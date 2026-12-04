"""Velocity-tracking walking environment, written as pure JAX functions.

Every function here works on one environment; ``jax.vmap`` turns them into a
batch of thousands of independent robots that step together on the GPU. The
whole state is a pytree, so a rollout is a single ``jax.lax.scan``.

The policy sees proprioception, a body-velocity command (vx, vy, yaw rate) and
a gait clock, and outputs joint-position offsets around the standing pose.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from . import robot

OBS_SIZE = 50
ACT_SIZE = 12


@dataclass(frozen=True)
class EnvConfig:
    episode_steps: int = 1000            # 20 s at 50 Hz
    action_scale: float = 0.4            # rad per unit action
    gait_period: float = 0.8             # s, one left+right cycle
    swing_height: float = 0.09           # m, peak foot clearance
    cmd_vx: tuple = (-0.4, 1.0)          # m/s
    cmd_vy: tuple = (-0.3, 0.3)
    cmd_yaw: tuple = (-0.8, 0.8)         # rad/s
    cmd_resample_steps: int = 400        # resample command every 8 s
    push_interval_steps: int = 250       # random push every 5 s
    push_vel: float = 0.5                # max pelvis velocity kick, m/s
    obs_noise: float = 1.0               # multiplier on per-term noise
    min_height: float = 0.55
    reward_scales: dict = field(default_factory=lambda: dict(
        track_lin=2.0,
        track_yaw=1.0,
        lin_vel_z=-2.0,
        ang_vel_xy=-0.05,
        orientation=-5.0,
        height=-10.0,
        torque=-2e-5,
        action_rate=-0.01,
        joint_vel=-1e-3,
        hip_pose=-1.0,
        contact_match=1.0,
        swing_height=-20.0,
        feet_slip=-0.25,
        alive=0.5,
        termination=-50.0,
    ))


def _quat_rotate_inv(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate world vector v into the frame of unit quaternion q (w, x, y, z)."""
    w, u = q[0], q[1:]
    return v * (2 * w * w - 1) - 2 * w * jnp.cross(u, v) + 2 * u * jnp.dot(u, v)


def _quat_rotate(q: jax.Array, v: jax.Array) -> jax.Array:
    w, u = q[0], q[1:]
    return v * (2 * w * w - 1) + 2 * w * jnp.cross(u, v) + 2 * u * jnp.dot(u, v)


@jax.tree_util.register_dataclass
@dataclass
class State:
    data: Any               # mjx.Data
    obs: jax.Array          # observation after this step (post-reset if done)
    final_obs: jax.Array    # observation before auto-reset (for bootstrapping)
    reward: jax.Array
    done: jax.Array         # episode ended (terminated or truncated)
    terminated: jax.Array   # fell over
    rng: jax.Array
    cmd: jax.Array          # (3,) vx, vy, yaw rate
    last_act: jax.Array
    phase: jax.Array        # gait clock in [0, 1)
    step: jax.Array
    feet_pos: jax.Array     # (2, 3) sole sites at the previous control step
    metrics: dict


class WalkEnv:
    def __init__(self, cfg: EnvConfig = EnvConfig(), impl: str | None = None, num_envs: int = 1):
        """``num_envs`` only matters for the Warp backend, which allocates one
        contact buffer shared by all environments (8 slots per robot)."""
        self.cfg = cfg
        self._make_data_kw = {"naconmax": 8 * num_envs} if impl == "warp" else {}
        self.mj_model = robot.load_model()
        self.model = mjx.put_model(self.mj_model, impl=impl)
        if impl == "warp":
            # 4 solver iterations is deliberate (same as the JAX backend, which
            # caps silently); keep Warp's overflow warnings but drop this one.
            from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
            o = self.model.opt
            o = o.replace(_impl=o._impl.replace(
                warn_overflow=int(OverflowType.ALL & ~OverflowType.ITERATIONS)))
            self.model = self.model.replace(opt=o)
        self.impl = impl
        self.dt = robot.PHYS_DT * robot.N_SUBSTEPS
        self.q0 = jnp.asarray(robot.default_qpos(self.mj_model))
        self.default_joints = self.q0[7:]
        self.sole_ids = jnp.array([self.mj_model.site(f"{s}_sole_site").id for s in ("l", "r")])
        lo, hi = self.mj_model.jnt_range[1:].T
        self.ctrl_lo, self.ctrl_hi = jnp.asarray(lo), jnp.asarray(hi)
        # hip yaw / roll indices within the 12 actuated joints
        self.hip_idx = jnp.array([0, 1, 6, 7])
        self.h_nom = robot.nominal_height()
        import mujoco
        d0 = mujoco.MjData(self.mj_model)
        d0.qpos[:] = np.asarray(self.q0)
        mujoco.mj_forward(self.mj_model, d0)
        self.feet0 = jnp.asarray(d0.site_xpos[np.asarray(self.sole_ids)])

    # ------------------------------------------------------------------ utils
    def _sample_cmd(self, rng):
        c = self.cfg
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        cmd = jnp.array([
            jax.random.uniform(k1, minval=c.cmd_vx[0], maxval=c.cmd_vx[1]),
            jax.random.uniform(k2, minval=c.cmd_vy[0], maxval=c.cmd_vy[1]),
            jax.random.uniform(k3, minval=c.cmd_yaw[0], maxval=c.cmd_yaw[1]),
        ])
        # 10% of commands are "stand still" (step in place)
        return jnp.where(jax.random.uniform(k4) < 0.1, jnp.zeros(3), cmd)

    def _obs(self, data, cmd, last_act, phase, rng):
        n = self.cfg.obs_noise
        quat = data.qpos[3:7]
        grav = _quat_rotate_inv(quat, jnp.array([0.0, 0.0, -1.0]))
        ang = data.qvel[3:6]                       # free-joint ang vel is in body frame
        lin = _quat_rotate_inv(quat, data.qvel[0:3])
        jq = data.qpos[7:] - self.default_joints
        jv = data.qvel[6:]
        noise = lambda k, shape, s: n * s * jax.random.uniform(k, shape, minval=-1, maxval=1)
        k = jax.random.split(rng, 5)
        obs = jnp.concatenate([
            grav + noise(k[0], (3,), 0.05),
            ang * 0.25 + noise(k[1], (3,), 0.05),
            lin * 2.0 + noise(k[2], (3,), 0.1),
            jq + noise(k[3], (12,), 0.01),
            jv * 0.05 + noise(k[4], (12,), 0.075),
            last_act,
            cmd * jnp.array([2.0, 2.0, 0.25]),
            jnp.sin(2 * jnp.pi * phase)[None],
            jnp.cos(2 * jnp.pi * phase)[None],
        ])
        return obs

    # -------------------------------------------------------------- api
    def reset(self, rng: jax.Array, forward: bool = True, template=None) -> State:
        """New episode. ``forward=False`` (used for auto-reset inside ``step``)
        skips the kinematics pass; the next physics step recomputes it.
        ``template`` reuses an existing mjx.Data instead of allocating one,
        which the Warp backend needs inside a jitted, vmapped step."""
        k_q, k_v, k_cmd, k_ph, k_obs, rng = jax.random.split(rng, 6)
        qpos = self.q0.at[7:].add(jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05))
        qvel = jax.random.uniform(k_v, (self.mj_model.nv,), minval=-0.1, maxval=0.1)
        if template is None:
            data = mjx.make_data(self.mj_model, impl=self.impl, **self._make_data_kw)  # Warp needs the MjModel
        else:
            data = template.replace(qacc_warmstart=jnp.zeros_like(template.qacc_warmstart),
                                    time=jnp.zeros_like(template.time))
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        if forward:
            data = mjx.forward(self.model, data)
        cmd = self._sample_cmd(k_cmd)
        last_act = jnp.zeros(ACT_SIZE)
        phase = jax.random.uniform(k_ph)
        obs = self._obs(data, cmd, last_act, phase, k_obs)
        zero = jnp.zeros(())
        metrics = {k: zero for k in self.cfg.reward_scales}
        metrics["vx"] = zero
        return State(
            data=data, obs=obs, final_obs=obs, reward=zero, done=zero, terminated=zero,
            rng=rng, cmd=cmd, last_act=last_act, phase=phase, step=jnp.zeros((), jnp.int32),
            feet_pos=self.feet0, metrics=metrics,
        )

    def _physics(self, data, ctrl):
        def body(d, _):
            return mjx.step(self.model, d), None
        data = data.replace(ctrl=ctrl)
        data, _ = jax.lax.scan(body, data, None, length=robot.N_SUBSTEPS)
        return data

    def _rewards(self, s: State, data, act, feet_pos):
        c = self.cfg
        quat = data.qpos[3:7]
        lin = _quat_rotate_inv(quat, data.qvel[0:3])
        ang = data.qvel[3:6]
        grav = _quat_rotate_inv(quat, jnp.array([0.0, 0.0, -1.0]))
        jq = data.qpos[7:] - self.default_joints

        # gait clock: left foot stance for phase in [0, .5), right for [.5, 1)
        ph = jnp.array([s.phase, (s.phase + 0.5) % 1.0])
        stance = ph < 0.5
        swing_prog = jnp.clip((ph - 0.5) / 0.5, 0, 1)
        z_target = jnp.where(stance, 0.0, c.swing_height * jnp.sin(jnp.pi * swing_prog))
        feet_z = feet_pos[:, 2]
        contact = feet_z < 0.015
        feet_vel = (feet_pos - s.feet_pos) / self.dt
        # ignore the clock when commanded to stand still
        moving = jnp.linalg.norm(s.cmd) > 0.05

        r = dict(
            track_lin=jnp.exp(-jnp.sum((s.cmd[:2] - lin[:2]) ** 2) / 0.1),
            track_yaw=jnp.exp(-(s.cmd[2] - ang[2]) ** 2 / 0.2),
            lin_vel_z=lin[2] ** 2,
            ang_vel_xy=jnp.sum(ang[:2] ** 2),
            orientation=jnp.sum(grav[:2] ** 2),
            height=(data.qpos[2] - self.h_nom) ** 2,
            torque=jnp.sum(data.actuator_force ** 2),
            action_rate=jnp.sum((act - s.last_act) ** 2),
            joint_vel=jnp.sum(data.qvel[6:] ** 2),
            hip_pose=jnp.sum(jq[self.hip_idx] ** 2),
            contact_match=jnp.where(moving, jnp.mean(contact == stance), jnp.mean(contact)),
            swing_height=jnp.where(moving, jnp.sum((feet_z - z_target) ** 2 * ~stance), 0.0),
            feet_slip=jnp.sum(jnp.sum(feet_vel[:, :2] ** 2, axis=1) * contact),
            alive=jnp.ones(()),
        )
        return r, lin

    def step(self, s: State, action: jax.Array) -> State:
        c = self.cfg
        rng, k_push, k_pushdir, k_obs, k_cmd, k_reset = jax.random.split(s.rng, 6)
        act = jnp.clip(action, -1.0, 1.0)
        target = jnp.clip(self.default_joints + c.action_scale * act, self.ctrl_lo, self.ctrl_hi)

        data = s.data
        # random pushes: kick the pelvis horizontal velocity
        push = jax.random.uniform(k_push, (2,), minval=-c.push_vel, maxval=c.push_vel)
        do_push = (s.step % c.push_interval_steps) == (c.push_interval_steps - 1)
        data = data.replace(qvel=data.qvel.at[:2].add(jnp.where(do_push, push, 0.0)))

        data = self._physics(data, target)
        feet_pos = data.site_xpos[self.sole_ids]
        r, lin = self._rewards(s, data, act, feet_pos)

        grav_z = _quat_rotate_inv(data.qpos[3:7], jnp.array([0.0, 0.0, -1.0]))[2]
        bad = jnp.any(~jnp.isfinite(data.qpos)) | jnp.any(~jnp.isfinite(data.qvel))
        terminated = (data.qpos[2] < c.min_height) | (grav_z > -0.6) | bad
        step = s.step + 1
        truncated = step >= c.episode_steps
        done = terminated | truncated

        r["termination"] = terminated.astype(jnp.float32)
        reward = sum(c.reward_scales[k] * r[k] for k in r) * self.dt
        reward = jnp.where(bad, -1.0, reward)

        phase = (s.phase + self.dt / c.gait_period) % 1.0
        resample = (step % c.cmd_resample_steps) == 0
        cmd = jnp.where(resample, self._sample_cmd(k_cmd), s.cmd)
        obs = self._obs(data, cmd, act, phase, k_obs)

        metrics = {k: v.astype(jnp.float32) for k, v in r.items()}
        metrics["vx"] = lin[0]

        nxt = State(
            data=data, obs=obs, final_obs=obs, reward=reward,
            done=done.astype(jnp.float32), terminated=terminated.astype(jnp.float32),
            rng=rng, cmd=cmd, last_act=act, phase=phase, step=step, feet_pos=feet_pos,
            metrics=metrics,
        )
        # auto-reset finished environments, keeping this step's reward/done
        fresh = self.reset(k_reset, forward=False, template=data)
        fresh = State(
            data=fresh.data, obs=fresh.obs, final_obs=obs, reward=reward,
            done=nxt.done, terminated=nxt.terminated, rng=fresh.rng, cmd=fresh.cmd,
            last_act=fresh.last_act, phase=fresh.phase, step=fresh.step,
            feet_pos=fresh.feet_pos, metrics=metrics,
        )
        # mjx.Data.where knows which Warp buffers are shared across envs (contacts)
        # and must not be selected per env; everything else is a plain select.
        data = nxt.data.where(done, fresh.data)
        rest = jax.tree.map(lambda a, b: jnp.where(done, a, b),
                            dataclasses.replace(fresh, data=None), dataclasses.replace(nxt, data=None))
        return dataclasses.replace(rest, data=data)


def batch(env: WalkEnv):
    """Vectorised reset/step over a leading batch axis."""
    return jax.vmap(env.reset), jax.vmap(env.step)
