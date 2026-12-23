"""Walking on rough terrain: slopes, stairs up and down, bumps and blocks.

Same robot, actions and reward structure as `env.WalkEnv`, with four changes:

* the floor is the curriculum heightfield from `terrain.py`;
* the observation adds a 9 x 5 height scan around the robot (45 values,
  terrain height relative to where the ground would be under a level stance),
  so the policy can see a step before it hits it;
* every height-dependent term (foot clearance, foot contact, pelvis height,
  the fall check) is measured from the terrain under the robot, not from z=0;
* each robot has a terrain level. At every reset it moves up a level if it
  walked (path length) at least 70 % of the distance its commands asked for
  without falling, and down a level if it fell or covered less than 40 %. Robots that clear the
  hardest level are sent back to a random level, so the top does not collapse
  into one tile.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from . import robot, terrain
from .env import ACT_SIZE, EnvConfig, State, WalkEnv, _quat_rotate, _quat_rotate_inv

SCAN_X = jnp.linspace(-0.45, 0.75, 9)
SCAN_Y = jnp.linspace(-0.3, 0.3, 5)
N_SCAN = 45
OBS_SIZE = 50 + N_SCAN


@dataclass(frozen=True)
class TerrainConfig(EnvConfig):
    start_level_max: int = 3
    level_up: float = 0.7
    clear_ahead: float = 0.15     # m, swing-clearance lookahead (stairs: 0.35 m treads)
    level_down: float = 0.4
    terrain_seed: int = 0
    scan_noise: float = 0.02
    fixed_level: int = -1         # >= 0: no curriculum, always this level (evaluation)
    fixed_type: int = -1          # >= 0: always this terrain type


def sphere_feet(xml: str) -> str:
    """Sole boxes keep their mass and look but stop colliding; four small spheres
    at the sole corners collide instead. Box-on-heightfield contacts in MJX are
    much less stable than sphere-on-heightfield ones (see README)."""
    r = 0.015
    x0, x1 = robot.FOOT_X[0] + r, robot.FOOT_X[1] - r
    y = robot.FOOT_Y - r
    z = -robot.ANKLE_H + r
    for s in ("l", "r"):
        old = f'<geom name="{s}_sole" type="box"'
        i = xml.index(old)
        j = xml.index("/>", i) + 2
        box = xml[i:j].replace('contype="1" conaffinity="1"', 'contype="0" conaffinity="0"')
        spheres = "".join(f'<geom name="{s}_toe{k}" type="sphere" size="{r}" pos="{px} {py} {z}" mass="0" '
                          f'contype="1" conaffinity="1" rgba="0.12 0.12 0.14 1"/>'
                          for k, (px, py) in enumerate([(x0, -y), (x0, y), (x1, -y), (x1, y)]))
        xml = xml[:i] + box + spheres + xml[j:]
    return xml


def terrain_mjcf(nrow, ncol, spheres: bool = True) -> str:
    asset, geom = terrain.hfield_xml(nrow, ncol)
    xml = robot.mjcf()
    if spheres:
        xml = sphere_feet(xml)
    xml = xml.replace('<geom name="floor" type="plane" size="0 0 0.1" material="grid" contype="1" conaffinity="1"/>', geom)
    xml = xml.replace("</asset>", '<texture name="tgrid" type="2d" builtin="checker" rgb1="0.42 0.44 0.47" '
                      'rgb2="0.36 0.38 0.41" width="512" height="512"/><material name="terrain" texture="tgrid" '
                      f'texrepeat="{ncol * terrain.RES / 2:.0f} {nrow * terrain.RES / 2:.0f}" reflectance="0.05"/>'
                      + asset + "</asset>")
    return xml


class TerrainWalkEnv(WalkEnv):
    obs_size = OBS_SIZE

    def __init__(self, cfg: TerrainConfig = TerrainConfig(), impl: str | None = None, num_envs: int = 1):
        data01, self.field = terrain.build(cfg.terrain_seed)
        nrow, ncol = data01.shape
        m = mujoco.MjModel.from_xml_string(terrain_mjcf(nrow, ncol))
        m.hfield_data[:] = data01.ravel()
        self._mj = m
        self.cfg = cfg
        # heightfield contacts: a box on a heightfield can make several contacts
        self._make_data_kw = {"naconmax": 24 * num_envs} if impl == "warp" else {}
        self.mj_model = m
        self.model = mjx.put_model(m, impl=impl)
        if impl == "warp":
            from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
            o = self.model.opt
            o = o.replace(_impl=o._impl.replace(
                warn_overflow=int(OverflowType.ALL & ~OverflowType.ITERATIONS)))
            self.model = self.model.replace(opt=o)
        self.impl = impl
        self.dt = robot.PHYS_DT * robot.N_SUBSTEPS
        self.q0 = jnp.asarray(robot.default_qpos(m))
        self.default_joints = self.q0[7:]
        self.sole_ids = jnp.array([m.site(f"{s}_sole_site").id for s in ("l", "r")])
        lo, hi = m.jnt_range[1:].T
        self.ctrl_lo, self.ctrl_hi = jnp.asarray(lo), jnp.asarray(hi)
        self.hip_idx = jnp.array([0, 1, 6, 7])
        self.h_nom = robot.nominal_height()
        d0 = mujoco.MjData(m)
        d0.qpos[:] = np.asarray(self.q0)
        mujoco.mj_forward(m, d0)
        self.feet_rel0 = jnp.asarray(d0.site_xpos[np.asarray(self.sole_ids)] - d0.qpos[:3])
        nt = len(terrain.TYPES)
        lv = jnp.arange(terrain.LEVELS)
        ty = jnp.arange(nt)
        self.centers_x = -terrain.LEVELS * terrain.TILE / 2 + (lv + 0.5) * terrain.TILE
        self.centers_y = -nt * terrain.TILE / 2 + (ty + 0.5) * terrain.TILE

    # ------------------------------------------------------------ terrain
    def ground(self, x, y):
        return terrain.height(self.field, x, y)

    def scan(self, data, rng=None):
        quat = data.qpos[3:7]
        fwd = _quat_rotate(quat, jnp.array([1.0, 0.0, 0.0]))
        yaw = jnp.arctan2(fwd[1], fwd[0])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        gx, gy = jnp.meshgrid(SCAN_X, SCAN_Y, indexing="ij")
        px = data.qpos[0] + c * gx - s * gy
        py = data.qpos[1] + s * gx + c * gy
        h = self.ground(px, py).ravel()
        rel = h - (data.qpos[2] - self.h_nom)          # 0 = level ground under a nominal stance
        if rng is not None:
            rel = rel + self.cfg.scan_noise * self.cfg.obs_noise * jax.random.uniform(rng, rel.shape, minval=-1, maxval=1)
        return jnp.clip(rel, -1.0, 1.0)

    def _obs_t(self, data, cmd, last_act, phase, rng):
        k1, k2 = jax.random.split(rng)
        return jnp.concatenate([self._obs(data, cmd, last_act, phase, k1), 5.0 * self.scan(data, k2)])

    # ------------------------------------------------------------ api
    def reset(self, rng, forward=True, template=None, level=None, ttype=None, yaw=None):
        c = self.cfg
        k_q, k_v, k_cmd, k_ph, k_obs, k_lv, k_ty, k_pos, k_yaw, rng = jax.random.split(rng, 10)
        if level is None:
            level = jax.random.randint(k_lv, (), 0, c.start_level_max + 1)
        if c.fixed_level >= 0:
            level = jnp.asarray(c.fixed_level)
        if ttype is None:
            ttype = jax.random.randint(k_ty, (), 0, len(terrain.TYPES))
        if c.fixed_type >= 0:
            ttype = jnp.asarray(c.fixed_type)
        xy = jnp.array([self.centers_x[level], self.centers_y[ttype]]) + jax.random.uniform(k_pos, (2,), minval=-0.3, maxval=0.3)
        if yaw is None:
            yaw = jax.random.uniform(k_yaw, minval=-jnp.pi, maxval=jnp.pi)
        quat = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])
        z = self.h_nom + jnp.max(self.ground(xy[0] + jnp.array([-0.2, 0.2, 0.0, 0.0]),
                                             xy[1] + jnp.array([0.0, 0.0, -0.2, 0.2]))) + 0.02
        qpos = self.q0.at[7:].add(jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05))
        qpos = qpos.at[0:2].set(xy).at[2].set(z).at[3:7].set(quat)
        qvel = jax.random.uniform(k_v, (self.mj_model.nv,), minval=-0.1, maxval=0.1)
        if template is None:
            data = mjx.make_data(self.mj_model, impl=self.impl, **self._make_data_kw)
        else:
            data = template.replace(qacc_warmstart=jnp.zeros_like(template.qacc_warmstart),
                                    time=jnp.zeros_like(template.time))
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        if forward:
            data = mjx.forward(self.model, data)
        cmd = self._sample_cmd(k_cmd)
        last_act = jnp.zeros(ACT_SIZE)
        phase = jax.random.uniform(k_ph)
        obs = self._obs_t(data, cmd, last_act, phase, k_obs)
        zero = jnp.zeros(())
        metrics = {k: zero for k in c.reward_scales}
        metrics.update(vx=zero, level=level.astype(jnp.float32), level_hard=zero)
        feet = qpos[:3] + jax.vmap(lambda v: _quat_rotate(quat, v))(self.feet_rel0)
        s = State(data=data, obs=obs, final_obs=obs, reward=zero, done=zero, terminated=zero,
                  rng=rng, cmd=cmd, last_act=last_act, phase=phase, step=jnp.zeros((), jnp.int32),
                  feet_pos=feet, metrics=metrics)
        return TState(**{f.name: getattr(s, f.name) for f in dataclasses.fields(State)},
                      level=level.astype(jnp.int32), ttype=ttype.astype(jnp.int32),
                      spawn=qpos[:2], cmd_dist=zero, path=zero)

    def _rewards_t(self, s, data, act, feet_pos):
        c = self.cfg
        quat = data.qpos[3:7]
        lin = _quat_rotate_inv(quat, data.qvel[0:3])
        ang = data.qvel[3:6]
        grav = _quat_rotate_inv(quat, jnp.array([0.0, 0.0, -1.0]))
        jq = data.qpos[7:] - self.default_joints
        ph = jnp.array([s.phase, (s.phase + 0.5) % 1.0])
        stance = ph < 0.5
        swing_prog = jnp.clip((ph - 0.5) / 0.5, 0, 1)
        z_target = jnp.where(stance, 0.0, c.swing_height * jnp.sin(jnp.pi * swing_prog))
        g_feet = self.ground(feet_pos[:, 0], feet_pos[:, 1])
        feet_z = feet_pos[:, 2] - g_feet
        contact = feet_z < 0.02
        # Swing clearance looks ahead: the target height is measured from the higher of the ground
        # under the foot and the ground c.clear_ahead metres in front of it (heading direction), so
        # a swing foot in front of a riser is asked to lift over the step instead of into it.
        fwd = _quat_rotate(quat, jnp.array([1.0, 0.0, 0.0]))
        hx, hy = fwd[0], fwd[1]
        hn = jnp.sqrt(hx ** 2 + hy ** 2) + 1e-6
        g_ahead = self.ground(feet_pos[:, 0] + c.clear_ahead * hx / hn, feet_pos[:, 1] + c.clear_ahead * hy / hn)
        feet_z_clear = feet_pos[:, 2] - jnp.maximum(g_feet, g_ahead)
        feet_vel = (feet_pos - s.feet_pos) / self.dt
        moving = jnp.linalg.norm(s.cmd) > 0.05
        g_pelvis = jnp.mean(g_feet)
        r = dict(
            track_lin=jnp.exp(-jnp.sum((s.cmd[:2] - lin[:2]) ** 2) / 0.1),
            track_yaw=jnp.exp(-(s.cmd[2] - ang[2]) ** 2 / 0.2),
            lin_vel_z=lin[2] ** 2,
            ang_vel_xy=jnp.sum(ang[:2] ** 2),
            orientation=jnp.sum(grav[:2] ** 2),
            height=(data.qpos[2] - g_pelvis - self.h_nom) ** 2,
            torque=jnp.sum(data.actuator_force ** 2),
            action_rate=jnp.sum((act - s.last_act) ** 2),
            joint_vel=jnp.sum(data.qvel[6:] ** 2),
            hip_pose=jnp.sum(jq[self.hip_idx] ** 2),
            contact_match=jnp.where(moving, jnp.mean(contact == stance), jnp.mean(contact)),
            swing_height=jnp.where(moving, jnp.sum((feet_z_clear - z_target) ** 2 * ~stance), 0.0),
            feet_slip=jnp.sum(jnp.sum(feet_vel[:, :2] ** 2, axis=1) * contact),
            alive=jnp.ones(()),
        )
        return r, lin

    def step(self, s: "TState", action):
        c = self.cfg
        rng, k_push, k_obs, k_cmd, k_reset = jax.random.split(s.rng, 5)
        act = jnp.clip(action, -1.0, 1.0)
        target = jnp.clip(self.default_joints + c.action_scale * act, self.ctrl_lo, self.ctrl_hi)
        data = s.data
        push = jax.random.uniform(k_push, (2,), minval=-c.push_vel, maxval=c.push_vel)
        do_push = (s.step % c.push_interval_steps) == (c.push_interval_steps - 1)
        data = data.replace(qvel=data.qvel.at[:2].add(jnp.where(do_push, push, 0.0)))
        data = self._physics(data, target)
        feet_pos = data.site_xpos[self.sole_ids]
        r, lin = self._rewards_t(s, data, act, feet_pos)

        grav_z = _quat_rotate_inv(data.qpos[3:7], jnp.array([0.0, 0.0, -1.0]))[2]
        bad = jnp.any(~jnp.isfinite(data.qpos)) | jnp.any(~jnp.isfinite(data.qvel))
        g_here = self.ground(data.qpos[0], data.qpos[1])
        terminated = (data.qpos[2] - g_here < c.min_height) | (grav_z > -0.6) | bad
        step = s.step + 1
        truncated = step >= c.episode_steps
        done = terminated | truncated
        r["termination"] = terminated.astype(jnp.float32)
        reward = sum(c.reward_scales[k] * r[k] for k in r) * self.dt
        reward = jnp.where(bad, -1.0, reward)

        phase = (s.phase + self.dt / c.gait_period) % 1.0
        resample = (step % c.cmd_resample_steps) == 0
        cmd = jnp.where(resample, self._sample_cmd(k_cmd), s.cmd)
        cmd_dist = s.cmd_dist + jnp.linalg.norm(s.cmd[:2]) * self.dt
        # path length actually walked (a turning command walks a curve, so displacement would undercount)
        path = s.path + jnp.linalg.norm(data.qvel[:2]) * self.dt
        obs = self._obs_t(data, cmd, act, phase, k_obs)

        # curriculum (used only if this env resets now)
        up = (~terminated) & (path >= c.level_up * cmd_dist)
        down = terminated | (path < c.level_down * cmd_dist)
        new_level = jnp.clip(s.level + up.astype(jnp.int32) - (down & ~up).astype(jnp.int32), 0, terrain.LEVELS - 1)
        k_top, k_reset = jax.random.split(k_reset)
        cleared_top = up & (s.level == terrain.LEVELS - 1)
        new_level = jnp.where(cleared_top, jax.random.randint(k_top, (), 0, terrain.LEVELS), new_level)

        metrics = {k: v.astype(jnp.float32) for k, v in r.items()}
        metrics.update(vx=lin[0], level=s.level.astype(jnp.float32),
                       level_hard=(s.level >= terrain.LEVELS - 3).astype(jnp.float32))
        nxt = TState(data=data, obs=obs, final_obs=obs, reward=reward,
                     done=done.astype(jnp.float32), terminated=terminated.astype(jnp.float32),
                     rng=rng, cmd=cmd, last_act=act, phase=phase, step=step, feet_pos=feet_pos,
                     metrics=metrics, level=s.level, ttype=s.ttype, spawn=s.spawn, cmd_dist=cmd_dist, path=path)
        fresh = self.reset(k_reset, forward=False, template=data, level=new_level)
        fresh = dataclasses.replace(fresh, final_obs=obs, reward=reward, done=nxt.done,
                                    terminated=nxt.terminated, metrics=metrics)
        data_out = nxt.data.where(done, fresh.data)
        rest = jax.tree.map(lambda a, b: jnp.where(done, a, b),
                            dataclasses.replace(fresh, data=None), dataclasses.replace(nxt, data=None))
        return dataclasses.replace(rest, data=data_out)


@jax.tree_util.register_dataclass
@dataclass
class TState(State):
    level: jax.Array = None
    ttype: jax.Array = None
    spawn: jax.Array = None
    cmd_dist: jax.Array = None
    path: jax.Array = None
