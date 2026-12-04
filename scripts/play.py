"""Run a trained policy and record a video, or watch it live.

    python scripts/play.py runs/<run>/policy_best.pkl --vx 0.8 --video walk.mp4
    python scripts/play.py runs/<run>/policy_best.pkl --viewer          # live window
    python scripts/play.py runs/<run>/policy_best.pkl --tour --video tour.mp4

The policy runs inside the same JAX/MJX environment it was trained in; frames
are rendered with the regular MuJoCo renderer from the MJX state.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import mjx  # noqa: E402

from gpuwalk.env import EnvConfig, WalkEnv  # noqa: E402
from gpuwalk.ppo import load_policy, policy_mean  # noqa: E402

# (seconds, vx, vy, yaw) segments for --tour
TOUR = [(3, 0.0, 0.0, 0.0), (5, 0.6, 0.0, 0.0), (4, 1.0, 0.0, 0.0), (4, 0.5, 0.0, 0.6),
        (3, 0.0, 0.25, 0.0), (3, -0.3, 0.0, 0.0), (3, 0.0, 0.0, 0.0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", type=Path)
    p.add_argument("--vx", type=float, default=0.6)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--tour", action="store_true", help="scripted sequence of commands")
    p.add_argument("--push", action="store_true", help="keep random pushes on")
    p.add_argument("--video", type=Path)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    blob = load_policy(a.policy)
    cfg = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9,
                  push_interval_steps=cfg.push_interval_steps if a.push else 10**9)
    env = WalkEnv(cfg)
    params, norm = blob["params"], blob["norm"]

    schedule = TOUR if a.tour else [(a.seconds, a.vx, a.vy, a.yaw)]
    cmds = np.concatenate([np.tile([vx, vy, w], (int(t / env.dt), 1)) for t, vx, vy, w in schedule])

    @jax.jit
    def act_step(s, cmd):
        # overwrite the command (and its slot in the observation) every step
        s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[45:48].set(cmd * jnp.array([2.0, 2.0, 0.25])))
        return env.step(s, policy_mean(params, norm, s.obs))

    s = jax.jit(env.reset)(jax.random.PRNGKey(a.seed))
    m = env.mj_model
    d = mujoco.MjData(m)
    frames, xs, vxs, falls = [], [], [], 0
    renderer = mujoco.Renderer(m, 480, 640) if a.video else None
    viewer = None
    if a.viewer:
        viewer = mujoco.viewer.launch_passive(m, d)

    t0 = time.time()
    for i, cmd in enumerate(cmds):
        s = act_step(s, jnp.asarray(cmd, jnp.float32))
        falls += int(s.terminated)
        mjx.get_data_into(d, m, s.data)
        xs.append(d.qpos[:3].copy())
        vxs.append(float(s.metrics["vx"]))
        if renderer is not None and i % 2 == 0:  # 25 fps
            renderer.update_scene(d, "track")
            frames.append(renderer.render())
        if viewer is not None:
            viewer.sync()
            time.sleep(max(0.0, env.dt * (i + 1) - (time.time() - t0)))
            if not viewer.is_running():
                break

    xs = np.array(xs)
    print(f"steps={len(xs)}  falls={falls}  distance={np.linalg.norm(xs[-1, :2] - xs[0, :2]):.2f} m  "
          f"mean vx={np.mean(vxs):.2f} m/s (cmd {cmds[:, 0].mean():.2f})")
    if a.video:
        import imageio
        a.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(a.video, frames, fps=25, quality=7)
        print(f"wrote {a.video}")


if __name__ == "__main__":
    main()
