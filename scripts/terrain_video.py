"""Video of a rough-terrain policy: one clip per terrain type.

    python scripts/terrain_video.py runs/terrain1/policy_last.pkl --levels 6,6,6,6,6 --video media/terrain.mp4

Each clip spawns the robot at the centre of a tile facing +x and walks it
forward. Physics and policy run in MJX (Warp backend); frames are rendered
with the regular MuJoCo renderer from the robot's qpos.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import imageio  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from gpuwalk import terrain  # noqa: E402
from gpuwalk.ppo import load_policy, policy_mean  # noqa: E402
from gpuwalk.terrain_env import TerrainConfig, TerrainWalkEnv  # noqa: E402
from scripts.terrain_eval import NICE, level_desc  # noqa: E402


def caption(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 38], fill=(20, 22, 26))
    dr.text((14, 7), text, fill=(235, 235, 235), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--levels", default="6,6,6,6,6", help="level per terrain type, in TYPES order")
    ap.add_argument("--vx", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--video", type=Path, default=Path("media/terrain.mp4"))
    a = ap.parse_args()
    blob = load_policy(a.policy)
    cfg = TerrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9, push_interval_steps=10**9)
    env = TerrainWalkEnv(cfg, impl="warp", num_envs=1)
    params, norm = blob["params"], blob["norm"]
    cmd = jnp.array([a.vx, 0.0, 0.0], jnp.float32)
    reset = jax.jit(jax.vmap(lambda k, lv, ty: env.reset(k, level=lv, ttype=ty, yaw=jnp.zeros(()))))

    @jax.jit
    def step(s):
        def one(s):
            s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[45:48].set(cmd * jnp.array([2.0, 2.0, 0.25])))
            return env.step(s, policy_mean(params, norm, s.obs))
        return jax.vmap(one)(s)

    m = env.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 540, 960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("pelvis").id
    cam.distance, cam.elevation, cam.azimuth = 3.6, -14, 120
    frames = []
    levels = [int(x) for x in a.levels.split(",")]
    for ti, (t, lv) in enumerate(zip(terrain.TYPES, levels)):
        s = reset(jax.random.split(jax.random.PRNGKey(ti), 1), jnp.array([lv]), jnp.array([ti]))
        fell = False
        text = f"{NICE[t]}, level {lv} ({level_desc(t, lv)}), {a.vx} m/s command"
        for i in range(int(a.seconds / env.dt)):
            s = step(s)
            if float(s.terminated[0]) > 0:
                fell = True
            if fell:
                break
            d.qpos[:] = np.asarray(s.data.qpos[0])
            mujoco.mj_forward(m, d)
            if i % 2 == 0:
                r.update_scene(d, cam)
                frames.append(caption(r.render(), text))
        print(f"{t} L{lv}: {'FELL' if fell else 'ok'}")
    a.video.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.video, frames, fps=25, quality=7)
    print(f"wrote {a.video} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
