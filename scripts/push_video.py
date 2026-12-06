"""Side-by-side push-recovery video: two policies, same start, same command, same kick.

    python scripts/push_video.py runs/gpu1/policy_best.pkl runs/gpu2_robust/policy_best.pkl \
        --labels standard robust --kick 1.5 --dir 90 --video media/push_side_by_side.mp4

Both robots walk at --vx, get one horizontal kick of --kick m/s (added to the base
velocity, like scripts/push_bench.py) at --pre seconds, and are watched for --post
seconds. With --search N, the first N seeds are tried and the first one where the
outcome differs (one falls, one stays up) is rendered; the clip is one trial, and
the fall rates over many trials are in results/push_bench/.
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

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import mjx  # noqa: E402

from gpuwalk.env import EnvConfig, WalkEnv  # noqa: E402
from gpuwalk.ppo import load_policy, policy_mean  # noqa: E402


def make(path):
    blob = load_policy(path)
    cfg = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9,
                  push_interval_steps=10**9)
    env = WalkEnv(cfg)
    params, norm = blob["params"], blob["norm"]

    @jax.jit
    def step(s, cmd, dv):
        s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[45:48].set(cmd * jnp.array([2.0, 2.0, 0.25])))
        s = dataclasses.replace(s, data=s.data.replace(qvel=s.data.qvel.at[:2].add(dv)))
        return env.step(s, policy_mean(params, norm, s.obs))

    return env, jax.jit(env.reset), step


def rollout(env, reset, step, seed, cmd, dvec, pre, n, keep_data=False):
    """Returns (fell_after_push, fell_before_push, list of MjData snapshots or None)."""
    s = reset(jax.random.PRNGKey(seed))
    datas, fell, fell_pre = [], False, False
    zero = jnp.zeros(2, jnp.float32)
    for t in range(n):
        s = step(s, cmd, dvec if t == pre else zero)
        term = bool(s.terminated)
        if term and t < pre:
            fell_pre = True
        if term and t >= pre and not fell:
            fell = True
        if term:
            # the env auto-resets on a fall, so this step's data is already a fresh robot:
            # stop here and hold the last pre-fall frame for the rest of the clip
            if keep_data and datas:
                datas += [None] * (n - len(datas))
            break
        if keep_data:
            datas.append(s.data)
    return fell, fell_pre, datas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policies", nargs=2, type=Path)
    p.add_argument("--labels", nargs=2, default=["standard", "robust"])
    p.add_argument("--vx", type=float, default=0.5)
    p.add_argument("--kick", type=float, default=1.5)
    p.add_argument("--dir", type=float, default=90.0, help="kick direction, degrees (0 = forward, 90 = left)")
    p.add_argument("--pre", type=float, default=2.0)
    p.add_argument("--post", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--search", type=int, default=0, help="try this many seeds for a differing outcome")
    p.add_argument("--video", type=Path, required=True)
    a = p.parse_args()

    sims = [make(pth) for pth in a.policies]
    env0 = sims[0][0]
    pre, n = int(a.pre / env0.dt), int((a.pre + a.post) / env0.dt)
    cmd = jnp.asarray([a.vx, 0.0, 0.0], jnp.float32)
    th = np.deg2rad(a.dir)
    dvec = jnp.asarray([a.kick * np.cos(th), a.kick * np.sin(th)], jnp.float32)

    seed = a.seed
    if a.search:
        for sd in range(a.seed, a.seed + a.search):
            res = [rollout(e, r, s, sd, cmd, dvec, pre, n)[:2] for e, r, s in sims]
            print(f"seed {sd}: " + ", ".join(f"{l} fell={f} (pre={fp})" for l, (f, fp) in zip(a.labels, res)))
            if not any(fp for _, fp in res) and res[0][0] != res[1][0]:
                seed = sd
                break
        else:
            print("no seed with differing outcomes; rendering --seed")

    outs = [rollout(e, r, s, seed, cmd, dvec, pre, n, keep_data=True) for e, r, s in sims]
    for l, (f, fp, _) in zip(a.labels, outs):
        print(f"render seed {seed}: {l} fell={f}")

    W, H = 480, 480
    panels = []
    for (env, _, _), (_, _, datas) in zip(sims, outs):
        m = env.mj_model
        d = mujoco.MjData(m)
        rnd = mujoco.Renderer(m, H, W)
        fr, last = [], None
        for i, dd in enumerate(datas):
            if i % 2:
                continue  # 25 fps from 50 Hz control
            if dd is None:  # fell: hold the last frame, dimmed
                img = (last * 0.55).astype(np.uint8)
                fr.append(img)
                continue
            mjx.get_data_into(d, m, dd)
            rnd.update_scene(d, "track")
            img = rnd.render().copy()
            last = img.copy()
            if pre <= i < pre + 25:  # red bar for half a second after the kick
                img[:12] = [220, 40, 40]
            fr.append(img)
        rnd.close()
        panels.append(fr)
    k = min(len(x) for x in panels)
    sep = np.full((H, 16, 3), 255, np.uint8)  # 480+16+480 = 976, a multiple of 16 for the encoder
    from PIL import Image, ImageDraw
    frames = []
    for i in range(k):
        im = Image.fromarray(np.concatenate([panels[0][i], sep, panels[1][i]], axis=1))
        dr = ImageDraw.Draw(im)
        for x, lab in ((12, a.labels[0]), (W + 16 + 12, a.labels[1])):
            dr.text((x, 20), lab, fill=(255, 255, 255), font_size=22)
        dr.text((12, H - 34), f"walking {a.vx} m/s, {a.kick} m/s kick at {a.dir:.0f} deg, t = {a.pre:.0f} s",
                fill=(220, 220, 220), font_size=16)
        frames.append(np.asarray(im))
    import imageio
    a.video.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.video, frames, fps=25, quality=7)
    print(f"wrote {a.video} ({k} frames); left = {a.labels[0]}, right = {a.labels[1]}")


if __name__ == "__main__":
    main()
