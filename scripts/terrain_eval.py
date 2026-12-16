"""Evaluate a rough-terrain policy on every terrain type and level.

    python scripts/terrain_eval.py runs/terrain1/policy_last.pkl --out results/terrain_eval

Robots are spawned at the centre of each (type, level) tile, facing a random
direction, and commanded to walk forward at --vx for --seconds. Pyramids go
up or down in every direction, so every robot meets the tile's terrain. A run
counts as a fall if the robot falls once; distance is measured from the spawn
point. No pushes, no observation noise.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gpuwalk import terrain  # noqa: E402
from gpuwalk.ppo import load_policy, policy_mean  # noqa: E402
from gpuwalk.terrain_env import TerrainConfig, TerrainWalkEnv  # noqa: E402

NICE = {"rough": "Rough", "slope": "Slope", "stairs_dn": "Stairs down", "stairs_up": "Stairs up", "blocks": "Blocks"}


def level_desc(t, lv):
    d = terrain.difficulty(lv)
    return {"rough": f"{100 * (0.005 + 0.055 * d):.1f} cm", "slope": f"{3 + 17 * d:.0f} deg",
            "stairs_dn": f"{100 * (0.02 + 0.12 * d):.1f} cm", "stairs_up": f"{100 * (0.02 + 0.12 * d):.1f} cm",
            "blocks": f"+-{100 * (0.01 + 0.09 * d):.0f} cm"}[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--per-tile", type=int, default=40)
    ap.add_argument("--vx", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--impl", default="warp")
    ap.add_argument("--out", type=Path, default=Path("results/terrain_eval"))
    a = ap.parse_args()

    blob = load_policy(a.policy)
    cfg = TerrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9, push_interval_steps=10**9)
    nt, nl = len(terrain.TYPES), terrain.LEVELS
    tt, ll = np.meshgrid(np.arange(nt), np.arange(nl), indexing="ij")
    tt = np.repeat(tt.ravel(), a.per_tile)
    ll = np.repeat(ll.ravel(), a.per_tile)
    n = len(tt)
    env = TerrainWalkEnv(cfg, impl=a.impl, num_envs=n)
    params, norm = blob["params"], blob["norm"]
    cmd = jnp.array([a.vx, 0.0, 0.0], jnp.float32)

    reset = jax.jit(jax.vmap(lambda k, lv, ty: env.reset(k, level=lv, ttype=ty)))

    @jax.jit
    def step(s):
        def one(s):
            s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[45:48].set(cmd * jnp.array([2.0, 2.0, 0.25])))
            return env.step(s, policy_mean(params, norm, s.obs))
        return jax.vmap(one)(s)

    s = reset(jax.random.split(jax.random.PRNGKey(0), n), jnp.asarray(ll), jnp.asarray(tt))
    spawn = np.asarray(s.data.qpos[:, :2])
    fell = np.zeros(n, bool)
    dist = np.zeros(n)
    climb = np.zeros(n)
    z0 = np.asarray(env.ground(s.data.qpos[:, 0], s.data.qpos[:, 1]))
    for _ in range(int(a.seconds / env.dt)):
        s = step(s)
        term = np.asarray(s.terminated) > 0
        alive = ~fell & ~term
        q = np.asarray(s.data.qpos[:, :3])
        g = np.asarray(env.ground(s.data.qpos[:, 0], s.data.qpos[:, 1]))
        dist = np.where(alive, np.linalg.norm(q[:, :2] - spawn, axis=1), dist)
        climb = np.where(alive, np.maximum(climb, np.abs(g - z0)), climb)
        fell |= term

    rows = []
    for ti, t in enumerate(terrain.TYPES):
        for lv in range(nl):
            m = (tt == ti) & (ll == lv)
            rows.append({"terrain": t, "level": lv, "difficulty": level_desc(t, lv),
                         "fall_pct": 100 * float(fell[m].mean()), "mean_dist_m": float(dist[m].mean()),
                         "mean_height_change_m": float(climb[m].mean())})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "eval.json").write_text(json.dumps({"policy": str(a.policy), "vx": a.vx, "seconds": a.seconds,
                                                 "robots_per_tile": a.per_tile, "rows": rows}, indent=2))

    F = np.array([[r["fall_pct"] for r in rows if r["terrain"] == t] for t in terrain.TYPES])
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    ax.imshow(F, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, t in enumerate(terrain.TYPES):
        for j in range(nl):
            ax.text(j, i - 0.12, f"{F[i, j]:.0f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if F[i, j] > 55 else "#1f1f1f")
            ax.text(j, i + 0.25, level_desc(t, j), ha="center", va="center", fontsize=6.5,
                    color="white" if F[i, j] > 55 else "#6b6b6b")
    ax.set_yticks(range(nt), [NICE[t] for t in terrain.TYPES], fontsize=9)
    ax.set_xticks(range(nl), [str(i) for i in range(nl)], fontsize=9)
    ax.set_xlabel("terrain level", color="#6b6b6b")
    ax.set_title(f"Fall rate walking {a.vx} m/s for {a.seconds:.0f} s ({a.per_tile} robots per tile; the policy sees a 9 x 5 height scan)",
                 fontsize=10, loc="left", color="#1f1f1f")
    fig.tight_layout()
    fig.savefig(a.out / "fall_rate.png", dpi=150)
    for r in rows:
        print(f"{r['terrain']:10s} L{r['level']}  {r['difficulty']:>8s}  fall {r['fall_pct']:5.1f} %  dist {r['mean_dist_m']:.2f} m")


if __name__ == "__main__":
    main()
