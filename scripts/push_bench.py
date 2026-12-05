"""Push-recovery benchmark for trained walking policies.

Each robot walks (or stands) on a fixed command for 2 s, gets one horizontal
velocity kick on the pelvis (the same kind of push used in training), and is
watched for 4 s more. A fall is the env's own termination (pelvis below
0.55 m or torso tilted past ~53 deg).

Grid: 8 push directions x a range of kick sizes x commands, with N robots per
cell (random initial joint offsets and gait phase). Output: CSV of fall rates
and a polar plot of the largest kick each policy survives in each direction.

    python scripts/push_bench.py runs/gpu1/policy_best.pkl runs/gpu2_robust/policy_best.pkl \
        --labels standard robust --out results/push_bench
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpuwalk.env import EnvConfig, WalkEnv
from gpuwalk.ppo import load_policy, policy_mean

DIRS_DEG = [0, 45, 90, 135, 180, 225, 270, 315]   # 0 = push from behind (toward +x)


def run_policy(path: Path, kicks, cmds, n_per_cell, pre_s, post_s, seed):
    blob = load_policy(path)
    cfg = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9,
                  push_interval_steps=10**9)
    env = WalkEnv(cfg)
    params, norm = blob["params"], blob["norm"]
    pre, post = int(pre_s / env.dt), int(post_s / env.dt)
    n = len(kicks) * n_per_cell
    kick_mag = jnp.repeat(jnp.asarray(kicks, jnp.float32), n_per_cell)

    def one_env(rng, cmd, dvec):
        s = env.reset(rng)
        cmd_obs = cmd * jnp.array([2.0, 2.0, 0.25])

        def step(carry, t):
            s, fell, fell_pre = carry
            s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[45:48].set(cmd_obs))
            # one kick at the start of step `pre`
            q = s.data.qvel.at[:2].add(jnp.where(t == pre, dvec, 0.0))
            s = dataclasses.replace(s, data=s.data.replace(qvel=q))
            s = env.step(s, policy_mean(params, norm, s.obs))
            term = s.terminated > 0
            fell_pre = fell_pre | (term & (t < pre))
            fell = fell | (term & (t >= pre))
            return (s, fell, fell_pre), None

        (s, fell, fell_pre), _ = jax.lax.scan(step, (s, False, False), jnp.arange(pre + post))
        return fell, fell_pre

    @jax.jit
    def cell_batch(rng, cmd, theta):
        u = jnp.array([jnp.cos(theta), jnp.sin(theta)])
        dvecs = kick_mag[:, None] * u[None, :]
        rngs = jax.random.split(rng, n)
        return jax.vmap(one_env, in_axes=(0, None, 0))(rngs, cmd, dvecs)

    rows = []
    key = jax.random.PRNGKey(seed)
    for cmd in cmds:
        for deg in DIRS_DEG:
            key, k = jax.random.split(key)
            fell, fell_pre = cell_batch(k, jnp.asarray(cmd, jnp.float32), jnp.deg2rad(deg))
            fell = np.asarray(fell).reshape(len(kicks), n_per_cell)
            pre_f = np.asarray(fell_pre).reshape(len(kicks), n_per_cell)
            for i, kv in enumerate(kicks):
                ok = ~pre_f[i]  # only count robots that were still up when pushed
                rate = float(fell[i][ok].mean()) if ok.any() else float("nan")
                rows.append(dict(vx_cmd=cmd[0], dir_deg=deg, kick=kv, n=int(ok.sum()),
                                 fall_rate=rate, fell_before_push=int(pre_f[i].sum())))
    return rows


def max_survived(rows, vx, deg, kicks, thresh):
    """Largest kick such that it and every smaller kick have fall rate <= thresh."""
    best = 0.0
    for kv in kicks:
        r = next(r for r in rows if r["vx_cmd"] == vx and r["dir_deg"] == deg and r["kick"] == kv)
        if r["fall_rate"] <= thresh:
            best = kv
        else:
            break
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+", type=Path)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--kicks", type=float, nargs="+",
                   default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
    p.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.5], help="forward commands to test")
    p.add_argument("--n", type=int, default=32, help="robots per (command, direction, kick) cell")
    p.add_argument("--pre", type=float, default=2.0, help="seconds before the push")
    p.add_argument("--post", type=float, default=4.0, help="seconds watched after the push")
    p.add_argument("--thresh", type=float, default=0.05, help="fall rate counted as survived")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/push_bench"))
    a = p.parse_args()
    labels = a.labels or [pp.parent.name for pp in a.policies]
    cmds = [(vx, 0.0, 0.0) for vx in a.vx]
    a.out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for path, lab in zip(a.policies, labels):
        t0 = time.time()
        rows = run_policy(path, a.kicks, cmds, a.n, a.pre, a.post, a.seed)
        for r in rows:
            r["policy"] = lab
        all_rows += rows
        print(f"{lab}: {len(rows)} cells x {a.n} robots in {time.time() - t0:.0f} s")

    with open(a.out / "fall_rates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "vx_cmd", "dir_deg", "kick", "n", "fall_rate",
                                          "fell_before_push"])
        w.writeheader()
        w.writerows(all_rows)

    summary = []
    for lab in labels:
        rows = [r for r in all_rows if r["policy"] == lab]
        for vx in a.vx:
            ms = [max_survived(rows, vx, d, a.kicks, a.thresh) for d in DIRS_DEG]
            summary.append(dict(policy=lab, vx_cmd=vx, **{f"dir{d}": m for d, m in zip(DIRS_DEG, ms)},
                                mean=float(np.mean(ms))))
    with open(a.out / "max_kick.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['policy']:>12} vx={s['vx_cmd']:.1f}  mean max kick {s['mean']:.2f} m/s  "
              + " ".join(f"{s[f'dir{d}']:.2f}" for d in DIRS_DEG))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(a.vx), subplot_kw=dict(projection="polar"),
                             figsize=(5 * len(a.vx), 5), squeeze=False)
    th = np.deg2rad(DIRS_DEG + [DIRS_DEG[0]])
    for ax, vx in zip(axes[0], a.vx):
        for s in summary:
            if s["vx_cmd"] != vx:
                continue
            r = [s[f"dir{d}"] for d in DIRS_DEG]
            ax.plot(th, r + [r[0]], marker="o", label=s["policy"])
        ax.set_title(f"{'standing' if vx == 0 else f'walking {vx} m/s'}\nlargest kick survived (m/s)", fontsize=10)
        ax.set_theta_zero_location("S")  # push from behind drawn at the bottom
        ax.set_rlim(0, max(a.kicks))
    axes[0][0].legend(loc="upper left", bbox_to_anchor=(-0.15, 1.15), fontsize=8)
    fig.text(0.5, 0.01, f"pelvis velocity kick, {a.n} robots per cell, survived = fall rate <= "
             f"{a.thresh:.0%} for it and all smaller kicks; 0 deg = push from behind",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out / "push_polar.png", dpi=130)
    print(f"wrote {a.out}/fall_rates.csv, max_kick.csv, push_polar.png")


if __name__ == "__main__":
    main()
