"""Train a walking policy with thousands of parallel MJX humanoids.

    python scripts/train.py                       # GPU defaults: 4096 envs, 200M steps
    python scripts/train.py --num-envs 8192       # bigger batch if VRAM allows
    python scripts/train.py --impl warp           # MuJoCo Warp backend (NVIDIA Warp kernels)
    python scripts/train.py --preset cpu-smoke    # tiny run to check everything works
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "warp" in sys.argv:
    # JAX preallocates 75 % of the GPU by default, which leaves Warp's kernels and
    # CUDA graphs no room on an 8 GB card
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax  # noqa: E402

from gpuwalk.env import EnvConfig, WalkEnv  # noqa: E402
from gpuwalk.ppo import PPOConfig, train  # noqa: E402
from gpuwalk.terrain_env import TerrainConfig, TerrainWalkEnv  # noqa: E402

PRESETS = {
    "gpu": PPOConfig(),
    "gpu-small": PPOConfig(num_envs=2048, total_steps=100_000_000),  # 6-8 GB laptop GPUs
    "cpu": PPOConfig(num_envs=256, unroll=24, total_steps=8_000_000, minibatches=4, epochs=4),
    "cpu-smoke": PPOConfig(num_envs=32, unroll=16, total_steps=32 * 16 * 3, minibatches=2, epochs=2),
    "terrain": PPOConfig(num_envs=4096, total_steps=600_000_000),
}

SHOW = ["iter", "env_steps", "steps_per_s", "reward_per_step", "ep_len", "fall_rate",
        "rew/vx", "rew/track_lin", "rew/level", "rew/level_hard", "approx_kl", "action_std"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="gpu")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--total-steps", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--impl", choices=["jax", "warp"], default="jax")
    p.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--push-vel", type=float, help="max random pelvis kick, m/s (default 0.5)")
    p.add_argument("--push-interval", type=int, help="control steps between kicks (default 250 = 5 s)")
    p.add_argument("--init", type=Path, help="warm-start from a saved policy (same observation size)")
    p.add_argument("--terrain", action="store_true", help="rough-terrain curriculum (slopes, stairs, bumps, blocks)")
    a = p.parse_args()

    cfg = PRESETS[a.preset]
    over = {k: v for k, v in dict(num_envs=a.num_envs, seed=a.seed,
                                  total_steps=int(a.total_steps) if a.total_steps else None).items() if v is not None}
    cfg = replace(cfg, **over)

    print(f"JAX {jax.__version__} devices: {jax.devices()}")
    if jax.default_backend() != "gpu":
        print("WARNING: no GPU visible to JAX; this will be slow. See README 'Fedora setup'.")
    env_over = {k: v for k, v in dict(push_vel=a.push_vel, push_interval_steps=a.push_interval).items()
                if v is not None}
    if a.terrain:
        env = TerrainWalkEnv(TerrainConfig(**env_over), impl=a.impl, num_envs=cfg.num_envs)
    else:
        env = WalkEnv(EnvConfig(**env_over), impl=a.impl, num_envs=cfg.num_envs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps(
        dict(ppo=asdict(cfg), env=asdict(env.cfg), impl=a.impl, device=str(jax.devices()[0])), indent=2))

    log_f = open(a.out / "log.csv", "w", newline="")
    writer = None

    def log(stats):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(log_f, fieldnames=list(stats))
            writer.writeheader()
        writer.writerow(stats)
        log_f.flush()
        print("  ".join(f"{k.split('/')[-1]}={stats[k]:.4g}" for k in SHOW if k in stats), flush=True)

    train(env, cfg, a.out, log=log, ckpt_every=a.ckpt_every, init_policy=a.init)
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
