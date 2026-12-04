"""Throughput benchmark: simulated control steps per second vs batch size.

    python scripts/bench.py                         # JAX backend
    python scripts/bench.py --impl warp             # MuJoCo Warp backend
    python scripts/bench.py --sizes 1024 4096 16384

One "env step" = 5 physics steps (20 ms of robot time), with observations and
rewards. Real-time factor = env steps/s * 0.02.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from gpuwalk.env import WalkEnv, batch  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["jax", "warp"], default="jax")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 64, 256, 1024, 4096, 8192])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("results/bench.json"))
    a = p.parse_args()

    dev = str(jax.devices()[0])
    print(f"device: {dev}  impl: {a.impl}")
    rows = []
    env = None
    for n in a.sizes:
        env = WalkEnv(impl=a.impl, num_envs=n)
        reset, step = batch(env)
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        s = jax.jit(reset)(keys)

        @jax.jit
        def roll(s, k):
            def f(c, _):
                s, k = c
                k, kk = jax.random.split(k)
                s = step(s, 0.3 * jax.random.normal(kk, (n, 12)))
                return (s, k), s.reward.mean()
            return jax.lax.scan(f, (s, k), None, length=a.steps)
        t = time.time()
        (s, k), r = roll(s, jax.random.PRNGKey(1))
        jax.block_until_ready(r)
        compile_s = time.time() - t
        t = time.time()
        (s, k), r = roll(s, k)
        jax.block_until_ready(r)
        run = time.time() - t
        sps = n * a.steps / run
        rows.append(dict(num_envs=n, env_steps_per_s=sps, physics_steps_per_s=sps * 5,
                         realtime_factor=sps * env.dt, compile_s=compile_s))
        print(f"envs={n:6d}  env-steps/s={sps:12,.0f}  physics-steps/s={sps*5:12,.0f}  "
              f"x real-time={sps*env.dt:10,.0f}  (compile {compile_s:.0f}s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(device=dev, impl=a.impl, rows=rows), indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
