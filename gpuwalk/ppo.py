"""Proximal Policy Optimisation in pure JAX.

One training iteration (rollout of ``unroll`` steps in every environment, GAE,
``epochs`` x ``minibatches`` SGD updates) is a single jitted function, so the
simulator, the policy and the optimiser all stay on the GPU with no host
round-trips.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .env import ACT_SIZE, OBS_SIZE, State, WalkEnv, batch


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 4096
    unroll: int = 24
    total_steps: int = 200_000_000
    epochs: int = 5
    minibatches: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 1.0
    ent_coef: float = 0.005
    max_grad_norm: float = 1.0
    hidden: tuple = (512, 256, 128)
    init_log_std: float = -0.5
    max_log_std: float = -0.35   # cap exploration noise (std ~0.7); without it ankle-roll noise drifted up in long runs
    seed: int = 0


# ---------------------------------------------------------------- networks
def mlp_init(rng, sizes, last_scale=1.0):
    params = []
    keys = jax.random.split(rng, len(sizes) - 1)
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = last_scale if i == len(sizes) - 2 else np.sqrt(2.0)
        w = jax.nn.initializers.orthogonal(scale)(k, (n_in, n_out))
        params.append({"w": w, "b": jnp.zeros(n_out)})
    return params


def mlp_apply(params, x):
    for layer in params[:-1]:
        x = jax.nn.elu(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def init_params(rng, cfg: PPOConfig, obs_size: int = OBS_SIZE):
    ka, kc = jax.random.split(rng)
    return {
        "actor": mlp_init(ka, (obs_size, *cfg.hidden, ACT_SIZE), last_scale=0.01),
        "critic": mlp_init(kc, (obs_size, *cfg.hidden, 1), last_scale=1.0),
        "log_std": jnp.full(ACT_SIZE, cfg.init_log_std, dtype=jnp.float32),
    }


# --------------------------------------------------------- normalisation
def norm_init(obs_size: int = OBS_SIZE):
    return {"mean": jnp.zeros(obs_size), "var": jnp.ones(obs_size), "count": jnp.array(1e-4)}


def norm_update(n, x):
    x = x.reshape(-1, x.shape[-1])
    b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
    delta = b_mean - n["mean"]
    tot = n["count"] + b_n
    mean = n["mean"] + delta * b_n / tot
    m2 = n["var"] * n["count"] + b_var * b_n + delta**2 * n["count"] * b_n / tot
    return {"mean": mean, "var": m2 / tot, "count": tot}


def normalize(n, x):
    return jnp.clip((x - n["mean"]) / jnp.sqrt(n["var"] + 1e-8), -10, 10)


def policy_mean(params, norm, obs):
    return mlp_apply(params["actor"], normalize(norm, obs))


def value(params, norm, obs):
    return mlp_apply(params["critic"], normalize(norm, obs))[..., 0]


def log_prob(mean, log_std, a):
    return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


# ------------------------------------------------------------- training
@jax.tree_util.register_dataclass
@dataclass
class TrainState:
    params: Any
    opt_state: Any
    norm: Any
    env_state: State
    rng: jax.Array


def make_train(env: WalkEnv, cfg: PPOConfig):
    reset_b, step_b = batch(env)
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    batch_size = cfg.num_envs * cfg.unroll
    mb_size = batch_size // cfg.minibatches

    def init(rng) -> TrainState:
        kp, ke, rng = jax.random.split(rng, 3)
        obs_size = getattr(env, "obs_size", OBS_SIZE)
        params = init_params(kp, cfg, obs_size)
        env_state = reset_b(jax.random.split(ke, cfg.num_envs))
        norm = norm_update(norm_init(obs_size), env_state.obs)
        return TrainState(params, tx.init(params), norm, env_state, rng)

    def rollout(ts: TrainState):
        def one(carry, _):
            env_state, rng = carry
            rng, k = jax.random.split(rng)
            mean = policy_mean(ts.params, ts.norm, env_state.obs)
            a = mean + jnp.exp(ts.params["log_std"]) * jax.random.normal(k, mean.shape)
            logp = log_prob(mean, ts.params["log_std"], a)
            nxt = step_b(env_state, a)
            tr = dict(obs=env_state.obs, act=a, logp=logp, reward=nxt.reward, done=nxt.done,
                      term=nxt.terminated, final_obs=nxt.final_obs, metrics=nxt.metrics,
                      ep_len=jnp.where(nxt.done > 0, env_state.step + 1, 0))
            return (nxt, rng), tr
        (env_state, rng), traj = jax.lax.scan(one, (ts.env_state, ts.rng), None, length=cfg.unroll)
        return env_state, rng, traj

    def gae(params, norm, traj):
        v = value(params, norm, traj["obs"])
        v_next = value(params, norm, traj["final_obs"])  # pre-reset obs: correct bootstrap on timeouts
        delta = traj["reward"] + cfg.gamma * (1 - traj["term"]) * v_next - v

        def back(adv, x):
            d, done = x
            adv = d + cfg.gamma * cfg.lam * (1 - done) * adv
            return adv, adv
        _, adv = jax.lax.scan(back, jnp.zeros_like(delta[0]), (delta, traj["done"]), reverse=True)
        return adv, adv + v

    def loss_fn(params, norm, mb):
        mean = policy_mean(params, norm, mb["obs"])
        logp = log_prob(mean, params["log_std"], mb["act"])
        ratio = jnp.exp(logp - mb["logp"])
        adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        v = value(params, norm, mb["obs"])
        vf = 0.5 * ((v - mb["ret"]) ** 2).mean()
        ent = jnp.sum(params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        kl = ((ratio - 1) - jnp.log(ratio)).mean()
        loss = pg + cfg.vf_coef * vf - cfg.ent_coef * ent
        return loss, dict(pg_loss=pg, vf_loss=vf, entropy=ent, approx_kl=kl)

    def update(ts: TrainState):
        env_state, rng, traj = rollout(ts)
        adv, ret = gae(ts.params, ts.norm, traj)
        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        data = dict(obs=flat(traj["obs"]), act=flat(traj["act"]), logp=flat(traj["logp"]),
                    adv=flat(adv), ret=flat(ret))

        def epoch(carry, _):
            params, opt_state, rng = carry
            rng, k = jax.random.split(rng)
            perm = jax.random.permutation(k, batch_size)
            mbs = jax.tree.map(lambda x: x[perm].reshape((cfg.minibatches, mb_size) + x.shape[1:]), data)

            def sgd(carry, mb):
                params, opt_state = carry
                (_, info), g = jax.value_and_grad(loss_fn, has_aux=True)(params, ts.norm, mb)
                upd, opt_state = tx.update(g, opt_state, params)
                params = optax.apply_updates(params, upd)
                params = {**params, "log_std": jnp.minimum(params["log_std"], cfg.max_log_std)}
                return (params, opt_state), info
            (params, opt_state), info = jax.lax.scan(sgd, (params, opt_state), mbs)
            return (params, opt_state, rng), info

        (params, opt_state, rng), info = jax.lax.scan(
            epoch, (ts.params, ts.opt_state, rng), None, length=cfg.epochs)
        norm = norm_update(ts.norm, traj["obs"])

        n_done = jnp.maximum(traj["done"].sum(), 1.0)
        stats = {k: v.mean() for k, v in info.items()}
        stats.update({f"rew/{k}": v.mean() for k, v in traj["metrics"].items()})
        stats["reward_per_step"] = traj["reward"].mean()
        stats["ep_len"] = jnp.where(traj["done"].sum() > 0, traj["ep_len"].sum() / n_done, jnp.nan)
        stats["fall_rate"] = traj["term"].sum() / n_done
        stats["action_std"] = jnp.exp(params["log_std"]).mean()
        return TrainState(params, opt_state, norm, env_state, rng), stats

    return init, jax.jit(update)


# --------------------------------------------------------------- driver
def save_policy(path: Path, params, norm, env_cfg, ppo_cfg, step: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = dict(params=jax.device_get(params), norm=jax.device_get(norm),
                env_cfg=asdict(env_cfg), ppo_cfg=asdict(ppo_cfg), step=step)
    with open(path, "wb") as f:
        pickle.dump(blob, f)


def load_policy(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def train(env: WalkEnv, cfg: PPOConfig, out_dir: Path,
          log: Callable[[dict], None] = print, ckpt_every: int = 50, init_policy: Path | None = None):
    init, update = make_train(env, cfg)
    t0 = time.time()
    ts = init(jax.random.PRNGKey(cfg.seed))
    if init_policy is not None:   # warm start: weights and observation statistics, fresh optimiser
        blob = load_policy(init_policy)
        params = jax.tree.map(jnp.asarray, blob["params"])
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
        ts = TrainState(params, tx.init(params), jax.tree.map(jnp.asarray, blob["norm"]), ts.env_state, ts.rng)
    steps_per_iter = cfg.num_envs * cfg.unroll
    iters = max(1, cfg.total_steps // steps_per_iter)
    best = -np.inf
    for it in range(1, iters + 1):
        t_it = time.time()
        ts, stats = update(ts)
        stats = {k: float(v) for k, v in jax.device_get(stats).items()}
        dt = time.time() - t_it
        stats.update(iter=it, env_steps=it * steps_per_iter, wall_s=time.time() - t0,
                     steps_per_s=steps_per_iter / dt if it > 1 else float("nan"))
        log(stats)
        if it % ckpt_every == 0 or it == iters:
            save_policy(out_dir / "policy_last.pkl", ts.params, ts.norm, env.cfg, cfg, stats["env_steps"])
            if stats["reward_per_step"] > best:
                best = stats["reward_per_step"]
                save_policy(out_dir / "policy_best.pkl", ts.params, ts.norm, env.cfg, cfg, stats["env_steps"])
    return ts
