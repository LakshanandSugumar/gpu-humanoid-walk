import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gpuwalk import robot
from gpuwalk.env import ACT_SIZE, OBS_SIZE, WalkEnv, _quat_rotate, _quat_rotate_inv, batch
from gpuwalk.ppo import PPOConfig, make_train


@pytest.fixture(scope="module")
def env():
    return WalkEnv()


def test_model():
    m = robot.load_model()
    assert m.nu == 12 and m.nq == 19
    assert abs(m.body_mass.sum() - 58.0) < 1e-6


def test_quat_roundtrip():
    q = jnp.array([0.9, 0.1, -0.3, 0.2]); q = q / jnp.linalg.norm(q)
    v = jnp.array([0.3, -1.2, 0.5])
    np.testing.assert_allclose(_quat_rotate_inv(q, _quat_rotate(q, v)), v, atol=1e-5)


def test_reset_starts_standing(env):
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert s.obs.shape == (OBS_SIZE,)
    # feet on the floor, upright
    assert np.all(np.abs(np.asarray(s.data.site_xpos[env.sole_ids, 2])) < 0.01)
    np.testing.assert_allclose(s.obs[:3], [0, 0, -1], atol=0.06)


def test_batched_step_and_autoreset(env):
    reset, step = batch(env)
    n = 4
    s = jax.jit(reset)(jax.random.split(jax.random.PRNGKey(1), n))

    @jax.jit
    def roll(s):
        def f(s, _):
            s = step(s, jnp.zeros((n, ACT_SIZE)))
            return s, (s.done, s.step)
        return jax.lax.scan(f, s, None, length=150)
    s, (done, steps) = roll(s)
    assert np.all(np.isfinite(np.asarray(s.obs)))
    # zero action (pure PD hold) falls over within 3 s; envs must auto-reset
    assert done.sum() >= n
    after = np.asarray(steps)[np.asarray(done) > 0]
    assert np.all(after == 0)


def test_ppo_iteration_runs(env):
    cfg = PPOConfig(num_envs=8, unroll=4, minibatches=2, epochs=1, hidden=(32, 32))
    init, update = make_train(env, cfg)
    ts = init(jax.random.PRNGKey(0))
    ts2, stats = update(ts)
    assert np.isfinite(float(stats["vf_loss"]))
    # parameters moved
    d = jax.tree.map(lambda a, b: jnp.abs(a - b).sum(), ts.params, ts2.params)
    assert float(sum(jax.tree.leaves(d))) > 0
