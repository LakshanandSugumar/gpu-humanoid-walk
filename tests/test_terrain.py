"""Rough-terrain heightfield, height sampling and the curriculum environment."""
import mujoco
import numpy as np
import pytest

from gpuwalk import terrain
from gpuwalk.terrain_env import OBS_SIZE, terrain_mjcf


@pytest.fixture(scope="module")
def field():
    return terrain.build(0)


def test_tiles_meet_at_zero_and_range(field):
    d01, f = field
    h = np.asarray(f.data) - terrain.BASE
    n = int(terrain.TILE / terrain.RES)
    b = int(terrain.BORDER / terrain.RES)
    # tile borders are at ground level, so neighbouring tiles join without walls
    for lv in range(terrain.LEVELS):
        col = b + lv * n
        assert np.abs(h[b:-b, col]).max() < 0.13
    assert h.max() <= 1.6 and h.min() >= -1.6
    assert d01.min() >= 0 and d01.max() <= 1


def test_difficulty_grows_with_level(field):
    _, f = field
    h = np.asarray(f.data) - terrain.BASE
    n = int(terrain.TILE / terrain.RES)
    b = int(terrain.BORDER / terrain.RES)
    stairs = terrain.TYPES.index("stairs_dn")
    tops = [h[b + stairs * n + n // 2, b + lv * n + n // 2] for lv in range(terrain.LEVELS)]
    assert all(np.diff(tops) > 0), "stair pyramids get taller with level"


def test_height_matches_mujoco_raycast(field):
    d01, f = field
    m = mujoco.MjModel.from_xml_string(terrain_mjcf(*d01.shape))
    m.hfield_data[:] = d01.ravel()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(1)
    gid = np.zeros(1, np.int32)
    errs = []
    for _ in range(200):
        x, y = rng.uniform(-40, 40), rng.uniform(-20, 20)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 5.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
        errs.append(5.0 - dist - float(terrain.height(f, x, y)))
    errs = np.abs(errs)
    assert np.median(errs) < 1e-3 and errs.max() < 0.03   # only stair edges differ (triangulation)


def test_observation_size():
    assert OBS_SIZE == 95
