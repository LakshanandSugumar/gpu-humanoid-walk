"""Procedural rough terrain as one MuJoCo heightfield, laid out as a curriculum grid.

The map is a grid of 8 m x 8 m tiles. Each column of tiles (along x) is one
difficulty level, 0 (almost flat) to LEVELS-1 (hardest); each row (along y)
is one terrain type:

    rough      random bumps                         0.5 to 6 cm
    slope      pyramid, robot starts on top         3 to 20 degrees
    stairs_dn  stair pyramid, robot starts on top   2 to 14 cm risers, 0.35 m treads
    stairs_up  inverted stair pyramid (a pit)       2 to 14 cm risers
    blocks     random flat blocks                   +-1 to +-10 cm

Every tile is 0 m high at its border, so tiles join without walls. A flat
border surrounds the grid. The whole field is lifted by BASE so the pits can
go below zero; the heightfield geom sits at z = -BASE.

`height(hf, x, y)` samples the terrain with bilinear interpolation in plain
JAX, for the height scan, foot clearance and spawn heights.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

TYPES = ["rough", "slope", "stairs_dn", "stairs_up", "blocks"]
LEVELS = 10
TILE = 8.0
BORDER = 6.0
RES = 0.05            # m per heightfield cell
BASE = 2.0            # field lifted by this much so pits stay above the hfield floor
TOP = 4.0             # hfield elevation range [m]


@dataclass(frozen=True)
class Field:
    """Everything the JAX side needs to sample the heightfield."""
    data: jnp.ndarray     # (nrow, ncol) height [m], world z = data - BASE
    x0: float             # world x of column 0
    y0: float             # world y of row 0
    res: float

    def tile_center(self, level, ttype):
        x = -LEVELS * TILE / 2 + (level + 0.5) * TILE
        y = -len(TYPES) * TILE / 2 + (ttype + 0.5) * TILE
        return x, y


def difficulty(level: int) -> float:
    return level / (LEVELS - 1)


def _tile(kind: str, d: float, rng: np.random.Generator) -> np.ndarray:
    n = int(round(TILE / RES))
    c = (np.arange(n) + 0.5) * RES - TILE / 2
    X, Y = np.meshgrid(c, c)                         # rows = y, cols = x
    r = np.maximum(np.abs(X), np.abs(Y))             # square "radius" from the tile centre
    edge = TILE / 2
    if kind == "rough":
        amp = 0.005 + 0.055 * d
        coarse = rng.uniform(-amp, amp, (n // 2 + 1, n // 2 + 1))
        h = np.kron(coarse, np.ones((2, 2)))[:n, :n]  # 10 cm bumps
        h *= np.clip((edge - r) / 0.5, 0, 1)          # fade to 0 at the border
    elif kind == "slope":
        s = np.tan(np.radians(3 + 17 * d))
        plat = 0.75
        h = s * np.clip(edge - np.maximum(r, plat), 0, None)
    elif kind in ("stairs_dn", "stairs_up"):
        rise = 0.02 + 0.12 * d
        tread = 0.35
        plat = 0.9
        steps = np.floor(np.clip(edge - np.maximum(r, plat), 0, None) / tread + 1e-6)
        h = rise * steps
        if kind == "stairs_up":
            h = -h
    elif kind == "blocks":
        hmax = 0.01 + 0.09 * d
        h = np.zeros((n, n))
        nb = int(round(TILE / 0.5))
        for _ in range(60):
            w = rng.uniform(0.4, 1.2)
            ln = rng.uniform(0.4, 1.2)
            cx, cy = rng.uniform(-edge + 0.6, edge - 0.6, 2)
            if max(abs(cx), abs(cy)) < 0.8:          # keep the spawn area flat
                continue
            m = (np.abs(X - cx) < w / 2) & (np.abs(Y - cy) < ln / 2)
            h[m] = rng.uniform(-hmax, hmax)
        del nb
    else:
        raise ValueError(kind)
    return h


def build(seed: int = 0) -> tuple[np.ndarray, Field]:
    """Returns (normalised heightfield data for MuJoCo in [0, 1], Field)."""
    rng = np.random.default_rng(seed)
    n = int(round(TILE / RES))
    b = int(round(BORDER / RES))
    W = LEVELS * n + 2 * b                    # columns (x)
    H = len(TYPES) * n + 2 * b                # rows (y)
    h = np.zeros((H, W))
    for lv in range(LEVELS):
        for ti, kind in enumerate(TYPES):
            h[b + ti * n: b + (ti + 1) * n, b + lv * n: b + (lv + 1) * n] = _tile(kind, difficulty(lv), rng)
    h += BASE
    assert h.min() >= 0 and h.max() <= TOP
    x0 = -(W - 1) * RES / 2
    y0 = -(H - 1) * RES / 2
    return (h / TOP).astype(np.float32), Field(jnp.asarray(h, jnp.float32), x0, y0, RES)


def hfield_xml(nrow: int, ncol: int) -> tuple[str, str]:
    """(asset, geom) XML. MuJoCo spans the hfield over [-rx, rx] x [-ry, ry]
    with nrow rows along y and ncol columns along x."""
    rx = (ncol - 1) * RES / 2
    ry = (nrow - 1) * RES / 2
    asset = f'<hfield name="terrain" nrow="{nrow}" ncol="{ncol}" size="{rx} {ry} {TOP} 0.5"/>'
    geom = (f'<geom name="floor" type="hfield" hfield="terrain" pos="0 0 {-BASE}" material="terrain" '
            f'contype="1" conaffinity="1"/>')
    return asset, geom


def height(f: Field, x, y):
    """World terrain height at (x, y), bilinear; works on arrays of points."""
    nrow, ncol = f.data.shape
    u = jnp.clip((x - f.x0) / f.res, 0, ncol - 1.001)
    v = jnp.clip((y - f.y0) / f.res, 0, nrow - 1.001)
    i0 = jnp.floor(u).astype(jnp.int32)
    j0 = jnp.floor(v).astype(jnp.int32)
    fu, fv = u - i0, v - j0
    h00 = f.data[j0, i0]
    h01 = f.data[j0, i0 + 1]
    h10 = f.data[j0 + 1, i0]
    h11 = f.data[j0 + 1, i0 + 1]
    return (h00 * (1 - fu) * (1 - fv) + h01 * fu * (1 - fv) + h10 * (1 - fu) * fv + h11 * fu * fv) - BASE
