"""
Equi-angular cubemap (EAC) geometry shared by the preprocessing scripts.

The Blender shader (globe/blender/build_globe_scene.py) re-implements exactly
these formulas in shader nodes, so any change here must be mirrored there.
`tests/test_eac.py` checks the two agree.

Conventions
-----------
* Object space is right-handed with +Z through the North Pole and +X through
  (lat 0, lon 0). +Y is lon 90 E.  This matches Blender's Z-up world.
      x = cos(lat) cos(lon),  y = cos(lat) sin(lon),  z = sin(lat)
* Six faces, numbered 0..5:  +X, -X, +Y, -Y, +Z, -Z.
  Each face has a centre c, a "right" axis r and an "up" axis t.  A unit
  direction P on face f has gnomonic coordinates
      gx = (P.r) / (P.c),   gy = (P.t) / (P.c),   both in [-1, 1]
  and equi-angular coordinates
      a = (4/pi) atan(gx),  b = (4/pi) atan(gy),  both in [-1, 1].
  EAC spaces texels evenly in angle, so the largest texel (along each face's
  centre lines) is exactly (pi/2)/N radians.  With N = 21,600 that is 15
  arc-seconds: never coarser than GEBCO anywhere on the globe.
* Face texel space: s = (a + 1)/2 * N, texel centres at i + 0.5, i in [0, N).
  s increases with a ("right"), and row index j increases with b ("up").
* A face is split into k x k tiles of T = N/k texels.  Each tile image is
  (T + 2g) square: the T x T interior plus a gutter of g texels on every side
  that holds real data from the extended face grid (beyond the cube edge it
  is resampled from the source at the extended EAC position).  Gutters let
  bilinear/cubic filtering and the first log2(g) mip levels stay continuous
  across tile and face boundaries.
* UDIM numbering: tile (face f, column i, row j) is
      1001 + i + 10 * (f * k + j)
  so k <= 10.  In UDIM UV space the tile occupies [i, i+1] x [f*k+j, f*k+j+1].
* Images are written top row first (EXR convention), so the array is flipped
  vertically before writing: image v = 0 is the bottom row (b = -1 side).
"""
from __future__ import annotations

import math
import numpy as np

# centre, right, up for faces +X, -X, +Y, -Y, +Z, -Z
FACES = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],     # 0 +X
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],   # 1 -X
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],    # 2 +Y
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],    # 3 -Y
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],    # 4 +Z (north)
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],    # 5 -Z (south)
], dtype=np.float64)
FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
# which component (0,1,2) and sign identifies each face
FACE_AXIS = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]

FOUR_OVER_PI = 4.0 / math.pi


def udim_number(face: int, i: int, j: int, k: int) -> int:
    return 1001 + i + 10 * (face * k + j)


# --------------------------------------------------------------------------
# forward: face texel -> direction -> lat/lon
# --------------------------------------------------------------------------
def eac_to_gnomonic(a):
    return np.tan(a * (math.pi / 4.0))


def gnomonic_to_eac(g):
    return np.arctan(g) * FOUR_OVER_PI


def face_ab_to_dir(face: int, a, b):
    """EAC coords (any shape, may extend slightly beyond [-1,1]) -> unit dirs (...,3)."""
    c, r, t = FACES[face]
    gx = eac_to_gnomonic(np.asarray(a, dtype=np.float64))
    gy = eac_to_gnomonic(np.asarray(b, dtype=np.float64))
    p = c + gx[..., None] * r + gy[..., None] * t
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def dir_to_latlon(p):
    """unit dirs (...,3) -> (lat_deg, lon_deg) with lon in [-180, 180)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))
    lon = np.where(lon >= 180.0, lon - 360.0, lon)
    return lat, lon


def latlon_to_dir(lat_deg, lon_deg):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def tile_texel_ab(N: int, k: int, g: int, i: int, j: int, rows=None, cols=None):
    """
    EAC (a, b) at the centres of every texel of tile (i, j), gutter included.
    Returns a, b arrays of shape (T+2g, T+2g) indexed [row_from_bottom, col].
    `rows` / `cols` optionally restrict to a block (for block processing).
    """
    T = N // k
    n = T + 2 * g
    cols = np.arange(n, dtype=np.float64) if cols is None else np.asarray(cols, dtype=np.float64)
    rws = np.arange(n, dtype=np.float64) if rows is None else np.asarray(rows, dtype=np.float64)
    s = i * T - g + cols + 0.5            # face texel coordinate
    q = j * T - g + rws + 0.5
    a = s / N * 2.0 - 1.0
    b = q / N * 2.0 - 1.0
    A, B = np.meshgrid(a, b)
    return A, B


# --------------------------------------------------------------------------
# inverse: direction -> face, EAC coords, UDIM UV (reference for the shader)
# --------------------------------------------------------------------------
def dir_to_face_ab(p, face: int):
    """EAC coords of dirs p projected onto `face` (valid where P.c > 0)."""
    c, r, t = FACES[face]
    d = p @ c
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = (p @ r) / d
        gy = (p @ t) / d
    return gnomonic_to_eac(gx), gnomonic_to_eac(gy)


def dominant_face(p):
    ax = np.argmax(np.abs(p), axis=-1)
    comp = np.take_along_axis(p, ax[..., None], axis=-1)[..., 0]
    return ax * 2 + (comp < 0).astype(int)


def ab_to_udim_uv(face, a, b, N: int, k: int, g: int):
    """EAC coords on a face -> UDIM UV, choosing the tile the shader would choose."""
    T = N / k
    n = T + 2 * g
    s = (np.asarray(a) + 1.0) * 0.5 * N
    q = (np.asarray(b) + 1.0) * 0.5 * N
    i = np.clip(np.floor(s / T), 0, k - 1)
    j = np.clip(np.floor(q / T), 0, k - 1)
    u = i + (s - i * T + g) / n
    v = face * k + j + (q - j * T + g) / n
    return u, v


def blend_weights(p, band_texels: float, N: int):
    """
    Seam cross-fade weights for the three candidate faces (one per axis, sign
    of that component).  Weight is 1 where the axis is dominant, falls to 0
    over `band_texels` texels inside the neighbouring face.  At a face edge
    the two faces get equal weight, so the blended value is continuous.
    Returns (faces[...,3], weights[...,3]) with weights normalised.
    """
    beta = band_texels * math.pi / N if band_texels > 0 else 1e-12
    ap = np.abs(p)
    m = ap.max(axis=-1, keepdims=True)
    w = np.clip((ap / m - (1.0 - beta)) / beta, 0.0, 1.0)
    faces = np.stack([0 + (p[..., 0] < 0), 2 + (p[..., 1] < 0), 4 + (p[..., 2] < 0)], axis=-1)
    w = w / w.sum(axis=-1, keepdims=True)
    return faces, w


def max_gutter_reach(band_texels: float, N: int) -> float:
    """How many texels beyond a face edge the blend reaches (plus filter taps)."""
    beta = band_texels * math.pi / N
    a = gnomonic_to_eac(1.0 / (1.0 - beta))
    return (a - 1.0) * 0.5 * N
