"""
Numerical seam check for a set of EAC cube tiles.

Re-implements the Blender shader's lookup in NumPy (same face choice, tile
choice, gutter offset, bilinear filtering and seam cross-fade) and measures:

  1. Jumps across every cube edge and corner: the value just either side of
     an edge, at a separation of 1e-4 texel, for many points along all 12
     edges, both with the cross-fade (band > 0) and without (band = 0).
  2. Jumps across interior tile boundaries (k > 1).
  3. Error against the source grid at random points (and against an exact
     analytic function when --analytic is given, see tests/make_test_source.py).

    python check_seams.py TILES_DIR elev_L1 --source src.npy [--band 8]

A pass means the jumps are at the level of half-float rounding, i.e. there is
nothing for a renderer to show as a join.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eac  # noqa: E402
from build_cube_tiles import read_exr  # noqa: E402


class CubeTiles:
    def __init__(self, tiles_dir, stem):
        self.meta = json.load(open(os.path.join(tiles_dir, stem + ".json")))
        m = self.meta
        self.N, self.k, self.g = m["N"], m["k"], m["gutter"]
        self.T = self.N // self.k
        self.n = self.T + 2 * self.g
        self.tiles = {}
        for f in range(6):
            for j in range(self.k):
                for i in range(self.k):
                    u = eac.udim_number(f, i, j, self.k)
                    self.tiles[(f, i, j)] = read_exr(os.path.join(tiles_dir, f"{stem}.{u}.exr"))

    def face_lookup(self, face, a, b):
        """Bilinear lookup on one face, as Cycles 'Linear' + 'Extend' does per UDIM tile."""
        N, k, g, T, n = self.N, self.k, self.g, self.T, self.n
        s = (a + 1.0) * 0.5 * N
        q = (b + 1.0) * 0.5 * N
        i = np.clip(np.floor(s / T), 0, k - 1).astype(int)
        j = np.clip(np.floor(q / T), 0, k - 1).astype(int)
        x = s - i * T + g - 0.5      # pixel-space, texel centres at integers
        y = q - j * T + g - 0.5
        out = np.zeros_like(a, dtype=np.float64)
        for ii in range(k):
            for jj in range(k):
                sel = (i == ii) & (j == jj)
                if not sel.any():
                    continue
                img = self.tiles[(face, ii, jj)]
                xs, ys = x[sel], y[sel]
                x0 = np.floor(xs).astype(int)
                y0 = np.floor(ys).astype(int)
                tx, ty = xs - x0, ys - y0
                xa, xb = np.clip(x0, 0, n - 1), np.clip(x0 + 1, 0, n - 1)
                ya, yb = np.clip(y0, 0, n - 1), np.clip(y0 + 1, 0, n - 1)
                out[sel] = ((1 - ty) * ((1 - tx) * img[ya, xa] + tx * img[ya, xb])
                            + ty * ((1 - tx) * img[yb, xa] + tx * img[yb, xb]))
        return out

    def lookup(self, p, band=8.0):
        """Value at unit directions p (M,3), with the seam cross-fade."""
        p = np.asarray(p, dtype=np.float64)
        if band <= 0:
            f = eac.dominant_face(p)
            out = np.zeros(len(p))
            for face in range(6):
                sel = f == face
                if sel.any():
                    a, b = eac.dir_to_face_ab(p[sel], face)
                    out[sel] = self.face_lookup(face, a, b)
            return out
        faces, w = eac.blend_weights(p, band, self.N)
        out = np.zeros(len(p))
        for c in range(3):
            for face in (2 * c, 2 * c + 1):
                sel = (faces[:, c] == face) & (w[:, c] > 0)
                if sel.any():
                    a, b = eac.dir_to_face_ab(p[sel], face)
                    out[sel] += w[sel, c] * self.face_lookup(face, a, b)
        return out


def edge_points(m=4000, rng=None):
    """Points on all 12 cube edges (as unit dirs) plus the edge-normal direction."""
    rng = rng or np.random.default_rng(0)
    pts, nrm = [], []
    for ax in range(3):            # edge parallel to axis ax
        o = [d for d in range(3) if d != ax]
        for s1 in (1, -1):
            for s2 in (1, -1):
                t = rng.uniform(-1, 1, m)
                p = np.zeros((m, 3))
                p[:, ax] = t
                p[:, o[0]] = s1
                p[:, o[1]] = s2
                d = np.zeros((m, 3))
                d[:, o[0]] = s1
                d[:, o[1]] = -s2       # crosses from face o[0] to face o[1]
                pts.append(p)
                nrm.append(d)
    p = np.concatenate(pts)
    d = np.concatenate(nrm)
    return p / np.linalg.norm(p, axis=1, keepdims=True), d / np.linalg.norm(d, axis=1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles_dir")
    ap.add_argument("stem", help="e.g. elev_L1")
    ap.add_argument("--source", help="global .npy the tiles were built from")
    ap.add_argument("--analytic", action="store_true", help="compare with tests' analytic()")
    ap.add_argument("--band", type=float, default=8.0)
    a = ap.parse_args(argv)
    ct = CubeTiles(a.tiles_dir, a.stem)
    texel = (math.pi / 2) / ct.N
    eps = 1e-4 * texel
    rng = np.random.default_rng(1)
    results = {}

    p, d = edge_points(rng=rng)
    corners = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], float)
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)
    # around each corner, small circles crossing all three faces
    ang = np.linspace(0, 2 * np.pi, 721)
    cpts = []
    for c in corners:
        u = np.cross(c, [0.3, 0.5, 0.8]); u /= np.linalg.norm(u)
        v = np.cross(c, u)
        for r in (0.3, 2.0):
            cp = c + (r * texel) * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
            cpts.append(cp / np.linalg.norm(cp, axis=1, keepdims=True))
    for band in sorted({0.0, a.band}):
        va = ct.lookup(_n(p - eps * d), band)
        vb = ct.lookup(_n(p + eps * d), band)
        jump = np.abs(va - vb)
        # corner rings: max jump between consecutive samples minus expected slope
        cj = []
        for cp in cpts:
            v = ct.lookup(cp, band)
            cj.append(np.abs(np.diff(v)).max())
        results[band] = (jump, np.array(cj))
        print(f"band {band:4.1f} texels: cube-edge jump  max {jump.max():9.4f} m  "
              f"p99 {np.percentile(jump, 99):8.4f} m  mean {jump.mean():.5f} m")

    # interior tile boundaries (k > 1): same face, tile i | i+1
    if ct.k > 1:
        jm = 0.0
        for face in range(6):
            for i in range(1, ct.k):
                aa = i * ct.T / ct.N * 2 - 1
                b = rng.uniform(-1, 1, 4000)
                v1 = ct.face_lookup(face, np.full_like(b, aa) - 1e-7, b)
                v2 = ct.face_lookup(face, np.full_like(b, aa) + 1e-7, b)
                v3 = ct.face_lookup(face, b, np.full_like(b, aa) - 1e-7)
                v4 = ct.face_lookup(face, b, np.full_like(b, aa) + 1e-7)
                jm = max(jm, np.abs(v1 - v2).max(), np.abs(v3 - v4).max())
        print(f"interior tile-edge jump max {jm:.5f} m")

    # typical texel-to-texel variation, for scale
    q = _n(rng.normal(size=(20000, 3)))
    dq = _n(np.cross(q, rng.normal(size=(20000, 3))))
    step = np.abs(ct.lookup(_n(q + texel * dq), a.band) - ct.lookup(q, a.band))
    print(f"typical change over one texel (for scale): median {np.median(step):.3f} m, "
          f"p99 {np.percentile(step, 99):.3f} m")
    print("corner rings (consecutive-sample change, 721 samples per ring):")
    for band, (_, cj) in results.items():
        print(f"   band {band:4.1f}: worst {cj.max():.4f} m")

    if a.source or a.analytic:
        lat, lon = eac.dir_to_latlon(q)
        v = ct.lookup(q, a.band)
        if a.source:
            from gebco_source import GlobalGrid
            ref = GlobalGrid(a.source).sample(lat, lon, "cubic")
            e = v - ref
            print(f"vs source grid (cubic): rms {np.sqrt(np.mean(e**2)):.2f} m, max {np.abs(e).max():.1f} m")
        if a.analytic:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
            from make_test_source import analytic
            e = v - analytic(lat, lon)
            print(f"vs analytic truth: rms {np.sqrt(np.mean(e**2)):.2f} m, max {np.abs(e).max():.1f} m")
        pole = ct.lookup(_n(np.array([[0, 0, 1.0], [1e-9, 0, 1], [0, 1e-9, 1], [0, 0, -1.0], [1e-9, 0, -1]])), a.band)
        print(f"poles (N, N+e, N+e', S, S+e): {np.round(pole, 3)}")


def _n(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


if __name__ == "__main__":
    main()
