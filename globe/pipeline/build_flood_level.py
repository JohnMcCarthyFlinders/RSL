"""
Flood level: the lowest sea level at which the open ocean can reach each point.

A point is under the sea at sea level S only if it is below S *and* joined to
the open ocean by a path that is everywhere below S.  So closed basins below
present sea level (Kati Thanda-Lake Eyre, the Dead Sea, the Qattara and
Turpan depressions) stay dry until the sea overtops their sill, and seas with
a shallow sill (the Black Sea at the LGM, the Persian Gulf) are cut off as
the sea falls.

For every cell this script stores F = the sea level at which the cell first
joins the ocean.  The shader then needs only one test, S > F, for any S, so
nothing has to be recomputed when the sea-level curve changes.

Method
  1. Downsample GEBCO by a block MINIMUM (default 4 x 4 -> 1 arc-minute).
     The minimum keeps narrow straits and channels open (the Bosphorus is
     about 1 km wide), so connections are not lost to averaging.
  2. Seed = the largest connected region deeper than --seed-depth (the world
     ocean).  Inland seas deeper than that are NOT seeds, because their own
     deep basins are separate regions.
  3. Fill every depression to the level at which it spills to the seed
     (morphological reconstruction by erosion, 4-connected, wrapping across
     the antimeridian; needs scikit-image).  F is exact, not stepped.
  4. Cells outside closed depressions get F = -1000 ("joined whenever below
     sea level"); depressions keep their spill level, capped at --max + 1.
     Keeping both values modest matters: the shader interpolates F between
     texels, and a huge value would bleed across coastlines.

Output is a global .npy (int16 metres, rows north->south) that
build_cube_tiles.py turns into cube tiles as layer "flood":

    python build_flood_level.py C:/globe/src/gebco2026_subice.npy C:/globe/src/flood_1min.npy
    python build_cube_tiles.py C:/globe/src/flood_1min.npy C:/globe/tiles --layer flood --level L1 --kernel bilinear

Limitation: lakes that hold water at their own level (the Caspian today, the
Black Sea as an LGM lake, palaeolakes) are not modelled here; they come in a
later stage as a lake-level layer.  With this rule alone they show dry.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

ALWAYS = -1000   # joined to the ocean even at the lowest level tested


def block_min(src, f, rows_per_chunk=2400):
    H, W = src.shape
    h, w = H // f, W // f
    out = np.empty((h, w), dtype=np.int16)
    step = (rows_per_chunk // f) * f
    for r in range(0, H, step):
        blk = np.asarray(src[r:r + step])
        n = blk.shape[0] // f
        out[r // f:r // f + n] = blk[:n * f].reshape(n, f, w, f).min(axis=(1, 3))
    return out


def label_wrapped(mask):
    """4-connected labels with regions joined across the antimeridian."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, n
    a, b = lab[:, 0], lab[:, -1]
    both = (a > 0) & (b > 0)
    if both.any():
        # union-find over label pairs that touch across the edge
        parent = np.arange(n + 1)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for p, q in set(zip(a[both].tolist(), b[both].tolist())):
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[max(rp, rq)] = min(rp, rq)
        roots = np.array([find(i) for i in range(n + 1)])
        lab = roots[lab]
    return lab, n


def build(src_path, out_path, factor=4, hi=20, seed_depth=-1000, pad=256,
          lakes_out=None, lake_min_km2=20.0):
    """
    F = the lowest water level at which the cell is joined to the ocean seed,
    computed exactly (not in steps) as a morphological reconstruction by
    erosion: the classic "fill depressions" with the world ocean as outlet.
    """
    from skimage.morphology import reconstruction
    t0 = time.time()
    src = np.load(src_path, mmap_mode="r")
    z = block_min(src, factor)
    print(f"block-min {factor}x{factor}: {z.shape[1]} x {z.shape[0]}  ({time.time()-t0:.0f}s)")

    lab, n = label_wrapped(z < seed_depth)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    seed_mask = lab == int(sizes.argmax())
    del lab
    print(f"ocean seed: {seed_mask.sum():,} cells deeper than {seed_depth} m ({time.time()-t0:.0f}s)")

    # Only levels up to `hi` matter, so higher ground is just a wall at hi + 1.
    zf = np.minimum(z, hi + 1).astype(np.float32)
    # wrap across the antimeridian by padding columns from the other side
    zp = np.concatenate([zf[:, -pad:], zf, zf[:, :pad]], axis=1)
    sp = np.concatenate([seed_mask[:, -pad:], seed_mask, seed_mask[:, :pad]], axis=1)
    seed = np.full_like(zp, hi + 2.0)
    seed[sp] = zp[sp]
    cross = ndimage.generate_binary_structure(2, 1)       # 4-connected: no diagonal leaks
    print("filling depressions (one pass; a few minutes at 1 arc-minute) ...", flush=True)
    Fp = reconstruction(seed, zp, method="erosion", footprint=cross)
    F = Fp[:, pad:-pad]
    del Fp, zp, sp, seed
    print(f"  done ({time.time()-t0:.0f}s)")

    # Where F equals the ground (no enclosing sill) the shader's own test
    # "below sea level" is enough, so store a constant 'always joined' value.
    # Only closed depressions keep their spill level.  This keeps F smooth
    # across coastlines, where texture interpolation would otherwise blend
    # land values into the shallow sea and dry it out.
    closed = F > zf + 0.5
    out = np.where(closed, np.round(F), ALWAYS).astype(np.int16)
    out[closed & (F > hi)] = hi + 1
    out = grow_onto_rim(out, zf)[0].astype(np.int16)
    np.save(out_path, out)
    n_closed = int(closed.sum())
    meta = {
        "what": "flood level F (m): the sea level at which the open ocean first reaches the cell, "
                f"for cells in closed depressions; {ALWAYS} elsewhere (joined whenever below sea level); "
                f"{hi + 1} = not joined below {hi} m",
        "cells_per_degree": z.shape[1] / 360.0,
        "block_min_factor": factor, "max_level_m": hi,
        "seed_depth_m": seed_depth, "closed_depression_cells": n_closed,
        "source": os.path.abspath(src_path),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, open(out_path + ".json", "w"), indent=2)
    print(f"{n_closed:,} cells lie in closed depressions; wrote {out_path} in {time.time()-t0:.0f}s")
    if lakes_out:
        possible_lakes(F, zf, closed, lakes_out, lake_min_km2)
    return out


def grow_onto_rim(out, z, extra=None, steps=3):
    """
    Copy each basin's spill level a few cells outwards onto its rim, but only
    onto ground at or above that level.  There it changes nothing (that
    ground is never below the water), but texture interpolation no longer
    blends the basin value with ALWAYS inside the basin, so the shader's
    shoreline follows the full-resolution elevation contour instead of the
    layer's cell grid (which showed as scalloped edges).
    """
    out = out.astype(np.float32)
    for _ in range(steps):
        grown = ndimage.maximum_filter(out, size=3, mode="wrap")
        add = (out == ALWAYS) & (grown > ALWAYS) & (z >= grown)
        if extra is not None:
            extra = np.where(add, ndimage.maximum_filter(extra, size=3, mode="wrap"), extra)
        out = np.where(add, grown, out)
    return out, extra


def possible_lakes(F, z, closed, path, min_km2, lowest_m=-200.0):
    """
    'Possible lake' layer: closed basins on TODAY'S SEAFLOOR (spill level
    below 0 m, so the sea reaches them now) that are cut off whenever sea
    level falls below their spill level.  Basins on present-day land (Lake
    Eyre, the Caspian, the Dead Sea) have spill levels at or above 0 and are
    left out.  Basins smaller than min_km2 are left out.  Stores the spill
    level for kept basins and ALWAYS (-1000) elsewhere.
    """
    H, W = F.shape
    # spill level below 0 (today's seafloor) but above lowest_m (deeper
    # basins are never cut off by glacial sea levels, so they don't matter)
    shelf = closed & (F < 0) & (F > lowest_m)
    lab, n = label_wrapped(shelf)
    lat = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    cell_km2 = (111.195 * 360.0 / W) ** 2 * np.cos(np.radians(lat))
    area = ndimage.sum(np.broadcast_to(cell_km2[:, None], F.shape), lab, index=np.arange(n + 1))
    area[0] = 0
    keep = area >= min_km2
    mask = keep[lab]
    out = np.where(mask, np.round(F), ALWAYS).astype(np.float32)
    la = np.where(mask, np.log10(np.maximum(area[lab], 1.0)), 0.0).astype(np.float32)
    # Carry each basin's values a few cells out onto its rim (only onto
    # ground at or above the spill level).  The shader then finds the
    # shoreline from the full-resolution elevation (z < spill level), not
    # from where the interpolated layer happens to change, so the edge
    # follows the real contour instead of the layer's cell grid.
    out, la = grow_onto_rim(out, z, la)
    out = out.astype(np.int16)
    np.save(path, out)
    # basin size, so the minimum size can also be chosen in Blender
    # (pl_lake_min_km2): log10(km2) inside kept basins, 0 elsewhere
    area_path = path[:-4] + "_area.npy" if path.endswith(".npy") else path + "_area.npy"
    np.save(area_path, la)
    del la
    big = np.sort(area[1:])[::-1]
    print(f"possible lakes: {n:,} closed basins on today's seafloor with spill levels above {lowest_m:g} m; "
          f"{int(keep[1:].sum()):,} are at least {min_km2:g} km2 (kept)")
    for lim in (10, 100, 500, 1000, 5000):
        print(f"  basins >= {lim:>5} km2: {int((big >= lim).sum()):,}")
    json.dump({"what": "spill level (m) of closed basins on today's seafloor, >= min_km2; "
                       f"{ALWAYS} elsewhere", "min_km2": min_km2, "kept_basins": int(keep[1:].sum()),
               "cells_per_degree": W / 360.0}, open(path + ".json", "w"), indent=2)
    print(f"wrote {path} and {area_path}")


CHECK_SEAS = [("Sea of Azov", 46.0, 36.5), ("Sea of Marmara", 40.8, 28.0), ("Black Sea", 43.0, 34.0),
              ("Baltic Sea", 58.0, 20.0), ("Red Sea", 20.0, 38.5), ("Persian Gulf", 27.0, 51.0)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="global GEBCO .npy from gebco_source.py")
    ap.add_argument("out", help="output .npy")
    ap.add_argument("--factor", type=int, default=4, help="block-min factor (4 = 1 arc-minute)")
    ap.add_argument("--max", type=int, default=20, help="highest sea level that matters (m)")
    ap.add_argument("--seed-depth", type=int, default=-1000)
    ap.add_argument("--lakes", default=None, help="also write the 'possible lake' layer here (.npy)")
    ap.add_argument("--lake-min-km2", type=float, default=20.0,
                    help="smallest basin kept in the layer (km2); the size actually drawn "
                         "is set in Blender (pl_lake_min_km2, default 500)")
    ap.add_argument("--probe", type=float, nargs=2, action="append", metavar=("LAT", "LON"),
                    help="print F at these points afterwards")
    a = ap.parse_args(argv)
    F = build(a.src, a.out, a.factor, a.max, a.seed_depth,
              lakes_out=a.lakes, lake_min_km2=a.lake_min_km2)
    cpd = F.shape[1] / 360.0
    for lat, lon in a.probe or []:
        r = int((90 - lat) * cpd)
        c = int((lon + 180) * cpd) % F.shape[1]
        print(f"  F at {lat}, {lon}: {F[r, c]} m")
    # Present-day seas behind narrow straits must come out joined to the
    # ocean today (F below 0 m).  If a strait is narrower than the grid it can
    # close, and the sea would show dry at 0 ka.  Nothing is fixed by hand:
    # this only reports, so the grid or --factor can be changed.
    bad = 0
    print("check: present-day seas behind narrow straits (need F < 0 m)")
    for name, lat, lon in CHECK_SEAS:
        r = int((90 - lat) * cpd)
        c = int((lon + 180) * cpd) % F.shape[1]
        ok = F[r, c] < 0
        bad += not ok
        print(f"  {name:13s} F = {int(F[r, c]):6d} m  {'ok' if ok else 'PROBLEM: closed today, strait too narrow on this grid'}")
    print("check passed" if not bad else f"check: {bad} sea(s) closed - send this output to Claude")


if __name__ == "__main__":
    main()
