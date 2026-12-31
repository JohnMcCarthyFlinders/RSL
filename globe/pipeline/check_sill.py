"""
check_sill.py - full-resolution check of where, and how deep, a basin spills
to the open ocean.

The global flood-level layer (build_flood_level.py) works on a 1 arc-minute
block-minimum grid.  A block minimum can only deepen channels, never close
them, so if a basin shows dry there, the question is whether the bathymetry
itself has a sill above that sea level.  This script answers it on the full
15" grid for one region, and reports the spill point.

    python check_sill.py SRC.npy --region S N W E --point LAT LON [--point LAT LON ...]

Edge cells of the region below 0 m, and every cell deeper than --seed-depth,
count as open ocean, so choose a region whose edges lie in open sea or on
land, not across the basin.

For each point it prints the depth there, the spill level (the sea level at
which the open ocean first reaches it) with 4- and 8-connected cells, and the
location and depth of the spill point for the 4-connected case.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import ndimage


def spill_levels(z, seed_depth, eight):
    from skimage.morphology import reconstruction
    zf = np.minimum(z, 50.0).astype(np.float64)
    m = zf < seed_depth
    edge = np.zeros_like(m)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    m |= edge & (zf < 0)
    seed = np.full_like(zf, 60.0)
    seed[m] = zf[m]
    fp = np.ones((3, 3), bool) if eight else ndimage.generate_binary_structure(2, 1)
    return reconstruction(seed, zf, method="erosion", footprint=fp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--region", type=float, nargs=4, required=True, metavar=("S", "N", "W", "E"))
    ap.add_argument("--point", type=float, nargs=2, action="append", required=True, metavar=("LAT", "LON"))
    ap.add_argument("--seed-depth", type=float, default=-1000.0)
    a = ap.parse_args(argv)

    src = np.load(a.src, mmap_mode="r")
    cpd = src.shape[1] / 360.0
    s, n, w, e = a.region
    r0, r1 = int((90 - n) * cpd), int(np.ceil((90 - s) * cpd))
    c0, c1 = int((w + 180) * cpd), int(np.ceil((e + 180) * cpd))
    z = np.asarray(src[r0:r1, c0:c1], dtype=np.float32)
    print(f"region {s}..{n} lat, {w}..{e} lon: {z.shape[1]} x {z.shape[0]} cells "
          f"({3600 / cpd:.0f}\" each)")
    F4 = spill_levels(z, a.seed_depth, False)
    F8 = spill_levels(z, a.seed_depth, True)

    def ll(r, c):
        return 90 - (r0 + r + 0.5) / cpd, (c0 + c + 0.5) / cpd - 180

    cross = ndimage.generate_binary_structure(2, 1)
    for lat, lon in a.point:
        r, c = int((90 - lat) * cpd) - r0, int((lon + 180) * cpd) - c0
        if not (0 <= r < z.shape[0] and 0 <= c < z.shape[1]):
            print(f"\npoint {lat}, {lon}: outside the region, skipped")
            continue
        f4, f8 = F4[r, c], F8[r, c]
        print(f"\npoint {lat}, {lon}: depth {z[r, c]:.0f} m")
        print(f"  spill level: {f4:.1f} m (4-connected), {f8:.1f} m (8-connected)")
        if f4 <= z[r, c] + 0.01:
            print("  not in a closed basin: open to the sea whenever it is below sea level")
            continue
        reg = ndimage.label(np.abs(F4 - f4) < 0.01, structure=cross)[0]
        R = reg == reg[r, c]
        basin = R & (z < f4 - 0.01)
        nb = ndimage.minimum_filter(np.where(R, 1e9, F4), footprint=cross)
        rr, cc = np.where(R & (nb < f4 - 0.01))
        print(f"  closed basin below {f4:.1f} m: {basin.sum() * (111.2 / cpd) ** 2 * np.cos(np.radians(lat)):,.0f} km2, "
              f"floor {z[basin].min():.0f} m")
        for k in range(min(3, len(rr))):
            la, lo = ll(rr[k], cc[k])
            print(f"  spill point {la:.3f}, {lo:.3f} (depth {z[rr[k], cc[k]]:.0f} m)")


if __name__ == "__main__":
    main()
