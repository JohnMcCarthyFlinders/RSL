"""
Make a small stand-in for GEBCO so the pipeline can be tested without the
real 20 GB of ASCII tiles.

It downloads public Mapzen/AWS "terrarium" elevation tiles (which include
bathymetry), reprojects them from Web Mercator to a cell-centred global
lat/lon grid at --cpd cells per degree, fills the polar caps the Mercator
tiles miss (|lat| > 85.05) with smooth 3-D noise so pole handling is actually
exercised, and writes the result as 8 ESRI ASCII tiles in GEBCO's layout.

    python make_test_source.py OUT_DIR --zoom 4 --cpd 12

Also writes OUT_DIR/analytic/ : the same layout filled with an analytic
function of the 3-D direction, used by check_seams.py as ground truth.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import urllib.request

import numpy as np

URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def fetch_mosaic(z, cache_dir):
    from PIL import Image
    os.makedirs(cache_dir, exist_ok=True)
    n = 2 ** z
    mos = np.zeros((n * 256, n * 256), dtype=np.float32)
    for x in range(n):
        for y in range(n):
            p = os.path.join(cache_dir, f"{z}_{x}_{y}.png")
            if not os.path.exists(p):
                with urllib.request.urlopen(URL.format(z=z, x=x, y=y), timeout=60) as r:
                    open(p, "wb").write(r.read())
            im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
            elev = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
            mos[y * 256:(y + 1) * 256, x * 256:(x + 1) * 256] = elev
    return mos


def analytic(lat, lon):
    """Smooth-but-busy function of the 3-D direction (no lat/lon seams)."""
    la, lo = np.radians(lat), np.radians(lon)
    x, y, z = np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)
    f = (900 * np.sin(7 * x + 3 * y) + 700 * np.cos(11 * y - 5 * z)
         + 500 * np.sin(17 * z + 13 * x) + 300 * np.sin(31 * x - 29 * y + 23 * z)
         - 1500)
    return f


def write_ascii_tiles(grid, cpd, out_dir, prefix="test_sub_ice"):
    os.makedirs(out_dir, exist_ok=True)
    H, W = grid.shape
    q = 90 * cpd
    for ti, (n_, s_) in enumerate(((90, 0), (0, -90))):
        for w_ in (-180, -90, 0, 90):
            r0 = ti * q
            c0 = (w_ + 180) * cpd
            blk = np.rint(grid[r0:r0 + q, c0:c0 + q]).astype(np.int32)
            name = f"{prefix}_n{n_:.1f}_s{s_:.1f}_w{w_:.1f}_e{w_+90:.1f}_ascii.asc"
            with open(os.path.join(out_dir, name), "w") as f:
                f.write(f"ncols        {q}\nnrows        {q}\nxllcorner    {w_}\n"
                        f"yllcorner    {s_}\ncellsize     {1.0/cpd:.14f}\n")
                np.savetxt(f, blk, fmt="%d")
            print("  wrote", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--zoom", type=int, default=4)
    ap.add_argument("--cpd", type=int, default=12)
    a = ap.parse_args()
    cpd = a.cpd
    H, W = 180 * cpd, 360 * cpd
    lat = 90 - (np.arange(H) + 0.5) / cpd
    lon = -180 + (np.arange(W) + 0.5) / cpd

    mos = fetch_mosaic(a.zoom, os.path.join(a.out_dir, "_terrarium_cache"))
    n = mos.shape[0]
    # Mercator row for each latitude
    LAT = np.clip(lat, -85.0511, 85.0511)
    yy = (1 - np.log(np.tan(np.radians(LAT)) + 1 / np.cos(np.radians(LAT))) / math.pi) / 2 * n - 0.5
    xx = (lon + 180) / 360 * n - 0.5
    from scipy.ndimage import map_coordinates
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    grid = map_coordinates(mos, [Y, X], order=1, mode="grid-wrap").astype(np.float32)

    # polar caps: blend to 3-D noise beyond 84 deg so the pole is not constant
    LATg = np.broadcast_to(lat[:, None], grid.shape)
    LONg = np.broadcast_to(lon[None, :], grid.shape)
    cap = np.clip((np.abs(LATg) - 84.0) / 1.0, 0, 1)
    noise = analytic(LATg, LONg) * 0.5 + np.where(LATg < 0, 1500.0, -3000.0)
    grid = grid * (1 - cap) + noise * cap
    write_ascii_tiles(grid, cpd, os.path.join(a.out_dir, "ascii"))
    write_ascii_tiles(analytic(LATg, LONg), cpd, os.path.join(a.out_dir, "analytic"), "analytic")


if __name__ == "__main__":
    main()
