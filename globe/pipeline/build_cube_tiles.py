"""
Resample a global lat/lon grid onto equi-angular cube-map (EAC) UDIM tiles.

Each tile is written as a single-channel half-float (or float32) EXR named
    <out>/<layer>_<level>.<UDIM>.exr
plus <out>/<layer>_<level>.json describing N, k, gutter etc.  The Blender
scene builder reads that JSON, so the shader always matches the tiles.

Levels (defaults; any N divisible by k works):
    L0  N=21600 per face, k=2 (tiles 10800 + gutters)  15"  ~ GEBCO native
    L1  N=5400,  k=1                                   1'   global stills
    L2  N=1350,  k=1                                   4'   viewport / drafts

Example (Windows, from the repo's globe/pipeline folder):
    python build_cube_tiles.py D:/globe/src/gebco2026_subice.npy D:/globe/tiles ^
        --layer elev --level L1 --workers 10

The job is resumable: finished tiles are skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eac  # noqa: E402
from gebco_source import GlobalGrid  # noqa: E402

LEVELS = {
    "L0": dict(N=21600, k=2),
    "L1": dict(N=5400, k=1),
    "L2": dict(N=1350, k=1),
}


def write_exr(path, arr_bottom_up, half=True):
    """Write a single-channel EXR. Input rows are bottom-up (row 0 = v 0)."""
    import OpenEXR
    img = np.ascontiguousarray(arr_bottom_up[::-1], dtype=np.float16 if half else np.float32)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    tmp = path + ".part"
    with OpenEXR.File(header, {"Y": img}) as f:
        f.write(tmp)
    os.replace(tmp, path)


def read_exr(path):
    """Read back a single-channel EXR as float32, bottom-up."""
    import OpenEXR
    with OpenEXR.File(path) as f:
        ch = f.channels()
        a = ch["Y"].pixels if "Y" in ch else next(iter(ch.values())).pixels
    return np.asarray(a, dtype=np.float32)[::-1]


def _build_tile(src, out_path, N, k, g, face, i, j, kernel, block_rows, half, scale, offset):
    grid = GlobalGrid(src)
    T = N // k
    n = T + 2 * g
    tile = np.empty((n, n), dtype=np.float32)
    # square blocks keep each source window small, even at the poles where a
    # block that contains the pole needs every longitude
    bs = block_rows
    for r0 in range(0, n, bs):
        rows = np.arange(r0, min(n, r0 + bs))
        for c0 in range(0, n, bs):
            cols = np.arange(c0, min(n, c0 + bs))
            A, B = eac.tile_texel_ab(N, k, g, i, j, rows, cols)
            p = eac.face_ab_to_dir(face, A, B)
            lat, lon = eac.dir_to_latlon(p)
            tile[r0:r0 + len(rows), c0:c0 + len(cols)] = grid.sample(lat, lon, kernel)
    if scale != 1.0 or offset != 0.0:
        tile = tile * scale + offset
    write_exr(out_path, tile, half)
    return out_path, float(tile.min()), float(tile.max())


def build(src, out_dir, layer, level, N=None, k=None, gutter=16, kernel="cubic",
          workers=4, overwrite=False, half=True, faces=None, block_rows=None,
          scale=1.0, offset=0.0):
    cfg = dict(LEVELS.get(level, {}))
    if N:
        cfg["N"] = N
    if k:
        cfg["k"] = k
    N, k = cfg["N"], cfg["k"]
    if N % k:
        raise SystemExit("N must be divisible by k")
    T = N // k
    g = gutter
    if k > 1 and T % g:   # only tiles within one face share a grid, so only they can align
        print(f"note: tile size {T} is not a multiple of the gutter {g}; mip levels "
              "will not align exactly across tile edges")
    if k > 10:
        raise SystemExit("k must be <= 10 for UDIM numbering")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{layer}_{level}"
    meta = {
        "layer": layer, "level": level, "projection": "equi-angular cubemap",
        "N": N, "k": k, "tile": T, "gutter": g, "image_size": T + 2 * g,
        "texel_arcsec_max": (90.0 / N) * 3600.0,
        "faces": eac.FACE_NAMES, "face_frames": eac.FACES.tolist(),
        "udim": "1001 + i + 10*(face*k + j)",
        "kernel": kernel, "dtype": "half" if half else "float",
        "scale": scale, "offset": offset,
        "source": os.path.abspath(src),
        "pattern": f"{stem}.<UDIM>.exr",
    }
    src_meta = src + ".json"
    if os.path.exists(src_meta):
        meta["source_meta"] = json.load(open(src_meta))

    n = T + 2 * g
    if block_rows is None:
        block_rows = 256                       # square blocks of 256 x 256 texels
    jobs = []
    for face in (faces if faces is not None else range(6)):
        for j in range(k):
            for i in range(k):
                path = os.path.join(out_dir, f"{stem}.{eac.udim_number(face, i, j, k)}.exr")
                if os.path.exists(path) and not overwrite:
                    continue
                jobs.append((face, i, j, path))
    print(f"{stem}: N={N} k={k} tile={T}+2x{g} -> {6*k*k} tiles, {len(jobs)} to build, "
          f"max texel {meta['texel_arcsec_max']:.2f}\"")
    t0 = time.time()
    ranges = []
    workers = max(1, min(workers, 61, len(jobs) or 1))
    if workers <= 1:
        for face, i, j, path in jobs:
            r = _build_tile(src, path, N, k, g, face, i, j, kernel, block_rows, half, scale, offset)
            ranges.append(r[1:])
            print(f"  {os.path.basename(path)}  [{r[1]:.0f}, {r[2]:.0f}]  {time.time()-t0:.0f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_build_tile, src, path, N, k, g, face, i, j, kernel,
                              block_rows, half, scale, offset) for face, i, j, path in jobs]
            for fu in as_completed(futs):
                p, lo, hi = fu.result()
                ranges.append((lo, hi))
                print(f"  {os.path.basename(p)}  [{lo:.0f}, {hi:.0f}]  {time.time()-t0:.0f}s")
    if ranges:
        meta["value_range_built"] = [min(r[0] for r in ranges), max(r[1] for r in ranges)]
    meta["built"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out_dir, stem + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {time.time()-t0:.0f}s -> {out_dir}")
    return meta


def default_workers():
    # Windows allows at most 61 processes in a pool, and each worker needs
    # about 2 GB at L0, so cap the default well below both limits.
    return max(1, min(12, (os.cpu_count() or 2) - 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="global .npy from gebco_source.py")
    ap.add_argument("out_dir")
    ap.add_argument("--layer", default="elev", help="name prefix: elev, ice, tid ...")
    ap.add_argument("--level", default="L1", help="L0, L1, L2, or any label with --N/--k")
    ap.add_argument("--N", type=int, help="texels per face edge (overrides level)")
    ap.add_argument("--k", type=int, help="tiles per face edge (overrides level)")
    ap.add_argument("--gutter", type=int, default=16)
    ap.add_argument("--kernel", default="cubic", choices=["cubic", "bilinear", "nearest"],
                    help="use nearest for class rasters such as the TID grid")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="parallel processes (default: cores - 2, at most 12; each needs about 2 GB of RAM)")
    ap.add_argument("--float32", action="store_true", help="write float32 instead of half")
    ap.add_argument("--faces", type=int, nargs="*", help="only these faces (0-5)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    build(a.src, a.out_dir, a.layer, a.level, a.N, a.k, a.gutter, a.kernel, a.workers,
          a.overwrite, not a.float32, a.faces)


if __name__ == "__main__":
    main()
