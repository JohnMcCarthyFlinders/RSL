"""
Read GEBCO into one global int16 grid on disk, then sample it anywhere.

GEBCO 2026 is 86,400 x 43,200 cells at 15 arc-seconds, cell-centred
(pixel-registered): cell (row 0, col 0) is centred at lat 90 - 7.5",
lon -180 + 7.5".  We store it as a NumPy .npy memmap (7.5 GB, int16 metres),
row 0 = north, so every later step can read any window without loading the
whole grid.

Inputs supported
  * ESRI ASCII tiles (.asc) as exported by GEBCO (the 8 x 90-degree tiles).
    Placement is read from each file's header, not its name.
  * GEBCO NetCDF (.nc), variable "elevation" (lat ascending) via h5py.

Run once per GEBCO product, e.g. for the sub-ice grid:
    python gebco_source.py ingest-ascii E:/.../gebco_2026_sub_ice_ascii  D:/globe/src/gebco2026_subice.npy
and optionally for the ice-surface grid, then:
    python gebco_source.py difference ice_surface.npy subice.npy ice_thickness.npy
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

CELLS_PER_DEG = 240
W_FULL = 360 * CELLS_PER_DEG   # 86,400
H_FULL = 180 * CELLS_PER_DEG   # 43,200


# --------------------------------------------------------------------------
# ingest
# --------------------------------------------------------------------------
def _read_ascii_header(f):
    hdr = {}
    while True:
        pos = f.tell()
        line = f.readline()
        if not line:
            raise ValueError("unexpected end of file in header")
        parts = line.split()
        if not parts:
            continue
        key = parts[0].decode().lower()
        if key[0].isdigit() or key[0] in "-+.":
            f.seek(pos)
            break
        hdr[key] = float(parts[1])
    return hdr


def _placement(hdr, cells_per_deg):
    cs = hdr["cellsize"]
    if abs(cs * cells_per_deg - 1.0) > 1e-6:
        raise ValueError(f"cellsize {cs} is not 1/{cells_per_deg} degree")
    ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    if "xllcorner" in hdr:
        x0 = hdr["xllcorner"]
        y0 = hdr["yllcorner"]
    else:  # xllcenter / yllcenter
        x0 = hdr["xllcenter"] - cs / 2
        y0 = hdr["yllcenter"] - cs / 2
    top = y0 + nrows * cs
    row0 = round((90.0 - top) * cells_per_deg)
    col0 = round((x0 + 180.0) * cells_per_deg)
    return row0, col0, nrows, ncols


def ingest_ascii(src_dir, out_path, cells_per_deg=CELLS_PER_DEG, chunk_bytes=64 << 20):
    files = sorted(glob.glob(os.path.join(src_dir, "*.asc")))
    if not files:
        raise SystemExit(f"no .asc files in {src_dir}")
    W, H = 360 * cells_per_deg, 180 * cells_per_deg
    print(f"creating {out_path}  ({W} x {H} int16, {W*H*2/1e9:.1f} GB)")
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int16, shape=(H, W))
    filled = np.zeros((180, 360), dtype=bool)   # 1-degree coverage check
    nodata_seen = set()
    for path in files:
        t0 = time.time()
        with open(path, "rb") as f:
            hdr = _read_ascii_header(f)
            row0, col0, nrows, ncols = _placement(hdr, cells_per_deg)
            if row0 < 0 or col0 < 0 or row0 + nrows > H or col0 + ncols > W:
                raise ValueError(f"{path}: tile falls outside the globe")
            nodata = hdr.get("nodata_value")
            if nodata is not None:
                nodata_seen.add(nodata)
            flat = out[row0:row0 + nrows, col0:col0 + ncols]
            total = nrows * ncols
            got = 0
            rest = b""
            while True:
                buf = f.read(chunk_bytes)
                if not buf:
                    data = rest
                    rest = b""
                else:
                    data = rest + buf
                    cut = max(data.rfind(b"\n"), data.rfind(b" "))
                    rest = data[cut + 1:]
                    data = data[:cut + 1]
                if data.strip():
                    vals = _parse_numbers(data)
                    n = vals.size
                    if got + n > total:
                        raise ValueError(f"{path}: more values than ncols*nrows")
                    r, c = divmod(got, ncols)
                    _put_flat(flat, vals, r, c, ncols)
                    got += n
                if not buf:
                    break
            if got != total:
                raise ValueError(f"{path}: read {got} values, expected {total}")
        out.flush()
        filled[row0 // cells_per_deg:(row0 + nrows) // cells_per_deg,
               col0 // cells_per_deg:(col0 + ncols) // cells_per_deg] = True
        print(f"  {os.path.basename(path)} -> rows {row0}:{row0+nrows} cols {col0}:{col0+ncols}"
              f"  {time.time()-t0:.0f}s")
    if not filled.all():
        print(f"WARNING: {(~filled).sum()} one-degree cells not covered by any tile")
    if nodata_seen:
        print(f"note: NODATA_value(s) {sorted(nodata_seen)} declared; GEBCO should have none")
    _write_meta(out_path, cells_per_deg, files)
    return out_path


_warned_float = False


def _count_tokens(data: bytes) -> int:
    b = np.frombuffer(data, dtype=np.uint8)
    ws = (b == 32) | (b == 10) | (b == 13) | (b == 9)
    starts = ~ws
    starts[1:] &= ws[:-1]
    return int(starts.sum())


def _parse_numbers(data: bytes):
    """Whitespace-separated numbers -> int32 metres. Fast path for integers."""
    global _warned_float
    if b"." not in data and b"e" not in data and b"E" not in data:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            vals = np.fromstring(data, dtype=np.int32, sep=" ")
        # fromstring stops quietly at a token it cannot parse; check the count
        if vals.size == _count_tokens(data):
            return vals
    vals = np.array(data.split(), dtype=np.float64)
    if not _warned_float and not np.all(vals == np.round(vals)):
        print("  warning: non-integer values, rounding to whole metres")
        _warned_float = True
    return np.round(vals).astype(np.int32)


def _put_flat(flat, vals, r, c, ncols):
    """Write a run of values into a 2-D view starting at (r, c), wrapping rows."""
    i = 0
    n = vals.size
    if c:
        m = min(ncols - c, n)
        flat[r, c:c + m] = vals[:m]
        i, r = m, r + 1
    full = (n - i) // ncols
    if full:
        flat[r:r + full, :] = vals[i:i + full * ncols].reshape(full, ncols)
        i += full * ncols
        r += full
    if i < n:
        flat[r, :n - i] = vals[i:]


def ingest_netcdf(nc_path, out_path, var="elevation"):
    import h5py
    with h5py.File(nc_path, "r") as h:
        v = h[var]
        H, W = v.shape
        cells_per_deg = W // 360
        lat = h["lat"][:]
        ascending = lat[1] > lat[0]
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int16, shape=(H, W))
        step = 1200
        for r in range(0, H, step):
            block = v[r:r + step, :].astype(np.int16)
            if ascending:
                out[H - r - block.shape[0]:H - r, :] = block[::-1]
            else:
                out[r:r + block.shape[0], :] = block
            print(f"\r  rows {r + block.shape[0]}/{H}", end="")
        print()
        out.flush()
    _write_meta(out_path, cells_per_deg, [nc_path])


def difference(a_path, b_path, out_path):
    """out = a - b (e.g. ice surface minus sub-ice = present ice thickness)."""
    a = np.load(a_path, mmap_mode="r")
    b = np.load(b_path, mmap_mode="r")
    assert a.shape == b.shape
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int16, shape=a.shape)
    for r in range(0, a.shape[0], 1200):
        d = a[r:r + 1200].astype(np.int32) - b[r:r + 1200]
        out[r:r + 1200] = np.clip(d, 0, 32767)  # thickness can't be negative
    out.flush()
    m = json.load(open(a_path + ".json"))
    m["derived"] = f"{os.path.basename(a_path)} - {os.path.basename(b_path)}, clipped >= 0"
    json.dump(m, open(out_path + ".json", "w"), indent=2)


def _write_meta(out_path, cells_per_deg, sources):
    meta = {
        "cells_per_degree": cells_per_deg,
        "registration": "cell-centred; row 0 north, col 0 at lon -180",
        "units": "m",
        "sources": [os.path.abspath(s) for s in sources],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_path + ".json", "w") as f:
        json.dump(meta, f, indent=2)


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def _keys_weights(t, a=-0.5):
    """Keys cubic convolution weights for taps at -1, 0, 1, 2 (t in [0,1))."""
    t2, t3 = t * t, t * t * t
    w0 = a * (t3 - 2 * t2 + t)
    w1 = (a + 2) * t3 - (a + 3) * t2 + 1
    w2 = -(a + 2) * t3 + (2 * a + 3) * t2 - a * t
    w3 = -a * (t3 - t2)
    return w0, w1, w2, w3


class GlobalGrid:
    """A global cell-centred lat/lon grid with pole- and dateline-aware sampling."""

    def __init__(self, path):
        self.path = path
        self.data = np.load(path, mmap_mode="r")
        self.H, self.W = self.data.shape
        if self.W != 2 * self.H:
            raise ValueError("expected a global grid with W = 2H")
        self.cpd = self.W / 360.0

    def _fold(self, R, C):
        """Map possibly out-of-range integer cell indices onto the globe.
        Rows beyond a pole reflect across it and shift 180 deg in longitude."""
        H, W = self.H, self.W
        north = R < 0
        south = R >= H
        R = np.where(north, -1 - R, np.where(south, 2 * H - 1 - R, R))
        C = np.where(north | south, C + W // 2, C) % W
        return R, C

    def _gather(self, R, C):
        R, C = self._fold(R, C)
        r0, r1 = int(R.min()), int(R.max())
        c0, c1 = int(C.min()), int(C.max())
        if (c1 - c0) < self.W // 2:
            win = np.asarray(self.data[r0:r1 + 1, c0:c1 + 1])
            return win[R - r0, C - c0].astype(np.float32)
        # block wraps the dateline or circles a pole: read full rows
        win = np.asarray(self.data[r0:r1 + 1, :])
        return win[R - r0, C].astype(np.float32)

    def sample(self, lat, lon, kernel="cubic"):
        """Sample at lat/lon (degrees, any shape). Returns float32."""
        fr = (90.0 - np.asarray(lat, dtype=np.float64)) * self.cpd - 0.5
        fc = (np.asarray(lon, dtype=np.float64) + 180.0) * self.cpd - 0.5
        r = np.floor(fr).astype(np.int64)
        c = np.floor(fc).astype(np.int64)
        tr = (fr - r).astype(np.float32)
        tc = (fc - c).astype(np.float32)
        if kernel == "nearest":
            return self._gather(np.rint(fr).astype(np.int64), np.rint(fc).astype(np.int64))
        if kernel == "bilinear":
            out = np.zeros(np.shape(fr), dtype=np.float32)
            for dr, wr in ((0, 1 - tr), (1, tr)):
                for dc, wc in ((0, 1 - tc), (1, tc)):
                    out += wr * wc * self._gather(r + dr, c + dc)
            return out
        wr = _keys_weights(tr)
        wc = _keys_weights(tc)
        # gather the 4x4 window once via a single bounding read
        R = r[..., None, None] + np.arange(-1, 3)[:, None]
        C = c[..., None, None] + np.arange(-1, 3)[None, :]
        R, C = np.broadcast_arrays(R, C)
        vals = self._gather(R, C)                       # (..., 4, 4)
        WR = np.stack(wr, axis=-1)[..., :, None]
        WC = np.stack(wc, axis=-1)[..., None, :]
        return (vals * WR * WC).sum(axis=(-2, -1)).astype(np.float32)


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest-ascii", help="8 GEBCO .asc tiles -> one global .npy")
    p.add_argument("src_dir")
    p.add_argument("out_npy")
    p.add_argument("--cells-per-degree", type=int, default=CELLS_PER_DEG,
                   help="240 for GEBCO 15 arc-second (default); smaller only for test data")
    p = sub.add_parser("ingest-netcdf", help="GEBCO NetCDF -> global .npy")
    p.add_argument("nc")
    p.add_argument("out_npy")
    p.add_argument("--var", default="elevation")
    p = sub.add_parser("difference", help="a - b, clipped at 0 (ice thickness)")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("out_npy")
    p = sub.add_parser("probe", help="print the value at lat lon (sanity check)")
    p.add_argument("npy")
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "ingest-ascii":
        ingest_ascii(a.src_dir, a.out_npy, a.cells_per_degree)
    elif a.cmd == "ingest-netcdf":
        ingest_netcdf(a.nc, a.out_npy, a.var)
    elif a.cmd == "difference":
        difference(a.a, a.b, a.out_npy)
    elif a.cmd == "probe":
        g = GlobalGrid(a.npy)
        print(f"{a.lat}, {a.lon}: nearest {g.sample(a.lat, a.lon, 'nearest'):.0f} m, "
              f"cubic {g.sample(a.lat, a.lon):.1f} m")


if __name__ == "__main__":
    main()
