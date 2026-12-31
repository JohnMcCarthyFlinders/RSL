"""
build_land_detail.py: fine surface texture (brightness detail only) for all
land, including the exposed shelf, borrowed from real Blue Marble land.

    python globe\\pipeline\\build_land_detail.py C:\\globe\\src\\bluemarble\\world.200408.3x5400x2700_geo.tif C:\\globe\\src\\climate\\LateQuaternary_Environment.nc C:\\globe\\tiles

Why: today's land has ~500 m detail in Blue Marble, while the exposed
shelf has only smooth model colours, so it looks blank next to the coast.

Rule (one rule everywhere, same result every run)
  1. Detail = brightness of Blue Marble divided by its ~15 km local mean
     (log ratio, clipped to +-0.35).  Brightness only, so no colours,
     and strong features are damped: water, snow and the coast edge give
     none.
  2. Today's land keeps its own detail.
  3. Each 1 degree block that is partly or wholly sea today gets detail
     copied from a land block elsewhere with similar climate (Beyer 0 ka
     leaf area, temperature, rainfall, from the nearest land) at least 5
     degrees away, flipped or turned at random (fixed seed), and blended
     with soft overlaps, so it carries no recognisable place.  Along the
     coast own and borrowed detail are cross-faded, so there is no seam.
  The detail is invented texture, not evidence: it is plain brightness
  variation and adds no rivers, lakes or dunes of its own.

Writes land_detail.exr (one channel in R, equirectangular, 1 px pad) and
land_detail.json.  Shader setting pl_land_detail (0 = off).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ground_colour import read_rgb, srgb_to_linear, wrap_blur  # noqa: E402


def beyer_features(nc_path):
    """Leaf area, temperature, rainfall at 0 ka on the 0.5 deg grid, ocean
    filled from the nearest land; north at row 0, 360 x 720."""
    import h5py
    with h5py.File(nc_path, "r") as f:
        lat = f["latitude"][:]
        k = int(np.argmin(np.abs(f["time"][:])))
        v = [f[n][k].astype(np.float32) for n in ("lai", "BIO1", "BIO12")]
    if lat[0] < lat[-1]:
        v = [a[::-1] for a in v]
        lat = lat[::-1]
    full = np.full((3, 360, 720), np.nan, np.float32)
    r0 = int(round((90.0 - lat[0]) / 0.5 - 0.5))
    for i, a in enumerate(v):
        full[i, r0:r0 + a.shape[0]] = a
    full[1, r0 + v[0].shape[0]:] = -30.0          # Antarctica: cold, no leaves
    full[0, r0 + v[0].shape[0]:] = 0.0
    full[2, r0 + v[0].shape[0]:] = 100.0
    nan = np.isnan(full[0])
    _, (ri, ci) = ndimage.distance_transform_edt(nan, return_indices=True)
    full = full[:, ri, ci]
    full[2] = np.log(np.maximum(full[2], 10.0))
    return full


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bluemarble")
    ap.add_argument("beyer_nc")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    t0 = time.time()

    rgb = read_rgb(a.bluemarble)
    H, W = rgb.shape[:2]
    lin = srgb_to_linear(np.clip(rgb, 0, 1))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    water = ((b > r * 1.05) & (b > g)) | (lin.max(-1) < 0.012)
    snow = (lin.min(-1) > 0.35)
    land = ~water
    good = (land & ~snow).astype(np.float32)
    lum = lin.mean(-1)
    px = W / 360.0
    s = 0.13 * px                                   # ~15 km local mean
    low = wrap_blur(lum * good, s) / np.maximum(wrap_blur(good, s), 1e-3)
    det = np.log((lum + 0.01) / (low + 0.01))
    det = np.clip(det, -0.35, 0.35) * good
    # damp the coast edge (land next to water picks up the dark sea)
    edge = wrap_blur(land.astype(np.float32), 0.15 * px)
    det *= np.clip((edge - 0.5) / 0.4, 0.0, 1.0)
    print(f"read {os.path.basename(a.bluemarble)} {W} x {H}; detail rms {det[land].std():.3f}")

    # broad variation, ~15 to ~150 km, per colour channel (log ratio of the
    # 15 km mean to the 150 km mean), from land only
    lo15 = np.stack([wrap_blur(lin[..., i] * good, s) for i in range(3)], -1) / np.maximum(wrap_blur(good, s), 1e-3)[..., None]
    s2 = 1.35 * px
    lo150 = np.stack([wrap_blur(lin[..., i] * good, s2) for i in range(3)], -1) / np.maximum(wrap_blur(good, s2), 1e-3)[..., None]
    broad = np.log((lo15 + 0.01) / (lo150 + 0.01))
    lumb = broad.mean(-1, keepdims=True)
    broad = np.clip(lumb, -0.35, 0.35) + np.clip(broad - lumb, -0.12, 0.12)   # gentle colour
    broad *= good[..., None]
    feat = beyer_features(a.beyer_nc)               # 360 x 720
    rng = np.random.default_rng(a.seed)

    def synth(src, B, min_sep):
        """Borrow src (H x W x C) into blocks of B px that are partly sea today."""
        nby, nbx = H // B, W // B
        landfrac = land[:nby * B, :nbx * B].reshape(nby, B, nbx, B).mean((1, 3))
        snowfrac = snow[:nby * B, :nbx * B].reshape(nby, B, nbx, B).mean((1, 3))
        fy = ((np.arange(nby) + 0.5) * 360 / nby).astype(int)
        fx = ((np.arange(nbx) + 0.5) * 720 / nbx).astype(int)
        Fb = feat[:, fy][:, :, fx]
        Fb = np.stack([Fb[0] / 150.0, Fb[1] / 6.0, Fb[2] / 0.5], -1)
        donor = (landfrac > 0.97) & (snowfrac < 0.05)
        target = landfrac < 0.97
        dy, dx = np.nonzero(donor)
        tree = cKDTree(Fb[dy, dx])
        T = B + B // 2
        ramp = np.minimum(np.arange(T) + 1, T - np.arange(T)).astype(np.float32)
        wt = np.minimum.outer(ramp, ramp)
        wt /= wt.max()
        C = src.shape[2]
        acc = np.zeros((H, W, C), np.float32)
        wsum = np.zeros((H, W), np.float32)
        ty, tx = np.nonzero(target)
        _, idx = tree.query(Fb[ty, tx], k=16)
        for n, (y, x) in enumerate(zip(ty, tx)):
            cand = idx[n]
            far = [c for c in cand
                   if (min(abs(dx[c] - x), nbx - abs(dx[c] - x)) + abs(dy[c] - y)) * B / px >= min_sep]
            c = far[rng.integers(len(far))] if far else cand[0]
            sy, sx = dy[c] * B, dx[c] * B
            rows = np.clip(np.arange(sy - B // 4, sy - B // 4 + T), 0, H - 1)
            cols = np.arange(sx - B // 4, sx - B // 4 + T) % W
            patch = src[np.ix_(rows, cols)]
            k = rng.integers(8)
            if k & 1:
                patch = patch[:, ::-1]
            if k & 2:
                patch = patch[::-1]
            if k & 4:
                patch = patch.transpose(1, 0, 2)
            trow = np.clip(np.arange(y * B - B // 4, y * B - B // 4 + T), 0, H - 1)
            tcol = np.arange(x * B - B // 4, x * B - B // 4 + T) % W
            acc[np.ix_(trow, tcol)] += patch * wt[..., None]
            wsum[np.ix_(trow, tcol)] += wt
        out = acc / np.maximum(wsum, 1e-6)[..., None]
        m = wsum > 0
        ref = src[land]
        for i in range(C):                     # keep the land's strength after averaging
            out[..., i] *= ref[:, i].std() / max(out[..., i][m].std(), 1e-6)
        return out

    # broad: 4 degree blocks, only borrowed (today's land already has it in
    # its Blue Marble ground colour)
    syn_b = synth(broad, int(round(4 * px)), 10.0)
    print("  broad variation borrowed")

    # 1 degree blocks
    B = int(round(px))                              # block size in px (15 at 5400)
    nby, nbx = H // B, W // B
    syn = synth(det[..., None], B, 5.0)[..., 0]
    # own detail on today's land, borrowed detail at sea, cross-faded
    own_w = np.clip((edge - 0.5) / 0.4, 0.0, 1.0)
    out = own_w * det + (1.0 - own_w) * syn
    out = np.clip(out, -0.35, 0.35).astype(np.float32)
    sea_w = 1.0 - np.clip((wrap_blur(land.astype(np.float32), 0.3 * px) - 0.3) / 0.6, 0.0, 1.0)
    bro = np.clip(syn_b * sea_w[..., None], -0.45, 0.45).astype(np.float32)
    out = np.concatenate([out[..., None], bro], -1)      # R fine, G B A broad r g b

    pad = np.concatenate([out[:, -1:], out, out[:, :1]], 1)
    pad = np.concatenate([pad[:1], pad, pad[-1:]], 0)
    os.makedirs(a.out_dir, exist_ok=True)
    import OpenEXR
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    img = pad.astype(np.float16)
    with OpenEXR.File(hdr, {"RGBA": img}) as f:
        f.write(os.path.join(a.out_dir, "land_detail.exr"))
    meta = {"source": "brightness detail of NASA Blue Marble NG, " + os.path.basename(a.bluemarble),
            "rule": "own detail on today's land; borrowed from climate-analogue land >=5 deg away "
                    "(random flips, fixed seed) where sea today",
            "width": W, "height": H, "pad": 1, "seed": a.seed,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.out_dir, "land_detail.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote land_detail.exr ({W + 2} x {H + 2}), land_detail.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
