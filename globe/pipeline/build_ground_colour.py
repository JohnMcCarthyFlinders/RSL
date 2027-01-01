"""
build_ground_colour.py: bare-ground (soil and rock) colour for the whole
globe, from NASA Blue Marble Next Generation (Stockli et al. 2005), using
one rule everywhere.

    python globe\\pipeline\\build_ground_colour.py C:\\globe\\src\\bluemarble\\world.200408.3x5400x2700_geo.tif C:\\globe\\src\\climate\\LateQuaternary_Environment.nc C:\\globe\\tiles

Rule
  1. Blue Marble is today's true colour.  Where today's vegetation is
     sparse (Beyer et al. 2020 leaf area at 0 ka gives fractional cover
     fc0 < 0.55), the ground shows through.  The expected vegetation share
     is removed:  ground = (pixel - canopy * fc0) / (1 - fc0), using the
     same canopy colours as build_climate_layers.py, so at 0 ka the shader
     gives back the Blue Marble colour there.  Water, snow, ice and green
     pixels (farmland, irrigation) are not used.
  2. Under dense vegetation, and on the exposed shelf and the sea floor,
     ground colour is unknown.  It is filled from the surrounding bare
     ground by a normalised Gaussian average, the finest of several scales
     (about 50 km to 1500 km) that has enough samples.
  3. The ground colour is fixed through time: soil colour mostly follows
     geology.  The shader puts each age's vegetation (from Beyer) on top.

Writes ground_colour.exr (linear RGB, equirectangular, 1 px pad, top row
at 90 N, wrap in longitude) and ground_colour.json.  Needs numpy, scipy,
h5py, OpenEXR and either tifffile or Pillow (pip install tifffile).
About 1 to 2 minutes and a few GB of RAM from the 5400 px Blue Marble;
about 10 minutes and ~40 GB from the 21600 px one (for regional views).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_climate_layers import CANOPY_RGB, fcover  # noqa: E402


def read_rgb(path):
    try:
        import tifffile
        a = tifffile.imread(path)
    except Exception:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        a = np.asarray(Image.open(path).convert("RGB"))
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    a = a[..., :3].astype(np.float32)
    return a / (65535.0 if a.max() > 255 else 255.0)


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def beyer_today(nc_path, H, W):
    """Leaf area (x100), biome and land mask at 0 ka on the H x W grid."""
    import h5py
    with h5py.File(nc_path, "r") as f:
        lat = f["latitude"][:]
        t = f["time"][:]
        k = int(np.argmin(np.abs(t)))
        lai = f["lai"][k].astype(np.float32)
        biome = f["biome"][k].astype(np.float32)
        tann = f["BIO1"][k].astype(np.float32)
    if lat[0] < lat[-1]:                       # make row 0 the north
        lai, biome, tann, lat = lai[::-1], biome[::-1], tann[::-1], lat[::-1]
    # Beyer stops at ~60 S: pad the south as ice / no data
    full = np.full((360, 720), np.nan, np.float32)
    fb = np.full((360, 720), 28.0, np.float32)
    ft = np.full((360, 720), -20.0, np.float32)
    ft[int(round((90.0 - lat[0]) / 0.5 - 0.5)):][:tann.shape[0]] = np.nan_to_num(tann, nan=10.0)
    r0 = int(round((90.0 - lat[0]) / 0.5 - 0.5))
    full[r0:r0 + lai.shape[0]] = lai
    fb[r0:r0 + lai.shape[0]] = biome
    zy, zx = H / 360.0, W / 720.0
    land = ~np.isnan(full)
    lai_f = ndimage.zoom(np.nan_to_num(full), (zy, zx), order=1)
    landf = ndimage.zoom(land.astype(np.float32), (zy, zx), order=1) > 0.5
    bio = ndimage.zoom(np.nan_to_num(fb), (zy, zx), order=0).astype(int)
    tf = ndimage.zoom(ft, (zy, zx), order=1)
    return lai_f[:H, :W], bio[:H, :W], landf[:H, :W], tf[:H, :W]


def wrap_blur(a, sigma):
    """Gaussian blur, wrapping in longitude, reflecting at the poles."""
    return ndimage.gaussian_filter(a, sigma, mode=("reflect", "wrap"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bluemarble")
    ap.add_argument("beyer_nc")
    ap.add_argument("out_dir")
    ap.add_argument("--max-cover", type=float, default=0.55,
                    help="use pixels where today's modelled vegetation cover is below this")
    ap.add_argument("--width", type=int, default=0,
                    help="output width (height is half); default: the Blue Marble's own width")
    a = ap.parse_args(argv)
    t0 = time.time()

    rgb = read_rgb(a.bluemarble)
    H0, W0 = rgb.shape[:2]
    W = a.width or W0
    H = W // 2
    if (H0, W0) != (H, W):
        rgb = np.stack([ndimage.zoom(rgb[..., i], (H / H0, W / W0), order=1)[:H, :W] for i in range(3)], -1)
    lin = srgb_to_linear(np.clip(rgb, 0, 1))
    print(f"read {os.path.basename(a.bluemarble)} {W0} x {H0}")

    lai, bio, land, tann = beyer_today(a.beyer_nc, H, W)
    fc0 = fcover(lai, bio)
    canopy = CANOPY_RGB[bio]
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    water = ((b > r * 1.05) & (b > g)) | (lin.max(-1) < 0.015)   # sea, lakes, dark wet ground
    # snow and ice: bright and grey where it is cold; bright salt pans in
    # warm deserts (Lake Eyre, the chotts) are kept
    grey = (lin.max(-1) - lin.min(-1)) < 0.25 * lin.max(-1)
    snow = (lin.min(-1) > 0.3) & grey & (tann < 3.0)
    green = (g > r * 1.02) & (g > b * 1.6)         # farmland, irrigation, forest
    # cold ground today is dark wet moss tundra, not soil: leave it out and
    # let it fill from the steppes and deserts to the south
    use = land & ~water & ~snow & ~green & (fc0 < a.max_cover) & (bio != 28) & (tann > -2.0)
    ground = (lin - canopy * fc0[..., None]) / np.maximum(1.0 - fc0, 0.3)[..., None]
    ground = np.clip(ground, 0.01, 0.9)
    print(f"bare-ground samples: {use.mean() * 100:.1f}% of pixels")

    # normalised Gaussian fill, finest scale with enough support.  The fill
    # is smooth (finest scale 0.5 deg), so it is worked out on a grid of at
    # most 5400 x 2700 and scaled up: same result, and fast for the
    # 21600 x 10800 Blue Marble too.
    f = max(1, W // 5400)
    Hc, Wc = H // f, W // f
    w_full = use.astype(np.float32)
    w = w_full[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).mean((1, 3))
    gw = (ground * w_full[..., None])[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f, 3).mean((1, 3))
    px_deg = Wc / 360.0
    # coarse to fine: each finer scale is blended in by how well it is
    # supported, so there are no rings where one scale hands over to the next
    out = np.broadcast_to(gw.sum((0, 1)) / max(w.sum(), 1e-6), (Hc, Wc, 3)).copy()
    for sig_deg in (30.0, 12.0, 4.0, 1.5, 0.5):
        s = sig_deg * px_deg
        wb = wrap_blur(w, s)
        conf = np.clip(wb / 0.15, 0.0, 1.0)[..., None]
        est = np.stack([wrap_blur(gw[..., i], s) for i in range(3)], -1) / np.maximum(wb, 1e-6)[..., None]
        out = out * (1.0 - conf) + est * conf
        print(f"  fill scale {sig_deg:>4} deg: {(conf[..., 0] > 0.99).mean() * 100:.0f}% fully supported")
    if f > 1:
        out = np.stack([ndimage.zoom(out[..., i], (H / Hc, W / Wc), order=1, mode="grid-wrap", grid_mode=True)[:H, :W]
                        for i in range(3)], -1)
    out = np.where(use[..., None], ground, out)     # native detail on bare ground
    # alpha: where the colour is Blue Marble's own (bare ground today, so it
    # already carries real fine detail) = 1, filled = 0, softened over ~5 km.
    # The shader adds the invented fine texture only where this is low.
    native = np.clip(ndimage.gaussian_filter(w_full, 0.05 * W / 360.0, mode=("reflect", "wrap")), 0.0, 1.0)
    out = np.concatenate([out, native[..., None]], -1)

    # 1 px pad: wrap in longitude, clamp at the poles
    pad = np.concatenate([out[:, -1:], out, out[:, :1]], 1)
    pad = np.concatenate([pad[:1], pad, pad[-1:]], 0).astype(np.float32)

    os.makedirs(a.out_dir, exist_ok=True)
    import OpenEXR
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    chans = {"RGBA": np.ascontiguousarray(pad).astype(np.float16)}
    with OpenEXR.File(hdr, chans) as f:
        f.write(os.path.join(a.out_dir, "ground_colour.exr"))
    meta = {"source": "NASA Blue Marble Next Generation (Stockli et al. 2005), "
                      + os.path.basename(a.bluemarble),
            "rule": f"bare where Beyer 0 ka cover < {a.max_cover}; vegetation share removed; "
                    "Gaussian fill under vegetation and offshore; fixed through time",
            "width": W, "height": H, "pad": 1, "lon0": -180.0, "lat_top": 90.0,
            "alpha": "native",
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.out_dir, "ground_colour.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote ground_colour.exr ({W + 2} x {H + 2}), ground_colour.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
