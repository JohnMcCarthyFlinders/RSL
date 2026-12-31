"""
Star background for the globe: an equirectangular EXR in J2000 equatorial
coordinates (column 0 = RA 0h, RA increasing to the right; top row = Dec +90).

Stars come from the HYG database v4.1 (Hipparcos, Yale Bright Star and
Gliese catalogues merged; David Nash, astronexus.com; CC BY-SA 4.0), about
119,600 stars to roughly magnitude 9-10.  Each star is drawn as a small
round Gaussian of fixed size on the sky, with its colour from the B-V index
(blackbody of the Ballesteros 2012 temperature, through the CIE 1931
observer, linear sRGB).

The diffuse glow of the Milky Way (the light of stars too faint for the
catalogue) is either
  * a smooth model of the galactic disc and bulge, broken up by the density
    of the faint catalogue stars (default; positions are right, detail is
    soft), or
  * a photograph you supply with --milky-way: an equirectangular all-sky
    image in GALACTIC coordinates (centre = galactic centre, longitude
    increasing to the left), such as ESO's "The Milky Way panorama"
    (eso0932a, S. Brunier / ESO, CC BY 4.0).  Point-like stars are removed
    from it with a median filter so they are not drawn twice.

Proper motion: by default the stars are at their J2000 positions.  With
--epoch-ka the catalogue's space velocities move each star in a straight
line to that date (good to a few kyr for nearby stars, the method most
planetarium programs use).  Precession of Earth's axis, the much larger
effect over 0-100 ka, is applied in Blender from the age, so one map serves
a whole animation.

Brightness: pixel values are 10^(-0.4 * contrast * m) per unit of sky area
equal to one equator pixel, i.e. a magnitude-0 star sums to about 1.  With
contrast 1 the map is photometrically linear; the default 0.8 compresses the
range a little, as long-exposure photographs do.  "physical_gain" in the
.json is the multiplier that would give true radiance under the globe's sun
(strength pi): stars at that exposure are invisible next to the sunlit
Earth, as in real daytime photographs from space.

Run (Miniforge prompt, env "globe"):
  python globe/pipeline/build_star_map.py C:/globe/src/stars/hygdata_v41.csv C:/globe/tiles
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np

M_SUN = -26.74


# ---------------------------------------------------------------- colour
def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cie_xyz(lam_nm):
    """CIE 1931 2-degree observer, multi-lobe fit of Wyman, Sloan & Shirley 2013."""
    x = (1.056 * _g(lam_nm, 599.8, 37.9, 31.0) + 0.362 * _g(lam_nm, 442.0, 16.0, 26.7)
         - 0.065 * _g(lam_nm, 501.1, 20.4, 26.2))
    y = 0.821 * _g(lam_nm, 568.8, 46.9, 40.5) + 0.286 * _g(lam_nm, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam_nm, 437.0, 11.8, 36.0) + 0.681 * _g(lam_nm, 459.0, 26.0, 13.8)
    return x, y, z


XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]])


def bv_to_rgb(bv, saturation):
    """Linear sRGB of unit luminance for each B-V."""
    bv = np.clip(np.nan_to_num(bv, nan=0.65), -0.4, 2.0)
    T = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
    lam = np.arange(380.0, 781.0, 5.0)
    cx, cy, cz = cie_xyz(lam)
    lm = lam * 1e-9
    planck = 1.0 / (lm[None, :] ** 5 * (np.exp(1.4388e-2 / (lm[None, :] * T[:, None])) - 1.0))
    X, Y, Z = (planck * cx).sum(1), (planck * cy).sum(1), (planck * cz).sum(1)
    xyz = np.stack([X, Y, Z], 1) / Y[:, None]
    rgb = np.clip(xyz @ XYZ_TO_SRGB.T, 0.0, None)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rgb = rgb / lum[:, None]
    return 1.0 + saturation * (rgb - 1.0)


# ---------------------------------------------------------------- catalogue
def read_hyg(path, mag_limit, epoch_ka):
    ra, dec, mag, ci = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["proper"] == "Sol" or not r["mag"]:
                continue
            m = float(r["mag"])
            if m > mag_limit:
                continue
            if epoch_ka and r["vx"] and float(r["dist"]) < 99999:
                # straight-line space motion: pc and pc/yr, J2000 equatorial
                yrs = -1000.0 * epoch_ka
                x = float(r["x"]) + float(r["vx"]) * yrs
                y = float(r["y"]) + float(r["vy"]) * yrs
                z = float(r["z"]) + float(r["vz"]) * yrs
                d0 = float(r["dist"])
                d1 = math.sqrt(x * x + y * y + z * z)
                m = m + 5.0 * math.log10(max(d1, 1e-3) / max(d0, 1e-3))
                ra.append(math.degrees(math.atan2(y, x)) % 360.0)
                dec.append(math.degrees(math.asin(max(-1.0, min(1.0, z / d1)))))
            else:
                ra.append(float(r["ra"]) * 15.0)
                dec.append(float(r["dec"]))
            mag.append(m)
            ci.append(float(r["ci"]) if r["ci"] else np.nan)
    return np.array(ra), np.array(dec), np.array(mag), np.array(ci)


# ---------------------------------------------------------------- geometry
def radec_to_galactic(ra_deg, dec_deg):
    """IAU 1958 galactic system, J2000 rotation matrix."""
    Rm = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                   [0.4941094279, -0.4448296300, 0.7469822445],
                   [-0.8676661490, -0.1980763734, 0.4559837762]])
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    v = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)
    g = v @ Rm.T
    l = np.degrees(np.arctan2(g[..., 1], g[..., 0])) % 360.0
    b = np.degrees(np.arcsin(np.clip(g[..., 2], -1, 1)))
    return l, b


def splat(img, ra, dec, flux, rgb, sigma_px):
    H, W, _ = img.shape
    px = ra / 360.0 * W - 0.5
    py = (90.0 - dec) / 180.0 * H - 0.5
    rad = int(math.ceil(3 * sigma_px))
    for i in range(len(ra)):
        cosd = max(math.cos(math.radians(dec[i])), 1.0 / W)
        sx = min(sigma_px / cosd, W / 8)
        rx = int(math.ceil(3 * sx))
        x0, y0 = px[i], py[i]
        xs = np.arange(int(x0) - rx, int(x0) + rx + 2)
        ys = np.arange(max(int(y0) - rad, 0), min(int(y0) + rad + 2, H))
        wx = np.exp(-0.5 * ((xs - x0) / sx) ** 2)
        wy = np.exp(-0.5 * ((ys - y0) / sigma_px) ** 2)
        w = wy[:, None] * wx[None, :]
        # equal-area normalisation: each pixel covers cos(dec) of an equator pixel
        cosr = np.maximum(np.cos(np.radians(90.0 - (ys + 0.5) / H * 180.0)), 1.0 / W)
        area = (w * cosr[:, None]).sum()
        w = w * (flux[i] / area)
        img[ys[:, None], (xs % W)[None, :], :] += w[..., None] * rgb[i][None, None, :]


def model_milky_way(W, H, ra_f, dec_f):
    """Smooth disc + bulge in galactic coordinates, modulated by faint-star density."""
    ys = (np.arange(H) + 0.5) / H
    xs = (np.arange(W) + 0.5) / W
    dec = 90.0 - ys * 180.0
    ra = xs * 360.0
    RA, DEC = np.meshgrid(ra, dec)
    l, b = radec_to_galactic(RA, DEC)
    lr = np.radians(l)
    # brighter towards the centre (Sagittarius), fading to the anticentre
    disc = (0.35 + 0.65 * (0.5 + 0.5 * np.cos(lr)) ** 1.5) * np.exp(-np.abs(b) / (4.0 + 2.0 * (1 - np.cos(lr))))
    dl = (l + 180.0) % 360.0 - 180.0
    bulge = 1.4 * np.exp(-0.5 * (dl / 11.0) ** 2 - 0.5 * (b / 8.0) ** 2)
    glow = disc + bulge
    # the Great Rift: dust along the plane from Cygnus to Sagittarius
    win = np.exp(-0.5 * ((dl - 20.0) / 30.0) ** 4)          # soft ends near l = -40 and 80
    rift = 1.0 - 0.55 * np.exp(-0.5 * ((b - 1.0) / 1.6) ** 2) * win
    glow *= rift
    # break it up with where the faint catalogue stars actually are
    hist, _, _ = np.histogram2d(dec_f, ra_f, bins=[H // 8, W // 8], range=[[-90, 90], [0, 360]])
    hist = hist[::-1]
    try:
        from scipy.ndimage import gaussian_filter
        hist = gaussian_filter(hist, 1.5, mode="wrap")
    except ImportError:
        pass
    cos = np.cos(np.radians(90.0 - (np.arange(H // 8) + 0.5) / (H // 8) * 180.0))
    dens = hist / np.maximum(cos[:, None], 0.05)
    dens = dens / max(np.percentile(dens, 99.5), 1e-9)
    dens = np.kron(dens, np.ones((8, 8)))[:H, :W]
    glow = glow * (0.6 + 0.4 * np.clip(dens, 0, 2))
    col = np.array([1.0, 0.93, 0.82])     # integrated starlight is warm
    return glow[..., None] * col[None, None, :]


def photo_milky_way(path, W, H):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    im = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    try:
        from scipy.ndimage import median_filter
        k = max(3, int(round(im.shape[1] / 1200)) | 1)
        im = np.stack([median_filter(im[..., c], size=k) for c in range(3)], -1)
    except ImportError:
        print("scipy not found: stars in the photograph are kept")
    im = np.clip(im - np.percentile(im, 5, axis=(0, 1)), 0, None)   # remove the sky floor
    gh, gw, _ = im.shape
    ys = (np.arange(H) + 0.5) / H
    xs = (np.arange(W) + 0.5) / W
    RA, DEC = np.meshgrid(xs * 360.0, 90.0 - ys * 180.0)
    l, b = radec_to_galactic(RA, DEC)
    gx = ((180.0 - ((l + 180.0) % 360.0 - 180.0)) / 360.0 * gw).astype(int) % gw
    gy = np.clip(((90.0 - b) / 180.0 * gh).astype(int), 0, gh - 1)
    out = im[gy, gx]
    return out / max(np.percentile(out.mean(-1), 99.9), 1e-6)


def write_exr(path, rgb):
    import OpenEXR
    h = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    ch = {"RGB": rgb.astype(np.float16)}
    with OpenEXR.File(h, ch) as f:
        f.write(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hyg_csv", help="hygdata_v41.csv from the HYG database")
    ap.add_argument("tiles", help="output folder (the globe's tiles folder)")
    ap.add_argument("--width", type=int, default=8192, help="map width in pixels (height = width/2)")
    ap.add_argument("--mag-limit", type=float, default=9.5)
    ap.add_argument("--contrast", type=float, default=0.8, help="1 = linear flux; lower lifts faint stars")
    ap.add_argument("--saturation", type=float, default=0.6, help="star colour: 0 = white, 1 = blackbody")
    ap.add_argument("--sigma-px", type=float, default=0.55, help="star size (Gaussian sigma, pixels)")
    ap.add_argument("--epoch-ka", type=float, default=0.0, help="move stars by their space motion to this age")
    ap.add_argument("--milky-way", default=None, help="optional all-sky photo in galactic equirectangular")
    ap.add_argument("--milky-way-level", type=float, default=0.0015,
                    help="diffuse Milky Way brightness relative to a magnitude-0 star pixel")
    a = ap.parse_args()

    t0 = time.time()
    W, H = a.width, a.width // 2
    ra, dec, mag, ci = read_hyg(a.hyg_csv, a.mag_limit, a.epoch_ka)
    print(f"{len(ra)} stars to magnitude {a.mag_limit} ({time.time() - t0:.0f} s)")
    flux = 10.0 ** (-0.4 * a.contrast * mag)
    rgb = bv_to_rgb(ci, a.saturation)
    img = np.zeros((H, W, 3), np.float32)
    order = np.argsort(-mag)       # faint first; order does not matter for a sum
    splat(img, ra[order], dec[order], flux[order], rgb[order], a.sigma_px * W / 8192)
    print(f"stars drawn ({time.time() - t0:.0f} s)")
    if a.milky_way:
        mw = photo_milky_way(a.milky_way, W, H)
        mw_src = os.path.basename(a.milky_way)
    else:
        faint = mag > 6.5
        mw = model_milky_way(W, H, ra[faint], dec[faint])
        mw = mw / max(np.percentile(mw.mean(-1), 99.9), 1e-6)
        mw_src = "model: exponential disc and bulge, Great Rift, faint HYG star density"
    img += a.milky_way_level * mw.astype(np.float32)
    os.makedirs(a.tiles, exist_ok=True)
    out = os.path.join(a.tiles, "stars.exr")
    write_exr(out, img)
    omega_eq = (2 * math.pi / W) * (math.pi / H)
    meta = {
        "source": "HYG database v4.1 (D. Nash, astronexus.com, CC BY-SA 4.0): Hipparcos, Yale BSC, Gliese",
        "milky_way": mw_src,
        "frame": "J2000 equatorial, equirectangular, u = RA/360, v = (Dec+90)/180 from the bottom",
        "width": W, "height": H, "mag_limit": a.mag_limit, "contrast": a.contrast,
        "saturation": a.saturation, "epoch_ka": a.epoch_ka, "stars": int(len(ra)),
        "physical_gain": math.pi * 10 ** (0.4 * M_SUN) / omega_eq if a.contrast == 1.0 else None,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(a.tiles, "stars.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out} ({W} x {H}) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
