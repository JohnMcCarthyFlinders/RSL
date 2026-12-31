"""
build_climate_layers.py - land-cover layers for the globe from the Beyer,
Krapp & Manica (2020) palaeoclimate and BIOME4 vegetation reconstruction
(LateQuaternary_Environment.nc, figshare 10.6084/m9.figshare.12293345).

    python build_climate_layers.py LateQuaternary_Environment.nc OUT_DIR [--max-ka 100] [--smooth-kyr 1.5]

What it does, in order:

1. Shelf gap-fill (approved rule, worldwide).  Exposed-shelf cells that the
   model labels "water bodies" (biome 0) but gives a climate take the most
   common biome among the 7 present-day land cells whose climate at the same
   date matches best (BIO1, BIO5, BIO6, log BIO12, log BIO14, BIO15,
   z-scored, plus a position term so nearby cells are preferred).  Their leaf
   area is the mean of the same 7 donors.  Land ice is never a donor.
2. Each cell's biome and leaf area are turned into CONTINUOUS look values,
   so they can be blended smoothly in space and time (a categorical biome
   map cannot be):
     cover  vegetation cover, 1 - exp(-0.5 LAI)
     tree   share of that cover that is woody (from the biome)
     cold   boreal / tundra character, from annual mean temperature
     ice    land ice
     wet    soil and grass moisture, from annual rainfall (log scale)
3. Values are interpolated to 1 kyr steps (the model has 2 kyr steps before
   22 ka) and smoothed over time with a Gaussian of --smooth-kyr, so the
   model's step-to-step rainfall jumps don't flicker in animation.
4. Ocean cells take the value of the nearest land cell, so the shader can
   blend up to any palaeo-coastline without a fringe.  South of 60 S (not in
   the dataset) is land ice.
5. Written as two time atlases of half-float RGBA EXRs, one 0.5-degree
   equirectangular frame per kyr (0 ka first), with a 2-pixel wrapped /
   clamped border around every frame so bilinear lookups never bleed:
     climate_A.exr  R cover, G tree, B cold, A ice
     climate_B.exr  R wet, G mean annual temperature / 40, B rainfall / 4000 mm, A 1
     climate_C.exr  RGB colour of the biome as seen from orbit (BIOME_RGB), A 1
   plus climate.json describing the layout.  These are small (about 100 MB)
   and also suit the later online viewer.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# share of the vegetation that is woody, per BIOME4 class
TREE = np.zeros(29, np.float32)
TREE[1:10] = 1.0
TREE[10:12] = 0.9
TREE[12] = 0.35; TREE[13] = 0.25; TREE[14] = 0.2; TREE[15] = 0.8; TREE[16] = 0.35
TREE[17] = 0.5; TREE[18] = 0.4; TREE[19] = 0.05; TREE[20] = 0.05; TREE[21] = 0.0
TREE[22:27] = 0.05; TREE[27] = 0.0; TREE[28] = 0.0

# Colour of each BIOME4 class as seen from orbit (linear RGB albedo, for a
# sun of strength pi straight overhead).  Classes found in Australia were
# set from the median colour of that class at 0 ka in a true-colour
# satellite mosaic of Australia; farmland-dominated classes use the darker
# 25th percentile so that crop and pasture greens are not taken as natural
# vegetation.  Other classes follow the same scale from global imagery.
BIOME_RGB = np.array([
    (0.20, 0.15, 0.08),    # 0 water bodies (only where unfilled)
    (0.020, 0.040, 0.010),  # 1 tropical evergreen forest
    (0.025, 0.042, 0.010),  # 2 tropical semi-deciduous forest
    (0.037, 0.047, 0.010),  # 3 tropical deciduous forest / woodland  [AU median]
    (0.035, 0.055, 0.018),  # 4 temperate deciduous forest
    (0.025, 0.040, 0.010),  # 5 temperate conifer forest               [AU p25-median]
    (0.030, 0.045, 0.012),  # 6 warm mixed forest                      [AU p25-median]
    (0.025, 0.040, 0.015),  # 7 cool mixed forest
    (0.018, 0.030, 0.014),  # 8 cool conifer forest
    (0.020, 0.032, 0.015),  # 9 cold mixed forest
    (0.015, 0.025, 0.013),  # 10 evergreen taiga / montane forest
    (0.025, 0.035, 0.018),  # 11 deciduous taiga / montane forest
    (0.074, 0.072, 0.019),  # 12 tropical savanna                      [AU median]
    (0.200, 0.130, 0.053),  # 13 tropical xerophytic shrubland         [AU median]
    (0.180, 0.130, 0.060),  # 14 temperate xerophytic shrubland
    (0.061, 0.068, 0.017),  # 15 temperate sclerophyll woodland        [AU p25]
    (0.080, 0.080, 0.030),  # 16 temperate broadleaved savanna
    (0.069, 0.066, 0.014),  # 17 open conifer woodland                 [AU p25]
    (0.060, 0.070, 0.040),  # 18 boreal parkland
    (0.130, 0.120, 0.040),  # 19 tropical grassland                    [AU, between median and p25]
    (0.120, 0.120, 0.050),  # 20 temperate grassland
    (0.287, 0.136, 0.063),  # 21 desert                                [AU median]
    (0.150, 0.140, 0.090),  # 22 steppe tundra
    (0.090, 0.090, 0.060),  # 23 shrub tundra
    (0.110, 0.100, 0.070),  # 24 dwarf shrub tundra
    (0.130, 0.120, 0.090),  # 25 prostrate shrub tundra
    (0.160, 0.150, 0.120),  # 26 cushion forb, lichen, moss tundra
    (0.330, 0.220, 0.110),  # 27 barren (sand seas: Sahara, Arabia)
    (0.160, 0.140, 0.120),  # 28 land ice: ground under it (rock); the shader adds the ice where cold enough
], np.float32)

# Closed forests: colour of each class in Blue Marble Next Generation
# (August 2004) where Beyer maps it at 0 ka (global, not regional): the
# median, or for temperate classes much replaced by farmland today (4, 5,
# 6, 9) the darkest quarter, i.e. the remaining natural forest.
for _b, _c in {1: (0.0103, 0.0222, 0.0033), 2: (0.0116, 0.0252, 0.0040),
               4: (0.0116, 0.0262, 0.0040), 5: (0.0097, 0.0160, 0.0033),
               6: (0.0110, 0.0212, 0.0037), 7: (0.0168, 0.0307, 0.0052),
               8: (0.0130, 0.0242, 0.0040), 9: (0.0091, 0.0194, 0.0030),
               10: (0.0137, 0.0203, 0.0040), 11: (0.0222, 0.0284, 0.0056)}.items():
    BIOME_RGB[_b] = _c

# Leaf area (x100) at which each BIOME_RGB colour was measured: the
# Australian median where the biome occurs there, else the global median.
LAI_REF = np.array([0, 451, 409, 414, 279, 214, 226, 251, 251, 286, 226, 226, 403, 101,
                    104, 101, 226, 101, 200, 201, 243, 89, 139, 151, 151, 151, 101, 0, 0],
                   np.float32)

# Colour of a closed canopy of each type (linear albedo).  Within a biome the
# colour slides between its bare ground and this canopy by fractional cover
# from leaf area, so e.g. leafy monsoon shrubland in India (LAI ~3) comes out
# greener than sparse Australian shrubland (LAI ~1) under the same label.
# Forests use their own calibrated colour as the canopy (dark tropical,
# temperate and boreal greens stay distinct); open woodland and shrubland
# an olive canopy; grassland and tundra a straw-green sward.
CANOPY_RGB = np.array([(0.035, 0.050, 0.015)] * 29, np.float32)
CANOPY_RGB[1:12] = BIOME_RGB[1:12] * 0.97
CANOPY_RGB[18] = (0.018, 0.030, 0.014)                   # boreal parkland
CANOPY_RGB[[15, 17]] = (0.018, 0.028, 0.008)             # dark evergreen sclerophyll / conifer leaves
CANOPY_RGB[[19, 20, 22, 23, 24, 25, 26]] = (0.060, 0.070, 0.030)  # grass, tundra


def fcover(lai100, bi=None):
    """Share of the ground hidden by vegetation, seen from above.  Trees
    (with their understorey) hide more ground per unit leaf area than grass
    and shrubs: grass/shrub ~50% at leaf area 1 and ~90% at 3; forest ~70%
    at 1 and ~92% at 2 (closed forest hides the soil)."""
    k = 0.7 if bi is None else 0.7 + 0.5 * TREE[bi]
    return 1.0 - np.exp(-k * lai100 / 100.0)


def biome_ground():
    """Bare-ground colour per biome, solved so that ground + canopy at the
    reference cover reproduces the calibrated BIOME_RGB."""
    fr = fcover(LAI_REF, np.arange(29))[:, None]
    g = (BIOME_RGB - fr * CANOPY_RGB) / np.maximum(1.0 - fr, 0.1)
    return np.clip(g, 0.02, 0.6).astype(np.float32)


GROUND_RGB = biome_ground()

FILL_VARS = ["BIO1", "BIO5", "BIO6", "BIO12", "BIO14", "BIO15"]
PAD = 2


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def read_step(f, i):
    g = {v: f[v][i].astype(np.float32) for v in FILL_VARS + ["biome", "lai"]}
    return g


def despike_dry(g, P_today, win=7, wet_mm=1200.0, frac=0.4, dry_mm=700.0, passes=3):
    """Implausible dry spots (one global rule): a cell with under 700 mm and
    under 40% of the rainfall of its surroundings, where the surroundings
    (7 x 7 cells, ~350 km) are wet (median > 1200 mm) and the cell itself is
    wet today (> 1200 mm, so real dry pockets such as coastal Ecuador are
    kept), and that is not land ice, is taken as a model artefact.  Beyer
    2020 has such patches at glacial ages in Borneo, Sulawesi and the
    Moluccas, with near-zero rain and no vegetation amid rainforest.  All its
    values are taken from the nearest unflagged land cell; repeated so a
    small patch is filled from its edges.  Returns the cell count."""
    return sum(_despike_once(g, P_today, win, wet_mm, frac, dry_mm) for _ in range(passes))


def _despike_once(g, P_today, win, wet_mm, frac, dry_mm):
    P = g["BIO12"]
    land = ~np.isnan(P)
    pad = win // 2
    Pw = np.concatenate([P[:, -pad:], P, P[:, :pad]], 1)
    from numpy.lib.stride_tricks import sliding_window_view
    Pp = np.pad(Pw, ((pad, pad), (0, 0)), constant_values=np.nan)
    med = np.nanmedian(sliding_window_view(Pp, (win, win)).reshape(P.shape[0], P.shape[1], -1), -1)
    with np.errstate(invalid="ignore"):
        bad = (land & (med > wet_mm) & (P < frac * med) & (P < dry_mm)
               & (np.nan_to_num(P_today) > wet_mm) & (g["biome"] != 28))
        # same test on the change since today (P / P_today), for small
        # islands and peninsulas whose 7 x 7 window is mostly sea
        r = P / np.where(P_today > 0, P_today, np.nan)
        rw = np.pad(np.concatenate([r[:, -pad:], r, r[:, :pad]], 1), ((pad, pad), (0, 0)), constant_values=np.nan)
        rmed = np.nanmedian(sliding_window_view(rw, (win, win)).reshape(P.shape[0], P.shape[1], -1), -1)
        bad |= (land & (r < 0.3 * rmed) & (rmed > 0.5) & (P < dry_mm)
                & (np.nan_to_num(P_today) > wet_mm) & (g["biome"] != 28))
    n = int(bad.sum())
    if n:
        good = land & ~bad
        _, (ri, ci) = ndimage.distance_transform_edt(~good, return_indices=True)
        for v in g:
            g[v][bad] = g[v][ri[bad], ci[bad]]
    return n


def shelf_fill(g, land0, P, k=7, geo=6.0):
    """Fill biome-0 cells that have a climate (approved rule)."""
    X = np.stack([g[v] for v in FILL_VARS], -1)
    X[..., 3] = np.log1p(np.maximum(X[..., 3], 0))
    X[..., 4] = np.log1p(np.maximum(X[..., 4], 0))
    ok = ~np.isnan(X).any(-1)
    b = g["biome"]
    donor = ok & ~np.isnan(b) & (b > 0) & (b < 28) & land0
    target = ok & (b == 0)
    biome = b.copy()
    lai = g["lai"].copy()
    if target.any() and donor.sum() > k:
        mu, sd = X[donor].mean(0), X[donor].std(0) + 1e-6
        Z = np.concatenate([(X - mu) / sd, P * geo], -1)
        _, idx = cKDTree(Z[donor]).query(Z[target], k=k)
        db = b[donor].astype(int)[idx]
        biome[target] = [np.bincount(r, minlength=29).argmax() for r in db]
        lai[target] = g["lai"][donor][idx].mean(1)
    return biome, lai, target


def encode(biome, lai, t_ann, p_ann):
    land = ~np.isnan(biome)
    bi = np.where(land, biome, 0).astype(int)
    cover = 1.0 - np.exp(-0.5 * np.nan_to_num(lai) / 100.0)
    tree = TREE[bi]
    ice = (bi == 28).astype(np.float32)
    cover = np.where(ice > 0, 0.0, cover)
    cold = smoothstep(8.0, -6.0, np.nan_to_num(t_ann, nan=0.0))
    wet = smoothstep(np.log(150.0), np.log(1800.0), np.log(np.maximum(np.nan_to_num(p_ann), 1.0)))
    tn = np.nan_to_num(t_ann) / 40.0
    pn = np.nan_to_num(p_ann) / 4000.0
    fc = fcover(np.nan_to_num(lai), bi)[..., None]
    fr = fcover(LAI_REF[bi], bi)[..., None]
    # Identical to BIOME_RGB at the reference leaf area; greener when leafier,
    # barer when sparser.  Ice and water keep their table colour.
    mixed = GROUND_RGB[bi] * (1.0 - fc) + CANOPY_RGB[bi] * fc
    fixed = np.isin(bi, (0, 27, 28))[..., None] | (np.abs(fc - fr) < 1e-4)
    rgb = np.where(fixed, BIOME_RGB[bi], mixed).transpose(2, 0, 1)
    # vegetation share and bare fraction, for an external ground colour
    # (build_ground_colour.py): colour = veg + ground * bare
    keep = np.isin(bi, (0, 28))[..., None]
    veg = np.where(keep, BIOME_RGB[bi], CANOPY_RGB[bi] * fc).transpose(2, 0, 1)
    bare = np.where(keep[..., 0], 0.0, 1.0 - fc[..., 0])[None]
    out = np.concatenate([np.stack([cover, tree, cold, ice, wet, tn, pn], 0), rgb, veg, bare],
                         0).astype(np.float32)
    out[:, ~land] = np.nan
    return out


def fill_under_ice(e, biome):
    """Give ice cells the vegetation and colours of the nearest ice-free land,
    so where the ice is partial or fading (time smoothing, the ice margin) it
    blends into that landscape, not into grey rock.  The ice channel stays."""
    ice = biome == 28
    donor = ~np.isnan(biome) & ~ice
    if not ice.any() or not donor.any():
        return e
    _, (ri, ci) = ndimage.distance_transform_edt(~donor, return_indices=True)
    e = e.copy()
    for c in (0, 1, 4, 7, 8, 9, 10, 11, 12, 13):
        e[c][ice] = e[c][ri[ice], ci[ice]]
    return e


def cell_mean_height(path, H, W):
    """Mean of max(height, 0) over each climate cell, read in row bands."""
    src = np.load(path, mmap_mode="r")
    f = src.shape[0] // H
    out = np.zeros((H, W), np.float32)
    for r in range(H):
        band = np.maximum(np.asarray(src[r * f:(r + 1) * f], np.float32), 0.0)
        out[r] = band.reshape(f, W, src.shape[1] // W).mean(axis=(0, 2))
    return out


def fill_ocean(a):
    """Nearest-land value for NaN cells (wrapping in longitude)."""
    nanm = np.isnan(a[0])
    W = a.shape[2]
    pad = W // 4
    m = np.concatenate([nanm[:, -pad:], nanm, nanm[:, :pad]], 1)
    _, (ri, ci) = ndimage.distance_transform_edt(m, return_indices=True)
    ri, ci = ri[:, pad:-pad], (ci[:, pad:-pad] - pad) % W
    return a[:, ri, ci]


def main(argv=None):
    import h5py
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--max-ka", type=int, default=100)
    ap.add_argument("--smooth-kyr", type=float, default=1.5)
    ap.add_argument("--elev", help="global GEBCO .npy (from gebco_source.py): adds each cell's mean "
                                   "land height, so the shader can place snow by real mountain height")
    a = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)

    f = h5py.File(a.src, "r")
    lon = f["longitude"][:]
    lat = f["latitude"][:]
    years = f["time"][:].astype(int)
    LON, LAT = np.meshgrid(np.radians(lon), np.radians(lat))
    P = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1)
    land0 = ~np.isnan(f["biome"][int(np.where(years == 0)[0][0])])
    P_today = f["BIO12"][int(np.where(years == 0)[0][0])].astype(np.float32)

    use = [i for i, y in enumerate(years) if -y <= (a.max_ka + 4) * 1000]
    steps_ka, enc = [], []
    for i in use:
        g = read_step(f, i)
        nd = despike_dry(g, P_today)
        if nd:
            print(f"  {-years[i] / 1000:5.0f} ka: {nd} implausible dry cell(s) replaced", flush=True)
        biome, lai, tg = shelf_fill(g, land0, P)
        e = encode(biome, lai, g["BIO1"], g["BIO12"])
        e = fill_under_ice(e, biome)
        e = fill_ocean(e)
        steps_ka.append(-years[i] / 1000.0)
        enc.append(e)
        print(f"  {-years[i] / 1000:5.0f} ka: {int(tg.sum()):5d} shelf cells filled  ({time.time() - t0:.0f}s)", flush=True)
    order = np.argsort(steps_ka)
    steps_ka = np.array(steps_ka)[order]
    enc = np.stack(enc)[order]                     # (S, C, H, W)

    # interpolate to 1 kyr, then smooth in time
    ka = np.arange(0, a.max_ka + 1)
    lo = np.clip(np.searchsorted(steps_ka, ka, side="right") - 1, 0, len(steps_ka) - 2)
    w = ((ka - steps_ka[lo]) / (steps_ka[lo + 1] - steps_ka[lo]))[:, None, None, None]
    fine_ka = np.arange(0, int(steps_ka[-1]) + 1)
    lo2 = np.clip(np.searchsorted(steps_ka, fine_ka, side="right") - 1, 0, len(steps_ka) - 2)
    w2 = ((fine_ka - steps_ka[lo2]) / (steps_ka[lo2 + 1] - steps_ka[lo2]))[:, None, None, None]
    fine = enc[lo2] * (1 - w2) + enc[lo2 + 1] * w2
    if a.smooth_kyr > 0:
        fine = ndimage.gaussian_filter1d(fine, a.smooth_kyr, axis=0, mode="nearest")
    frames = fine[: a.max_ka + 1]
    del fine, enc

    # full globe rows (-90..90, north at the top), south of 60 S is ice
    H0, W = frames.shape[2], frames.shape[3]
    res = 180.0 / 360
    H = 360
    full = np.empty((frames.shape[0], frames.shape[1], H, W), np.float32)
    south = H - H0                                   # rows below -60
    full[:, :, :H0] = frames[:, :, ::-1]             # file is south-up
    full[:, :, H0:] = frames[:, :, ::-1][:, :, -1:]  # placeholder, then ice
    full[:, 0, H0:] = 0.0; full[:, 1, H0:] = 0.0; full[:, 2, H0:] = 1.0; full[:, 3, H0:] = 1.0
    full[:, 4, H0:] = 0.0; full[:, 5, H0:] = -0.5; full[:, 6, H0:] = 0.02
    full[:, 7:10, H0:] = BIOME_RGB[28][:, None, None]
    full[:, 10:13, H0:] = BIOME_RGB[28][:, None, None]
    full[:, 13, H0:] = 0.0
    if a.elev:
        zc = cell_mean_height(a.elev, H, W)
        # Temperature reduced to sea level is smooth in space; smooth it
        # over ~1.5 cells to remove cell-to-cell noise, then return it to
        # the cell height.  The shader moves it on to each point's own
        # GEBCO height, so snow and ice follow the real mountains.
        for k in range(full.shape[0]):
            tsl = full[k, 5] * 40.0 + 0.0065 * zc
            tsl = ndimage.gaussian_filter(tsl, 1.5, mode=("nearest", "wrap"))
            full[k, 5] = (tsl - 0.0065 * zc) / 40.0
        full = np.concatenate([full, np.broadcast_to(zc / 1000.0, (n_ := full.shape[0], 1, H, W))], 1)
        print(f"cell mean land height from {os.path.basename(a.elev)} (max {zc.max():.0f} m)")

    n = full.shape[0]
    cols = int(np.ceil(np.sqrt(n * (H + 2 * PAD) / (W + 2 * PAD))))
    rows = int(np.ceil(n / cols))
    fw, fh = W + 2 * PAD, H + 2 * PAD

    def atlas(chans):
        img = np.zeros((rows * fh, cols * fw, 4), np.float32)
        img[..., 3] = 1.0
        for k in range(n):
            fr = np.stack([full[k, c] for c in chans], -1)
            fr = np.concatenate([fr[:, -PAD:], fr, fr[:, :PAD]], 1)       # wrap longitude
            fr = np.concatenate([fr[:1].repeat(PAD, 0), fr, fr[-1:].repeat(PAD, 0)], 0)  # clamp poles
            r, c = divmod(k, cols)
            img[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw, :len(chans)] = fr
        return img

    import OpenEXR
    for name, chans in (("climate_A.exr", [0, 1, 2, 3]), ("climate_B.exr", [4, 5, 6] + ([14] if a.elev else [])),
                        ("climate_C.exr", [7, 8, 9]), ("climate_D.exr", [10, 11, 12, 13])):
        img = atlas(chans).astype(np.float16)
        hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
        with OpenEXR.File(hdr, {"RGBA": img}) as ex:
            ex.write(os.path.join(a.out_dir, name))
    meta = {"source": "Beyer, Krapp & Manica 2020, LateQuaternary_Environment.nc (doi:10.1038/s41597-020-0552-1)",
            "frames": n, "first_ka": 0, "step_ka": 1, "cols": cols, "rows": rows,
            "frame_w": W, "frame_h": H, "pad": PAD, "lon0": -180.0, "lat_top": 90.0, "res_deg": res,
            "smooth_kyr": a.smooth_kyr, "shelf_fill": "k=7 climate analogues, geo=6",
            "A": ["cover", "tree", "cold", "ice"], "B": ["wet", "t_ann/40", "p_ann/4000", "1"],
            "C": ["biome colour R", "G", "B (linear albedo)", "1"],
            "B_alpha": "cell mean land height km" if a.elev else "none",
            "D": ["vegetation colour x cover R", "G", "B", "bare fraction"],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(a.out_dir, "climate.json"), "w"), indent=2)
    print(f"wrote climate_A.exr ... climate_D.exr ({rows * fh} x {cols * fw}), climate.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
