"""
Present-day lakes layer: today's outline and surface level of large lakes,
drawn by the globe at every age (except under ice).

Rule (one, global):
  * Outlines: Natural Earth 1:10m lakes (public domain), class "Lake" only.
    "Alkaline Lake" (intermittent salt lakes such as Kati Thanda-Lake Eyre)
    and "Reservoir" are left out, so salt pans stay salt pans and dams are
    not projected into the past.  Enclosed seas that Natural Earth keeps in
    its ocean layer (the Caspian) are added: every ocean part except the
    world ocean.
  * Lakes smaller than --min-km2 (default 100 km2) are dropped.
  * Surface level: median GEBCO height at the outline's vertices (GEBCO
    heights are relative to mean sea level, so the Caspian comes out near
    -28 m).
Output: present_lakes.exr (R = level in m inside lakes, -10000 outside;
equirectangular with a 1 px wrapped border) and present_lakes.json.

Usage:
  python build_present_lakes.py SRC.npy OUT_DIR [--res-min 2] [--min-km2 100]
SRC.npy is the GEBCO height grid used for the tiles.  The two Natural Earth
files are downloaded from GitHub on first use (or pass --lakes/--ocean).
Needs numpy, Pillow, OpenEXR.
"""
import argparse
import json
import math
import os
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"


def fetch(path, name):
    if path and os.path.exists(path):
        return path
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.exists(path):
        print("downloading", name, flush=True)
        urllib.request.urlretrieve(NE + name, path)
    return path


def polys(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return list(geom["coordinates"])
    return []


def ring_area_deg2(ring):
    x = np.asarray(ring)[:, 0]
    y = np.asarray(ring)[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--lakes", default=None, help="ne_10m_lakes.geojson")
    ap.add_argument("--ocean", default=None, help="ne_10m_ocean.geojson")
    ap.add_argument("--res-min", type=float, default=2.0, help="output cell size in arc-minutes")
    ap.add_argument("--min-km2", type=float, default=100.0)
    a = ap.parse_args(argv)
    t0 = time.time()

    lakes = json.load(open(fetch(a.lakes, "ne_10m_lakes.geojson"), encoding="utf-8"))
    ocean = json.load(open(fetch(a.ocean, "ne_10m_ocean.geojson"), encoding="utf-8"))
    items = []
    for f in lakes["features"]:
        if f["properties"].get("featurecla") != "Lake":
            continue
        for p in polys(f["geometry"]):
            items.append((f["properties"].get("name") or "", p))
    oparts = [p for f in ocean["features"] for p in polys(f["geometry"])]
    oparts.sort(key=lambda p: -ring_area_deg2(p[0]))
    for p in oparts[1:]:
        items.append(("enclosed sea", p))

    src = np.load(a.src, mmap_mode="r")
    SH, SW = src.shape
    W = int(round(360 * 60 / a.res_min))
    H = W // 2
    cell_km2 = lambda lat: (111.32 * a.res_min / 60) ** 2 * math.cos(math.radians(lat))

    def to_px(ring):
        r = np.asarray(ring, float)
        return list(zip((r[:, 0] + 180.0) / 360.0 * W, (90.0 - r[:, 1]) / 180.0 * H))

    level = np.full((H, W), -1.0e4, np.float32)
    kept = []
    for name, p in items:
        ext = np.asarray(p[0], float)
        lat_c = ext[:, 1].mean()
        km2 = ring_area_deg2(p[0]) * 111.32 ** 2 * math.cos(math.radians(lat_c))
        km2 -= sum(ring_area_deg2(h) for h in p[1:]) * 111.32 ** 2 * math.cos(math.radians(lat_c))
        if km2 < a.min_km2:
            continue
        si = np.clip(((90.0 - ext[:, 1]) / 180.0 * SH).astype(int), 0, SH - 1)
        sj = np.clip(((ext[:, 0] + 180.0) / 360.0 * SW).astype(int), 0, SW - 1)
        lev = float(np.median(np.asarray(src[si, sj], np.float32)))
        x0, x1 = int(ext[:, 0].min() // 1) - 1, int(ext[:, 0].max() // 1) + 2
        y0, y1 = int(ext[:, 1].min() // 1) - 1, int(ext[:, 1].max() // 1) + 2
        c0, c1 = max(int((x0 + 180) / 360 * W), 0), min(int((x1 + 180) / 360 * W), W)
        r0, r1 = max(int((90 - y1) / 180 * H), 0), min(int((90 - y0) / 180 * H), H)
        m = Image.new("L", (c1 - c0, r1 - r0), 0)
        d = ImageDraw.Draw(m)
        sh = lambda ring: [(x - c0, y - r0) for x, y in to_px(ring)]
        d.polygon(sh(p[0]), fill=1)
        for hole in p[1:]:
            d.polygon(sh(hole), fill=0)
        mk = np.asarray(m, bool)
        sub = level[r0:r1, c0:c1]
        sub[mk] = np.maximum(sub[mk], lev)
        kept.append((name, round(km2), round(lev, 1)))
    kept.sort(key=lambda k: -k[1])
    for k in kept[:12]:
        print(f"  {k[0][:28]:28s} {k[1]:>8d} km2  level {k[2]:7.1f} m")
    print(f"  {len(kept)} lakes kept (>= {a.min_km2:g} km2)")

    pad = np.concatenate([level[:, -1:], level, level[:, :1]], 1)
    pad = np.concatenate([pad[:1], pad, pad[-1:]], 0)
    rgb = np.repeat(pad[..., None], 3, -1).astype(np.float32)
    os.makedirs(a.out_dir, exist_ok=True)
    import OpenEXR
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(hdr, {"RGB": np.ascontiguousarray(rgb)}) as f:
        f.write(os.path.join(a.out_dir, "present_lakes.exr"))
    meta = {"source": "Natural Earth 1:10m lakes + enclosed seas from the ocean layer (public domain); "
                      "level = median GEBCO height on the outline",
            "rule": f"class Lake only (no alkaline/intermittent lakes, no reservoirs), >= {a.min_km2:g} km2",
            "lakes": len(kept), "width": W, "height": H, "pad": 1, "lon0": -180.0, "lat_top": 90.0,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.out_dir, "present_lakes.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote present_lakes.exr ({W + 2} x {H + 2}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
