"""
Check that the Blender shader samples the cube tiles exactly as the NumPy
reference (pipeline/check_seams.py) does.

Builds the scene with vertical exaggeration 0 (so the globe is an exact
sphere), renders the pl_elevation_m AOV with one un-jittered sample per
pixel through a camera looking at a chosen point (by default a cube corner),
casts the same pixel rays at the sphere in NumPy, looks the elevations up in
the tiles, and reports the difference.

    python test_shader_vs_numpy.py TILES_DIR LEVEL [--look LAT LON] [--alt-km 800]
(run with a Python that has the `bpy` module, or inside Blender.)
"""
import argparse
import math
import os
import sys
import tempfile

import numpy as np

OFFSET = 20000.0
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
sys.path.insert(0, os.path.join(HERE, "..", "blender"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles")
    ap.add_argument("level")
    ap.add_argument("--look", type=float, nargs=2, default=(-35.2644, 135.0))
    ap.add_argument("--alt-km", type=float, default=800.0)
    ap.add_argument("--res", type=int, default=200)
    ap.add_argument("--band", type=float, default=8.0)
    a = ap.parse_args()

    import bpy
    import build_globe_scene as bgs
    from check_seams import CubeTiles

    out = os.path.join(tempfile.mkdtemp(), "aov.exr")
    bgs.main(["--tiles", a.tiles, "--level", a.level, "--fresh", "--ve", "0", "--samples", "1",
              "--res", str(a.res), str(a.res), "--look", str(a.look[0]), str(a.look[1]),
              "--alt-km", str(a.alt_km), "--subdiv", "16",
              "--no-atmosphere", "--no-clouds", "--no-lens-effects"])
    sc = bpy.context.scene
    sc["pl_seam_band_texels"] = a.band
    sc["pl_sea_level_m"] = -20000.0          # everything is "land": no clamping to sea level
    sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 0.01
    sc.cycles.seed = 0
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = out
    # turn the globe's adaptive subdivision off: VE=0 so it is a sphere anyway,
    # but the flat facets would still differ from the analytic sphere
    globe = bpy.data.objects["PL_Globe"]
    globe.modifiers["PL_Adaptive"].use_adaptive_subdivision = True
    # write elevation (+ OFFSET, so it stays positive) straight into the
    # Combined pass through an emission shader, saved as float32 EXR
    mat = bpy.data.materials["PL_Globe"]
    nt = mat.node_tree
    elev = [n for n in nt.nodes if n.type == "GROUP" and n.node_tree.name == "PL Elevation"][0]
    add = nt.nodes.new("ShaderNodeMath"); add.operation = "ADD"; add.inputs[1].default_value = OFFSET
    nt.links.new(elev.outputs["Value"], add.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(add.outputs[0], em.inputs["Color"])
    out_node = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    nt.links.new(em.outputs[0], out_node.inputs["Surface"])
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.cycles.max_bounces = 0
    sc.render.film_transparent = True
    bpy.ops.render.render(write_still=True)

    import OpenEXR
    with OpenEXR.File(out) as f:
        ch = f.channels()
        key = [k for k in ch if k in ("RGBA", "RGB", "R")][0]
        aov = np.asarray(ch[key].pixels, dtype=np.float64)
        if aov.ndim == 3:
            aov = aov[..., 0]
        aov = aov - OFFSET

    # same rays in numpy
    cam = sc.camera
    M = np.array(cam.matrix_world)
    res = a.res
    sensor = cam.data.sensor_width
    f_mm = cam.data.lens
    px = (np.arange(res) + 0.5) / res - 0.5
    X, Y = np.meshgrid(px, -px)
    d_cam = np.stack([X * sensor / f_mm, Y * sensor / f_mm, -np.ones_like(X)], -1)
    d = d_cam @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = M[:3, 3]
    R = bgs.R_BU
    bq = d @ o
    cq = o @ o - R * R
    disc = bq * bq - cq
    hit = disc > 0
    t = -bq - np.sqrt(np.where(hit, disc, 0))
    p = o + t[..., None] * d
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    ct = CubeTiles(a.tiles, f"elev_{a.level}")
    ref = np.full(hit.shape, np.nan)
    ref[hit] = ct.lookup(p[hit], a.band)
    # the facets of the base mesh are displaced back onto the sphere, but a
    # ray hits the displaced micro-polygon, not the exact sphere: compare
    # with that in mind (differences scale with the local gradient)
    inner = hit.copy()
    inner[:2] = inner[-2:] = False
    inner[:, :2] = inner[:, -2:] = False
    diff = aov - ref
    dd = np.abs(diff[inner])
    grad = np.abs(np.diff(ref, axis=1))[inner[:, 1:]]
    print(f"pixels compared: {inner.sum()}")
    print(f"|shader - numpy|: median {np.median(dd):.3f} m, p99 {np.percentile(dd, 99):.3f} m, max {dd.max():.3f} m")
    print(f"for scale, neighbouring-pixel change: median {np.nanmedian(grad):.3f} m")
    np.save(out.replace(".exr", "_diff.npy"), diff)
    print("diff saved:", out.replace(".exr", "_diff.npy"))


if __name__ == "__main__":
    main()
