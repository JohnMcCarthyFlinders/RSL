"""
Build the seamless palaeo-landscape globe in Blender 5.2 LTS.

Run headless (Windows example, one line):
  "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background
      --python globe/blender/build_globe_scene.py --
      --tiles D:/globe/tiles --level L1 --proxy L2
      --curve D:/globe/curves/rsl_composite_0-100ka.csv
      --out D:/globe/globe.blend

or from Blender's Scripting tab with the same arguments in ARGS below.

What it makes
  * PL_Globe: a watertight cube-sphere mesh (radius 6.371 BU, 1 BU = 1000 km)
    with adaptive subdivision.  Displacement sets each point's absolute
    radius, so the base mesh's flat facets never show.
  * PL_Globe material.  Every texture lookup is computed from the 3-D
    direction of the shading point, not from mesh UVs, through the
    equi-angular cube map (see globe/pipeline/eac.py).  Neighbouring cube faces
    are cross-faded over a few texels, so there is no seam at cube edges,
    corners, the poles or the antimeridian, and no UV seam for displacement
    to crack along.
  * Scene custom properties (animatable, read by the shader through
    Attribute nodes of type View Layer):
        pl_time_ka                 time before present, ka
        pl_sea_level_m             sea level relative to present, m
        pl_vertical_exaggeration   x, displacement only
        pl_seam_band_texels        cross-fade width at cube edges
        pl_water_attenuation       1/m, colour of water by depth
        pl_snowline_equator_m      m, placeholder snow rule
        pl_coast_band_m            m above sea level shaded as coast
  * pl_time_ka and pl_sea_level_m keyframed (linear) from a sea-level CSV
    (age_ka, sea_level_m), one frame per --frames-per-kyr.
  * Camera and sun aimed by latitude/longitude.

All geographic preparation happens outside Blender (globe/pipeline).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import bpy
import bmesh

R_EARTH_M = 6_371_008.8
R_BU = 6.371            # 1 Blender unit = 1000 km
SEAM_DEFAULT = 8.0

# ----------------------------------------------------------------------------
# small node-graph builder
# ----------------------------------------------------------------------------


class NB:
    """Terse helper to build shader node graphs from math expressions."""

    def __init__(self, tree):
        self.t = tree
        self.col = 0
        self.row = 0

    def node(self, kind, label=None, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        if label:
            n.label = label
        n.location = (self.col * 190, -self.row * 160)
        self.row += 1
        if self.row > 14:
            self.row = 0
            self.col += 1
        return n

    def feed(self, sock, val):
        if hasattr(val, "is_output") or isinstance(val, bpy.types.NodeSocket):
            self.t.links.new(val, sock)
        elif isinstance(val, (tuple, list)):
            if len(val) == 3 and len(sock.default_value) == 4:
                val = (*val, 1.0)
            sock.default_value = val
        else:
            sock.default_value = val

    def math(self, op, a, b=None, c=None, clamp=False, label=None):
        n = self.node("ShaderNodeMath", label=label, operation=op, use_clamp=clamp)
        self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if c is not None:
            self.feed(n.inputs[2], c)
        return n.outputs[0]

    # shorthands
    def add(self, a, b): return self.math("ADD", a, b)
    def sub(self, a, b): return self.math("SUBTRACT", a, b)
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def div(self, a, b): return self.math("DIVIDE", a, b)
    def abs(self, a): return self.math("ABSOLUTE", a)
    def mx(self, a, b): return self.math("MAXIMUM", a, b)
    def mn(self, a, b): return self.math("MINIMUM", a, b)
    def floor(self, a): return self.math("FLOOR", a)
    def clamp(self, a, lo, hi): return self.mn(self.mx(a, lo), hi)
    def mad(self, a, b, c): return self.math("MULTIPLY_ADD", a, b, c)

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if scale is not None:
            self.feed(n.inputs["Scale"], scale)
        return n.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else n.outputs["Vector"]

    def sep(self, v):
        n = self.node("ShaderNodeSeparateXYZ")
        self.feed(n.inputs[0], v)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for s, v in zip(n.inputs, (x, y, z)):
            self.feed(s, v)
        return n.outputs[0]

    def maprange(self, v, a0, a1, b0, b1, clamp=True, smooth=False):
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR",
                      clamp=clamp)
        for s, val in zip(n.inputs[:5], (v, a0, a1, b0, b1)):
            self.feed(s, val)
        return n.outputs[0]

    def mixc(self, fac, a, b):
        n = self.node("ShaderNodeMix", data_type="RGBA")
        self.feed(n.inputs["Factor"], fac)
        self.feed(n.inputs[6], a)
        self.feed(n.inputs[7], b)
        return n.outputs[2]

    def attr(self, name):
        n = self.node("ShaderNodeAttribute", label=name, attribute_type="VIEW_LAYER", attribute_name=name)
        return n.outputs["Fac"]


def new_group(name, inputs, outputs):
    """inputs/outputs: list of (name, socket_type, default)."""
    if name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[name])
    g = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for nm, typ, dflt in inputs:
        s = g.interface.new_socket(nm, in_out="INPUT", socket_type=typ)
        if dflt is not None:
            s.default_value = dflt
    for nm, typ, _ in outputs:
        g.interface.new_socket(nm, in_out="OUTPUT", socket_type=typ)
    gi = g.nodes.new("NodeGroupInput")
    go = g.nodes.new("NodeGroupOutput")
    gi.location = (-400, 0)
    go.location = (3000, 0)
    return g, gi, go


# ----------------------------------------------------------------------------
# node groups
# ----------------------------------------------------------------------------


def build_eac_group():
    """
    PL EAC Coords: unit direction -> three UDIM UVs and seam weights.
    Mirrors eac.py: ab_to_udim_uv() and blend_weights().
    """
    g, gi, go = new_group(
        "PL EAC Coords",
        [("Direction", "NodeSocketVector", None),
         ("N", "NodeSocketFloat", 5400.0),
         ("k", "NodeSocketFloat", 1.0),
         ("Gutter", "NodeSocketFloat", 16.0),
         ("Band", "NodeSocketFloat", SEAM_DEFAULT)],
        [(f"{nm}{c}", typ, None) for c in range(3) for nm, typ in
         (("UV", "NodeSocketVector"), ("W", "NodeSocketFloat"))])
    b = NB(g)
    P = b.vmath("NORMALIZE", gi.outputs["Direction"])
    x, y, z = b.sep(P)
    N, k, gut, band = (gi.outputs[s] for s in ("N", "k", "Gutter", "Band"))
    T = b.div(N, k)
    n_img = b.mad(gut, 2.0, T)
    comps = (x, y, z)
    absv = [b.abs(c) for c in comps]
    m = b.mx(b.mx(absv[0], absv[1]), absv[2])
    beta = b.mx(b.div(b.mul(band, math.pi), N), 1e-6)
    four_pi = 4.0 / math.pi
    ws = []
    for c in range(3):
        neg = b.math("LESS_THAN", comps[c], 0.0)
        sgn = b.mad(neg, -2.0, 1.0)
        d = absv[c]
        if c == 0:
            gx = b.div(b.mul(sgn, y), d)
            gy = b.div(z, d)
        elif c == 1:
            gx = b.div(b.mul(b.mul(sgn, -1.0), x), d)
            gy = b.div(z, d)
        else:
            gx = b.div(y, d)
            gy = b.div(b.mul(b.mul(sgn, -1.0), x), d)
        a_ = b.mul(b.math("ARCTANGENT", gx), four_pi)
        b_ = b.mul(b.math("ARCTANGENT", gy), four_pi)
        s = b.mul(b.mul(b.add(a_, 1.0), 0.5), N)
        q = b.mul(b.mul(b.add(b_, 1.0), 0.5), N)
        kmax = b.sub(k, 1.0)
        i = b.clamp(b.floor(b.div(s, T)), 0.0, kmax)
        j = b.clamp(b.floor(b.div(q, T)), 0.0, kmax)
        u = b.add(i, b.div(b.add(b.sub(s, b.mul(i, T)), gut), n_img))
        face = b.add(neg, 2.0 * c)
        v = b.add(b.mad(face, k, j), b.div(b.add(b.sub(q, b.mul(j, T)), gut), n_img))
        b.t.links.new(b.comb(u, v, 0.0), go.inputs[f"UV{c}"])
        w = b.math("DIVIDE", b.sub(b.div(d, m), b.sub(1.0, beta)), beta, clamp=True)
        ws.append(w)
    wsum = b.add(b.add(ws[0], ws[1]), ws[2])
    for c in range(3):
        b.t.links.new(b.div(ws[c], wsum), go.inputs[f"W{c}"])
    return g


def build_palaeo_group():
    """
    PL Palaeo Surface: present-datum elevation z, GIA anomaly A and sea level S
    -> height above contemporary sea h, water depth, land mask and the
    object-space displacement vector that puts the point at its exact radius.
    """
    g, gi, go = new_group(
        "PL Palaeo Surface",
        [("Elevation m", "NodeSocketFloat", 0.0),
         ("GIA anomaly m", "NodeSocketFloat", 0.0),
         ("Sea level m", "NodeSocketFloat", 0.0),
         ("Vertical exaggeration", "NodeSocketFloat", 20.0),
         ("Position", "NodeSocketVector", None),
         ("Planet radius m", "NodeSocketFloat", R_EARTH_M),
         ("Planet radius BU", "NodeSocketFloat", R_BU),
         ("Flat sea", "NodeSocketFloat", 0.0),
         ("Flood level m", "NodeSocketFloat", -1.0e4),
         ("Lake level m", "NodeSocketFloat", -1.0e5)],
        [("Height above sea m", "NodeSocketFloat", None),
         ("Water depth m", "NodeSocketFloat", None),
         ("Land", "NodeSocketFloat", None),
         ("Latitude deg", "NodeSocketFloat", None),
         ("Displacement", "NodeSocketVector", None)])
    b = NB(g)
    zc = b.add(gi.outputs["Elevation m"], gi.outputs["GIA anomaly m"])   # palaeo elevation, present datum
    S = gi.outputs["Sea level m"]
    h = b.sub(zc, S)
    b.t.links.new(h, go.inputs["Height above sea m"])
    # Wet only where below the sea AND joined to the open ocean at this sea
    # level (flood level F from build_flood_level.py; GIA shifts the local
    # sea level, so compare S - A with F).  Closed basins below sea level
    # (Lake Eyre, the Dead Sea) therefore stay dry.
    below = b.math("LESS_THAN", h, 0.0)
    joined = b.math("GREATER_THAN", b.sub(S, gi.outputs["GIA anomaly m"]), gi.outputs["Flood level m"])
    wet = b.mul(below, joined)
    b.t.links.new(b.mul(wet, b.mx(b.mul(h, -1.0), 0.0)), go.inputs["Water depth m"])
    b.t.links.new(b.sub(1.0, wet), go.inputs["Land"])
    P = gi.outputs["Position"]
    dirn = b.vmath("NORMALIZE", P)
    _, _, dz = b.sep(dirn)
    b.t.links.new(b.math("DEGREES", b.math("ARCSINE", dz)), go.inputs["Latitude deg"])
    # The solid surface is the real land and seafloor relief.  With "Flat sea"
    # = 1 it is instead clamped to the sea surface (the old colour-only look).
    top_m = b.mad(b.mul(gi.outputs["Flat sea"], wet), b.sub(b.mx(zc, S), zc), zc)
    # lakes (modelled and present-day) have a flat surface at their level
    top_m = b.mx(top_m, gi.outputs["Lake level m"])
    r_target = b.mul(gi.outputs["Planet radius BU"],
                     b.add(1.0, b.div(b.mul(top_m, gi.outputs["Vertical exaggeration"]),
                                      gi.outputs["Planet radius m"])))
    target = b.vmath("SCALE", dirn, scale=r_target)
    b.t.links.new(b.vmath("SUBTRACT", target, P), go.inputs["Displacement"])
    return g


def build_lookup_group(name, image, meta):
    """
    One raster layer sampled seamlessly: PL EAC Coords + 3 UDIM image lookups
    + weighted sum.  Output is in the layer's physical unit (scale/offset
    from the tile JSON applied).
    """
    g, gi, go = new_group(name, [("Direction", "NodeSocketVector", None),
                                 ("Band", "NodeSocketFloat", SEAM_DEFAULT)],
                          [("Value", "NodeSocketFloat", None)])
    b = NB(g)
    eacn = b.node("ShaderNodeGroup", label="EAC coords")
    eacn.node_tree = bpy.data.node_groups["PL EAC Coords"]
    b.feed(eacn.inputs["Direction"], gi.outputs["Direction"])
    b.feed(eacn.inputs["Band"], gi.outputs["Band"])
    eacn.inputs["N"].default_value = float(meta["N"])
    eacn.inputs["k"].default_value = float(meta["k"])
    eacn.inputs["Gutter"].default_value = float(meta["gutter"])
    acc = None
    for c in range(3):
        tex = b.node("ShaderNodeTexImage", label=f"{name} face-set {c}",
                     interpolation="Linear", extension="EXTEND")
        tex.image = image
        b.feed(tex.inputs["Vector"], eacn.outputs[f"UV{c}"])
        sepc = b.node("ShaderNodeSeparateColor")
        b.feed(sepc.inputs[0], tex.outputs["Color"])
        term = b.mul(sepc.outputs[0], eacn.outputs[f"W{c}"])
        acc = term if acc is None else b.add(acc, term)
    scale, offset = meta.get("scale", 1.0), meta.get("offset", 0.0)
    if scale != 1.0 or offset != 0.0:  # tiles store value*scale+offset
        acc = b.div(b.sub(acc, offset), scale)
    b.t.links.new(acc, go.inputs["Value"])
    g["pl_layer_stem"] = f"{meta['layer']}_{meta['level']}"
    return g


def build_surface_shading_group():
    """
    PL Surface Colour (placeholder, stage 1): ocean by depth (Beer-Lambert-like),
    coast band, hypsometric land, latitude snowline.  Every threshold is in
    real units.  Stage 2 replaces the land part with climate- and
    slope-driven land cover.
    """
    g, gi, go = new_group(
        "PL Surface Colour",
        [("Height above sea m", "NodeSocketFloat", 0.0),
         ("Water depth m", "NodeSocketFloat", 0.0),
         ("Latitude deg", "NodeSocketFloat", 0.0),
         ("Water attenuation per m", "NodeSocketFloat", 0.012),
         ("Coast band m", "NodeSocketFloat", 4.0),
         ("Snowline at equator m", "NodeSocketFloat", 4800.0),
         ("Flat sea", "NodeSocketFloat", 0.0),
         ("Land", "NodeSocketFloat", 1.0)],
        [("Color", "NodeSocketColor", None), ("Roughness", "NodeSocketFloat", None),
         ("Land", "NodeSocketFloat", None)])
    b = NB(g)
    h = gi.outputs["Height above sea m"]
    depth = gi.outputs["Water depth m"]
    lat = gi.outputs["Latitude deg"]
    # ocean: shallow shelf colour fades to deep blue with exp(-k * depth)
    trans = b.math("EXPONENT", b.mul(b.mul(depth, gi.outputs["Water attenuation per m"]), -1.0))
    water = b.mixc(trans, (0.005, 0.018, 0.06), (0.03, 0.32, 0.36))
    # seabed seen through the water shell: shelf sands grading to deep-sea mud
    seabed = b.mixc(b.maprange(depth, 0.0, 150.0, 0.0, 1.0, smooth=True),
                    (0.58, 0.53, 0.40), (0.36, 0.34, 0.29))
    seabed = b.mixc(b.maprange(depth, 500.0, 4000.0, 0.0, 1.0, smooth=True), seabed, (0.20, 0.20, 0.19))
    water = b.mixc(gi.outputs["Flat sea"], seabed, water)
    # land: hypsometric in metres above the contemporary sea
    low = (0.13, 0.20, 0.07)
    mid = (0.30, 0.27, 0.13)
    high = (0.36, 0.33, 0.30)
    land = b.mixc(b.maprange(h, 150.0, 1200.0, 0.0, 1.0, smooth=True), low, mid)
    land = b.mixc(b.maprange(h, 1500.0, 3500.0, 0.0, 1.0, smooth=True), land, high)
    # beach band just above the sea; ground below sea level that the sea
    # can't reach (closed basins) is NOT beach, so it gets no band
    coast = b.mul(b.maprange(h, 0.0, gi.outputs["Coast band m"], 1.0, 0.0),
                  b.math("GREATER_THAN", h, -0.01))
    land = b.mixc(b.mul(coast, 0.8), land, (0.55, 0.50, 0.38))
    # snowline falls with latitude (placeholder until climate fields are wired in)
    alat = b.div(b.abs(lat), 90.0)
    snow_h = b.mul(gi.outputs["Snowline at equator m"],
                   b.sub(1.0, b.math("POWER", alat, 1.6)))
    snow = b.maprange(b.sub(h, snow_h), -150.0, 150.0, 0.0, 1.0, smooth=True)
    land = b.mixc(snow, land, ICE_RGB)
    is_land = gi.outputs["Land"]
    col = b.mixc(is_land, water, land)
    rough = b.add(0.3, b.mul(b.mx(is_land, b.sub(1.0, gi.outputs["Flat sea"])), 0.6))
    b.t.links.new(col, go.inputs["Color"])
    b.t.links.new(rough, go.inputs["Roughness"])
    b.t.links.new(is_land, go.inputs["Land"])
    return g


def build_water_group():
    """
    PL Water: the sea surface shell.  Light reaching the seafloor and coming
    back up is attenuated per colour channel by exp(-2 k d), with d the TRUE
    water depth in metres (from GEBCO, GIA and sea level, not the exaggerated
    geometry), so shelf colours stay physical at any vertical exaggeration.
    What is not transmitted is replaced by the colour of the water body.
    Opacity 0 = as clear as the absorption allows, 1 = opaque ocean.
    """
    g, gi, go = new_group(
        "PL Water",
        [("Water depth m", "NodeSocketFloat", 0.0),
         ("Absorption red per m", "NodeSocketFloat", 0.30),
         ("Absorption green per m", "NodeSocketFloat", 0.05),
         ("Absorption blue per m", "NodeSocketFloat", 0.02),
         ("Opacity", "NodeSocketFloat", 0.0),
         ("Deep water colour", "NodeSocketColor", (0.004, 0.006, 0.045, 1.0)),   # navy, as in satellite true colour
         ("Surface roughness", "NodeSocketFloat", 0.06),
         ("Sun reflection strength", "NodeSocketFloat", 1.0)],
        [("Shader", "NodeSocketShader", None), ("Transmittance", "NodeSocketFloat", None)])
    b = NB(g)
    d2 = b.mul(gi.outputs["Water depth m"], -2.0)
    keep = b.sub(1.0, gi.outputs["Opacity"])
    T = [b.mul(b.math("EXPONENT", b.mul(d2, gi.outputs[f"Absorption {c} per m"])), keep)
         for c in ("red", "green", "blue")]
    Tcol = b.node("ShaderNodeCombineColor")
    for sock, v in zip(Tcol.inputs, T):
        b.feed(sock, v)
    Tavg = b.div(b.add(b.add(T[0], T[1]), T[2]), 3.0)
    transp = b.node("ShaderNodeBsdfTransparent")
    b.feed(transp.inputs["Color"], Tcol.outputs[0])
    body = b.node("ShaderNodeBsdfDiffuse")
    inv = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    inv.inputs["Factor"].default_value = 1.0
    # shallow coastal water scatters turquoise (suspended sediment, bright
    # floor), fading to the deep colour over a few tens of metres
    shallow = b.math("EXPONENT", b.div(gi.outputs["Water depth m"], -25.0))
    b.feed(inv.inputs[6], b.mixc(b.mul(shallow, 0.8), gi.outputs["Deep water colour"], (0.02, 0.14, 0.13)))
    one_minus = b.node("ShaderNodeCombineColor")
    for sock, v in zip(one_minus.inputs, T):
        b.feed(sock, b.sub(1.0, v))
    b.feed(inv.inputs[7], one_minus.outputs[0])
    b.feed(body.inputs["Color"], inv.outputs[2])
    under = b.node("ShaderNodeAddShader")
    b.feed(under.inputs[0], transp.outputs[0])
    b.feed(under.inputs[1], body.outputs[0])
    gloss = b.node("ShaderNodeBsdfGlossy")
    b.feed(gloss.inputs["Roughness"], gi.outputs["Surface roughness"])
    fres = b.node("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.333
    mix = b.node("ShaderNodeMixShader")
    b.feed(mix.inputs[0], b.mul(fres.outputs[0], gi.outputs["Sun reflection strength"]))
    b.feed(mix.inputs[1], under.outputs[0])
    b.feed(mix.inputs[2], gloss.outputs[0])
    b.t.links.new(mix.outputs[0], go.inputs["Shader"])
    b.t.links.new(Tavg, go.inputs["Transmittance"])
    return g


def build_ocean_material():
    build_water_group()
    mat = bpy.data.materials.get("PL_Ocean") or bpy.data.materials.new("PL_Ocean")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    b = NB(t)
    P = b.node("ShaderNodeTexCoord").outputs["Object"]
    elev = b.node("ShaderNodeGroup", label="Elevation (GEBCO, m)")
    elev.node_tree = bpy.data.node_groups["PL Elevation"]
    b.feed(elev.inputs["Direction"], P)
    b.feed(elev.inputs["Band"], b.attr("pl_seam_band_texels"))
    S = b.attr("pl_sea_level_m")
    zc = b.add(elev.outputs["Value"], b.attr("pl_gia_uniform_m"))  # noqa
    gia = b.attr("pl_gia_uniform_m")
    joined = b.math("GREATER_THAN", b.sub(S, gia), flood_level_socket(b, P, b.attr("pl_seam_band_texels")))
    wet = b.mul(b.math("LESS_THAN", zc, S), joined)
    depth = b.mul(wet, b.mx(b.sub(S, zc), 0.0))
    water = b.node("ShaderNodeGroup", label="Water")
    water.node_tree = bpy.data.node_groups["PL Water"]
    b.feed(water.inputs["Water depth m"], depth)
    for c in ("red", "green", "blue"):
        b.feed(water.inputs[f"Absorption {c} per m"], b.attr(f"pl_water_k_{c}"))
    b.feed(water.inputs["Opacity"], b.attr("pl_water_opacity"))
    # displacement: the shell sits exactly at the sea level of the time
    pal = b.node("ShaderNodeGroup", label="Sea surface radius")
    pal.node_tree = bpy.data.node_groups["PL Palaeo Surface"]
    pal.inputs["Elevation m"].default_value = -1.0e5
    pal.inputs["Flat sea"].default_value = 1.0
    b.feed(pal.inputs["Sea level m"], S)
    b.feed(pal.inputs["Vertical exaggeration"], b.attr("pl_vertical_exaggeration"))
    b.feed(pal.inputs["Position"], P)
    out = b.node("ShaderNodeOutputMaterial")
    b.feed(water.inputs["Surface roughness"], b.attr("pl_water_roughness"))
    b.feed(water.inputs["Sun reflection strength"], b.attr("pl_water_reflection"))
    # where the shell passes over dry ground (closed basins, land) it must
    # vanish completely: no tint, no reflection, no shadow
    clear = b.node("ShaderNodeBsdfTransparent")
    mixw = b.node("ShaderNodeMixShader")
    b.feed(mixw.inputs[0], wet)
    b.feed(mixw.inputs[1], clear.outputs[0])
    b.feed(mixw.inputs[2], water.outputs["Shader"])
    b.feed(out.inputs["Surface"], mixw.outputs[0])
    vd = b.node("ShaderNodeVectorDisplacement", space="OBJECT")
    b.feed(vd.inputs["Vector"], pal.outputs["Displacement"])
    vd.inputs["Midlevel"].default_value = 0.0
    vd.inputs["Scale"].default_value = 1.0      # Blender's default is 0.01
    b.feed(out.inputs["Displacement"], vd.outputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"
    return mat


# ----------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------


def load_udim(tiles_dir, stem):
    meta = json.load(open(os.path.join(tiles_dir, stem + ".json")))
    first = None
    k = meta["k"]
    numbers = []
    for f in range(6):
        for j in range(k):
            for i in range(k):
                numbers.append(1001 + i + 10 * (f * k + j))
    path = os.path.join(tiles_dir, f"{stem}.{numbers[0]}.exr")
    missing = [u for u in numbers if not os.path.exists(os.path.join(tiles_dir, f"{stem}.{u}.exr"))]
    if missing:
        raise SystemExit(f"{stem}: missing tiles {missing}")
    name = f"PL_{stem}"
    udim_path = os.path.join(tiles_dir, f"{stem}.<UDIM>.exr")
    if name in bpy.data.images:
        old = bpy.data.images[name]
        same = (os.path.normcase(os.path.abspath(bpy.path.abspath(old.filepath)))
                == os.path.normcase(os.path.abspath(udim_path)))
        if same and old.source == "TILED":
            # already loaded in this build (e.g. --proxy L2 after the smooth
            # L2 layer): removing it would leave the first user's nodes empty
            return old, meta
        bpy.data.images.remove(old)
    img = bpy.data.images.load(path, check_existing=False)
    img.name = name
    img.source = "TILED"
    # UDIM path with the <UDIM> token so Blender finds every tile
    img.filepath = os.path.join(tiles_dir, f"{stem}.<UDIM>.exr")
    for u in numbers:
        if not img.tiles.get(u):
            img.tiles.new(tile_number=u)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "NONE"
    img.reload()
    return img, meta


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------


def make_cube_sphere(name, subdiv, radius):
    """Watertight cube-sphere with vertices on an equi-angular grid."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    frames = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
              ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
              ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    cache = {}

    def vert(p):
        key = tuple(round(c, 9) for c in p)
        v = cache.get(key)
        if v is None:
            v = bm.verts.new(p)
            cache[key] = v
        return v

    for c, r, t in frames:
        grid = []
        for jj in range(subdiv + 1):
            row = []
            for ii in range(subdiv + 1):
                a = -1 + 2 * ii / subdiv
                bb = -1 + 2 * jj / subdiv
                gx, gy = math.tan(a * math.pi / 4), math.tan(bb * math.pi / 4)
                p = [c[d] + gx * r[d] + gy * t[d] for d in range(3)]
                L = math.sqrt(sum(q * q for q in p))
                row.append(vert(tuple(radius * q / L for q in p)))
            grid.append(row)
        for jj in range(subdiv):
            for ii in range(subdiv):
                quad = [grid[jj][ii], grid[jj][ii + 1], grid[jj + 1][ii + 1], grid[jj + 1][ii]]
                try:
                    bm.faces.new(quad)
                except ValueError:
                    pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ----------------------------------------------------------------------------
# material
# ----------------------------------------------------------------------------


def flood_level_socket(b, P, band):
    """Flood level (m) at P from the flood layer, or 'always joined' without one."""
    g = bpy.data.node_groups.get("PL Flood Level")
    if g is None:
        return -1.0e4
    n = b.node("ShaderNodeGroup", label="Flood level (m)")
    n.node_tree = g
    b.feed(n.inputs["Direction"], P)
    b.feed(n.inputs["Band"], band)
    return n.outputs["Value"]


def build_modelled_water_group():
    """
    PL Modelled Water: ONE shared look for every water body that is modelled
    rather than mapped (possible lakes now, palaeorivers later).

    Style 0, realistic (default): shallow turbid inland water as seen from
    orbit (cf. Lake Chad, western Balkhash, Kati Thanda in flood): olive,
    murkier than the sea, one even colour with no depth shading, so no water
    level is implied.  Only the outer edge fades in, over the first
    pl_modelled_water_edge_m metres below the rim, to give a soft shoreline.
    Style 1, map: one flat tint with a hard edge, for explanatory maps.

    Outputs the colour and Cover (0..1), which the material uses to make the
    surface smooth and flat-looking where there is water.
    """
    g, gi, go = new_group(
        "PL Modelled Water",
        [("Ground colour", "NodeSocketColor", (0.5, 0.5, 0.5, 1.0)),
         ("Amount", "NodeSocketFloat", 0.0),
         ("Depth below rim m", "NodeSocketFloat", 100.0),
         ("Position", "NodeSocketVector", (0, 0, 0))],
        [("Color", "NodeSocketColor", None), ("Cover", "NodeSocketFloat", None)])
    b = NB(g)
    style = b.attr("pl_modelled_water_style")

    def rgb(prefix):
        c = b.node("ShaderNodeCombineColor")
        for sock, ch in zip(c.inputs, ("red", "green", "blue")):
            b.feed(sock, b.attr(f"{prefix}_{ch}"))
        return c.outputs[0]

    edge = b.div(gi.outputs["Depth below rim m"], b.mx(b.attr("pl_modelled_water_edge_m"), 0.01))
    edge = b.mn(b.mx(edge, 0.0), 1.0)
    soft = b.mul(edge, edge)
    soft = b.mul(soft, b.sub(3.0, b.mul(edge, 2.0)))        # smoothstep
    real_cover = b.mul(b.mul(gi.outputs["Amount"], soft), b.attr("pl_modelled_water_opacity"))
    map_cover = gi.outputs["Amount"]
    cover = b.add(b.mul(real_cover, b.sub(1.0, style)), b.mul(map_cover, style))
    # realistic style: paler over shallows, darker over deep water (depth
    # below the flat surface, like light lost in turbid water), with soft
    # natural variation (plumes, wind slicks) at ~10-50 km
    deep = b.sub(1.0, b.math("EXPONENT", b.div(b.mul(b.mx(gi.outputs["Depth below rim m"], 0.0), -1.0),
                                                b.mx(b.attr("pl_modelled_water_depth_m"), 0.1))))
    nz = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(nz.inputs["Vector"], gi.outputs["Position"])
    nz.inputs["Scale"].default_value = 250.0
    nz.inputs["Detail"].default_value = 4.0
    nz.inputs["Roughness"].default_value = 0.55
    tone = b.mul(b.sub(1.35, b.mul(deep, 0.75)), b.add(1.0, b.mul(b.sub(nz.outputs["Fac"], 0.5), 0.3)))
    shade = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    b.feed(shade.inputs["Factor"], 1.0)
    b.feed(shade.inputs[6], rgb("pl_modelled_water"))
    b.feed(shade.inputs[7], b.comb(tone, tone, tone))
    water = b.mixc(style, shade.outputs[2], rgb("pl_modelled_water_map"))
    b.t.links.new(b.mixc(cover, gi.outputs["Ground colour"], water), go.inputs["Color"])
    b.t.links.new(b.mul(cover, b.sub(1.0, style)), go.inputs["Cover"])
    return g


def modelled_water(b, ground, amount, depth, position=None):
    """Apply the shared modelled-water look (use this for rivers later too).
    Returns (colour, cover)."""
    g = bpy.data.node_groups.get("PL Modelled Water") or build_modelled_water_group()
    n = b.node("ShaderNodeGroup", label="Modelled water")
    n.node_tree = g
    b.feed(n.inputs["Ground colour"], ground)
    b.feed(n.inputs["Amount"], amount)
    b.feed(n.inputs["Depth below rim m"], depth)
    if position is not None:
        b.feed(n.inputs["Position"], position)
    return n.outputs["Color"], n.outputs["Cover"]


def present_lake_level(b, P):
    """Surface level (m) of present-day lakes at P, or -1e4 (or None without
    the layer from build_present_lakes.py)."""
    g = bpy.data.node_groups.get("PL Present Lakes")
    if g is None:
        return None
    n = b.node("ShaderNodeGroup", label="Present-day lake level (m)")
    n.node_tree = g
    b.feed(n.inputs["Direction"], P)
    sep = b.node("ShaderNodeSeparateColor")
    b.feed(sep.inputs[0], n.outputs["Color"])
    return sep.outputs[0]


def possible_lake_factor(b, P, band, elev_value, land):
    """(amount, depth below rim): amount is 1 inside a cut-off basin on
    today's seafloor below its spill level, at least pl_lake_min_km2 in
    size, times pl_show_lakes.  Layers from build_flood_level.py --lakes."""
    g = bpy.data.node_groups.get("PL Possible Lakes")
    if g is None:
        return None, None, None
    n = b.node("ShaderNodeGroup", label="Possible lake spill level (m)")
    n.node_tree = g
    b.feed(n.inputs["Direction"], P)
    b.feed(n.inputs["Band"], band)
    Fl = n.outputs["Value"]
    gia = b.attr("pl_gia_uniform_m")
    depth = b.sub(Fl, b.add(elev_value, gia))
    below = b.math("GREATER_THAN", depth, 0.0)
    cut_off = b.math("LESS_THAN", b.sub(b.attr("pl_sea_level_m"), gia), Fl)
    amt = b.mul(b.mul(b.mul(below, cut_off), land), b.attr("pl_show_lakes"))
    ga = bpy.data.node_groups.get("PL Possible Lake Area")
    if ga is not None:
        na = b.node("ShaderNodeGroup", label="Possible lake size (log10 km2)")
        na.node_tree = ga
        b.feed(na.inputs["Direction"], P)
        b.feed(na.inputs["Band"], band)
        big = b.math("GREATER_THAN", na.outputs["Value"],
                     b.math("LOGARITHM", b.mx(b.attr("pl_lake_min_km2"), 1.0), 10.0))
        amt = b.mul(amt, big)
    return amt, depth, Fl


def build_river_ratio_group(meta, img):
    """PL River Ratio: discharge at the age / largest discharge, from the
    0.5-degree time atlas of build_rivers.py (climate atlas layout), blended
    between the two nearest 1 kyr frames."""
    g, gi, go = new_group("PL River Ratio",
                          [("Direction", "NodeSocketVector", (1, 0, 0)), ("Time ka", "NodeSocketFloat", 0.0)],
                          [("Ratio", "NodeSocketFloat", None)])
    b = NB(g)
    W, H, pad = meta["frame_w"], meta["frame_h"], meta["pad"]
    cols, rows = meta["cols"], meta["rows"]
    fw, fh = W + 2 * pad, H + 2 * pad
    AW, AH = cols * fw, rows * fh
    res = meta["res_deg"]
    d = b.vmath("NORMALIZE", gi.outputs["Direction"])
    x, y, z = b.sep(d)
    lon = b.math("DEGREES", b.math("ARCTAN2", y, x))
    lat = b.math("DEGREES", b.math("ARCSINE", b.clamp(z, -1.0, 1.0)))
    u = b.add(b.div(b.add(lon, 180.0), res), pad)
    v = b.add(b.div(b.sub(90.0, lat), res), pad)
    t = b.clamp(gi.outputs["Time ka"], 0.0, meta["frames"] - 1.0001)
    i0 = b.floor(t)
    f = b.sub(t, i0)
    vals = []
    for di in (0.0, 1.0):
        i = b.add(i0, di)
        r = b.floor(b.div(i, cols))
        c = b.sub(i, b.mul(r, cols))
        uv = b.comb(b.div(b.add(b.mul(c, fw), u), AW), b.sub(1.0, b.div(b.add(b.mul(r, fh), v), AH)), 0.0)
        tex = b.node("ShaderNodeTexImage", interpolation="Linear", extension="EXTEND")
        tex.image = img
        b.feed(tex.inputs["Vector"], uv)
        sp = b.node("ShaderNodeSeparateColor")
        b.feed(sp.inputs[0], tex.outputs["Color"])
        vals.append(sp.outputs[0])
    b.t.links.new(b.add(vals[0], b.mul(f, b.sub(vals[1], vals[0]))), go.inputs["Ratio"])
    return g


def load_rivers(tiles_dir, level):
    """River layers from build_rivers.py: builds PL River SD / UD / LQ and
    PL River Ratio.  Returns the texel size (m) of the level used, or None."""
    for nm in ("PL River SD", "PL River UD", "PL River LQ", "PL River Ratio"):
        if nm in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups[nm])
    mp = os.path.join(tiles_dir, "rivers.json")
    if not os.path.exists(mp):
        return None
    lv = next((lv for lv in (level, "L1", "L0", "L2")
               if os.path.exists(os.path.join(tiles_dir, f"river_sd_{lv}.json"))), None)
    rpath = os.path.join(tiles_dir, "river_ratio.exr")
    if lv is None or not os.path.exists(rpath):
        return None
    meta = json.load(open(mp))
    texel = None
    for key, nm in (("sd", "PL River SD"), ("ud", "PL River UD"), ("lq", "PL River LQ")):
        img, m = load_udim(tiles_dir, f"river_{key}_{lv}")
        build_lookup_group(nm, img, m)
        texel = m.get("texel_m", 6371008.8 * math.pi / 2 / m["N"])
    rimg = bpy.data.images.load(rpath, check_existing=True)
    rimg.name = "PL_river_ratio"
    rimg.colorspace_settings.name = "Non-Color"
    build_river_ratio_group(meta["ratio_atlas"], rimg)
    print("using river layers", f"river_*_{lv}", "texel", round(texel), "m")
    return texel


def river_floodplain(b, P, band):
    """0..1 alluvial corridor along the modelled rivers (wider than the
    channel): floodplain width ~ 120 sqrt(Q) m, 1.5-40 km, with a soft noisy
    edge.  Used only for the invented shelf texture, so the exposed seafloor
    is organised by its valleys.  None without the river layers."""
    if "PL River SD" not in bpy.data.node_groups:
        return None

    def look(name):
        n = b.node("ShaderNodeGroup", label=name)
        n.node_tree = bpy.data.node_groups[name]
        b.feed(n.inputs["Direction"], P)
        b.feed(n.inputs["Band"], band)
        return n.outputs["Value"]

    ud, lq = look("PL River UD"), look("PL River LQ")
    q = b.math("POWER", 10.0, lq)
    # wider for whole-globe views, like the channels (pl_river_width_scale)
    fp = b.mul(b.clamp(b.mul(b.math("SQRT", q), 120.0), 1500.0, 40000.0),
               b.math("SQRT", b.mx(b.attr("pl_river_width_scale"), 1.0)))
    nz = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(nz.inputs["Vector"], P)
    nz.inputs["Scale"].default_value = 600.0
    nz.inputs["Detail"].default_value = 5.0
    x = b.div(b.abs(ud), b.mul(fp, b.add(0.7, b.mul(nz.outputs["Fac"], 0.6))))
    f = b.math("EXPONENT", b.mul(b.mul(x, x), -1.0))
    minq = b.mx(b.attr("pl_river_min_q_m3s"), 0.001)
    return b.mul(f, b.maprange(q, b.mul(minq, 0.3), minq, 0.0, 1.0, smooth=True))


def river_factor(b, P, band, elev_value, texel_m):
    """
    (amount, depth) of palaeorivers at P.  One rule everywhere: the network
    routed once on today's land and seafloor (build_rivers.py), drawn where
    the ground is not sea at the time (own test from S and the flood level,
    never pal.outputs, which would make a node loop), with width
    w = 7 sqrt(Q) * pl_river_width_scale and Q = largest discharge x the
    age's ratio.  Lakes, ice and the visibility cut are applied by the caller
    and here.
    """
    if "PL River SD" not in bpy.data.node_groups:
        return None, None

    def look(name):
        n = b.node("ShaderNodeGroup", label=name)
        n.node_tree = bpy.data.node_groups[name]
        b.feed(n.inputs["Direction"], P)
        b.feed(n.inputs["Band"], band)
        return n.outputs["Value"]

    sd, ud, lq = look("PL River SD"), look("PL River UD"), look("PL River LQ")
    rn = b.node("ShaderNodeGroup", label="River discharge ratio")
    rn.node_tree = bpy.data.node_groups["PL River Ratio"]
    b.feed(rn.inputs["Direction"], P)
    b.feed(rn.inputs["Time ka"], b.attr("pl_time_ka"))
    q = b.mul(b.math("POWER", 10.0, lq), b.mx(rn.outputs["Ratio"], 0.0))
    half = b.mul(b.mul(b.math("SQRT", q), 3.5), b.attr("pl_river_width_scale"))
    d = b.abs(sd)
    aa = b.mx(b.mul(half, 0.35), 25.0)
    amt = b.maprange(d, b.sub(half, aa), b.add(half, aa), 1.0, 0.0, smooth=True)
    # the signed field is exact near a centreline; between two rivers it can
    # pass through zero, but there the unsigned field stays large
    amt = b.mul(amt, b.maprange(ud, b.add(half, 0.6 * texel_m), b.add(half, 0.9 * texel_m), 1.0, 0.0))
    minq = b.mx(b.attr("pl_river_min_q_m3s"), 0.001)
    amt = b.mul(amt, b.maprange(q, b.mul(minq, 0.5), minq, 0.0, 1.0, smooth=True))
    # not where it is sea: below the sea level of the time and joined to the ocean
    gia = b.attr("pl_gia_uniform_m")
    s_eff = b.sub(b.attr("pl_sea_level_m"), gia)
    below = b.math("LESS_THAN", elev_value, s_eff)
    joined = b.math("GREATER_THAN", s_eff, flood_level_socket(b, P, band))
    amt = b.mul(amt, b.sub(1.0, b.mul(below, joined)))
    show = b.attr("pl_show_rivers")
    amt = b.mul(amt, show)
    # riparian corridor: in dry country rivers are seen from orbit mostly as
    # dark lines of trees along the banks, out to pl_riparian_width_x river
    # widths on each side (scaled with the river, so it follows the width setting)
    reach = b.mul(b.mul(half, 2.0), b.mx(b.attr("pl_riparian_width_x"), 0.0))
    corr = b.maprange(d, half, b.add(half, b.mx(reach, 1.0)), 1.0, 0.0, smooth=True)
    vis = b.maprange(q, b.mul(minq, 0.5), minq, 0.0, 1.0, smooth=True)
    corr = b.mul(b.mul(b.mul(corr, vis), b.sub(1.0, b.mul(below, joined))), show)
    corr = b.mul(corr, b.maprange(ud, b.add(b.add(half, reach), 0.6 * texel_m),
                                  b.add(b.add(half, reach), 0.9 * texel_m), 1.0, 0.0))
    RIVER_CORRIDOR[0] = corr
    return amt, b.attr("pl_river_depth_m")


def river_valley_fields(b, P, band):
    """For other layers (e.g. the invented shelf texture following the
    valleys): (distance to the nearest river centreline in m, log10 of that
    river's largest discharge in m3/s), or (None, None) without river layers.
    Static through time; the river network itself never moves."""
    if "PL River UD" not in bpy.data.node_groups:
        return None, None
    out = []
    for name in ("PL River UD", "PL River LQ"):
        n = b.node("ShaderNodeGroup", label=name)
        n.node_tree = bpy.data.node_groups[name]
        b.feed(n.inputs["Direction"], P)
        b.feed(n.inputs["Band"], band)
        out.append(n.outputs["Value"])
    return out[0], out[1]


def load_climate(tiles_dir):
    """Climate atlases from build_climate_layers.py, or None."""
    mp = os.path.join(tiles_dir, "climate.json")
    if not os.path.exists(mp):
        return None
    meta = json.load(open(mp))
    imgs = {}
    for k in ("A", "B", "C", "D"):
        path = os.path.join(tiles_dir, f"climate_{k}.exr")
        if not os.path.exists(path):
            continue
        img = bpy.data.images.get(f"PL_climate_{k}")
        if img is None or bpy.path.abspath(img.filepath) != path:
            img = bpy.data.images.load(path, check_existing=True)
            img.name = f"PL_climate_{k}"
        img.colorspace_settings.name = "Non-Color"
        imgs[k] = img
    return meta, imgs


GROUND_ALPHA_NATIVE = [False]   # set when ground_colour.exr carries the native mask


def load_ground_colour(tiles_dir):
    """Bare-ground colour from build_ground_colour.py, or None."""
    mp = os.path.join(tiles_dir, "ground_colour.json")
    path = os.path.join(tiles_dir, "ground_colour.exr")
    if not (os.path.exists(mp) and os.path.exists(path)):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    img.name = "PL_ground_colour"
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"          # alpha = native Blue Marble colour (data)
    meta = json.load(open(mp))
    GROUND_ALPHA_NATIVE[0] = meta.get("alpha") == "native"
    return meta, img


def load_land_detail(tiles_dir):
    """Fine brightness detail from build_land_detail.py, or None."""
    mp = os.path.join(tiles_dir, "land_detail.json")
    path = os.path.join(tiles_dir, "land_detail.exr")
    if not (os.path.exists(mp) and os.path.exists(path)):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    img.name = "PL_land_detail"
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"          # alpha is data, not coverage
    return json.load(open(mp)), img


def build_ground_group(meta, img, name="PL Ground Colour", interp="Cubic"):
    """Equirectangular lookup (bare-ground colour, or land detail in R)."""
    g, gi, go = new_group(name, [("Direction", "NodeSocketVector", (1, 0, 0))],
                          [("Color", "NodeSocketColor", None), ("Alpha", "NodeSocketFloat", None)])
    b = NB(g)
    W, H, pad = meta["width"], meta["height"], meta["pad"]
    d = b.vmath("NORMALIZE", gi.outputs["Direction"])
    x, y, z = b.sep(d)
    lon = b.math("DEGREES", b.math("ARCTAN2", y, x))
    lat = b.math("DEGREES", b.math("ARCSINE", b.clamp(z, -1.0, 1.0)))
    px = b.add(b.mul(b.div(b.add(lon, 180.0), 360.0), W), pad)
    py = b.add(b.mul(b.div(b.sub(90.0, lat), 180.0), H), pad)
    uv = b.comb(b.div(px, W + 2 * pad), b.sub(1.0, b.div(py, H + 2 * pad)), 0.0)
    tex = b.node("ShaderNodeTexImage", interpolation=interp, extension="EXTEND")
    tex.image = img
    b.feed(tex.inputs["Vector"], uv)
    b.t.links.new(tex.outputs["Color"], go.inputs["Color"])
    b.t.links.new(tex.outputs["Alpha"], go.inputs["Alpha"])
    return g


def build_climate_group(meta, imgs):
    """
    PL Climate: samples the climate atlases at a direction and time (ka),
    blending the two nearest 1 kyr frames.  Equirectangular 0.5 deg frames
    with wrapped / clamped borders, so lookups are seamless across the
    antimeridian.  Outputs the continuous look values.
    """
    g, gi, go = new_group(
        "PL Climate",
        [("Direction", "NodeSocketVector", (1, 0, 0)), ("Time ka", "NodeSocketFloat", 0.0),
         ("Warp deg", "NodeSocketFloat", 0.6)],
        [("Cover", "NodeSocketFloat", None), ("Tree", "NodeSocketFloat", None),
         ("Cold", "NodeSocketFloat", None), ("Ice", "NodeSocketFloat", None),
         ("Wet", "NodeSocketFloat", None), ("Mean temperature C", "NodeSocketFloat", None),
         ("Biome colour", "NodeSocketColor", None),
         ("Vegetation colour", "NodeSocketColor", None), ("Bare fraction", "NodeSocketFloat", None),
         ("Cell height m", "NodeSocketFloat", None)])
    b = NB(g)
    W, H, pad = meta["frame_w"], meta["frame_h"], meta["pad"]
    cols, rows = meta["cols"], meta["rows"]
    fw, fh = W + 2 * pad, H + 2 * pad
    AW, AH = cols * fw, rows * fh
    res = meta["res_deg"]
    d = b.vmath("NORMALIZE", gi.outputs["Direction"])
    x, y, z = b.sep(d)
    lon = b.math("DEGREES", b.math("ARCTAN2", y, x))
    lat = b.math("DEGREES", b.math("ARCSINE", b.clamp(z, -1.0, 1.0)))
    # Break up the 0.5 degree grid: warp the lookup with fractal noise, so
    # biome boundaries become irregular, natural-looking edges (scale from
    # ~25 to ~300 km) instead of stair-steps along cell edges.
    warp = gi.outputs["Warp deg"]
    for idx, off in ((0, (0.0, 0.0, 0.0)), (1, (17.3, -5.1, 9.7))):
        nz = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
        nz.inputs["Scale"].default_value = 22.0
        nz.inputs["Detail"].default_value = 6.0
        nz.inputs["Roughness"].default_value = 0.6
        b.feed(nz.inputs["Vector"], b.vmath("ADD", d, off))
        w = b.mul(b.sub(nz.outputs["Fac"], 0.5), b.mul(warp, 3.0))
        if idx == 0:
            lon = b.add(lon, b.div(w, b.math("MAXIMUM", b.math("COSINE", b.math("RADIANS", lat)), 0.2)))
        else:
            lat = b.add(lat, w)
    u = b.add(b.div(b.add(lon, 180.0), res), pad)
    v = b.add(b.div(b.sub(90.0, lat), res), pad)
    t = b.clamp(gi.outputs["Time ka"], 0.0, meta["frames"] - 1.0001)
    i0 = b.floor(t)
    f = b.sub(t, i0)
    outs = {}
    for k in [k for k in ("A", "B", "C", "D") if k in imgs]:
        samples = []
        for di in (0.0, 1.0):
            i = b.add(i0, di)
            r = b.floor(b.div(i, cols))
            c = b.sub(i, b.mul(r, cols))
            px = b.add(b.mul(c, fw), u)
            py = b.add(b.mul(r, fh), v)
            uv = b.comb(b.div(px, AW), b.sub(1.0, b.div(py, AH)), 0.0)
            tex = b.node("ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
            tex.image = imgs[k]
            b.feed(tex.inputs["Vector"], uv)
            samples.append(tex)
        # colour channels and alpha, blended in time
        rgb = b.node("ShaderNodeMix", data_type="RGBA")
        b.feed(rgb.inputs["Factor"], f)
        b.feed(rgb.inputs[6], samples[0].outputs["Color"])
        b.feed(rgb.inputs[7], samples[1].outputs["Color"])
        sp = b.node("ShaderNodeSeparateColor")
        b.feed(sp.inputs[0], rgb.outputs[2])
        alpha = b.add(samples[0].outputs["Alpha"],
                      b.mul(f, b.sub(samples[1].outputs["Alpha"], samples[0].outputs["Alpha"])))
        outs[k] = (sp.outputs[0], sp.outputs[1], sp.outputs[2], alpha)
        if k == "C":
            b.t.links.new(rgb.outputs[2], go.inputs["Biome colour"])
        if k == "D":
            b.t.links.new(rgb.outputs[2], go.inputs["Vegetation colour"])
            b.t.links.new(alpha, go.inputs["Bare fraction"])
    A, B = outs["A"], outs["B"]
    for name, sock in (("Cover", A[0]), ("Tree", A[1]), ("Cold", A[2]), ("Ice", A[3]),
                       ("Wet", B[0]), ("Mean temperature C", b.mul(B[1], 40.0)),
                       ("Cell height m", b.mul(B[3], 1000.0) if "km" in meta.get("B_alpha", "")
                        else -1.0e4)):
        b.t.links.new(sock, go.inputs[name])
    return g


# Ice sheets and snowfields as seen from orbit (Greenland and Antarctica in
# Blue Marble read about sRGB 205-220, slightly blue): kept below white so
# the surface shading still shows under the overhead sun plus skylight.
ICE_RGB = (0.60, 0.64, 0.70)


def build_land_cover_group():
    """
    PL Land Cover: land colour as seen from orbit, from the continuous
    climate look values.  One global rule set (no regional edits):
      soil   arid red-tan to humid dark brown, by rainfall
      grass  dry straw to green, by rainfall; tundra brown-grey when cold
      trees  tropical / temperate green to dark boreal, by cold
      colour = soil, covered by vegetation (grass or trees) as leaf cover rises
    then bare rock with height, land ice, and the snowline.  Real
    landforms (GEBCO relief and slope) break up the 0.5 deg climate cells;
    an optional procedural mottle (pl_land_mottle, off by default) remains.
    All colours are linear RGB, set from satellite views of today's biomes.
    """
    g, gi, go = new_group(
        "PL Land Cover",
        [("Cover", "NodeSocketFloat", 0.0), ("Tree", "NodeSocketFloat", 0.0),
         ("Cold", "NodeSocketFloat", 0.0), ("Ice", "NodeSocketFloat", 0.0),
         ("Wet", "NodeSocketFloat", 0.0), ("Height above sea m", "NodeSocketFloat", 0.0),
         ("Position", "NodeSocketVector", (0, 0, 0)),
         ("Latitude deg", "NodeSocketFloat", 0.0),
         ("Slope", "NodeSocketFloat", 0.0),
         ("Relief m", "NodeSocketFloat", 0.0),
         ("Basin depth m", "NodeSocketFloat", -1000.0),
         ("Mean temperature C", "NodeSocketFloat", 10.0),
         ("Cell height m", "NodeSocketFloat", -1.0e4),
         ("Biome colour", "NodeSocketColor", (0.2, 0.15, 0.08, 1.0))],
        [("Color", "NodeSocketColor", None)])
    b = NB(g)
    noise = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(noise.inputs["Vector"], gi.outputs["Position"])
    noise.inputs["Scale"].default_value = 45.0        # features ~150 km on the 6.37-unit globe
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.6
    fine = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(fine.inputs["Vector"], gi.outputs["Position"])
    fine.inputs["Scale"].default_value = 900.0       # ~7 km patches: scrub, pans, dune fields
    fine.inputs["Detail"].default_value = 6.0
    fine.inputs["Roughness"].default_value = 0.7
    mottle = b.add(b.sub(noise.outputs["Fac"], 0.5), b.mul(b.sub(fine.outputs["Fac"], 0.5), 0.8))
    amt = b.attr("pl_land_mottle")
    # local relief (height above the ~7 km regional mean, from GEBCO):
    # hollows and valleys collect water (greener, alluvial), ridges are drier
    # and rockier.  Data-driven, so the pattern follows real landforms.
    relief = gi.outputs["Relief m"]
    lf = b.attr("pl_landform_strength")
    hollow = b.mul(b.maprange(relief, 0.0, -120.0, 0.0, 1.0, smooth=True), lf)
    ridge = b.mul(b.maprange(relief, 0.0, 250.0, 0.0, 1.0, smooth=True), lf)
    wet = b.clamp(b.add(b.add(gi.outputs["Wet"], b.mul(mottle, b.mul(amt, 0.6))),
                        b.sub(b.mul(hollow, 0.25), b.mul(ridge, 0.15))), 0.0, 1.0)
    cover = b.clamp(b.add(b.add(gi.outputs["Cover"], b.mul(mottle, amt)),
                          b.sub(b.mul(hollow, 0.15), b.mul(ridge, 0.2))), 0.0, 1.0)
    cold = gi.outputs["Cold"]
    # Base colour: each vegetation type's colour as seen from orbit, from
    # the climate layer (BIOME_RGB in build_climate_layers.py, calibrated
    # against true-colour satellite imagery), blended smoothly in space
    # and time.
    land = gi.outputs["Biome colour"]
    # overall greenness: shift vegetated ground towards green or brown
    gshift = b.mul(b.sub(b.attr("pl_land_greenness"), 1.0), cover)
    gtint = b.node("ShaderNodeCombineColor")
    for sock, k in zip(gtint.inputs, (-0.35, 0.30, -0.35)):
        b.feed(sock, b.add(1.0, b.mul(gshift, k)))
    land = b.mixc(1.0, land, gtint.outputs[0])
    land.node.blend_type = "MULTIPLY"
    # soil redness: 1 = calibrated red sand, lower = paler, yellower soils
    pale = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    b.feed(pale.inputs["Factor"], 1.0)
    b.feed(pale.inputs[6], land)
    b.feed(pale.inputs[7], (1.0, 1.45, 1.8))
    land = b.mixc(b.mul(b.sub(1.0, b.attr("pl_soil_redness")), b.sub(1.0, cover)), land, pale.outputs[2])
    # landforms: hollows in dry country are pale pans and alluvium (the
    # cream Lake Eyre basin and its channels); in wet country they are
    # darker, denser vegetation along rivers
    dry = b.sub(1.0, wet)
    # vegetation hides bare landform colours: none under closed forest
    open_ground = b.maprange(cover, 0.65, 0.25, 0.0, 1.0, smooth=True)
    land = b.mixc(b.mul(b.mul(b.mul(hollow, dry), 0.7), open_ground), land, (0.50, 0.40, 0.26))
    # closed basins on land (endorheic sumps such as Lake Eyre, from the
    # flood-level layer: depth below the basin's spill level).  In dry
    # country their floors are pale salt and clay pans, palest at the
    # bottom; in wet country they are left to the vegetation.
    pan = b.mul(b.mul(b.maprange(gi.outputs["Basin depth m"], 1.0, 25.0, 0.0, 1.0, smooth=True),
                      b.maprange(wet, 0.55, 0.25, 0.0, 1.0, smooth=True)), lf)
    # With the Blue Marble ground, only where the real ground is pale (true
    # playas such as Kati Thanda); a large dry depression with ordinary
    # steppe ground (the Caspian lowland) is not painted as salt.
    bc = gi.outputs["Biome colour"]
    bsep = b.node("ShaderNodeSeparateColor")
    b.feed(bsep.inputs[0], bc)
    lum = b.add(b.add(b.mul(bsep.outputs[0], 0.3), b.mul(bsep.outputs[1], 0.6)), b.mul(bsep.outputs[2], 0.1))
    pale = b.maprange(lum, 0.17, 0.28, 0.0, 1.0, smooth=True)
    ug = b.attr("pl_use_ground_colour")
    pan = b.mul(pan, b.add(b.mul(ug, pale), b.sub(1.0, ug)))
    # salt and clay crust: organic tonal variation (crust, damp patches,
    # wind streaks) at ~1-20 km; the terrain shading stays
    pn = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(pn.inputs["Vector"], gi.outputs["Position"])
    pn.inputs["Scale"].default_value = 1500.0
    pn.inputs["Detail"].default_value = 8.0
    pn.inputs["Roughness"].default_value = 0.65
    pn.inputs["Distortion"].default_value = 0.4
    pt = b.add(0.82, b.mul(pn.outputs["Fac"], 0.4))
    damp = b.maprange(pn.outputs["Fac"], 0.35, 0.25, 0.0, 1.0, smooth=True)
    crust = b.mixc(b.mul(damp, 0.5), b.comb(b.mul(pt, 0.64), b.mul(pt, 0.55), b.mul(pt, 0.40)), (0.30, 0.27, 0.22))
    land = b.mixc(b.mul(pan, 0.85), land, crust)
    dark = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    b.feed(dark.inputs["Factor"], 1.0)
    b.feed(dark.inputs[6], land)
    b.feed(dark.inputs[7], (0.6, 0.75, 0.6))
    land = b.mixc(b.mul(b.mul(hollow, wet), 0.5), land, dark.outputs[2])
    h = gi.outputs["Height above sea m"]
    # bare rock with height and on steep slopes (slope from the displaced
    # GEBCO surface, so it holds full resolution)
    rock = b.mx(b.mx(b.maprange(h, 4000.0, 6000.0, 0.0, 1.0, smooth=True),
                     b.maprange(gi.outputs["Slope"], 0.12, 0.45, 0.0, 1.0, smooth=True)),
                b.mul(ridge, 0.5))
    # bare rock shows only where vegetation is open (or above the tree line)
    rock_vis = b.mx(open_ground, b.maprange(h, 3500.0, 4500.0, 0.0, 1.0, smooth=True))
    land = b.mixc(b.mul(rock, rock_vis), land, (0.13, 0.10, 0.08))   # dark rocky ranges
    # permanent snow from the climate: the cell's mean annual temperature,
    # cooled at 6.5 C/km for ground above the regional mean, so peaks carry
    # snow but cold, dry plateaus (Tibet) stay bare.  Snow where it is
    # colder than about -6 C, fully by -10 C.
    # With the cell's mean land height (climate layers built with --elev),
    # temperature is moved to each point's own GEBCO height, so snow
    # follows the real ridges; otherwise fall back to local relief.
    zc = gi.outputs["Cell height m"]
    has_zc = b.math("GREATER_THAN", zc, -5000.0)
    above = b.add(b.mul(has_zc, b.sub(h, zc)),
                  b.mul(b.sub(1.0, has_zc), b.math("MAXIMUM", relief, 0.0)))
    t_loc = b.sub(gi.outputs["Mean temperature C"], b.mul(above, 0.0065))
    snow = b.maprange(t_loc, -5.0, -10.0, 0.0, 1.0, smooth=True)
    # Beyer's land-ice cells are 55 km wide: keep their ice only where the
    # point itself is cold enough (ice sheets yes, warm valleys between
    # Himalayan glaciers no), so ice follows the terrain too
    # Ice sheets (Beyer / ICE-6G extent) stay ice even where the margin is
    # near 0 C (Ireland, Wales at the LGM); only ground well below its cell's
    # mean height (deep valleys between mountain glaciers) is left bare.
    ice_keep = b.mx(b.maprange(above, -800.0, -300.0, 0.0, 1.0, smooth=True),
                    b.maprange(t_loc, 0.0, -5.0, 0.0, 1.0, smooth=True))
    # Beyer's ice is a 55 km cell field blended through time, so its margin
    # is a broad blurry ramp with cell-shaped steps.  Turn it into a margin:
    # threshold the fraction at 0.5, shifted by local relief (ice holds on
    # higher ground and retreats first from hollows and valleys) and by
    # broad noise (lobes), over a narrow band.  Where Beyer is fully ice or
    # fully free, nothing changes.
    ice_f = b.add(b.add(gi.outputs["Ice"], b.mul(b.clamp(b.div(relief, 400.0), -1.0, 1.0), 0.15)),
                  b.add(b.mul(b.sub(noise.outputs["Fac"], 0.5), 0.45),
                        b.mul(b.sub(fine.outputs["Fac"], 0.5), 0.25)))
    ice_f = b.maprange(ice_f, 0.42, 0.58, 0.0, 1.0, smooth=True)
    ice = b.mul(ice_f, ice_keep)
    # gentle broad tone on ice and snow (wind-packed and blue-ice areas,
    # ~100 km), so a sheet does not read as flat paint; bed relief under
    # the ice is not used
    it = b.add(0.92, b.mul(noise.outputs["Fac"], 0.16))
    ice_col = b.comb(b.mul(it, ICE_RGB[0]), b.mul(it, ICE_RGB[1]), b.mul(b.sqrt(it) if hasattr(b, "sqrt") else it, ICE_RGB[2]))
    land = b.mixc(b.mx(snow, ice), land, ice_col)
    b.t.links.new(land, go.inputs["Color"])
    return g


def build_material(elev_img, elev_meta, seabed_ao=False):
    if "PL EAC Coords" not in bpy.data.node_groups:
        build_eac_group()
    build_palaeo_group()
    build_surface_shading_group()
    look = build_lookup_group("PL Elevation", elev_img, elev_meta)

    mat = bpy.data.materials.get("PL_Globe") or bpy.data.materials.new("PL_Globe")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    b = NB(t)
    texco = b.node("ShaderNodeTexCoord")
    P = texco.outputs["Object"]
    band = b.attr("pl_seam_band_texels")
    elev = b.node("ShaderNodeGroup", label="Elevation (GEBCO, m)")
    elev.node_tree = look
    b.feed(elev.inputs["Direction"], P)
    b.feed(elev.inputs["Band"], band)

    pal = b.node("ShaderNodeGroup", label="Palaeo surface")
    pal.node_tree = bpy.data.node_groups["PL Palaeo Surface"]
    b.feed(pal.inputs["Elevation m"], elev.outputs["Value"])
    b.feed(pal.inputs["GIA anomaly m"], b.attr("pl_gia_uniform_m"))   # stage 3: GIA raster
    b.feed(pal.inputs["Sea level m"], b.attr("pl_sea_level_m"))
    b.feed(pal.inputs["Vertical exaggeration"], b.attr("pl_vertical_exaggeration"))
    b.feed(pal.inputs["Position"], P)
    flat = b.attr("pl_flat_sea")
    b.feed(pal.inputs["Flat sea"], flat)
    b.feed(pal.inputs["Flood level m"], flood_level_socket(b, P, band))

    col = b.node("ShaderNodeGroup", label="Surface colour")
    col.node_tree = bpy.data.node_groups["PL Surface Colour"]
    b.feed(col.inputs["Height above sea m"], pal.outputs["Height above sea m"])
    b.feed(col.inputs["Water depth m"], pal.outputs["Water depth m"])
    b.feed(col.inputs["Latitude deg"], pal.outputs["Latitude deg"])
    b.feed(col.inputs["Water attenuation per m"], b.attr("pl_water_attenuation"))
    b.feed(col.inputs["Coast band m"], b.attr("pl_coast_band_m"))
    b.feed(col.inputs["Snowline at equator m"], b.attr("pl_snowline_equator_m"))
    b.feed(col.inputs["Flat sea"], flat)
    b.feed(col.inputs["Land"], pal.outputs["Land"])

    base = col.outputs["Color"]
    if "PL Climate" in bpy.data.node_groups:
        clim = b.node("ShaderNodeGroup", label="Climate (Beyer 2020)")
        clim.node_tree = bpy.data.node_groups["PL Climate"]
        b.feed(clim.inputs["Direction"], P)
        b.feed(clim.inputs["Time ka"], b.attr("pl_time_ka"))
        b.feed(clim.inputs["Warp deg"], b.attr("pl_climate_warp_deg"))
        lc = b.node("ShaderNodeGroup", label="Land cover")
        lc.node_tree = bpy.data.node_groups.get("PL Land Cover") or build_land_cover_group()
        for nm in ("Cover", "Tree", "Cold", "Ice", "Wet", "Biome colour", "Mean temperature C", "Cell height m"):
            b.feed(lc.inputs[nm], clim.outputs[nm])
        if "PL Ground Colour" in bpy.data.node_groups and "PL_climate_D" in bpy.data.images:
            # true ground colour (Blue Marble bare ground) under each age's
            # vegetation: vegetation share + ground x bare fraction
            gc = b.node("ShaderNodeGroup", label="Ground colour (Blue Marble)")
            gc.node_tree = bpy.data.node_groups["PL Ground Colour"]
            b.feed(gc.inputs["Direction"], P)
            # Under vegetation, Blue Marble "ground" is estimated (filled or
            # unmixed) and can come out too bright; there use the darker of
            # it and the vegetation type's own calibrated ground colour,
            # recovered as (biome colour - vegetation share) / bare fraction.
            # In open country (deserts) the Blue Marble colour is used as is.
            bare0 = clim.outputs["Bare fraction"]
            own = b.vmath("DIVIDE", b.vmath("SUBTRACT", clim.outputs["Biome colour"], clim.outputs["Vegetation colour"]),
                          b.comb(b.math("MAXIMUM", bare0, 0.05), b.math("MAXIMUM", bare0, 0.05),
                                 b.math("MAXIMUM", bare0, 0.05)))
            darker = b.vmath("MINIMUM", gc.outputs["Color"], b.vmath("MAXIMUM", own, (0.01, 0.01, 0.01)))
            gsel = b.node("ShaderNodeMix", data_type="RGBA")
            b.feed(gsel.inputs["Factor"], b.maprange(bare0, 0.75, 0.35, 0.0, 1.0, smooth=True))
            b.feed(gsel.inputs[6], gc.outputs["Color"])
            b.feed(gsel.inputs[7], darker)
            under = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
            b.feed(under.inputs["Factor"], 1.0)
            b.feed(under.inputs[6], gsel.outputs[2])
            # humid soils are darker (moisture, organic matter): the ground
            # seen between plants darkens by up to 40% with rainfall
            bf = b.mul(clim.outputs["Bare fraction"], b.sub(1.0, b.mul(clim.outputs["Wet"], 0.4)))
            b.feed(under.inputs[7], b.comb(bf, bf, bf))
            tot = b.node("ShaderNodeMix", data_type="RGBA", blend_type="ADD")
            b.feed(tot.inputs["Factor"], 1.0)
            b.feed(tot.inputs[6], clim.outputs["Vegetation colour"])
            b.feed(tot.inputs[7], under.outputs[2])
            b.feed(lc.inputs["Biome colour"],
                   b.mixc(b.attr("pl_use_ground_colour"), clim.outputs["Biome colour"], tot.outputs[2]))
        b.feed(lc.inputs["Height above sea m"], pal.outputs["Height above sea m"])
        b.feed(lc.inputs["Position"], P)
        b.feed(lc.inputs["Latitude deg"], pal.outputs["Latitude deg"])
        rad = b.node("ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="OBJECT", convert_to="WORLD")
        b.feed(rad.inputs[0], P)
        geo_n = b.node("ShaderNodeNewGeometry")
        slope = b.sub(1.0, b.vmath("DOT_PRODUCT", geo_n.outputs["Normal"], b.vmath("NORMALIZE", rad.outputs[0])))
        b.feed(lc.inputs["Slope"], slope)
        if "PL Elevation Smooth" in bpy.data.node_groups:
            es = b.node("ShaderNodeGroup", label="Regional mean elevation")
            es.node_tree = bpy.data.node_groups["PL Elevation Smooth"]
            b.feed(es.inputs["Direction"], P)
            b.feed(es.inputs["Band"], band)
            b.feed(lc.inputs["Relief m"], b.sub(elev.outputs["Value"], es.outputs["Value"]))
        b.feed(lc.inputs["Basin depth m"], b.sub(flood_level_socket(b, P, band), elev.outputs["Value"]))
        # keep the stage-1 coast band and snowline on top: blend the climate
        # colour in where it is land, scaled by pl_use_climate
        k = b.mul(pal.outputs["Land"], b.attr("pl_use_climate"))
        coast_snow = col.outputs["Color"]
        land_col = lc.outputs["Color"]
        if "PL Land Detail" in bpy.data.node_groups:
            # fine brightness texture: today's land its own, the exposed
            # shelf borrowed from climate-analogue land (build_land_detail.py)
            ld = b.node("ShaderNodeGroup", label="Land detail")
            ld.node_tree = bpy.data.node_groups["PL Land Detail"]
            b.feed(ld.inputs["Direction"], P)
            sep = b.node("ShaderNodeSeparateColor")
            b.feed(sep.inputs[0], ld.outputs["Color"])
            st_shelf = b.attr("pl_land_detail")
            # Where the ground colour is Blue Marble's own (bare today) and
            # that ground shows at this age, it already carries real fine
            # detail, and adding the high-pass again doubled it into a
            # squiggly pattern: there the texture is x0.1.  Everywhere else
            # (dense vegetation, ground colour filled in, e.g. south-west
            # and south-east Australia where today's land is farmland or
            # forest) it is at full strength, like the exposed shelf.
            bare_t = clim.outputs["Bare fraction"] if "PL_climate_D" in bpy.data.images else 1.0
            gmeta = bpy.data.images.get("PL_ground_colour")
            if gmeta is not None and "PL Ground Colour" in bpy.data.node_groups and GROUND_ALPHA_NATIVE[0]:
                gcd = b.node("ShaderNodeGroup", label="Ground colour native")
                gcd.node_tree = bpy.data.node_groups["PL Ground Colour"]
                b.feed(gcd.inputs["Direction"], P)
                native = b.mul(gcd.outputs["Alpha"], b.attr("pl_use_ground_colour"))
            else:
                native = b.attr("pl_use_ground_colour")    # older ground layer: treat bare ground as native
            today = b.maprange(elev.outputs["Value"], -30.0, 0.0, 0.0, 1.0, smooth=True)
            land_k = b.sub(0.8, b.mul(b.mul(native, bare_t), 0.7))   # 0.8 filled, 0.1 native bare
            st = b.mul(st_shelf, b.sub(1.0, b.mul(today, b.sub(1.0, land_k))))
            # R: fine brightness detail.  G, B, A: broad (15-150 km) colour
            # variation borrowed for the exposed shelf, shown where the
            # ground shows between plants
            bare = clim.outputs["Bare fraction"] if "PL_climate_D" in bpy.data.images else 1.0
            sb = b.mul(st, b.add(0.4, b.mul(bare, 0.6)))   # strongest where ground shows
            fr = b.math("EXPONENT", b.add(b.mul(sep.outputs[0], st), b.mul(sep.outputs[1], sb)))
            fg = b.math("EXPONENT", b.add(b.mul(sep.outputs[0], st), b.mul(sep.outputs[2], sb)))
            fb = b.math("EXPONENT", b.add(b.mul(sep.outputs[0], st), b.mul(ld.outputs["Alpha"], sb)))
            mul = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
            b.feed(mul.inputs["Factor"], 1.0)
            b.feed(mul.inputs[6], land_col)
            b.feed(mul.inputs[7], b.comb(fr, fg, fb))
            land_col = mul.outputs[2]
            # the invented shelf texture follows the modelled valleys: on
            # today's seafloor, ground near a river is darker and greener
            # (moist alluvium, gallery vegetation), ridges between stay as is
            fpl = river_floodplain(b, P, band)
            if fpl is not None:
                shelf = b.maprange(elev.outputs["Value"], 0.0, -30.0, 0.0, 1.0, smooth=True)
                vf = b.mul(b.mul(fpl, shelf), b.mul(b.mn(st_shelf, 1.0), b.attr("pl_shelf_valleys")))
                vmul = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
                b.feed(vmul.inputs["Factor"], vf)
                b.feed(vmul.inputs[6], land_col)
                b.feed(vmul.inputs[7], (0.62, 0.78, 0.55, 1.0))
                land_col = vmul.outputs[2]
        base = b.mixc(k, coast_snow, land_col)
    # (no Land gate: a cut-off basin is land by definition, and the lake level
    # feeds back into the surface group, so it must not depend on it)
    lake, lake_depth, lake_lvl = possible_lake_factor(b, P, band, elev.outputs["Value"], 1.0)
    no_ice = (b.maprange(clim.outputs["Ice"], 0.2, 0.6, 1.0, 0.0, smooth=True)
              if "PL Climate" in bpy.data.node_groups else 1.0)
    if lake is not None:
        # no modelled lakes under an ice sheet (e.g. the Baltic at the LGM)
        lake = b.mul(lake, no_ice)
    gia = b.attr("pl_gia_uniform_m")
    if lake is not None:
        lake_lvl = b.add(lake_lvl, gia)
    # present-day lakes (Caspian, Baikal, ...): today's outline and level at
    # every age, except under ice
    plv = present_lake_level(b, P)
    if plv is not None:
        inside = b.math("GREATER_THAN", plv, -5000.0)
        # full cover right up to today's shore (no soft rim fade), so very
        # shallow parts such as the northern Caspian still read as water
        pdepth = b.mx(b.sub(plv, elev.outputs["Value"]), b.attr("pl_modelled_water_edge_m"))
        pamt = b.mul(b.mul(inside, no_ice), b.attr("pl_show_present_lakes"))
        plvl = b.add(plv, gia)
        if lake is None:
            lake, lake_depth, lake_lvl = pamt, pdepth, plvl
        else:
            use_p = b.math("GREATER_THAN", pamt, lake)
            lake_depth = b.add(b.mul(use_p, pdepth), b.mul(b.sub(1.0, use_p), lake_depth))
            lake_lvl = b.add(b.mul(use_p, plvl), b.mul(b.sub(1.0, use_p), lake_lvl))
            lake = b.mx(lake, pamt)
    cover = None
    if lake is not None:
        b.feed(pal.inputs["Lake level m"], b.add(b.mul(lake, b.add(lake_lvl, 1.0e5)), -1.0e5))
    # palaeorivers: same modelled-water look, never inside a lake or under
    # ice, and never raising the surface (not fed to "Lake level m")
    riv, riv_depth = river_factor(b, P, band, elev.outputs["Value"], RIVER_TEXEL_M[0])
    if riv is not None:
        riv = b.mul(riv, no_ice)
        # riparian trees darken the land along the river (darken blend, so
        # forest that is already darker is left alone), not under lakes or ice
        corr = b.mul(RIVER_CORRIDOR[0], b.mul(no_ice, b.attr("pl_riparian_strength")))
        if lake is not None:
            corr = b.mul(corr, b.sub(1.0, lake))
        rp = b.node("ShaderNodeCombineColor")
        for sock, ch in zip(rp.inputs, ("red", "green", "blue")):
            b.feed(sock, b.attr(f"pl_riparian_{ch}"))
        dk = b.node("ShaderNodeMix", data_type="RGBA", blend_type="DARKEN")
        b.feed(dk.inputs["Factor"], corr)
        b.feed(dk.inputs[6], base)
        b.feed(dk.inputs[7], rp.outputs[0])
        base = dk.outputs[2]
        if lake is None:
            lake, lake_depth = riv, riv_depth
        else:
            riv = b.mul(riv, b.sub(1.0, lake))
            use_r = b.math("GREATER_THAN", riv, lake)
            lake_depth = b.add(b.mul(use_r, riv_depth), b.mul(b.sub(1.0, use_r), lake_depth))
            lake = b.mx(lake, riv)
    if lake is not None:
        base, cover = modelled_water(b, base, lake, b.mx(lake_depth, 0.0), P)
    if seabed_ao:
        # Optional occlusion on the seafloor (after John's flat-plane set-up):
        # hollows and channels darken, which reads well through shallow water.
        # The search distance is entered in true metres and converted to the
        # exaggerated scene, so the effect does not change with exaggeration.
        dist_bu = b.mul(b.mul(b.attr("pl_seabed_ao_distance_m"), b.attr("pl_vertical_exaggeration")),
                        R_BU / R_EARTH_M)
        ao = b.node("ShaderNodeAmbientOcclusion", label="Seabed occlusion", samples=16, only_local=True)
        b.feed(ao.inputs["Distance"], dist_bu)
        under = b.sub(1.0, pal.outputs["Land"])
        k = b.mul(b.mul(under, b.attr("pl_seabed_ao_strength")), b.sub(1.0, ao.outputs["AO"]))
        base = b.mixc(k, base, (0.0, 0.0, 0.0))
    bsdf = b.node("ShaderNodeBsdfPrincipled")
    b.feed(bsdf.inputs["Base Color"], base)
    b.feed(bsdf.inputs["Roughness"], col.outputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.04   # land is nearly matte from orbit: a stronger sheen greys out dark forest
    if cover is not None:
        # water lies flat and is smoother: shade it with the sphere's normal
        # (no hillshade of the floor beneath) and a lower roughness
        b.feed(bsdf.inputs["Roughness"], b.add(col.outputs["Roughness"],
               b.mul(cover, b.sub(b.attr("pl_modelled_water_roughness"), col.outputs["Roughness"]))))
        radial = b.node("ShaderNodeVectorTransform", vector_type="NORMAL",
                        convert_from="OBJECT", convert_to="WORLD")
        b.feed(radial.inputs[0], P)
        geo = b.node("ShaderNodeNewGeometry")
        nm = b.node("ShaderNodeMix", data_type="VECTOR")
        b.feed(nm.inputs["Factor"], cover)
        b.feed(nm.inputs[4], geo.outputs["Normal"])
        b.feed(nm.inputs[5], radial.outputs[0])
        nn = b.node("ShaderNodeVectorMath", operation="NORMALIZE")
        b.feed(nn.inputs[0], nm.outputs[1])
        b.feed(bsdf.inputs["Normal"], nn.outputs["Vector"])
        # a calm shallow lake does glint, but at the globe's sun angle that
        # blows out to white specks: damp the specular on modelled water
        b.feed(bsdf.inputs["Specular IOR Level"], b.add(0.04, b.mul(cover, 0.02)))
    out = b.node("ShaderNodeOutputMaterial")
    b.feed(out.inputs["Surface"], bsdf.outputs["BSDF"])
    vd = b.node("ShaderNodeVectorDisplacement", space="OBJECT")
    b.feed(vd.inputs["Vector"], pal.outputs["Displacement"])
    vd.inputs["Midlevel"].default_value = 0.0
    vd.inputs["Scale"].default_value = 1.0
    b.feed(out.inputs["Displacement"], vd.outputs["Displacement"])
    # AOVs for compositing / checking
    for nm, sock in (("pl_height_above_sea_m", pal.outputs["Height above sea m"]),
                     ("pl_land", pal.outputs["Land"]),
                     ("pl_elevation_m", elev.outputs["Value"])) + \
            ((("pl_possible_lake", lake),) if lake is not None else ()):
        aov = b.node("ShaderNodeOutputAOV", label=nm)
        aov.aov_name = nm
        b.feed(aov.inputs["Value"], sock)
    mat.displacement_method = "BOTH"
    return mat


# ----------------------------------------------------------------------------
# scene
# ----------------------------------------------------------------------------

RIVER_TEXEL_M = [5000.0]   # set by main() from the river layers
RIVER_CORRIDOR = [0.0]     # riparian corridor socket, set by river_factor()

SCENE_PROPS = {
    "pl_show_rivers": (1.0, 0.0, 1.0, "1 = draw palaeorivers (needs the river layers from build_rivers.py)"),
    "pl_river_width_scale": (20.0, 0.0, 100.0, "River width x this: 20 for whole-globe views (largest rivers only, with pl_river_min_q_m3s 300); 1 = true width (w = 7 sqrt(Q) m) for regional views"),
    "pl_river_min_q_m3s": (300.0, 0.0, 10000.0, "Smallest mean discharge drawn as a river (m3/s): 300 for whole-globe views, about 5 for regional views"),
    "pl_riparian_strength": (0.8, 0.0, 1.0, "Riparian trees: how strongly the land along rivers darkens to pl_riparian_* (0 = off)"),
    "pl_riparian_width_x": (2.0, 0.0, 20.0, "Riparian corridor reach on each side, in river widths"),
    "pl_riparian_red": (0.030, 0.0, 1.0, "Riparian woodland colour (linear), red"),
    "pl_riparian_green": (0.042, 0.0, 1.0, "Riparian woodland colour (linear), green"),
    "pl_riparian_blue": (0.014, 0.0, 1.0, "Riparian woodland colour (linear), blue"),
    "pl_river_depth_m": (18.0, 0.1, 100.0, "Depth used for the river water's tone (shallow = paler; ~18 gives the mid-tone of big rivers from orbit)"),
    "pl_use_climate": (1.0, 0.0, 1.0, "1 = land colour from the Beyer 2020 climate and vegetation layers, 0 = simple height colours"),
    "pl_land_greenness": (1.0, 0.0, 2.0, "Overall greenness: scales the model's vegetation cover (1 = as modelled)"),
    "pl_soil_redness": (1.0, 0.0, 1.0, "Arid soil colour: 0 = pale tan, 1 = deep red sand"),
    "pl_landform_strength": (1.0, 0.0, 3.0, "How strongly GEBCO landforms show: greener hollows, rockier ridges"),
    "pl_show_present_lakes": (1.0, 0.0, 1.0, "Draw large present-day lakes (Caspian etc.) at today's level at every age"),
    "pl_modelled_water_depth_m": (30.0, 1.0, 500.0, "Depth over which lake water darkens (m)"),
    "pl_shelf_valleys": (1.0, 0.0, 1.0, "With pl_land_detail on: darker, greener ground along modelled valleys on the exposed shelf"),
    "pl_land_detail": (1.5, 0.0, 2.0, "Fine land texture (Blue Marble detail; borrowed on the exposed shelf); 0 = off"),
    "pl_use_ground_colour": (1.0, 0.0, 1.0, "Bare-ground colour from Blue Marble (1) or one colour per vegetation type (0)"),
    "pl_climate_warp_deg": (0.6, 0.0, 3.0, "Irregular edges between vegetation zones (degrees of warp; 0 = raw 0.5 degree cells)"),
    "pl_land_mottle": (0.0, 0.0, 0.5, "Soft natural mottle that breaks up the 0.5 degree climate cells"),
    # name: (default, min, max, description)
    "pl_time_ka": (0.0, 0.0, 1000.0, "Time before present (ka)"),
    "pl_sea_level_m": (0.0, -200.0, 50.0, "Sea level relative to present (m)"),
    "pl_vertical_exaggeration": (10.0, 0.0, 200.0, "Vertical exaggeration, displacement only (x)"),
    "pl_seam_band_texels": (SEAM_DEFAULT, 0.0, 12.0, "Cube-edge cross-fade width (texels); keep <= gutter - 3"),
    "pl_gia_uniform_m": (0.0, -500.0, 500.0, "Placeholder uniform GIA offset until GIA rasters arrive (m)"),
    "pl_water_attenuation": (0.012, 0.0, 1.0, "Water colour attenuation (1/m)"),
    "pl_coast_band_m": (4.0, 0.0, 50.0, "Height above sea shaded as coast (m)"),
    "pl_snowline_equator_m": (4800.0, 0.0, 8000.0, "Snowline at the equator (m above sea)"),
    "pl_show_lakes": (1.0, 0.0, 1.0, "1 = show cut-off basins on today's seafloor as possible lakes, 0 = off"),
    "pl_lake_min_km2": (500.0, 1.0, 1.0e6, "Smallest possible lake drawn (km2): about 500 for whole-globe views, smaller for regional renders"),
    "pl_modelled_water_style": (0.0, 0.0, 1.0, "Modelled water (possible lakes, later rivers): 0 = realistic as from space, 1 = flat map tint"),
    "pl_modelled_water_opacity": (1.0, 0.0, 1.0, "Realistic style: how fully the water hides the ground"),
    "pl_modelled_water_edge_m": (2.0, 0.0, 50.0, "Realistic style: soft shoreline, faded in over this many metres below the rim"),
    "pl_modelled_water_roughness": (0.6, 0.0, 1.0, "Realistic style: surface roughness of the water"),
    "pl_modelled_water_red": (0.038, 0.0, 1.0, "Realistic modelled water colour (linear), red: turbid olive"),
    "pl_modelled_water_green": (0.050, 0.0, 1.0, "Realistic modelled water colour (linear), green"),
    "pl_modelled_water_blue": (0.035, 0.0, 1.0, "Realistic modelled water colour (linear), blue"),
    "pl_modelled_water_map_red": (0.10, 0.0, 1.0, "Map style tint, red"),
    "pl_modelled_water_map_green": (0.18, 0.0, 1.0, "Map style tint, green"),
    "pl_modelled_water_map_blue": (0.24, 0.0, 1.0, "Map style tint, blue"),
    "pl_water_reflection": (0.08, 0.0, 1.0, "Strength of sun and sky reflections on the sea (1 = physical, lower tames the glare)"),
    "pl_water_roughness": (0.3, 0.0, 1.0, "Sea surface roughness: higher spreads the sun's reflection (waves)"),
    "pl_water_opacity": (0.0, 0.0, 1.0, "Sea shell: 0 = clear (seafloor visible), 1 = opaque ocean"),
    "pl_water_k_red": (0.30, 0.0, 5.0, "Water absorption, red (1/m, true depth)"),
    "pl_water_k_green": (0.05, 0.0, 5.0, "Water absorption, green (1/m, true depth)"),
    "pl_water_k_blue": (0.02, 0.0, 5.0, "Water absorption, blue (1/m, true depth)"),
    "pl_seabed_ao_strength": (0.6, 0.0, 1.0, "Seafloor occlusion strength (needs --seabed-ao)"),
    "pl_seabed_ao_distance_m": (30.0, 0.0, 5000.0, "Seafloor occlusion search height (true m)"),
    "pl_flat_sea": (0.0, 0.0, 1.0, "1 = flatten the seafloor to the sea surface and colour by depth (no water shell needed)"),
    # atmosphere (seen by the camera only; does not change the lighting of the ground)
    "pl_atmosphere": (1.0, 0.0, 1.0, "1 = atmosphere glow and haze on, 0 = off"),
    "pl_atmo_strength": (1.0, 0.0, 5.0, "Brightness of the scattered light in the air (1 = single scattering)"),
    "pl_atmo_nadir_haze": (0.0, 0.0, 1.0, "Haze looking straight down: 0 = none (surface colours exactly as approved), 1 = physical"),
    "pl_atmo_clear": (3.0, 0.0, 20.0, "Clear core: haze fades in only where the view crosses this many extra air masses (3 = about 75 deg from straight down)"),
    "pl_atmo_thickness": (1.0, 0.2, 5.0, "Scale heights x this: above 1 widens the glow band at the horizon"),
    "pl_atmo_density": (1.0, 0.0, 5.0, "Air (Rayleigh, blue) amount x this"),
    "pl_atmo_haze": (1.0, 0.0, 10.0, "Aerosol (dust, haze; whitish, glows round the sun) amount x this"),
    "pl_atmo_ozone": (1.0, 0.0, 5.0, "Ozone amount x this: absorbs orange light, keeps the limb and twilight blue"),
    "pl_atmo_multiple": (0.5, 0.0, 5.0, "Multiple-scattering fill: pale blue haze where the air is thick (horizon, limb)"),
    "pl_airglow": (0.0, 0.0, 10.0, "Faint green airglow line on the night-side limb (0 = off; real airglow is far fainter than day)"),
    # clouds
    "pl_clouds": (1.0, 0.0, 1.0, "1 = clouds on, 0 = off"),
    "pl_cloud_cover": (0.10, 0.0, 1.0, "Fraction of the globe under cloud (0.10 leaves about 90% of the surface in view)"),
    "pl_cloud_opacity": (0.9, 0.0, 1.0, "How fully a thick cloud hides the ground"),
    "pl_cloud_wisp": (1.0, 0.0, 3.0, "How much thin cloud breaks into wisps and small cells (0 = smooth edges)"),
    "pl_cloud_softness": (0.03, 0.002, 0.3, "Cloud edges: higher = softer, wispier"),
    "pl_cloud_scale": (3.0, 0.5, 20.0, "Cloud pattern scale: higher = smaller cloud systems"),
    "pl_cloud_pattern": (1.0, 0.0, 3.0, "Strength of the real latitude pattern (cloudy equator and storm tracks, clear subtropics)"),
    "pl_cloud_height_km": (6.0, 0.5, 20.0, "Cloud layer height above the regional ground (true km; the ground itself is exaggerated)"),
    "pl_cloud_drift_deg": (0.3, -30.0, 30.0, "Eastward drift of the cloud field per ka (= per frame), degrees"),
    "pl_cloud_evolve": (0.04, 0.0, 2.0, "How fast clouds re-form per ka (= per frame)"),
    "pl_cirrus": (1.0, 0.0, 3.0, "Thin high streaks of cirrus x this (0 = none)"),
    "pl_cloud_albedo": (0.85, 0.0, 1.0, "Cloud top brightness (albedo)"),
    "pl_cloud_shadow": (0.6, 0.0, 1.0, "Darkness of cloud shadows on the ground (0 = no shadows)"),
    # sky
    "pl_stars": (1.0, 0.0, 1.0, "1 = star background on, 0 = off (true exposure for the sunlit Earth shows no stars)"),
    "pl_star_brightness": (3.0, 0.0, 1000.0, "Star brightness (a long-exposure look; physical is far darker)"),
    "pl_star_precession": (1.0, 0.0, 1.0, "1 = turn the sky for precession of Earth's axis at each age, 0 = today's sky at every age"),
    "pl_star_rotation_deg": (0.0, 0.0, 360.0, "Sidereal angle: set by the build so the sun sits at its place among the stars"),
    "pl_obliquity_deg": (23.44, 21.0, 25.0, "Tilt of Earth's axis used for the sky"),
    "pl_sky_day_only": (1.0, 0.0, 1.0, "1 = skylight only from the sunlit sky, so the night side is dark; 0 = skylight everywhere (older look)"),
    "pl_sun_disk": (1.0, 0.0, 1.0, "1 = the sun's disk shows when it is in the frame"),
    "pl_sun_x": (0.0, -100.0, 100.0, "Sun direction (driven by PL_Sun)"),
    "pl_sun_y": (0.0, -100.0, 100.0, "Sun direction (driven by PL_Sun)"),
    "pl_sun_z": (1.0, -100.0, 100.0, "Sun direction (driven by PL_Sun)"),
    # lens
    "pl_glow_threshold": (2.5, 0.0, 1.0e5, "Only pixels brighter than this glow (above the label and the brightest ground)"),
    "pl_glow_max": (12.0, 0.0, 1.0e5, "Brightest value fed into the glow (keeps the sun's halo lens-sized)"),
    "pl_glow_strength": (0.6, 0.0, 5.0, "Strength of the glow round the sun, its glint and bright stars"),
    "pl_glow_size": (0.6, 0.0, 1.0, "Size of that glow"),
    "pl_glow_dispersion": (0.03, 0.0, 1.0, "Colour fringing of the glow, like a real lens (0 = none)"),
}


def set_scene_props(scene):
    for k, (v, lo, hi, desc) in SCENE_PROPS.items():
        scene[k] = float(v)
        ui = scene.id_properties_ui(k)
        ui.update(min=lo, max=hi, description=desc)


def bake_curve(scene, csv_path, frames_per_kyr=1, start_ka=None, end_ka=None):
    """
    Keyframe the timeline from a sea-level CSV (columns age_ka, sea_level_m).

    Frame 1 is the oldest age and time runs forward to the youngest, at
    frames_per_kyr frames per kyr.  Each CSV row is keyed at its exact
    (possibly fractional) frame, so sub-kyr rows such as the 19 ka dip are
    kept rather than rounded away.  All keys are LINEAR: Bezier keys would
    overshoot sharp features.
    """
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["age_ka"]), float(r["sea_level_m"])))
    rows.sort()
    if start_ka is not None:
        rows = [r for r in rows if r[0] <= start_ka]
    if end_ka is not None:
        rows = [r for r in rows if r[0] >= end_ka]
    ages = [r[0] for r in rows]
    if len(set(ages)) != len(ages):
        raise SystemExit(f"{csv_path}: duplicate ages")
    oldest, youngest = rows[-1][0], rows[0][0]

    def frame_of(age):
        return 1.0 + (oldest - age) * frames_per_kyr

    for k in ("pl_time_ka", "pl_sea_level_m"):
        if scene.animation_data and scene.animation_data.action:
            for fc in _fcurves(scene.animation_data):
                if fc.data_path == f'["{k}"]':
                    fc.keyframe_points.clear()
    for age in (oldest, youngest):
        scene["pl_time_ka"] = age
        scene.keyframe_insert('["pl_time_ka"]', frame=frame_of(age))
    for age, sl in rows:
        scene["pl_sea_level_m"] = sl
        scene.keyframe_insert('["pl_sea_level_m"]', frame=frame_of(age))
    for fc in _fcurves(scene.animation_data):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.extrapolation = "CONSTANT"
    scene.frame_start = 1
    scene.frame_end = int(round(frame_of(youngest)))
    scene["pl_curve_source"] = os.path.basename(csv_path)
    scene["pl_frames_per_kyr"] = frames_per_kyr


def _fcurves(ad):
    act = ad.action
    try:  # Blender 4.4+ layered actions
        out = []
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
        if out:
            return out
    except AttributeError:
        pass
    return list(getattr(act, "fcurves", []))


def latlon_vec(lat, lon, r=1.0):
    la, lo = math.radians(lat), math.radians(lon)
    return (r * math.cos(la) * math.cos(lo), r * math.cos(la) * math.sin(lo), r * math.sin(la))


def aim(ob, target=(0, 0, 0)):
    from mathutils import Vector
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def tilt_camera(cam, tilt_deg, heading_deg):
    """Point the camera tilt_deg away from straight down, towards a compass heading, horizon level."""
    from mathutils import Matrix, Vector
    up = cam.location.normalized()
    north = (Vector((0, 0, 1)) - up * up.z).normalized()
    east = north.cross(up).normalized()
    h = math.radians(heading_deg)
    along = (north * math.cos(h) + east * math.sin(h)).normalized()
    t = math.radians(tilt_deg)
    d = (-up * math.cos(t) + along * math.sin(t)).normalized()
    y = (up - d * up.dot(d)).normalized()
    x = y.cross(-d).normalized()
    cam.rotation_euler = Matrix((x, y, -d)).transposed().to_euler()


def setup_camera_light(scene, look_lat, look_lon, alt_km, sun_lat, sun_lon, lens_mm):
    cam = bpy.data.objects.get("PL_Camera")
    if cam is None:
        cam = bpy.data.objects.new("PL_Camera", bpy.data.cameras.new("PL_Camera"))
        scene.collection.objects.link(cam)
    cam.data.lens = lens_mm
    cam.data.clip_start = 0.01
    cam.data.clip_end = 1000.0
    cam.location = latlon_vec(look_lat, look_lon, R_BU + alt_km / 1000.0)
    aim(cam)
    scene.camera = cam
    sun = bpy.data.objects.get("PL_Sun")
    if sun is None:
        sun = bpy.data.objects.new("PL_Sun", bpy.data.lights.new("PL_Sun", "SUN"))
        scene.collection.objects.link(sun)
    sun.data.energy = math.pi     # an albedo of x shows as x with the sun overhead
    sun.data.angle = math.radians(0.53)
    sun.location = latlon_vec(sun_lat, sun_lon, 30.0)
    aim(sun)
    return cam, sun


# ----------------------------------------------------------------------------
# atmosphere, clouds, stars, sun disk and lens glow
# ----------------------------------------------------------------------------
#
# The atmosphere is a shell whose surface shader works out, for each camera
# ray, how much air the ray crosses on its way to the ground (or past the
# limb) in an exponential atmosphere (Rayleigh scale height 8 km, aerosol
# 1.2 km), using Schuler's 2012 approximation of the Chapman function.  It
# adds the single-scattered sunlight along that path (Rayleigh and
# Cornette-Shanks aerosol phase functions, with the sunlight itself reddened
# by its own path through the air, so the terminator glows orange) and dims
# what lies behind by the path's transmittance.  Nothing is ray-marched, so it
# costs almost nothing and has no noise.  Straight down, the haze is scaled by
# pl_atmo_nadir_haze, so the approved surface colours are unchanged when it is
# 0 and nearly unchanged at the default.
# Only camera rays see the shell; shadow and light rays pass straight through,
# so the lighting of the ground is not changed.

RAYLEIGH_TAU = (0.046, 0.108, 0.265)   # vertical optical depth at 680/550/440 nm
OZONE_TAU = (0.020, 0.035, 0.001)       # Chappuis band, vertical (makes the limb and twilight blue)
MIE_TAU = 0.03                          # clear-sky aerosol optical depth
MIE_G = 0.76
MIE_ALBEDO = 0.9
SUN_RADIUS_RAD = math.radians(0.2665)
SKY_RGB = (0.45, 0.6, 0.85)
SKY_STRENGTH = 0.45


def _vexp_neg(b, v):
    return b.vmath("POWER", (math.e, math.e, math.e), b.vmath("SCALE", v, scale=-1.0))


def _smooth(b, v, lo, hi):
    return b.maprange(v, lo, hi, 0.0, 1.0, clamp=True, smooth=True)


def sun_dir_socket(b):
    return b.vmath("NORMALIZE", b.comb(b.attr("pl_sun_x"), b.attr("pl_sun_y"), b.attr("pl_sun_z")))


def build_atmosphere_material():
    mat = bpy.data.materials.get("PL_Atmosphere") or bpy.data.materials.new("PL_Atmosphere")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    b = NB(t)
    Rk = R_EARTH_M / 1000.0
    geo = b.node("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    D = b.vmath("SCALE", geo.outputs["Incoming"], scale=-1.0)      # view ray direction
    S = sun_dir_socket(b)
    k = b.mx(b.attr("pl_atmo_thickness"), 0.05)
    HR, HM = b.mul(8.0, k), b.mul(1.2, k)
    tstar = b.mul(b.vmath("DOT_PRODUCT", P, D), -1.0)              # to the ray's closest approach
    Pc = b.vmath("ADD", P, b.vmath("SCALE", D, scale=tstar))
    bk = b.mul(b.vmath("LENGTH", Pc), 1000.0)                      # closest approach radius, km
    hit = b.math("LESS_THAN", bk, Rk)                              # ray meets the ground
    mu_g = b.math("SQRT", b.mx(b.sub(1.0, b.math("POWER", b.div(bk, Rk), 2.0)), 0.0))
    hb = b.mx(b.sub(bk, Rk), 0.0)
    nadir = b.attr("pl_atmo_nadir_haze")

    def chapman_c(H):
        return b.math("SQRT", b.div(math.pi * Rk / 2.0, H))

    def view_column(H):
        """air crossed by the view ray, in units of the vertical column"""
        c = chapman_c(H)
        ch = b.div(c, b.add(b.mul(b.sub(c, 1.0), mu_g), 1.0))
        # keep the inner disc clear: below pl_atmo_clear extra air masses the
        # haze fades in smoothly from pl_atmo_nadir_haze to the full amount
        ramp = _smooth(b, ch, 1.0, b.add(1.0, b.attr("pl_atmo_clear")))
        ground = b.mul(ch, b.add(nadir, b.mul(b.sub(1.0, nadir), ramp)))
        limb = b.mul(b.mul(2.0, c), b.math("EXPONENT", b.div(b.mul(hb, -1.0), H)))
        return b.add(limb, b.mul(hit, b.sub(ground, limb)))

    dens = b.attr("pl_atmo_density")
    haze = b.attr("pl_atmo_haze")
    tauR = b.vmath("SCALE", RAYLEIGH_TAU, scale=b.mul(dens, view_column(HR)))
    tauM = b.mul(b.mul(MIE_TAU, haze), view_column(HM))
    tauT = b.vmath("ADD", tauR, tauM)
    # Ozone is left out of the view path: over land near the horizon it tints
    # the ground purple, which photographs don't show (multiple scattering
    # fills it in).  It stays in the sunlight path, for the blue twilight band.
    T_air = _vexp_neg(b, tauT)
    T = T_air
    oz = b.attr("pl_atmo_ozone")

    # where the light is scattered: the ground point, or the limb's tangent point
    tq = b.sub(tstar, b.mul(mu_g, R_BU))
    Q = b.vmath("ADD", P, b.vmath("SCALE", D, scale=tq))
    nQ = b.vmath("NORMALIZE", Q)
    hQ = b.mx(b.sub(b.mul(b.vmath("LENGTH", Q), 1000.0), Rk), 0.0)
    mu_s = b.vmath("DOT_PRODUCT", nQ, S)
    mu_sp = b.mx(mu_s, 0.0)

    def sun_column(H):
        c = chapman_c(H)
        ch = b.div(c, b.add(b.mul(b.sub(c, 1.0), mu_sp), 1.0))
        # taken one scale height up, where most of the light on a slant path
        # is scattered; at the ground point itself it would over-redden
        return b.mul(ch, b.math("EXPONENT", b.sub(b.div(b.mul(hQ, -1.0), H), 1.0)))

    tauS = b.vmath("ADD", b.vmath("SCALE", RAYLEIGH_TAU, scale=b.mul(dens, sun_column(HR))),
                   b.mul(b.mul(MIE_TAU, haze), sun_column(HM)))
    o_sun = b.div(1.0, b.math("SQRT", b.add(b.mul(mu_sp, mu_sp), 50.0 / Rk)))
    tauS = b.vmath("ADD", tauS, b.vmath("SCALE", OZONE_TAU, scale=b.mul(oz, o_sun)))
    Ts = _vexp_neg(b, tauS)
    # Earth's shadow: the air above a point stays lit a little past sunset
    dip = b.math("SQRT", b.div(b.mul(2.0, b.add(hQ, b.mul(0.5, HR))), Rk))
    lit = b.maprange(mu_s, b.sub(-0.02, dip), 0.03, 0.0, 1.0, clamp=True, smooth=True)

    cos_t = b.vmath("DOT_PRODUCT", D, S)
    c2 = b.add(1.0, b.mul(cos_t, cos_t))
    pR = b.mul(3.0 / (16.0 * math.pi), c2)
    g = MIE_G
    pM = b.div(b.mul(3.0 / (8.0 * math.pi) * (1 - g * g) / (2 + g * g), c2),
               b.math("POWER", b.sub(1 + g * g, b.mul(2 * g, cos_t)), 1.5))
    scat = b.vmath("ADD", b.vmath("SCALE", tauR, scale=pR), b.vmath("SCALE", (1.0, 1.0, 1.0),
                                                                     scale=b.mul(b.mul(tauM, MIE_ALBEDO), pM)))
    frac = b.vmath("DIVIDE", scat, b.vmath("ADD", tauT, (1e-6, 1e-6, 1e-6)))
    L = b.vmath("MULTIPLY", frac, b.vmath("SUBTRACT", (1.0, 1.0, 1.0), T_air))
    L = b.vmath("MULTIPLY", L, Ts)
    # multiple scattering, roughly: light scattered more than once fills in
    # what extinction removes with a pale blue haze, so far clouds and land
    # near the horizon read blue-white rather than sunset-tan
    ms = b.vmath("MULTIPLY", (0.06, 0.075, 0.095), b.vmath("SUBTRACT", (1.0, 1.0, 1.0), T_air))
    L = b.vmath("ADD", L, b.vmath("SCALE", ms, scale=b.attr("pl_atmo_multiple")))
    L = b.vmath("SCALE", L, scale=b.mul(b.mul(math.pi, b.attr("pl_atmo_strength")), lit))
    # airglow: the faint green line seen on the night-side limb from orbit
    ag = b.mul(b.mul(b.attr("pl_airglow"), b.sub(1.0, lit)), b.sub(1.0, hit))
    ag = b.mul(ag, b.math("EXPONENT", b.mul(-0.5, b.math("POWER", b.div(b.sub(hb, b.mul(95.0, k)), b.mul(4.0, k)), 2.0))))
    L = b.vmath("ADD", L, b.vmath("SCALE", (0.006, 0.02, 0.008), scale=ag))

    em = b.node("ShaderNodeEmission")
    b.feed(em.inputs["Color"], L)
    em.inputs["Strength"].default_value = 1.0
    tr = b.node("ShaderNodeBsdfTransparent")
    b.feed(tr.inputs["Color"], T)
    air = b.node("ShaderNodeAddShader")
    b.feed(air.inputs[0], em.outputs[0])
    b.feed(air.inputs[1], tr.outputs[0])
    clear = b.node("ShaderNodeBsdfTransparent")
    lp = b.node("ShaderNodeLightPath")
    on = b.mul(b.mul(lp.outputs["Is Camera Ray"], b.sub(1.0, geo.outputs["Backfacing"])), b.attr("pl_atmosphere"))
    mix = b.node("ShaderNodeMixShader")
    b.feed(mix.inputs[0], on)
    b.feed(mix.inputs[1], clear.outputs[0])
    b.feed(mix.inputs[2], air.outputs[0])
    out = b.node("ShaderNodeOutputMaterial")
    b.feed(out.inputs["Surface"], mix.outputs[0])
    return mat


# Cloud cover: threshold of the cloud field that leaves the given fraction of
# the globe (area-weighted) cloudy.  Measured from the shader's own field
# (equirectangular render of the field over frames 1, 30, 60 and 101).
CLOUD_THR_SHIFT = 2.5
CLOUD_COVER_TABLE = [(0.0, 0.83), (0.02, 0.668), (0.05, 0.6375), (0.1, 0.609), (0.2, 0.575),
                     (0.3, 0.550), (0.5, 0.510), (0.7, 0.469), (0.9, 0.410), (1.0, 0.20)]


def build_cloud_material():
    mat = bpy.data.materials.get("PL_Clouds") or bpy.data.materials.new("PL_Clouds")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    b = NB(t)
    P = b.node("ShaderNodeTexCoord").outputs["Object"]
    n = b.vmath("NORMALIZE", P)
    age = b.attr("pl_time_ka")
    # drift: the whole field turns slowly eastward, one step per ka
    rot = b.node("ShaderNodeVectorRotate", rotation_type="Z_AXIS")
    b.feed(rot.inputs["Vector"], n)
    b.feed(rot.inputs["Angle"], b.mul(age, b.mul(b.attr("pl_cloud_drift_deg"), -math.pi / 180.0)))
    nr = rot.outputs["Vector"]
    W = b.mul(age, b.attr("pl_cloud_evolve"))
    # swirls: warp the coordinates by a larger, slower noise
    warp = b.node("ShaderNodeTexNoise", noise_dimensions="4D")
    b.feed(warp.inputs["Vector"], nr)
    b.feed(warp.inputs["W"], b.add(b.mul(W, 0.5), 11.3))
    warp.inputs["Scale"].default_value = 1.6
    warp.inputs["Detail"].default_value = 2.0
    wv = b.vmath("SUBTRACT", warp.outputs["Color"], (0.5, 0.5, 0.5))
    nw = b.vmath("ADD", nr, b.vmath("SCALE", wv, scale=0.55))
    # weather systems (large, smooth) carrying cloud fields (small, cellular)
    big = b.node("ShaderNodeTexNoise", noise_dimensions="4D")
    b.feed(big.inputs["Vector"], nw)
    b.feed(big.inputs["W"], W)
    b.feed(big.inputs["Scale"], b.attr("pl_cloud_scale"))
    big.inputs["Detail"].default_value = 3.0
    big.inputs["Roughness"].default_value = 0.5
    small = b.node("ShaderNodeTexNoise", noise_dimensions="4D")
    b.feed(small.inputs["Vector"], nw)
    b.feed(small.inputs["W"], b.add(W, 5.1))
    b.feed(small.inputs["Scale"], b.mul(b.attr("pl_cloud_scale"), 7.0))
    small.inputs["Detail"].default_value = 10.0
    small.inputs["Roughness"].default_value = 0.62
    small.inputs["Lacunarity"].default_value = 2.2
    d = b.add(b.mul(0.65, big.outputs["Fac"]), b.mul(0.35, small.outputs["Fac"]))
    d = b.add(d, b.mul(0.5, b.sub(b.mul(0.65, big.outputs["Fac"]), 0.325)))   # more contrast at large scale
    # where clouds form: ITCZ near 6 N and the storm tracks near 55-60 deg;
    # the subtropical highs near 25 deg are clearer (MODIS cloud climatology)
    lat = b.mul(b.math("ARCSINE", b.sep(n)[2]), 180.0 / math.pi)
    alat = b.abs(lat)

    def gauss(x, mu, s):
        return b.math("EXPONENT", b.mul(-0.5, b.math("POWER", b.div(b.sub(x, mu), s), 2.0)))

    prof = b.add(b.add(b.mul(0.6, gauss(lat, 6.0, 8.0)), b.mul(0.5, gauss(alat, 58.0, 13.0))),
                 b.mul(-0.5, gauss(alat, 25.0, 9.0)))
    dd = b.add(d, b.mul(b.attr("pl_cloud_pattern"), b.mul(0.06, prof)))
    # cover fraction -> threshold
    fc = b.node("ShaderNodeFloatCurve")
    b.feed(fc.inputs["Value"], b.clamp(b.attr("pl_cloud_cover"), 0.0, 1.0))
    cm = fc.mapping
    cm.clip_min_y, cm.clip_max_y = 0.0, 1.0
    cv = cm.curves[0]
    pts = CLOUD_COVER_TABLE or [(0.0, 0.80), (0.5, 0.50), (1.0, 0.20)]
    while len(cv.points) > 2:
        cv.points.remove(cv.points[-1])
    cv.points[0].location = pts[0]
    cv.points[1].location = pts[-1]
    for p in pts[1:-1]:
        cv.points.new(*p)
    cm.update()
    soft = b.attr("pl_cloud_softness")
    thr = b.sub(fc.outputs["Value"], b.mul(CLOUD_THR_SHIFT, soft))
    core = _smooth(b, dd, thr, b.add(thr, b.mul(3.0, soft)))
    thick = _smooth(b, dd, thr, b.add(thr, b.mul(6.0, soft)))
    # thin parts break into wisps and small cells; thick parts stay solid
    fine = b.node("ShaderNodeTexNoise", noise_dimensions="4D")
    b.feed(fine.inputs["Vector"], b.vmath("ADD", nw, b.vmath("SCALE", wv, scale=0.6)))
    b.feed(fine.inputs["W"], b.add(W, 9.4))
    b.feed(fine.inputs["Scale"], b.mul(b.attr("pl_cloud_scale"), 30.0))
    fine.inputs["Detail"].default_value = 6.0
    fine.inputs["Roughness"].default_value = 0.7
    brk = b.clamp(b.add(b.mul(b.sub(fine.outputs["Fac"], 0.5), b.mul(4.0, b.attr("pl_cloud_wisp"))),
                        b.mul(core, 2.2)), 0.0, 1.0)
    alpha = b.mul(b.mul(core, brk), b.add(0.55, b.mul(0.45, thick)))
    # cirrus: thin streaks stretched east-west
    ci = b.node("ShaderNodeTexNoise", noise_dimensions="4D")
    nw2 = b.vmath("ADD", nr, b.vmath("SCALE", wv, scale=1.4))
    b.feed(ci.inputs["Vector"], b.vmath("MULTIPLY", nw2, (4.0, 4.0, 9.0)))
    b.feed(ci.inputs["W"], b.add(W, 3.7))
    ci.inputs["Scale"].default_value = 1.0
    ci.inputs["Detail"].default_value = 6.0
    ci.inputs["Roughness"].default_value = 0.55
    cthr = b.sub(thr, 0.0)
    near = _smooth(b, big.outputs["Fac"], 0.5, 0.62)          # cirrus near weather systems
    calpha = b.mul(b.mul(_smooth(b, ci.outputs["Fac"], b.add(cthr, 0.04), b.add(cthr, 0.16)), near),
                   b.mul(0.22, b.attr("pl_cirrus")))
    alpha = b.sub(1.0, b.mul(b.sub(1.0, alpha), b.sub(1.0, calpha)))
    alpha = b.mul(b.mul(alpha, b.attr("pl_cloud_opacity")), b.attr("pl_clouds"))
    # look: bright white tops with a little relief and light through thin parts
    bump = b.node("ShaderNodeBump")
    b.feed(bump.inputs["Height"], thick)
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.004
    alb = b.attr("pl_cloud_albedo")
    diff = b.node("ShaderNodeBsdfDiffuse")
    b.feed(diff.inputs["Color"], b.comb(alb, alb, alb))
    b.feed(diff.inputs["Normal"], bump.outputs["Normal"])
    trl = b.node("ShaderNodeBsdfTranslucent")
    b.feed(trl.inputs["Color"], b.comb(alb, alb, alb))
    body = b.node("ShaderNodeMixShader")
    body.inputs[0].default_value = 0.2
    b.feed(body.inputs[1], diff.outputs[0])
    b.feed(body.inputs[2], trl.outputs[0])
    lp = b.node("ShaderNodeLightPath")
    # shadows on the ground can be lighter than the cloud itself
    fac = b.mul(alpha, b.add(1.0, b.mul(lp.outputs["Is Shadow Ray"], b.sub(b.attr("pl_cloud_shadow"), 1.0))))
    clear = b.node("ShaderNodeBsdfTransparent")
    mix = b.node("ShaderNodeMixShader")
    b.feed(mix.inputs[0], fac)
    b.feed(mix.inputs[1], clear.outputs[0])
    b.feed(mix.inputs[2], body.outputs[0])
    out = b.node("ShaderNodeOutputMaterial")
    b.feed(out.inputs["Surface"], mix.outputs[0])
    # height: pl_cloud_height_km (true km) above the regional mean ground,
    # which is raised by the vertical exaggeration like the relief, so the
    # layer drapes over high country instead of being cut by it, and sits
    # only a few km above the sea at the limb, as in photographs from orbit
    eg = "PL Elevation Smooth" if "PL Elevation Smooth" in bpy.data.node_groups else "PL Elevation"
    el = b.node("ShaderNodeGroup", label="regional ground height")
    el.node_tree = bpy.data.node_groups[eg]
    b.feed(el.inputs["Direction"], P)
    b.feed(el.inputs["Band"], b.attr("pl_seam_band_texels"))
    loc = b.node("ShaderNodeGroup", label="local ground height")
    loc.node_tree = bpy.data.node_groups["PL Elevation"]
    b.feed(loc.inputs["Direction"], P)
    b.feed(loc.inputs["Band"], b.attr("pl_seam_band_texels"))
    # never below the local peaks, so exaggerated islands and ridges don't
    # poke through the layer
    ground_m = b.mx(b.mx(el.outputs["Value"], loc.outputs["Value"]), b.sub(b.attr("pl_sea_level_m"), b.attr("pl_gia_uniform_m")))
    ground_m = b.add(ground_m, b.attr("pl_gia_uniform_m"))
    alt_m = b.add(b.mul(ground_m, b.attr("pl_vertical_exaggeration")), b.mul(b.attr("pl_cloud_height_km"), 1000.0))
    r_t = b.mul(R_BU, b.add(1.0, b.div(alt_m, R_EARTH_M)))
    vd = b.node("ShaderNodeVectorDisplacement", space="OBJECT")
    b.feed(vd.inputs["Vector"], b.vmath("SUBTRACT", b.vmath("SCALE", n, scale=r_t), P))
    vd.inputs["Midlevel"].default_value = 0.0
    vd.inputs["Scale"].default_value = 1.0      # Blender's default is 0.01
    b.feed(out.inputs["Displacement"], vd.outputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"
    # AOV with the raw field, used to calibrate CLOUD_COVER_TABLE
    aov = b.node("ShaderNodeOutputAOV")
    aov.aov_name = "pl_cloud_field"
    b.feed(aov.inputs["Value"], dd)
    return mat


def load_stars(tiles_dir):
    p = os.path.join(tiles_dir, "stars.exr")
    if not os.path.exists(p):
        return None, None
    img = bpy.data.images.load(p, check_existing=True)
    img.name = "PL_stars"
    img.colorspace_settings.name = "Linear Rec.709"
    meta = {}
    mp = os.path.join(tiles_dir, "stars.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    return img, meta


def star_rotation_deg(sun_lat, sun_lon, obliquity=23.44):
    """
    Sidereal angle that puts the sun (given by its sub-solar point) at its
    right place among the stars: the sun's declination is its sub-solar
    latitude, its ecliptic longitude follows from that (northern-spring side),
    and the Earth-fixed longitude it sits over fixes the Earth's rotation.
    """
    e = math.radians(obliquity)
    s = max(-1.0, min(1.0, math.sin(math.radians(sun_lat)) / math.sin(e)))
    lam = math.asin(s)
    ra = math.atan2(math.cos(e) * math.sin(lam), math.cos(lam))
    return (math.degrees(ra) - sun_lon) % 360.0


def setup_world(scene, stars_img):
    world = scene.world or bpy.data.worlds.new("PL_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    b = NB(nt)
    # Space looks black to the camera, but the ground also gets soft blue
    # skylight (about 14% of the sun), so shadowed slopes are dark, not
    # solid black specks.
    # Skylight.  With pl_sky_day_only = 1 (default) it comes from PL_Skylight,
    # a hemisphere-wide lamp centred on the sun: a sunlit horizontal surface
    # gets the same light as from the old uniform sky (about 14% of the sun),
    # but the planet itself shadows it, so the night side is dark.  Mirror
    # rays (water) still see a blue sky on the sunlit side.  With 0, the old
    # uniform sky lights everything, including the night side.
    v = b.vmath("NORMALIZE", b.vmath("SCALE", b.node("ShaderNodeNewGeometry").outputs["Incoming"], scale=-1.0))
    S = sun_dir_socket(b)
    lpk = b.node("ShaderNodeLightPath")
    day_only = b.attr("pl_sky_day_only")
    dayw = _smooth(b, b.vmath("DOT_PRODUCT", v, S), -0.1, 0.2)
    w_gloss = b.add(b.sub(1.0, day_only), b.mul(day_only, dayw))
    w = b.add(b.mul(lpk.outputs["Is Glossy Ray"], w_gloss),
              b.mul(b.sub(1.0, lpk.outputs["Is Glossy Ray"]), b.sub(1.0, day_only)))
    sky = b.node("ShaderNodeBackground")
    sky.inputs["Color"].default_value = SKY_RGB + (1.0,)
    b.feed(sky.inputs["Strength"], b.mul(SKY_STRENGTH, w))
    col = b.comb(0.0, 0.0, 0.0)            # space is black
    if stars_img is not None:
        # Earth-fixed direction -> J2000 equatorial: turn by the sidereal angle,
        # and (optional) undo precession of the axis about the ecliptic pole
        def rot(vec, axis, ang):
            r = b.node("ShaderNodeVectorRotate", rotation_type=axis)
            b.feed(r.inputs["Vector"], vec)
            b.feed(r.inputs["Angle"], ang)
            return r.outputs["Vector"]
        deg = math.pi / 180.0
        eps = b.mul(b.attr("pl_obliquity_deg"), deg)
        q = rot(v, "Z_AXIS", b.mul(b.attr("pl_star_rotation_deg"), deg))
        q = rot(q, "X_AXIS", b.mul(eps, -1.0))
        q = rot(q, "Z_AXIS", b.mul(b.mul(b.attr("pl_time_ka"), b.attr("pl_star_precession")),
                                   13.97 * deg))     # 50.29"/yr general precession
        q = rot(q, "X_AXIS", eps)
        x, y, z = b.sep(q)
        u = b.math("FRACT", b.div(b.math("ARCTAN2", y, x), 2 * math.pi))
        w = b.add(0.5, b.div(b.math("ARCSINE", b.clamp(z, -1.0, 1.0)), math.pi))
        tex = b.node("ShaderNodeTexImage", interpolation="Cubic", extension="REPEAT")
        tex.image = stars_img
        b.feed(tex.inputs["Vector"], b.comb(u, w, 0.0))
        starc = b.vmath("SCALE", tex.outputs["Color"],
                        scale=b.mul(b.attr("pl_star_brightness"), b.attr("pl_stars")))
        col = b.vmath("ADD", col, starc)
    # the sun's disk (the sun lamp itself is invisible to the camera), with
    # limb darkening; radiance chosen so its irradiance matches the lamp (pi)
    ang = b.div(b.vmath("DISTANCE", v, S), SUN_RADIUS_RAD)
    disk = b.sub(1.0, _smooth(b, ang, 0.97, 1.03))
    mu = b.math("SQRT", b.mx(b.sub(1.0, b.mul(ang, ang)), 0.0))
    limb = b.sub(1.0, b.mul(0.6, b.sub(1.0, mu)))
    L_sun = 1.0 / (SUN_RADIUS_RAD ** 2) / 0.8         # /0.8: mean of the limb darkening
    sun_rad = b.mul(b.mul(disk, limb), b.mul(L_sun, b.attr("pl_sun_disk")))
    col = b.vmath("ADD", col, b.vmath("SCALE", (1.0, 0.98, 0.95), scale=sun_rad))
    space = b.node("ShaderNodeBackground")
    b.feed(space.inputs["Color"], col)
    space.inputs["Strength"].default_value = 1.0
    lp = b.node("ShaderNodeLightPath")
    mix = b.node("ShaderNodeMixShader")
    b.feed(mix.inputs["Fac"], lp.outputs["Is Camera Ray"])
    b.feed(mix.inputs[1], sky.outputs["Background"])
    b.feed(mix.inputs[2], space.outputs["Background"])
    wo = b.node("ShaderNodeOutputWorld")
    b.feed(wo.inputs["Surface"], mix.outputs["Shader"])


def _drive(owner, path, scene, prop, index=-1):
    fc = owner.driver_add(path, index) if index >= 0 else owner.driver_add(path)
    drv = fc.driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = scene
    var.targets[0].data_path = f'["{prop}"]'


def add_skylight_lamp(scene, sun):
    """Hemisphere skylight that follows the sun and is shadowed by the planet."""
    lamp = bpy.data.objects.get("PL_Skylight")
    if lamp is None:
        lamp = bpy.data.objects.new("PL_Skylight", bpy.data.lights.new("PL_Skylight", "SUN"))
        scene.collection.objects.link(lamp)
    lamp.data.color = SKY_RGB
    # 100 deg wide: shaded slopes on the day side still get blue fill, but
    # beyond about 50 deg past the terminator nothing of it is above the horizon
    lamp.data.angle = math.radians(100.0)
    lamp.data.use_shadow = True
    for c in list(lamp.constraints):
        lamp.constraints.remove(c)
    cr = lamp.constraints.new("COPY_ROTATION")
    cr.target = sun
    lamp.location = sun.location
    # irradiance pi x 0.45 = the uniform sky's on a level surface; no glossy
    # contribution (the world gives water its sky reflection)
    lamp.data.energy = math.pi * SKY_STRENGTH
    lamp.data.specular_factor = 0.0
    try:
        lamp.data.driver_remove("energy")
    except TypeError:
        pass
    fc = lamp.data.driver_add("energy")
    drv = fc.driver
    drv.type = "SCRIPTED"
    var = drv.variables.new()
    var.name = "d"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = scene
    var.targets[0].data_path = '["pl_sky_day_only"]'
    drv.expression = f"{math.pi * SKY_STRENGTH:.6f} * d"     # a simple expression: runs without Python
    return lamp


def drive_sun_direction(scene, sun):
    """pl_sun_x/y/z follow the sun lamp (plain transform drivers, no Python)."""
    for axis, nm in zip("XYZ", ("pl_sun_x", "pl_sun_y", "pl_sun_z")):
        try:
            scene.driver_remove(f'["{nm}"]')
        except TypeError:
            pass
        fc = scene.driver_add(f'["{nm}"]')
        drv = fc.driver
        drv.type = "AVERAGE"
        var = drv.variables.new()
        var.type = "TRANSFORMS"
        var.targets[0].id = sun
        var.targets[0].transform_type = f"LOC_{axis}"
        var.targets[0].transform_space = "WORLD_SPACE"


def setup_lens_effects(scene):
    """
    Compositor: a bloom around very bright things only (the sun, its glint on
    water, bright stars), whose colour fringes slightly like a real lens.  The
    threshold sits above the on-screen label and the brightest ground, so they
    stay crisp.
    """
    name = "PL Lens Effects"
    if name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[name])
    ng = bpy.data.node_groups.new(name, "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    N = ng.nodes.new
    rl = N("CompositorNodeRLayers")
    rl.scene = scene
    gl = N("CompositorNodeGlare")
    gl.inputs["Type"].default_value = "Fog Glow"
    gl.inputs["Quality"].default_value = "High"
    # cap what feeds the glow, so the sun (tens of thousands of times brighter
    # than the ground) gives a lens-sized halo, not a veil over the frame
    gl.inputs["Clamp"].default_value = True
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ld = N("CompositorNodeLensdist")
    ng.links.new(gl.outputs["Glare"], ld.inputs["Image"])
    add = N("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    add.inputs["Factor"].default_value = 1.0
    ng.links.new(rl.outputs["Image"], add.inputs[6])
    ng.links.new(ld.outputs["Image"], add.inputs[7])
    go = N("NodeGroupOutput")
    ng.links.new(add.outputs[2], go.inputs[0])
    for sock, prop in ((gl.inputs["Threshold"], "pl_glow_threshold"),
                       (gl.inputs["Strength"], "pl_glow_strength"),
                       (gl.inputs["Size"], "pl_glow_size"),
                       (gl.inputs["Maximum"], "pl_glow_max"),
                       (ld.inputs["Dispersion"], "pl_glow_dispersion")):
        _drive(sock, "default_value", scene, prop)
    scene.compositing_node_group = ng
    scene.render.use_compositing = True
    scene.render.compositor_precision = "FULL"      # the sun's disk is far above half-float range
    if scene.cycles.device == "CPU":
        scene.render.compositor_device = "CPU"
    return ng


def add_sky_shells(scene, ve, subdiv, cloud_km=None, dicing_px=1.0):
    """
    Cloud shell draped over the exaggerated relief, atmosphere shell above
    everything (its shader treats the air analytically, so its radius only
    has to clear the highest relief and clouds).
    """
    scene["pl_cloud_height_km"] = 6.0 if cloud_km is None else float(cloud_km)
    top_km = max(11.5 * max(ve, 1.0) + scene["pl_cloud_height_km"] + 40.0, 150.0)
    made = {}
    for nm in ("PL_Clouds", "PL_Atmosphere"):
        old = bpy.data.objects.get(nm)
        if old:
            bpy.data.objects.remove(old)
    cl = make_cube_sphere("PL_Clouds", subdiv, R_BU)
    cmat = build_cloud_material()
    cl.data.materials.append(cmat)
    sag = R_BU * (1 - math.cos(math.pi / 4 / subdiv))
    cmat.max_vertex_displacement = sag + (11500.0 * max(ve, 1.0) + 1000.0 * scene["pl_cloud_height_km"]) / 1.0e6
    mod = cl.modifiers.new("PL_Adaptive", "SUBSURF")
    mod.subdivision_type = "SIMPLE"
    mod.levels = mod.render_levels = 1
    mod.use_adaptive_subdivision = True
    mod.adaptive_space = "PIXEL"
    mod.adaptive_pixel_size = max(2.0, dicing_px)     # fine enough to follow the peaks it rises over
    made["PL_Clouds"] = cl
    at = make_cube_sphere("PL_Atmosphere", subdiv, R_BU + top_km / 1000.0)
    at.data.materials.append(build_atmosphere_material())
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy",
                 "visible_transmission", "visible_volume_scatter"):
        setattr(at, attr, False)
    made["PL_Atmosphere"] = at
    scene["pl_atmo_top_km"] = top_km
    return made


def configure_render(scene, device, samples, res, dicing_px, use_cache):
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.samples = samples
    cy.use_denoising = True
    cy.dicing_rate = dicing_px
    cy.preview_dicing_rate = 4.0
    cy.offscreen_dicing_scale = 8.0
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.use_texture_cache = use_cache
    scene.render.use_auto_generate_texture_cache = use_cache
    # Standard (sRGB) like satellite true-colour products, so the calibrated
    # albedos show as their measured colours
    scene.view_settings.view_transform = "Standard"
    # camera rays cross the atmosphere, cloud and sea shells twice at the limb
    cy.transparent_max_bounces = max(cy.transparent_max_bounces, 16)
    if device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == device
        cy.device = "GPU"
    else:
        cy.device = "CPU"
    for nm in ("pl_height_above_sea_m", "pl_land", "pl_elevation_m", "pl_cloud_field"):
        vl = scene.view_layers[0]
        if nm not in vl.aovs:
            a = vl.aovs.add()
            a.name = nm
            a.type = "VALUE"


def _gn_input(mod, ident):
    """A geometry-nodes modifier input (Blender 5.x keeps them under .properties.inputs)."""
    props = getattr(mod, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        return getattr(props.inputs, ident)
    raise RuntimeError("this Blender version stores modifier inputs differently")


def add_time_label(scene, cam, res, corner="BOTTOM_LEFT", size_frac=0.028):
    """
    On-screen counter in the camera corner: "19.0 ka" and the sea level.

    Built with geometry nodes (Value to String -> String to Curves -> Fill),
    and fed from the scene's keyed pl_time_ka / pl_sea_level_m by plain
    single-property drivers.  No Python runs, so it updates in a file opened
    by double-click (scripts blocked), in F12 renders and in animations.
    """
    old = bpy.data.objects.get("PL_TimeLabel")
    if old:
        bpy.data.objects.remove(old)
    name = "PL Time Label"
    if name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[name])
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    s_t = g.interface.new_socket("Time ka", in_out="INPUT", socket_type="NodeSocketFloat")
    s_s = g.interface.new_socket("Sea level m", in_out="INPUT", socket_type="NodeSocketFloat")
    s_z = g.interface.new_socket("Size", in_out="INPUT", socket_type="NodeSocketFloat")
    s_z.default_value = 1.0
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = g.nodes.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")

    def join(socks):
        # multi-input sockets list the most recently linked string first,
        # so link in reverse to keep the reading order
        j = N("GeometryNodeStringJoin")
        for sk in reversed(socks):
            g.links.new(sk, j.inputs["Strings"])
        return j.outputs[0]

    def text(parts):
        """Join literal strings and numbers into one string, in order."""
        cur = None
        for part in parts:
            if isinstance(part, str):
                n = N("FunctionNodeInputString")
                n.string = part
                sock = n.outputs[0]
            else:
                src, dec = part
                n = N("FunctionNodeValueToString")
                g.links.new(gi.outputs[src], n.inputs["Value"])
                n.inputs["Decimals"].default_value = dec
                sock = n.outputs["String"]
            if cur is None:
                cur = sock
            else:
                cur = join([cur, sock])
        return cur

    nl = N("FunctionNodeInputSpecialCharacters").outputs["Line Break"]
    line1 = text([("Time ka", 1), " ka"])
    line2 = text(["sea level ", ("Sea level m", 0), " m"])
    s2c = N("GeometryNodeStringToCurves")
    g.links.new(join([line1, nl, line2]), s2c.inputs["String"])
    g.links.new(gi.outputs["Size"], s2c.inputs["Size"])
    real = N("GeometryNodeRealizeInstances")
    g.links.new(s2c.outputs["Curve Instances"], real.inputs["Geometry"])
    fill = N("GeometryNodeFillCurve")
    g.links.new(real.outputs[0], fill.inputs["Curve"])
    mat = bpy.data.materials.get("PL_Label") or bpy.data.materials.new("PL_Label")
    mat.use_nodes = True
    mt = mat.node_tree
    mt.nodes.clear()
    em = mt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1, 1, 1, 1)
    em.inputs["Strength"].default_value = 1.6
    mo = mt.nodes.new("ShaderNodeOutputMaterial")
    mt.links.new(em.outputs[0], mo.inputs["Surface"])
    sm = N("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    g.links.new(fill.outputs[0], sm.inputs["Geometry"])
    g.links.new(sm.outputs[0], go.inputs["Geometry"])

    me = bpy.data.meshes.new("PL_TimeLabel")
    ob = bpy.data.objects.new("PL_TimeLabel", me)
    scene.collection.objects.link(ob)
    mod = ob.modifiers.new("PL_TimeLabel", "NODES")
    mod.node_group = g
    for sock, prop in ((s_t, "pl_time_ka"), (s_s, "pl_sea_level_m")):
        fc = ob.driver_add(_gn_input(mod, sock.identifier).path_from_id("value"))
        drv = fc.driver
        drv.type = "AVERAGE"          # a plain property copy: no Python
        var = drv.variables.new()
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "SCENE"
        var.targets[0].id = scene
        var.targets[0].data_path = f'["{prop}"]'
    # place it in the frame corner, just in front of the camera
    d = 0.02                                          # BU in front of the lens
    half_w = d * (cam.data.sensor_width / 2) / cam.data.lens
    half_h = half_w * res[1] / res[0]
    size = size_frac * 2 * half_h
    _gn_input(mod, s_z.identifier).value = size
    margin = 0.03 * 2 * half_h
    ob.parent = cam
    ob.location = (-half_w + margin, -half_h + margin + 1.25 * size, -d)
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    cam.data.clip_start = min(cam.data.clip_start, d / 4)
    return ob


LOD_SWITCH_TEXT = '''\
# Switch the globe between tile levels (e.g. L2 for the viewport, L1/L0 to render).
# Edit LEVEL and press Alt+P.  The tiles folder is stored on the scene.
import bpy, json, os
LEVEL = "L2"
sc = bpy.context.scene
tiles = bpy.path.abspath(sc["pl_tiles_dir"])
meta = json.load(open(os.path.join(tiles, f"elev_{LEVEL}.json")))
name = f"PL_elev_{LEVEL}"
img = bpy.data.images.get(name)
if img is None:
    k = meta["k"]
    nums = [1001 + i + 10 * (f * k + j) for f in range(6) for j in range(k) for i in range(k)]
    img = bpy.data.images.load(os.path.join(tiles, f"elev_{LEVEL}.{nums[0]}.exr"))
    img.name = name; img.source = "TILED"
    img.filepath = os.path.join(tiles, f"elev_{LEVEL}.<UDIM>.exr")
    for u in nums:
        if not img.tiles.get(u): img.tiles.new(tile_number=u)
    img.colorspace_settings.name = "Non-Color"; img.reload()
g = bpy.data.node_groups["PL Elevation"]
for n in g.nodes:
    if n.type == "TEX_IMAGE": n.image = img
    if n.type == "GROUP" and n.node_tree.name == "PL EAC Coords":
        n.inputs["N"].default_value = meta["N"]; n.inputs["k"].default_value = meta["k"]
        n.inputs["Gutter"].default_value = meta["gutter"]
sc["pl_level"] = LEVEL
print("globe now uses", LEVEL)
'''


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True, help="folder with elev_<LEVEL>.json and tiles")
    ap.add_argument("--level", default="L1", help="tile level used by the material")
    ap.add_argument("--proxy", default=None, help="also register this level (e.g. L2) for the viewport")
    ap.add_argument("--curve", default=None, help="CSV with age_ka, sea_level_m")
    ap.add_argument("--frames-per-kyr", type=int, default=1)
    ap.add_argument("--subdiv", type=int, default=48, help="base mesh quads per cube-face edge")
    ap.add_argument("--dicing-px", type=float, default=1.0)
    ap.add_argument("--ve", type=float, default=10.0)
    ap.add_argument("--look", type=float, nargs=2, default=(-12.0, 130.0), metavar=("LAT", "LON"))
    ap.add_argument("--alt-km", type=float, default=14000.0)
    ap.add_argument("--lens", type=float, default=50.0)
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="tilt the camera this many degrees from straight down towards --heading, to see the horizon")
    ap.add_argument("--heading", type=float, default=90.0, help="compass direction of the tilt (90 = east)")
    ap.add_argument("--sun", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                    help="sub-solar point; default ~10 deg north-west of --look, so the view is lit "
                         "nearly overhead like a satellite mosaic")
    ap.add_argument("--device", default="CPU", choices=["CPU", "OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"])
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--texture-cache", action="store_true", help="enable Cycles texture cache (.tx)")
    ap.add_argument("--sea-level", type=float, default=None, help="fixed sea level (m) when no curve")
    ap.add_argument("--seam-band", type=float, default=None, help="cube-edge cross-fade (texels)")
    ap.add_argument("--no-ocean", action="store_true",
                    help="no water shell: flatten the sea and colour it by depth instead")
    ap.add_argument("--seabed-ao", action="store_true",
                    help="add ambient occlusion to the seafloor (costs render time)")
    ap.add_argument("--no-label", action="store_true", help="no on-screen ka / sea-level counter")
    ap.add_argument("--water-opacity", type=float, default=None)
    ap.add_argument("--river-width-scale", type=float, default=None,
                    help="rivers drawn this many times their true width (default 20, whole-globe; 1 for regional)")
    ap.add_argument("--no-atmosphere", action="store_true", help="no atmosphere shell")
    ap.add_argument("--no-clouds", action="store_true", help="no cloud shell")
    ap.add_argument("--no-lens-effects", action="store_true", help="no glow / colour fringing in the compositor")
    ap.add_argument("--cloud-cover", type=float, default=None, help="fraction of the globe under cloud (default 0.10)")
    ap.add_argument("--cloud-km", type=float, default=None,
                    help="cloud layer height above the regional ground, true km (default 6)")
    ap.add_argument("--fresh", action="store_true", help="start from an empty scene")
    ap.add_argument("--out", default=None, help="save .blend here")
    ap.add_argument("--render", default=None, help="render the current frame to this image")
    ap.add_argument("--frame", type=int, default=None)
    a = ap.parse_args(argv)

    if a.fresh:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # Blender's start-up Cube, Light and Camera: at this scale (1 unit =
    # 1000 km) the 1000 W start-up point light sits just above Europe and
    # makes a yellow-white glare there, so remove them.
    for nm, kind in (("Cube", "MESH"), ("Light", "LIGHT"), ("Camera", "CAMERA")):
        ob = bpy.data.objects.get(nm)
        if ob is not None and ob.type == kind:
            bpy.data.objects.remove(ob, do_unlink=True)
    tiles = os.path.abspath(a.tiles)
    elev_img, elev_meta = load_udim(tiles, f"elev_{a.level}")
    flood_stem = next((f"flood_{lv}" for lv in (a.level, "L1", "L2")
                       if os.path.exists(os.path.join(tiles, f"flood_{lv}.json"))), None)
    build_eac_group()
    if flood_stem:
        fimg, fmeta = load_udim(tiles, flood_stem)
        build_lookup_group("PL Flood Level", fimg, fmeta)
        print("using flood level layer", flood_stem)
    else:
        if "PL Flood Level" in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups["PL Flood Level"])
        print("no flood_*.json in the tiles folder: closed basins below sea level will show as water")
    if "PL Climate" in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups["PL Climate"])
    if "PL Elevation Smooth" in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups["PL Elevation Smooth"])
    smooth_stem = next((f"elev_{lv}" for lv in ("L2", "S") if lv != a.level
                        and os.path.exists(os.path.join(tiles, f"elev_{lv}.json"))), None)
    if smooth_stem:
        simg, smeta = load_udim(tiles, smooth_stem)
        build_lookup_group("PL Elevation Smooth", simg, smeta)
        print("regional mean elevation from", smooth_stem)
    clim = load_climate(tiles)
    if clim:
        build_climate_group(*clim)
        print("using climate layers", clim[0]["source"])
        if "PL Ground Colour" in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups["PL Ground Colour"])
        ground = load_ground_colour(tiles)
        if ground and "D" in clim[1]:
            build_ground_group(*ground)
            print("using ground colour", ground[0]["source"])
        if "PL Land Detail" in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups["PL Land Detail"])
        if "PL Present Lakes" in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups["PL Present Lakes"])
        mp = os.path.join(tiles, "present_lakes.json")
        if os.path.exists(mp) and os.path.exists(os.path.join(tiles, "present_lakes.exr")):
            pimg = bpy.data.images.load(os.path.join(tiles, "present_lakes.exr"), check_existing=True)
            pimg.name = "PL_present_lakes"
            pimg.colorspace_settings.name = "Non-Color"
            pmeta = json.load(open(mp))
            build_ground_group(pmeta, pimg, name="PL Present Lakes", interp="Linear")
            print("using present-day lakes", pmeta["source"])
        detail = load_land_detail(tiles)
        if detail:
            build_ground_group(*detail, name="PL Land Detail")
            print("using land detail", detail[0]["source"])
    lakes_stem = next((f"lakes_{lv}" for lv in (a.level, "L1", "L2")
                       if os.path.exists(os.path.join(tiles, f"lakes_{lv}.json"))), None)
    if "PL Possible Lakes" in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups["PL Possible Lakes"])
    if "PL Possible Lake Area" in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups["PL Possible Lake Area"])
    if lakes_stem:
        limg, lmeta = load_udim(tiles, lakes_stem)
        build_lookup_group("PL Possible Lakes", limg, lmeta)
        print("using possible-lake layer", lakes_stem)
        area_stem = lakes_stem.replace("lakes_", "lakes_area_")
        if os.path.exists(os.path.join(tiles, area_stem + ".json")):
            aimg, ameta = load_udim(tiles, area_stem)
            build_lookup_group("PL Possible Lake Area", aimg, ameta)
            print("using possible-lake size layer", area_stem)
    rt = load_rivers(tiles, a.level)
    if rt:
        RIVER_TEXEL_M[0] = rt
    if a.proxy:
        load_udim(tiles, f"elev_{a.proxy}")

    set_scene_props(scene)
    scene["pl_vertical_exaggeration"] = a.ve
    scene["pl_tiles_dir"] = tiles
    scene["pl_level"] = a.level
    band_max = elev_meta["gutter"] - 3
    if SCENE_PROPS["pl_seam_band_texels"][0] > band_max:
        scene["pl_seam_band_texels"] = float(band_max)

    old = bpy.data.objects.get("PL_Globe")
    if old:
        bpy.data.objects.remove(old)
    globe = make_cube_sphere("PL_Globe", a.subdiv, R_BU)
    mat = build_material(elev_img, elev_meta, a.seabed_ao)
    globe.data.materials.append(mat)
    # worst-case |displacement|: facet sagitta + exaggerated relief, in BU
    sag = R_BU * (1 - math.cos(math.pi / 4 / a.subdiv))
    mat.max_vertex_displacement = sag + R_BU * 11500.0 * max(a.ve, 1.0) / R_EARTH_M
    mod = globe.modifiers.new("PL_Adaptive", "SUBSURF")
    mod.subdivision_type = "SIMPLE"
    mod.levels = 1
    mod.render_levels = 1
    mod.use_adaptive_subdivision = True
    mod.adaptive_space = "PIXEL"
    mod.adaptive_pixel_size = a.dicing_px

    # sea-surface shell at the sea level of the time
    old = bpy.data.objects.get("PL_Ocean")
    if old:
        bpy.data.objects.remove(old)
    if not a.no_ocean:
        ocean = make_cube_sphere("PL_Ocean", a.subdiv, R_BU)
        omat = build_ocean_material()
        ocean.data.materials.append(omat)
        omat.max_vertex_displacement = sag + R_BU * 250.0 * max(a.ve, 1.0) / R_EARTH_M
        om = ocean.modifiers.new("PL_Adaptive", "SUBSURF")
        om.subdivision_type = "SIMPLE"
        om.levels = om.render_levels = 1
        om.use_adaptive_subdivision = True
        om.adaptive_space = "PIXEL"
        om.adaptive_pixel_size = max(4.0, a.dicing_px)   # a smooth sphere needs less dicing
    else:
        scene["pl_flat_sea"] = 1.0

    sun = a.sun or (min(a.look[0] + 6.0, 80.0), a.look[1] - 8.0)
    cam, sun_ob = setup_camera_light(scene, a.look[0], a.look[1], a.alt_km, sun[0], sun[1], a.lens)
    if a.tilt:
        tilt_camera(cam, a.tilt, a.heading)
    drive_sun_direction(scene, sun_ob)
    add_skylight_lamp(scene, sun_ob)
    stars_img, stars_meta = load_stars(tiles)
    if stars_img is not None:
        print("using star map", stars_meta.get("source", "stars.exr"))
    else:
        print("no stars.exr in the tiles folder: plain black sky (see build_star_map.py)")
    scene["pl_star_rotation_deg"] = star_rotation_deg(sun[0], sun[1])
    setup_world(scene, stars_img)
    for nm in ("PL_Clouds", "PL_Atmosphere"):
        ob = bpy.data.objects.get(nm)
        if ob:
            bpy.data.objects.remove(ob)
    shells = add_sky_shells(scene, a.ve, a.subdiv, a.cloud_km, a.dicing_px)
    if a.no_clouds:
        bpy.data.objects.remove(shells["PL_Clouds"])
        scene["pl_clouds"] = 0.0
    if a.no_atmosphere:
        bpy.data.objects.remove(shells["PL_Atmosphere"])
        scene["pl_atmosphere"] = 0.0
    if a.cloud_cover is not None:
        scene["pl_cloud_cover"] = a.cloud_cover
    if a.alt_km < scene["pl_atmo_top_km"] + 20.0:
        print(f"note: the camera ({a.alt_km:.0f} km) is inside the sky shells "
              f"(top {scene['pl_atmo_top_km']:.0f} km); use --no-atmosphere --no-clouds for low views")
    configure_render(scene, a.device, a.samples, a.res, a.dicing_px, a.texture_cache)
    if not a.no_lens_effects:
        setup_lens_effects(scene)
    else:
        scene.compositing_node_group = None
    if not a.no_label:
        add_time_label(scene, scene.camera, a.res)
    if a.seam_band is not None:
        scene["pl_seam_band_texels"] = min(a.seam_band, float(band_max))
    if a.curve:
        bake_curve(scene, a.curve, a.frames_per_kyr)
    elif a.sea_level is not None:
        scene["pl_sea_level_m"] = a.sea_level
    if a.river_width_scale is not None:
        scene["pl_river_width_scale"] = a.river_width_scale
    if a.water_opacity is not None:
        scene["pl_water_opacity"] = a.water_opacity
    txt = bpy.data.texts.get("pl_switch_lod.py") or bpy.data.texts.new("pl_switch_lod.py")
    txt.from_string(LOD_SWITCH_TEXT)

    if a.frame is not None:
        scene.frame_set(a.frame)
    if a.out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), relative_remap=False)
        print("saved", a.out)
    if a.render:
        scene.render.filepath = os.path.abspath(a.render)
        bpy.ops.render.render(write_still=True)
        print("rendered", a.render)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(argv)
