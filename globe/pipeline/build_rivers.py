"""
build_rivers.py - palaeorivers for the globe: one drainage network routed on
today's land and seafloor, cut by the shoreline of each age in the shader.

    python build_rivers.py SRC.npy TILES_DIR --hydrorivers HydroRIVERS_v10.shp \
        --climate LateQuaternary_Environment.nc [--factor 4] [--cube L1] [--workers 24]

One rule everywhere (no local corrections):

1. Surface.  GEBCO block MINIMUM (default 4 x 4 -> 1 arc-minute, the same
   grid as build_flood_level.py, so narrow valleys stay open).  On today's
   land, rivers mapped by HydroRIVERS (Lehner & Grill 2013) with catchments
   of at least --burn-km2 are lowered by --burn-m for the routing only, so
   modern rivers sit where they really are; their courses then continue
   over the exposed seafloor by the shape of today's seabed.
2. Outlets.  The open ocean below --lowstand (the lowest sea level of the
   curve, -121.1 m at 19 ka) and today's endorheic sinks (the terminal
   points of HydroRIVERS rivers that end inland, e.g. Kati Thanda-Lake Eyre,
   the Caspian, Lake Chad), each with the flat basin floor around it.
3. Routing.  Priority-flood with a tiny gradient (Barnes et al. 2014), then
   D8 steepest descent.  Water crossing a closed basin on the shelf (a
   "possible lake") runs through it and leaves over its lowest sill.
4. Discharge.  Flow accumulation of runoff from Beyer et al. (2020) monthly
   temperature and rainfall (Thornthwaite evaporation demand, Budyko-Fu
   partition, w = 2.6), at every Beyer time step.  Rivers draining at
   least --min-km2 are kept.
5. Centrelines.  Each river cell's position is averaged along its flow path
   (--smooth cells up and downstream) to remove the 8-direction zigzag,
   then sampled every ~250 m.
6. Layers, written straight onto the globe's cube-map tiles (--cube L1,
   add L0 for regional renders), same layout as build_cube_tiles.py:
     river_sd_<L>   signed distance (m) to the nearest centreline, capped
     river_ud_<L>   the same, unsigned.  The shader uses |interpolated
                    signed| for the exact edge and the interpolated
                    unsigned value to reject false zeros between rivers.
     river_lq_<L>   log10 of that river's largest discharge over time (m3/s)
     river_ratio.exr  0.5-degree time atlas (one frame per kyr, climate
                    layout): discharge at that age / largest discharge
     rivers.json    what the scene builder needs
   Width in the shader: w = 7 * sqrt(Q) m (hydraulic geometry), times
   pl_river_width_scale.
7. Angular-river check: prints the share of river length in straight runs
   (> --check-km) for the whole globe and for flat shelves (Arafura,
   Carpentaria, Sunda, North Sea, Bering), outside basins drawn as lakes.

Limitations: today's seafloor only (valleys buried by later sediment do not
show); positions on flat shelves are indicative; ice sheets are not yet a
barrier (rivers are hidden under ice in the shader); runoff is a proxy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import heapq

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numba as nb
except ImportError:          # pragma: no cover
    raise SystemExit("needs numba:  conda install numba   (or pip install numba)")

R_EARTH = 6371008.8
DR = np.array([-1, -1, 0, 1, 1, 1, 0, -1], np.int64)
DC = np.array([0, 1, 1, 1, 0, -1, -1, -1], np.int64)


# ---------------------------------------------------------------------------
# routing kernels (columns wrap across the antimeridian)
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def priority_flood_eps(z, seed, eps):
    H, W = z.shape
    out = z.astype(np.float64)
    done = np.zeros((H, W), np.bool_)
    heap = [(0.0, 0, 0)]
    heap.pop()
    cnt = 0
    for r in range(H):
        for c in range(W):
            if seed[r, c]:
                done[r, c] = True
                # only seeds that border a non-seed cell need to be queued
                edge = False
                for k in range(8):
                    rr = r + DR[k]
                    if rr < 0 or rr >= H:
                        continue
                    cc = (c + DC[k]) % W
                    if not seed[rr, cc]:
                        edge = True
                        break
                if edge:
                    heapq.heappush(heap, (out[r, c], cnt, r * W + c))
                    cnt += 1
    while len(heap) > 0:
        v, _, idx = heapq.heappop(heap)
        r = idx // W
        c = idx % W
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            if done[rr, cc]:
                continue
            done[rr, cc] = True
            nv = out[rr, cc]
            if nv <= v + eps:
                nv = v + eps
            out[rr, cc] = nv
            heapq.heappush(heap, (nv, cnt, rr * W + cc))
            cnt += 1
    return out


@nb.njit(cache=True)
def d8(f, seed, dx_row, dy):
    H, W = f.shape
    rec = np.full(H * W, -1, np.int64)
    for r in range(H):
        dx = dx_row[r]
        dd = np.sqrt(dx * dx + dy * dy)
        for c in range(W):
            if seed[r, c]:
                continue
            best = 0.0
            bi = -1
            for k in range(8):
                rr = r + DR[k]
                if rr < 0 or rr >= H:
                    continue
                cc = (c + DC[k]) % W
                d = dy if DC[k] == 0 else (dx if DR[k] == 0 else dd)
                s = (f[r, c] - f[rr, cc]) / d
                if s > best:
                    best = s
                    bi = rr * W + cc
            rec[r * W + c] = bi
    return rec


@nb.njit(cache=True)
def resolve_flats(f, seed, rec, dx_row, dy):
    """
    Flow directions on flats (Garbrecht & Martz 1997, as in Barnes et al.
    2014): on each flat, flow goes TOWARDS lower ground and AWAY FROM higher
    ground (gradient 2:1), so water gathers along the middle of a flat into
    one channel instead of running in parallel straight lines to the outlet.
    f is the depression-filled surface WITHOUT epsilon; rec from d8() (-1 on
    flats).  Edits rec in place.  Returns the number of flat cells.
    """
    H, W = f.shape
    n = H * W
    flat = np.zeros(n, np.bool_)
    for i in range(n):
        if rec[i] < 0 and not seed[i // W, i % W]:
            flat[i] = True
    toward = np.full(n, -1, np.int32)
    away = np.full(n, -1, np.int32)
    q = np.empty(n, np.int64)
    # BFS 1: towards lower ground, from cells that drain and touch a flat cell of the same height
    head = 0
    tail = 0
    for i in range(n):
        if flat[i] or rec[i] < 0:
            continue
        r = i // W
        c = i % W
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            j = rr * W + cc
            if flat[j] and f[rr, cc] == f[r, c]:
                q[tail] = i
                tail += 1
                toward[i] = 0
                break
    while head < tail:
        i = q[head]
        head += 1
        r = i // W
        c = i % W
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            j = rr * W + cc
            if flat[j] and toward[j] < 0 and f[rr, cc] == f[r, c]:
                toward[j] = toward[i] + 1
                q[tail] = j
                tail += 1
    # BFS 2: away from higher ground, from flat cells that touch higher ground
    head = 0
    tail = 0
    for i in range(n):
        if not flat[i]:
            continue
        r = i // W
        c = i % W
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            if f[rr, cc] > f[r, c]:
                q[tail] = i
                tail += 1
                away[i] = 0
                break
    while head < tail:
        i = q[head]
        head += 1
        r = i // W
        c = i % W
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            j = rr * W + cc
            if flat[j] and away[j] < 0 and f[rr, cc] == f[r, c]:
                away[j] = away[i] + 1
                q[tail] = j
                tail += 1
    # combined: 2 x towards + (max away on this flat - away); max taken over
    # the flat by flooding the maximum through it
    lab = np.full(n, -1, np.int64)
    nl = 0
    for s0 in range(n):
        if not flat[s0] or lab[s0] >= 0:
            continue
        lab[s0] = nl
        head = 0
        tail = 0
        q[tail] = s0
        tail += 1
        while head < tail:
            i = q[head]
            head += 1
            r = i // W
            c = i % W
            for k in range(8):
                rr = r + DR[k]
                if rr < 0 or rr >= H:
                    continue
                cc = (c + DC[k]) % W
                j = rr * W + cc
                if flat[j] and lab[j] < 0 and f[rr, cc] == f[r, c]:
                    lab[j] = nl
                    q[tail] = j
                    tail += 1
        nl += 1
    lmax = np.zeros(nl, np.int32)
    for i in range(n):
        if flat[i] and away[i] > lmax[lab[i]]:
            lmax[lab[i]] = away[i]
    amax = np.zeros(n, np.int32)
    for i in range(n):
        if flat[i]:
            amax[i] = lmax[lab[i]]
    for i in range(n):
        if not flat[i]:
            continue
        r = i // W
        c = i % W
        a_i = (amax[i] - away[i]) if away[i] >= 0 else 0
        mine = 2 * max(toward[i], 0) + a_i
        dx = dx_row[r]
        dd = np.sqrt(dx * dx + dy * dy)
        best = 0.0
        bi = -1
        for k in range(8):
            rr = r + DR[k]
            if rr < 0 or rr >= H:
                continue
            cc = (c + DC[k]) % W
            j = rr * W + cc
            if f[rr, cc] != f[r, c] and not (f[rr, cc] < f[r, c]):
                continue
            if f[rr, cc] < f[r, c] or (not flat[j]):
                other = -1          # drains, or the flat's outlet
            else:
                a_j = (amax[j] - away[j]) if away[j] >= 0 else 0
                other = 2 * max(toward[j], 0) + a_j
            d = dy if DC[k] == 0 else (dx if DR[k] == 0 else dd)
            s = (mine - other) / d
            if s > best:
                best = s
                bi = j
        rec[i] = bi
    cnt = 0
    for i in range(n):
        if flat[i]:
            cnt += 1
    return cnt


@nb.njit(cache=True)
def topo_order(rec):
    n = rec.size
    ndon = np.zeros(n, np.int32)
    for i in range(n):
        if rec[i] >= 0:
            ndon[rec[i]] += 1
    order = np.empty(n, np.int64)
    stack = np.empty(n, np.int64)
    top = 0
    k = 0
    for i in range(n):
        if ndon[i] == 0:
            stack[top] = i
            top += 1
    while top > 0:
        top -= 1
        i = stack[top]
        order[k] = i
        k += 1
        j = rec[i]
        if j >= 0:
            ndon[j] -= 1
            if ndon[j] == 0:
                stack[top] = j
                top += 1
    return order[:k]


@nb.njit(cache=True)
def accumulate(order, rec, w):
    acc = w.astype(np.float64)
    for i in order:
        j = rec[i]
        if j >= 0:
            acc[j] += acc[i]
    return acc


@nb.njit(cache=True)
def main_donor(rec, acc):
    n = rec.size
    md = np.full(n, -1, np.int64)
    best = np.zeros(n)
    for i in range(n):
        j = rec[i]
        if j >= 0 and acc[i] > best[j]:
            best[j] = acc[i]
            md[j] = i
    return md


@nb.njit(cache=True)
def smooth_path(cells, rec, md, ux, uy, uz, k):
    """Average unit vectors over k cells down- and upstream (main stem)."""
    m = cells.size
    out = np.empty((m, 3))
    for t in range(m):
        i = cells[t]
        sx = ux[i]; sy = uy[i]; sz = uz[i]
        j = i
        for s in range(k):
            j = rec[j]
            if j < 0:
                break
            sx += ux[j]; sy += uy[j]; sz += uz[j]
        j = i
        for s in range(k):
            j = md[j]
            if j < 0:
                break
            sx += ux[j]; sy += uy[j]; sz += uz[j]
        nrm = np.sqrt(sx * sx + sy * sy + sz * sz)
        out[t, 0] = sx / nrm; out[t, 1] = sy / nrm; out[t, 2] = sz / nrm
    return out


# ---------------------------------------------------------------------------
def unit_vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def block_min(src, f):
    from build_flood_level import block_min as bm
    return bm(src, f) if f > 1 else np.asarray(src).astype(np.int16)


def label_wrapped(mask):
    from build_flood_level import label_wrapped as lw
    return lw(mask)


def read_hydrorivers(paths, burn_km2):
    """Polylines with UPLAND_SKM >= burn_km2, and endorheic terminal points."""
    import shapefile   # pyshp
    lines, sinks = [], []
    for p in paths:
        sf = shapefile.Reader(p)
        names = [f[0] for f in sf.fields[1:]]
        iu, ie, inx = names.index("UPLAND_SKM"), names.index("ENDORHEIC"), names.index("NEXT_DOWN")
        for sr in sf.iterShapeRecords():
            rec = sr.record
            if rec[iu] < burn_km2:
                continue
            pts = np.asarray(sr.shape.points, np.float64)
            lines.append(pts)
            if rec[ie] == 1 and rec[inx] == 0:
                sinks.append((pts[-1, 0], pts[-1, 1], rec[iu]))   # lines run downstream
    return lines, sinks


def rasterise_lines(lines, H, W, cpd):
    from skimage.draw import line as draw_line
    m = np.zeros((H, W), bool)
    for pts in lines:
        c = np.floor((pts[:, 0] + 180.0) * cpd).astype(np.int64)
        r = np.floor((90.0 - pts[:, 1]) * cpd).astype(np.int64)
        for k in range(len(c) - 1):
            if abs(c[k + 1] - c[k]) > W // 2:     # antimeridian jump
                continue
            rr, cc = draw_line(r[k], c[k], r[k + 1], c[k + 1])
            ok = (rr >= 0) & (rr < H)
            m[rr[ok], cc[ok] % W] = True
    return m


def beyer_runoff(nc_path):
    """Yield (age_ka, runoff mm/yr on the 0.5 deg grid, gaps filled)."""
    import netCDF4
    d = netCDF4.Dataset(nc_path)
    years = np.array(d.variables["time"][:])
    lat = np.array(d.variables["latitude"][:])
    doy = np.array([15, 46, 75, 106, 136, 167, 197, 228, 259, 289, 320, 350])
    dec = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    L = np.empty((12, lat.size))
    for m in range(12):
        x = -np.tan(np.radians(lat)) * np.tan(np.radians(dec[m]))
        L[m] = 24 / np.pi * np.arccos(np.clip(x, -1, 1))
    for t in np.argsort(-years):           # 0 ka first
        T = np.array(d.variables["temperature"][t], np.float64)
        P = np.array(d.variables["precipitation"][t], np.float64)
        Tp = np.clip(T, 0, None)
        I = ((Tp / 5.0) ** 1.514).sum(0)
        a = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + 0.49239
        with np.errstate(all="ignore"):
            pet_m = 16.0 * (10.0 * Tp / np.where(I > 0, I, np.nan)[None]) ** a[None]
            pet = np.nansum(pet_m * (L[:, :, None] / 12.0) * (days[:, None, None] / 30.0), 0)
            pet = np.where(I > 0, pet, 0.0)
            Pa = P.sum(0)
            phi = pet / Pa
            Q = np.clip(Pa - Pa * (1 + phi - (1 + phi ** 2.6) ** (1 / 2.6)), 0, None)
        Q = np.where(Pa > 0, Q, 0.0)
        bad = ~np.isfinite(Q)
        if bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            Q = Q[tuple(idx)]
        # full globe rows north->south (file is south-up, 59.75S..89.75N);
        # south of 60 S (ice) gives no runoff
        full = np.zeros((360, 720))
        full[:Q.shape[0]] = Q[::-1]
        yield -years[t] / 1000.0, full


# ---------------------------------------------------------------------------
def build(a):
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    os.makedirs(a.tiles, exist_ok=True)
    src = np.load(a.src, mmap_mode="r")
    z = block_min(src, a.factor).astype(np.float32)
    H, W = z.shape
    cpd = W / 360.0
    tag = a.tag or f"{round(60 / cpd)}min"
    lat = 90.0 - (np.arange(H) + 0.5) / cpd
    lon = -180.0 + (np.arange(W) + 0.5) / cpd
    log(f"surface {W} x {H} ({60 / cpd:.2f}' cells)")

    # ocean reachable at the lowstand: connected below LOW to the deep ocean
    lab, n = label_wrapped(z < a.lowstand)
    deep_lab, _ = label_wrapped(z < -1000)
    sizes = np.bincount(deep_lab.ravel()); sizes[0] = 0
    big = deep_lab == int(sizes.argmax())
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[big])] = True
    keep[0] = False
    seed = keep[lab]
    del lab, deep_lab, big
    log(f"ocean outlet below {a.lowstand} m: {seed.mean() * 100:.1f}% of cells")

    # today's ocean (for burning: only on land)
    lab0, n0 = label_wrapped(z < 0)
    s0 = np.bincount(lab0.ravel()); s0[0] = 0
    ocean0 = lab0 == int(s0.argmax())
    del lab0

    sinks_mask = np.zeros((H, W), bool)
    zr = z.copy()
    if a.hydrorivers:
        lines, sinks = read_hydrorivers(a.hydrorivers, a.burn_km2)
        burn = rasterise_lines(lines, H, W, cpd) & ~ocean0
        zr[burn] -= a.burn_m
        log(f"burned {len(lines):,} HydroRIVERS reaches (>= {a.burn_km2:g} km2) into {burn.sum():,} land cells")
        # endorheic sinks: the terminal cell and the flat floor around it
        for x, y, up in sinks:
            if up < a.sink_km2:
                continue
            r, c = int((90 - y) * cpd), int((x + 180) * cpd) % W
            if not (0 <= r < H) or ocean0[r, c]:
                continue
            rad = max(int(a.sink_radius_km / (111.195 / cpd)), 3)
            r0, r1 = max(r - rad, 0), min(r + rad, H)
            c0, c1 = c - rad, c + rad
            cols = np.arange(c0, c1) % W
            win = zr[r0:r1][:, cols]
            zz = zr[r, c]
            l2, _ = ndimage.label((win <= zz + a.sink_flat_m) & ~ocean0[r0:r1][:, cols])
            k = l2[r - r0, c - c0]
            m = (l2 == k) if k > 0 else np.zeros_like(win, bool)
            m[r - r0, c - c0] = True
            sub = sinks_mask[r0:r1]
            sub[:, cols] |= m
        log(f"{int(sinks_mask.sum()):,} cells in {len(sinks):,} endorheic sinks")
    seed |= sinks_mask

    dy = R_EARTH * np.pi / 180.0 / cpd
    dx_row = dy * np.cos(np.radians(lat))
    if a.flats == "epsilon":
        f = priority_flood_eps(zr, seed, 1e-3)
        rec = d8(f, seed, dx_row, dy)
        log("filled (epsilon flats)")
        basin = (f > zr + 0.5).ravel()
    else:
        f = priority_flood_eps(zr, seed, 0.0)
        rec = d8(f, seed, dx_row, dy)
        nflat = resolve_flats(f, seed, rec, dx_row, dy)
        basin = (f > zr + 0.5).ravel()      # inside filled basins (drawn as lakes)
        left = (rec < 0) & ~seed.ravel()
        if left.any():      # rare: flats with no outlet of the same height; route them straight
            fe = priority_flood_eps(zr, seed, 1e-3)
            rec[left] = d8(fe, seed, dx_row, dy)[left]
            del fe
        log(f"filled; {nflat:,} flat cells routed towards lower and away from higher ground")
    del f
    order = topo_order(rec)
    cellkm2 = (dx_row * dy / 1e6).astype(np.float64)
    area = np.broadcast_to(cellkm2[:, None], (H, W)).ravel()
    acc = accumulate(order, rec, area)
    log(f"routed; largest catchment {acc.max():,.0f} km2")

    ch = (acc >= a.min_km2) & ~seed.ravel()
    cells = np.nonzero(ch)[0]
    log(f"{cells.size:,} river cells (catchment >= {a.min_km2:g} km2)")

    # discharge at every Beyer step, at river cells only
    ages, Qs = [], []
    bi = np.clip(((90.0 - lat) / 0.5).astype(int), 0, 359)
    bj = np.clip(((lon + 180.0) / 0.5).astype(int), 0, 719)
    for age, q in beyer_runoff(a.climate):
        if age > a.max_ka + 2:
            continue
        w = (q[bi][:, bj] * cellkm2[:, None] * 1e3 / 3.15576e7).ravel()   # m3/s per cell
        Qs.append(accumulate(order, rec, w)[cells].astype(np.float32))
        ages.append(age)
        log(f"  discharge at {age:5.1f} ka: largest {Qs[-1].max():,.0f} m3/s")
    ages = np.array(ages)
    Qs = np.stack(Qs)                                   # (steps, cells)
    qref = np.maximum(Qs.max(0), 1e-3)

    # centrelines
    md = main_donor(rec, acc)
    r_, c_ = np.divmod(np.arange(H * W, dtype=np.int64), W)
    U = unit_vec(lat[r_], lon[c_]).astype(np.float64)
    del r_, c_
    P = smooth_path(cells, rec, md, U[:, 0], U[:, 1], U[:, 2], a.smooth)
    pos = np.full(H * W, -1, np.int64)
    pos[cells] = np.arange(cells.size)
    nxt = rec[cells]
    ok = nxt >= 0
    Pn = np.where((pos[np.maximum(nxt, 0)] >= 0)[:, None], P[np.maximum(pos[np.maximum(nxt, 0)], 0)],
                  U[np.maximum(nxt, 0)])
    del U, md
    seg_m = np.linalg.norm(Pn - P, axis=1) * R_EARTH
    nsub = np.where(ok, np.ceil(seg_m / a.step_m).astype(np.int64), 0) + 1
    owner = np.repeat(np.arange(cells.size), nsub)
    frac = _fracs(nsub)
    pts = P[owner] + (Pn[owner] - P[owner]) * frac[:, None]
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    tang = Pn - P
    tang /= np.maximum(np.linalg.norm(tang, axis=1), 1e-12)[:, None]
    log(f"{pts.shape[0]:,} centreline points")
    cap = a.cap_m

    # distance fields, written straight onto the cube-map tiles (one
    # interpolation only, in the shader)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    lqref = np.log10(qref)
    wref = 7.0 * np.sqrt(qref)
    straightness_report(cells[~basin[cells]], rec, acc, W, cpd, a.check_km)
    del basin
    for level in a.cube:
        write_cube_layers(a, tree, pts, owner, tang, wref, lqref, level, log)
    # time atlas of discharge / largest discharge (0.5 deg, 1 kyr frames)
    ratio_t = Qs / qref[None]
    frames = np.arange(0, a.max_ka + 1, 1.0)
    rr2, cc2 = np.divmod(cells, W)
    gi = np.clip(((90.0 - lat[rr2]) / 0.5).astype(int), 0, 359)
    gj = np.clip(((lon[cc2] + 180.0) / 0.5).astype(int), 0, 719)
    gidx = gi * 720 + gj
    wt = qref
    den = np.bincount(gidx, wt, 360 * 720)
    have = den > 0
    fill_idx = ndimage.distance_transform_edt(~have.reshape(360, 720), return_distances=False,
                                              return_indices=True)
    raw = []
    for k in range(len(ages)):
        num = np.bincount(gidx, wt * ratio_t[k], 360 * 720)
        g = np.where(have, num / np.maximum(den, 1e-9), 0).reshape(360, 720)
        raw.append(g[tuple(fill_idx)])
    raw = np.stack(raw)
    order_a = np.argsort(ages)
    interp = np.empty((frames.size, 360, 720), np.float32)
    for i, fa in enumerate(frames):
        j = np.searchsorted(ages[order_a], fa)
        j0, j1 = max(j - 1, 0), min(j, len(ages) - 1)
        a0, a1 = ages[order_a][j0], ages[order_a][j1]
        t = 0.0 if a1 == a0 else (fa - a0) / (a1 - a0)
        interp[i] = (1 - t) * raw[order_a][j0] + t * raw[order_a][j1]
    interp = ndimage.gaussian_filter1d(interp, a.smooth_kyr, axis=0, mode="nearest")
    interp = ndimage.gaussian_filter(interp, (0, 0.7, 0.7), mode=("nearest", "nearest", "wrap"))
    write_atlas(os.path.join(a.tiles, "river_ratio.exr"), interp)
    PAD = 2
    n = frames.size
    cols = int(np.ceil(np.sqrt(n * (360 + 2 * PAD) / (720 + 2 * PAD))))
    meta = {
        "levels": a.cube,
        "what": "palaeorivers: signed/unsigned distance to centreline (m), log10 max discharge (m3/s), "
                "discharge ratio time atlas",
        "tag": tag, "cells_per_degree": cpd, "cap_m": cap, "min_km2": a.min_km2,
        "lowstand_m": a.lowstand, "width_rule": "w = 7 * sqrt(Q) m",
        "ratio_atlas": {"file": "river_ratio.exr", "frames": int(n), "first_ka": 0, "step_ka": 1,
                        "cols": cols, "rows": int(np.ceil(n / cols)), "frame_w": 720, "frame_h": 360,
                        "pad": PAD, "res_deg": 0.5},
        "sources": ["GEBCO", "HydroRIVERS v1.0 (Lehner & Grill 2013)" if a.hydrorivers else None,
                    "Beyer, Krapp & Manica 2020"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, open(os.path.join(a.tiles, "rivers.json"), "w"), indent=2)
    json.dump(meta, open(os.path.join(a.tiles, "rivers.json"), "w"), indent=2)
    log(f"wrote river_sd/ud/lq tiles ({', '.join(a.cube)}), river_ratio.exr, rivers.json in {a.tiles}")
    for la_, lo_ in a.probe or []:
        # rivers are one cell wide, so report the largest river within ~15 km
        r, c = int((90 - la_) * cpd), int((lo_ + 180) * cpd) % W
        rad = max(int(15.0 / (111.195 / cpd)), 1)
        rows = np.arange(max(r - rad, 0), min(r + rad + 1, H))
        cols = np.arange(c - rad, c + rad + 1) % W
        ids = (rows[:, None] * W + cols[None, :]).ravel()
        i = ids[np.argmax(acc[ids])]
        k = pos[i]
        print(f"  probe {la_}, {lo_}: largest river within 15 km is at "
              f"{90 - (i // W + 0.5) / cpd:.2f}, {-180 + (i % W + 0.5) / cpd:.2f}, catchment {acc[i]:,.0f} km2"
              + (f", discharge now {Qs[0][k]:,.0f} m3/s, max {qref[k]:,.0f}" if k >= 0 else ""))
    return meta


LEVELS = {"L0": (21600, 2), "L1": (5400, 1), "L2": (1350, 1)}


def write_cube_layers(a, tree, pts, owner, tang, wref, lqref, level, log):
    """Signed / unsigned distance (m) and log10 max discharge on EAC tiles,
    same layout and JSON as build_cube_tiles.py (so the scene loads them
    with load_udim)."""
    import eac
    from build_cube_tiles import write_exr
    N, k = LEVELS.get(level, (None, None))
    if a.N:
        N, k = a.N, a.k
    g = a.gutter
    T = N // k
    cap = a.cap_m
    texel_m = R_EARTH * (np.pi / 2) / N
    for face in range(6):
        for j in range(k):
            for i in range(k):
                udim = eac.udim_number(face, i, j, k)
                n = T + 2 * g
                sd = np.empty((n, n), np.float32)
                lq = np.empty((n, n), np.float32)
                bs = 512
                for r0 in range(0, n, bs):
                    rows = np.arange(r0, min(n, r0 + bs))
                    A, B = eac.tile_texel_ab(N, k, g, i, j, rows, None)
                    X = eac.face_ab_to_dir(face, A, B).reshape(-1, 3)
                    dist, idx = tree.query(X, k=a.knn, distance_upper_bound=1.5 * cap / R_EARTH,
                                           workers=a.workers)
                    valid = np.isfinite(dist)
                    idx = np.where(valid, idx, 0)
                    dm = np.where(valid, dist * R_EARTH, np.inf)
                    own = owner[idx]
                    score = np.where(valid, wref[own] / 2.0 - dm, -np.inf)
                    best = score.argmax(1)
                    ar = np.arange(X.shape[0])
                    o = own[ar, best]
                    d_best = dm[ar, best]
                    p = pts[idx[ar, best]]
                    side = np.sign(np.einsum("ij,ij->i", np.cross(tang[o], p), X - p))
                    side[side == 0] = 1.0
                    hit = np.isfinite(d_best)
                    sd[r0:r0 + len(rows)] = np.where(hit, np.minimum(d_best, cap) * side, cap).reshape(len(rows), n)
                    lq[r0:r0 + len(rows)] = np.where(hit, lqref[o], -3.0).reshape(len(rows), n)
                for nm, arr in (("river_sd", sd), ("river_ud", np.abs(sd)), ("river_lq", lq)):
                    write_exr(os.path.join(a.tiles, f"{nm}_{level}.{udim}.exr"), arr, half=False)
                log(f"  {level} face {face} tile {i},{j} done")
    for nm in ("river_sd", "river_ud", "river_lq"):
        meta = {"layer": nm, "level": level, "projection": "equi-angular cubemap",
                "N": N, "k": k, "tile": T, "gutter": g, "image_size": T + 2 * g,
                "texel_arcsec_max": (90.0 / N) * 3600.0, "texel_m": texel_m,
                "faces": eac.FACE_NAMES, "face_frames": eac.FACES.tolist(),
                "udim": "1001 + i + 10*(face*k + j)", "kernel": "bilinear", "dtype": "float",
                "scale": 1.0, "offset": 0.0, "pattern": f"{nm}_{level}.<UDIM>.exr",
                "built": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(meta, open(os.path.join(a.tiles, f"{nm}_{level}.json"), "w"), indent=2)


REGIONS = {   # (west, east, south, north): flat shelves to watch for angular rivers
    "Arafura plain": (128.0, 138.0, -12.5, -8.5),
    "Gulf of Carpentaria": (135.5, 142.0, -17.5, -10.5),
    "Sunda shelf": (103.0, 118.0, -7.0, 6.0),
    "North Sea / Doggerland": (-4.0, 9.0, 51.0, 58.0),
    "Bering land bridge": (-180.0, -160.0, 58.0, 68.0),
}


def straightness_report(cells, rec, acc, W, cpd, run_km, lat_top=90.0, lon_left=-180.0, regions=None):
    """Angular-river check: share of river length (catchment >= 1000 km2)
    lying in straight runs (same flow direction cell after cell) longer than
    run_km.  On natural ground this is a few percent; a high share on a flat
    shelf means straight or 45-degree runs, which then show as ruler lines."""
    big = cells[acc[cells] >= 1000]
    nxt = rec[big]
    ok = nxt >= 0
    big, nxt = big[ok], nxt[ok]
    r, c = np.divmod(big, W)
    r2, c2 = np.divmod(nxt, W)
    dc = (c2 - c + W // 2) % W - W // 2
    code = (r2 - r + 1) * 3 + (dc + 1)
    dirn = np.full(rec.size, -1, np.int8)
    dirn[big] = code
    cell_km = 111.195 / cpd
    # run length: number of consecutive downstream cells with the same direction
    same = np.zeros(big.size, bool)
    same = dirn[nxt] == code
    # walk runs from their tops (cells whose donor in the run is absent)
    pos = {}
    run = np.zeros(big.size, np.int32)
    idx = np.full(rec.size, -1, np.int64)
    idx[big] = np.arange(big.size)
    order = np.argsort(-acc[big])[::-1]      # small to large catchments (upstream first, roughly)
    # simple propagation: run[t] = 1 + run[donor] when same direction; iterate a few times
    run[:] = 1
    for _ in range(60):
        down = idx[nxt]
        m = same & (down >= 0)
        new = run.copy()
        np.maximum.at(new, down[m], run[m] + 1)
        if np.array_equal(new, run):
            break
        run = new
    # cells belonging to a long run: mark from run ends back upstream
    # a run counts as straight if it is longer than run_km AND at least 8 cells
    # (on a coarse grid a few cells in a row are normal)
    long_end = (run * cell_km * np.where(code % 2 == 0, 1.4142, 1.0) >= run_km) & (run >= 8)
    in_long = long_end.copy()
    for _ in range(60):
        down = idx[nxt]
        m = same & (down >= 0) & ~in_long
        m2 = np.zeros_like(m)
        m2[m] = in_long[down[m]]
        if not m2.any():
            break
        in_long |= m2
    lat = lat_top - (r + 0.5) / cpd
    lon = lon_left + (c + 0.5) / cpd
    print(f"Angular-river check (rivers draining >= 1000 km2, straight runs > {run_km:g} km):")
    print(f"  whole globe: {100 * in_long.mean():.1f}% of river length")
    for name, (w, e, s, n) in (regions or REGIONS).items():
        m = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
        if m.sum() > 20:
            print(f"  {name}: {100 * in_long[m].mean():.1f}%  ({m.sum():,} river cells)")
    return in_long, big


def _fracs(nsub):
    starts = np.repeat(np.cumsum(nsub) - nsub, nsub)
    k = np.repeat(nsub, nsub)
    return (np.arange(nsub.sum()) - starts) / k


def write_atlas(path, frames, PAD=2):
    import OpenEXR
    n, H, W = frames.shape
    cols = int(np.ceil(np.sqrt(n * (H + 2 * PAD) / (W + 2 * PAD))))
    rows = int(np.ceil(n / cols))
    fw, fh = W + 2 * PAD, H + 2 * PAD
    img = np.zeros((rows * fh, cols * fw, 4), np.float32)
    img[..., 3] = 1.0
    for k in range(n):
        fr = frames[k]
        fr = np.concatenate([fr[:, -PAD:], fr, fr[:, :PAD]], 1)
        fr = np.concatenate([fr[:1].repeat(PAD, 0), fr, fr[-1:].repeat(PAD, 0)], 0)
        r, c = divmod(k, cols)
        img[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw, 0] = fr
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(hdr, {"RGBA": img.astype(np.float16)}) as ex:
        ex.write(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="global GEBCO .npy from gebco_source.py")
    ap.add_argument("tiles", help="tiles folder (river layers and rivers.json are written here)")
    ap.add_argument("--climate", required=True, help="Beyer LateQuaternary_Environment.nc")
    ap.add_argument("--hydrorivers", nargs="*", default=None, help="HydroRIVERS .shp file(s)")
    ap.add_argument("--factor", type=int, default=4, help="block-min factor (4 = 1 arc-minute from 15\")")
    ap.add_argument("--tag", default=None, help="name suffix (default from cell size, e.g. 1min)")
    ap.add_argument("--lowstand", type=float, default=-121.1, help="lowest sea level of the curve (m)")
    ap.add_argument("--min-km2", type=float, default=100.0, help="smallest catchment drawn as a river")
    ap.add_argument("--burn-km2", type=float, default=100.0)
    ap.add_argument("--burn-m", type=float, default=30.0)
    ap.add_argument("--sink-km2", type=float, default=1000.0, help="smallest endorheic river kept as a sink")
    ap.add_argument("--sink-flat-m", type=float, default=1.0)
    ap.add_argument("--sink-radius-km", type=float, default=400.0, help="largest reach of a sink's flat floor")
    ap.add_argument("--flats", default="gm", choices=["gm", "epsilon"],
                    help="flat routing: gm = towards lower / away from higher (default), epsilon = straight to outlet")
    ap.add_argument("--smooth", type=int, default=4, help="centreline smoothing, cells each way")
    ap.add_argument("--step-m", type=float, default=250.0)
    ap.add_argument("--cap-m", type=float, default=15000.0)
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--max-ka", type=float, default=100.0)
    ap.add_argument("--smooth-kyr", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cube", nargs="+", default=["L1"], help="tile levels to write (L1; add L0 for regional)")
    ap.add_argument("--N", type=int, default=None, help="texels per face (overrides the level, for tests)")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--gutter", type=int, default=16)
    ap.add_argument("--check-km", type=float, default=20.0, help="angular-river check: straight run length")
    ap.add_argument("--probe", type=float, nargs=2, action="append", metavar=("LAT", "LON"))
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
