# Seamless palaeo-landscape globe (Blender 5.2 LTS)

Stage 1 of the global renderer: GEBCO on a sphere with no visible joins, a
sea level you can animate, and a shader driven by height above the sea of
the time. Later stages add GIA, climate-driven land cover, distance to the
coast, rivers, ocean and clouds (see "Roadmap").

## Why a cube map and not equirectangular UDIMs

An equirectangular texture on a sphere has three kinds of joins: the
antimeridian (u = 0/1), the poles (every longitude meets at one point), and
every UDIM tile edge, because Cycles never filters across tiles. Mesh UV
seams also let displacement crack, because each side reads its own UVs.

This globe uses an **equi-angular cube map (EAC)** instead:

* No poles and no antimeridian. The six faces are gnomonic projections
  re-spaced evenly in angle, so the largest texel is exactly (90/N)°. With
  N = 21,600 per face that is 15″, so the cube is never coarser than GEBCO
  anywhere. It also needs 25% fewer texels than the equirectangular grid,
  which oversamples high latitudes.
* **Gutters.** Each tile carries 16 texels of real data beyond its edge,
  resampled from the source at the extended face coordinates. Bilinear
  filtering and the first four mip levels never see a hard edge. Interior
  tile gutters are bit-identical to the neighbour's pixels.
* **Cross-fade at cube edges.** Near a cube edge the shader samples both
  faces (three at a corner) and blends them over `pl_seam_band_texels`
  (default 8). At the edge the weights are exactly 50/50 from either side,
  so the value is continuous by construction.
* **Lookups from position, not UVs.** Every lookup is computed from the
  3-D direction of the shading point, so displacement is the same function
  of position on both sides of any edge and cannot crack. Displacement sets
  the absolute radius, so the base mesh's flat facets never show.

Measured on the test data (`pipeline/check_seams.py`, `tests/test_shader_vs_numpy.py`):

| check | result |
|---|---|
| jump across cube edges, no cross-fade | up to 157 m (this is what would show as a join) |
| jump across cube edges, 8-texel cross-fade | 0.36 m max, the same as the change over 1e-4 of a texel |
| jump across interior tile edges | gutters identical to neighbours, 0 m |
| Blender shader vs NumPy reference, at a cube corner, both poles, the antimeridian, a tile edge | median 1–10 mm, max 0.65 m (ray-hit jitter on a 7.6 m/pixel slope) |

## Folder layout

```
globe/
  pipeline/            run with a normal Python 3.11+ (numpy, OpenEXR; scipy, h5py optional)
    eac.py             cube-map geometry; the shader mirrors these formulas
    gebco_source.py    GEBCO .asc tiles or NetCDF -> one global int16 .npy (memory-mapped)
    build_cube_tiles.py  global .npy -> EAC UDIM EXR tiles for L0 / L1 / L2
    check_seams.py     numeric seam and accuracy check of a tile set
  blender/
    build_globe_scene.py  builds the .blend: globe, node groups, scene properties, camera, sun
  tests/
    make_test_source.py   small stand-in for GEBCO (AWS terrarium tiles), ASCII layout
    test_shader_vs_numpy.py  renders the shader's elevation and compares with NumPy
```

## Running it on your PC

Tested here with Blender 5.2.6 LTS (`bpy` module) and Python 3.13. Paths are
examples. Put the outputs on the internal NVMe (C: or D:), not on E:.

1. **Python environment** (once). Use Miniforge or any Python 3.11+:
   ```
   conda create -n globe python=3.12 numpy scipy h5py pillow
   conda activate globe
   pip install OpenEXR
   ```
2. **GEBCO to one global grid** (once per product, about 10–20 min from the
   ASCII tiles, mostly disk reading). Writes a 7.5 GB `.npy`:
   ```
   python globe\pipeline\gebco_source.py ingest-ascii E:\BigRasterStorage\GEBCO\gebco_2026_sub_ice_ascii D:\globe\src\gebco2026_subice.npy
   python globe\pipeline\gebco_source.py probe D:\globe\src\gebco2026_subice.npy 27.988 86.925
   ```
   The probe should print about 8,800 m (Everest). Try 11.35 142.2
   (Challenger Deep, about −10,900 m) too.
3. **Cube tiles**, smallest first:
   ```
   python globe\pipeline\build_cube_tiles.py D:\globe\src\gebco2026_subice.npy D:\globe\tiles --level L2
   python globe\pipeline\build_cube_tiles.py D:\globe\src\gebco2026_subice.npy D:\globe\tiles --level L1
   python globe\pipeline\build_cube_tiles.py D:\globe\src\gebco2026_subice.npy D:\globe\tiles --level L0 --workers 10
   python globe\pipeline\check_seams.py D:\globe\tiles elev_L1 --source D:\globe\src\gebco2026_subice.npy
   ```
   L0 is 24 tiles of 10,832² (about 5.6 GB as half float, before
   compression). The job can be stopped and restarted; finished tiles are kept.
4. **Blender scene**:
   ```
   "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --python globe\blender\build_globe_scene.py -- --tiles D:\globe\tiles --level L1 --proxy L2 --curve D:\globe\curves\rsl_composite_0-100ka.csv --device OPTIX --texture-cache --out D:\globe\globe.blend
   ```
   Open `globe.blend`. Scrub the timeline to move through 100 → 0 ka. The
   scene properties (Properties → Scene → Custom Properties) hold every
   input in real units. To swap tile levels, run the `pl_switch_lod.py`
   text block (set `LEVEL` to L2 for the viewport, L1 or L0 to render).

### Inputs (scene custom properties)

| property | unit | default | meaning |
|---|---|---|---|
| `pl_time_ka` | ka | keyed | time before present |
| `pl_sea_level_m` | m | keyed | sea level relative to present, from the curve CSV |
| `pl_vertical_exaggeration` | × | 20 | displacement only; shading is computed at true scale |
| `pl_seam_band_texels` | texels | 8 | cube-edge cross-fade; keep ≤ gutter − 3 |
| `pl_gia_uniform_m` | m | 0 | placeholder until GIA rasters (stage 3) |
| `pl_water_attenuation` | 1/m | 0.012 | water colour by depth |
| `pl_coast_band_m` | m | 4 | height above sea shaded as coast |
| `pl_snowline_equator_m` | m | 4,800 | placeholder snow rule (stage 4 replaces it) |

The shader writes AOVs `pl_height_above_sea_m`, `pl_land` and
`pl_elevation_m` for compositing and checks.

## Roadmap

1. **Seamless foundation** (this folder). Done here on test data. Next: run on GEBCO 2026.
2. **Terrain layers on the same cube**: true-scale slope and aspect, the
   GEBCO TID source mask, present ice thickness (GEBCO ice-surface minus
   sub-ice), and a signed distance-to-coast stack indexed by sea level.
3. **GIA**: ICE-6G_C 0–26 ka and PaleoMIST 26–80 ka as anomaly rasters,
   with all time steps packed one per UDIM tile so the shader blends two
   steps per pixel with no image-sequence tricks.
4. **Climate-driven and regional shaders**: Beyer et al. 2020 temperature
   and precipitation with lapse-rate downscaling, biome rules, coastal
   proximity effects, and region masks that switch shader presets.
5. **Rivers and palaeochannels, ocean, clouds, atmosphere, flat-map and
   regional scenes.**
