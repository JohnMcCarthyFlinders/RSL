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

Full-resolution check: a synthetic 86,400 × 43,200 grid gave a 15″ L0 set
(24 tiles, 120 MB each as compressed half-float EXR) in about 2 minutes per
tile per core, with about 1.7 GB of RAM per worker. Blender 5.2.6 rendered it
with the texture cache on (it wrote 3.4 GB of .tx files on first use). A
render with the cross-fade off and one with it on differ only along the three
cube edges meeting at the corner in South Australia, which is the seam the
cross-fade removes.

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
3b. **Flood level** (which low ground the ocean can actually reach). Needs
   `pip install scikit-image`. About 5–10 min and up to about 50 GB of RAM at
   the default 1 arc-minute:
   ```
   python globe\pipeline\build_flood_level.py D:\globe\src\gebco2026_subice.npy D:\globe\src\flood_1min.npy --probe -28.4 137.3 --probe -11 129
   python globe\pipeline\build_cube_tiles.py D:\globe\src\flood_1min.npy D:\globe\tiles --layer flood --level L1 --kernel bilinear
   ```
   The scene builder picks up `flood_L1` automatically. Without it, closed
   basins below sea level (Kati Thanda-Lake Eyre, the Dead Sea) show as sea.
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
| `pl_water_reflection` | 0–1 | 0.08 | strength of sun and sky reflections on the sea (1 = physical; lower tames the sun glare) |
| `pl_water_roughness` | 0–1 | 0.3 | sea surface roughness: higher spreads the sun's reflection |
| `pl_show_lakes` | 0/1 | 1 | possible lakes in cut-off shelf basins (needs the lakes layer) |
| `pl_lake_min_km2` | km² | 500 | smallest possible lake drawn |
| `pl_modelled_water_style` | 0/1 | 0 | 0 = realistic, 1 = flat map tint (`pl_modelled_water_map_*`) |
| `pl_modelled_water_edge_m` | m | 2 | realistic: shoreline softened over this depth below the rim |
| `pl_modelled_water_roughness` | 0–1 | 0.25 | realistic: water surface roughness |
| `pl_modelled_water_red` / `_green` / `_blue` | 0–1 | 0.075 / 0.10 / 0.07 | realistic colour of all modelled water (possible lakes, later palaeorivers), linear |
| `pl_modelled_water_opacity` | 0–1 | 1 | how strongly that colour covers the ground |
| `pl_water_opacity` | 0–1 | 0 | water shell: 0 = as clear as the absorption allows, 1 = opaque ocean |
| `pl_water_k_red` / `_green` / `_blue` | 1/m | 0.30 / 0.05 / 0.02 | absorption by true depth (clear tropical water); lower = clearer |
| `pl_flat_sea` | 0/1 | 0 | 1 = old look: seafloor flattened to the sea surface and coloured by depth |
| `pl_water_attenuation` | 1/m | 0.012 | depth colour used only when `pl_flat_sea` = 1 |
| `pl_seabed_ao_strength` | 0–1 | 0.6 | seafloor occlusion (build with `--seabed-ao`) |
| `pl_seabed_ao_distance_m` | m | 30 | occlusion search height, true metres |
| `pl_coast_band_m` | m | 4 | height above sea shaded as coast |
| `pl_snowline_equator_m` | m | 4,800 | placeholder snow rule (stage 4 replaces it) |

**Land and seafloor are both real geometry.** The globe surface is displaced
to the GEBCO height everywhere, above and below water. A second object,
`PL_Ocean`, is a see-through shell placed exactly at the sea level of the
time. Light through it is absorbed per colour by exp(−2kd), where d is the
true depth in metres from the same elevation lookup, so shelf colours don't
change with vertical exaggeration. The shell meets the terrain exactly
where height above sea = 0, so the geometric coastline and the shaded
coastline agree.

**Only water joined to the ocean is sea.** `build_flood_level.py` fills every
closed depression on a 1′ grid (block minimum of the 15″ data, so narrow
channels stay open) up to the level where it spills into the world ocean,
and stores that spill level F. A point is sea when it is below sea level
and the sea level is above F. Elsewhere F is a constant −1000 m, so
coastlines interpolate cleanly. Closed basins are shown dry. A basin that
holds its own lake (the Caspian today, Lake Carpentaria and Lake Bonaparte
at the LGM) is also shown dry for now; a lake-level layer is on the roadmap.
The block minimum can only deepen channels, never close them, so a basin
that shows dry has a real sill in GEBCO. `check_sill.py` measures the sill
on the full 15″ grid for one region and reports where it is.

**Possible lakes (one rule everywhere).** A closed basin on today's
seafloor (spill level below 0 m) that the sea level of the time leaves cut
off is drawn as a *possible lake*, filled to its spill level. The surface is
flat at that level (no lake-floor relief shows under low sun), in the shared
"modelled water" look: turbid inland water as seen from orbit, paler over
shallows and darker over deep water (`pl_modelled_water_depth_m`), with soft
natural variation. `pl_modelled_water_style` = 1 switches to a flat map tint.
Basins smaller than `pl_lake_min_km2` (default 500 km² for whole-globe views;
lower it for regional renders) are left out, and so are lakes under Beyer
land ice. Build the layer with `build_flood_level.py ... --lakes
C:\globe\src\lakes_1min.npy`, tile it with `--layer lakes`, and switch it with
`pl_show_lakes`. The flood step also reports whether present-day seas behind
narrow straits (Azov, Marmara, Black Sea, Baltic, Red Sea, Persian Gulf) come
out joined to the ocean today; nothing is fixed by hand.

**Present-day lakes.** Large lakes that exist today (the Caspian, Baikal,
the Great Lakes, Victoria ...) are drawn at today's outline and surface level
at every age, except under ice. Outlines: Natural Earth 1:10m lakes (public
domain), class "Lake" only, so intermittent salt lakes (Kati Thanda-Lake Eyre)
stay salt pans and reservoirs are left out; enclosed seas from Natural
Earth's ocean layer (the Caspian) are added. Level: median GEBCO height on
the outline. `python globe\pipeline\build_present_lakes.py
C:\globe\src\gebco2026_subice.npy C:\globe\tiles`; switch with
`pl_show_present_lakes`.

**Salt pans.** Dry closed basins on land are tinted as salt or clay crust
with organic texture, only where the real (Blue Marble) ground is pale.

**Climate-driven land (stage 2).** `build_climate_layers.py` turns the
Beyer, Krapp & Manica (2020) reconstruction into smooth look values (cover,
woodiness, cold, ice, wetness) with the approved shelf gap-fill, at 1 kyr
steps smoothed over ~1.5 kyr:
```
python globe\pipeline\build_climate_layers.py C:\globe\src\climate\LateQuaternary_Environment.nc C:\globe\tiles
```
The scene builder picks up `climate.json` automatically. Each biome has
one colour (linear albedo, `BIOME_RGB` in the script) measured from a
true-colour satellite mosaic of Australia, by vegetation type and not by
region (farmland classes use darker, natural-vegetation values). The scene
uses the Standard view transform with sun strength π, so an albedo renders
as itself with the sun overhead, like a satellite image. GEBCO landforms (relief against
the L2 regional mean, and slope) add the fine detail. Settings:
`pl_use_climate`, `pl_land_greenness`, `pl_soil_redness`,
`pl_landform_strength`, `pl_land_mottle` (off).

**Ground colour and snow (stage 2b).** Build the climate layers with
`--elev C:\globe\src\gebco2026_subice.npy`, so each climate cell knows its
mean land height; snow and ice are then placed by temperature at each
point's own GEBCO height (lapse rate 6.5 °C/km). Bare-ground colour comes
from NASA Blue Marble Next Generation (Stöckli et al. 2005): pixels where
today's modelled vegetation is sparse give the ground colour, with the
vegetation share removed; elsewhere, and offshore, it is filled from the
nearest bare ground and held fixed through time. Each age's vegetation
(Beyer leaf area) is laid over it.
```
pip install tifffile
python globe\pipeline\build_ground_colour.py C:\globe\src\bluemarble\world.200408.3x5400x2700_geo.tif C:\globe\src\climate\LateQuaternary_Environment.nc C:\globe\tiles
```
Settings: `pl_use_ground_colour` (1 Blue Marble ground, 0 one colour per
vegetation type), `pl_climate_warp_deg` (irregular zone edges, 0.6).

**On-screen age.** Every .blend built by the script has a small white label
in the bottom-left corner of the camera view: age in ka and sea level. It is
geometry parented to the camera and driven by simple drivers (no Python), so
it updates in F12 and animation renders even when Blender blocks scripts.
Build with `--no-label` to leave it out.

The shader writes AOVs `pl_height_above_sea_m`, `pl_land` and
`pl_elevation_m` for compositing and checks.

## Atmosphere, clouds, stars and lens glow

Built by default (`--no-atmosphere`, `--no-clouds`, `--no-lens-effects` leave
them out). Every setting is a `pl_` scene property, so it can be changed or
keyframed in Blender without rebuilding.

* **Atmosphere** (`PL_Atmosphere`, a shell seen by the camera only). Its
  shader works out how much air each view ray crosses (exponential air, 8 km
  Rayleigh and 1.2 km aerosol scale heights, Chapman function after Schuler
  2012), adds the single-scattered sunlight (Rayleigh and aerosol phase
  functions, sunlight reddened by its own path and by ozone, a rough
  multiple-scattering fill) and dims
  what lies behind. Nothing is ray-marched, so it adds no noise and almost no
  render time. The inner disc stays clear (`pl_atmo_clear`,
  `pl_atmo_nadir_haze` 0), so the approved colours seen from above are
  unchanged; haze builds in the outer ring, the limb glows blue and the
  terminator orange. Shadow and light rays pass through it, so it does not
  change the lighting of the ground.
* **Skylight on the day side only.** The soft blue fill light now comes from
  `PL_Skylight`, a 100-degree-wide lamp that follows `PL_Sun`. A level sunlit
  surface gets the same fill as from the old uniform sky, but the planet
  shadows it, so the night side is dark. `pl_sky_day_only 0` brings back the
  old uniform sky.
* **Clouds** (`PL_Clouds`). Procedural: large weather systems carrying small
  cloud fields, swirled by a slower noise, with more cloud near the ITCZ and
  the storm tracks and less in the subtropics (`pl_cloud_pattern`), plus thin
  cirrus. `pl_cloud_cover` is the fraction of the globe under cloud (0.10 by
  default, calibrated on the shader's own field). The field drifts east by
  `pl_cloud_drift_deg` and re-forms by `pl_cloud_evolve` per ka (one frame),
  so an animation shows slow, gentle change; it is illustrative, not modelled
  weather. The layer sits `pl_cloud_height_km` (6, true km) above the regional
  mean ground (and never below the local peaks), which is exaggerated like the relief, so it drapes over high
  country and sits only a few km above the sea at the limb. Clouds cast
  shadows (`pl_cloud_shadow`).
* **Stars.** `pipeline/build_star_map.py` writes `tiles/stars.exr` from the
  HYG database v4.1 (Hipparcos, Yale Bright Star and Gliese catalogues;
  D. Nash, CC BY-SA 4.0), about 99,000 stars to magnitude 9.5 with colours
  from B-V, plus a soft Milky Way (a model of the disc, bulge and Great Rift,
  shaped by the faint stars; `--milky-way` takes an all-sky photograph in
  galactic coordinates instead). The build turns the sky so the sun sits at its
  real place among the stars (`pl_star_rotation_deg`), and
  `pl_star_precession 1` turns it for the precession of Earth's axis at each
  age (13.97 degrees per ka about the ecliptic pole). Proper motion is left out
  (`--epoch-ka` moves the stars for a single still). Stars are shown as in a
  long exposure (`pl_star_brightness`); a true exposure for the sunlit Earth
  shows none.
* **Sun disk and lens glow.** The sun's disk shows when it is in frame. A
  compositor bloom (`PL Lens Effects`) acts only on pixels brighter than
  `pl_glow_threshold` (2.5: above the label and the brightest ground), so only
  the sun, its glint and bright stars glow, with slight colour fringing
  (`pl_glow_dispersion`).

| setting | default | what it does |
|---|---|---|
| `pl_atmosphere` / `pl_clouds` / `pl_stars` | 1 | on/off |
| `pl_atmo_strength` | 1 | brightness of the air glow |
| `pl_atmo_thickness` | 1 | widens the glow band at the limb (1 = real scale heights) |
| `pl_atmo_clear` | 3 | size of the clear inner disc (higher = clearer) |
| `pl_atmo_nadir_haze` | 0 | haze straight down (1 = physical) |
| `pl_atmo_haze` | 1 | dust and aerosol amount |
| `pl_cloud_cover` | 0.10 | fraction of the globe under cloud |
| `pl_cloud_wisp` | 1 | how much thin cloud breaks into wisps (0 = smooth edges) |
| `pl_atmo_multiple` | 0.5 | pale blue fill where the air is thick (horizon) |
| `pl_cloud_drift_deg`, `pl_cloud_evolve` | 0.3, 0.04 | motion per ka (= per frame) |
| `pl_cloud_height_km` | 6 | above the regional ground |
| `pl_star_brightness` | 3 | star exposure |
| `pl_star_precession` | 1 | 0 = today's sky at every age |
| `pl_glow_strength`, `pl_glow_dispersion` | 0.6, 0.03 | lens glow and fringing |

Low cameras: the sky shells reach about 160 km at vertical exaggeration 10;
for a camera below that, build with `--no-atmosphere --no-clouds`.
`--tilt 62 --heading 135` tips the camera from straight down to look at the
horizon; a sun from the side (`--sun`) shows the relief, and `--level L0`
gives sharper ground for such close views.

## Roadmap

1. **Seamless foundation** (this folder). Done here on test data. Next: run on GEBCO 2026.
2. **Terrain layers on the same cube**, built by the same tile builder so
   they inherit the seam handling:
   * true-scale slope, aspect and curvature (from L0, using the gutters for
     neighbours, never from exaggerated normals);
   * the GEBCO TID grid (`--kernel nearest`) to flag gravity-interpolated seabed;
   * present ice thickness = GEBCO ice-surface minus sub-ice
     (`gebco_source.py difference`). Palaeo ice is then this 15″ field plus the
     GIA model's change in thickness, rather than a blocky 1° model surface;
   * **distance to the coast**. A shader cannot measure distance, and the
     coast moves with sea level, so the pipeline precomputes a signed
     geodesic distance to the shoreline (positive inland, negative offshore)
     for sea levels from +10 to −140 m in 5 m steps, at 1′. The shader reads
     the two levels either side of the local sea level and blends them. This
     drives coastal vegetation and moisture, beaches, surf, shelf water
     colour and lagoon/estuary effects.
3. **GIA**: ICE-6G_C 0–26 ka and PaleoMIST 26–80 ka as signed anomaly
   rasters. Each time step's six faces go into one atlas image, one UDIM
   tile per step (101 steps fit easily), so the shader picks and blends the
   two steps around `pl_time_ka` per pixel. No image-sequence frame tricks
   and nothing to re-key when the curve changes. The same packing serves
   climate fields and the coast-distance stack.
4. **Climate-driven and regional shaders**: Beyer et al. 2020 temperature
   and precipitation (0.5°, 500-yr steps) with lapse-rate downscaling to the
   15″ surface, biome weights from climate, slope and distance to the coast,
   snowline and treeline from temperature. Regions get a mask layer (painted
   or rasterised from polygons) that switches or blends parameter presets,
   for example monsoon Sahul versus glacial Beringia.
5. **Rivers and palaeochannels, ocean, clouds, atmosphere, flat-map and
   regional scenes.**

**Palaeorivers (stage 5, first pass).** `build_rivers.py` routes water once
over today's land and seafloor (1′ block minimum of GEBCO, the same grid as
the flood layer), with today's rivers from HydroRIVERS (Lehner & Grill 2013)
lowered into the land for the routing so they sit where they really are.
The ocean below the curve's lowest sea level and today's endorheic sinks
(Kati Thanda, the Caspian, Lake Chad) are the outlets; water crossing a
closed shelf basin runs through it and leaves over its sill. Flats drain
towards lower and away from higher ground (no ruler-straight channels).
Discharge is the accumulated runoff of Beyer et al. (2020) at every time
step (Thornthwaite + Budyko), so rivers shrink and grow with climate. The
shader draws a river where the ground is above the sea of the time, outside
lakes and ice, w = 7√Q m wide times `pl_river_width_scale`, in the shared
modelled-water look. It writes its own cube tiles and prints an
angular-river check for flat shelves.
```
pip install numba pyshp netCDF4
python globe\pipeline\build_rivers.py C:\globe\src\gebco2026_subice.npy C:\globe\tiles --climate C:\globe\src\climate\LateQuaternary_Environment.nc --hydrorivers C:\globe\src\hydrorivers\HydroRIVERS_v10.shp --workers 24
```
Settings: `pl_show_rivers`, `pl_river_width_scale` and `pl_river_min_q_m3s`
(whole-globe views: 20 and 300 m³/s, the defaults, so only the largest rivers
show; regional views: 1, true width, and about 5 m³/s), `pl_river_depth_m`
(18, water tone).
Limitations: today's seafloor only (buried valleys don't show), positions on
flat shelves are indicative, ice sheets don't yet reroute rivers (rivers are
hidden under ice), runoff is a simple proxy.

**Riparian corridors.** In dry country, rivers seen from orbit are mostly
dark lines of trees along the banks, not water. Along every drawn river the
land is darkened towards a riparian woodland colour out to
`pl_riparian_width_x` river widths on each side (darken blend, so forest that
is already darker is unchanged; not under lakes or ice). Settings:
`pl_riparian_strength` (0.8, 0 = off), `pl_riparian_width_x` (2),
`pl_riparian_red/green/blue`. `river_valley_fields()` gives other layers the
distance to the nearest river and its size, so the shelf texture can follow
the valleys.
