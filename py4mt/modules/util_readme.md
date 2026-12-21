# util.py — General-purpose utilities for Py4MT

`util.py` is a collection of general-purpose helper functions used across the
Py4MT package. It covers workspace persistence, coordinate transforms, file
manipulation, grid generation, geometry, numerical utilities and digital
elevation models.

---

## HDF5 workspace save/load

MATLAB-like workspace persistence using HDF5. Numeric arrays, scalars,
strings, and JSON-serializable objects are stored; non-serializable objects
are skipped with a warning.

- `save_workspace_hdf5(filename, namespace=None)` — save filtered namespace
- `load_workspace_hdf5(filename, namespace=None)` — restore into namespace

---

## Module introspection

- `list_module_callables(module, public_only=False)` — list callable objects
  defined in a module
- `running_in_notebook()` — detect Jupyter notebook environment
- `runtime_env()` — detect runtime (spyder, jupyter, ipython, python)
- `list_functions(filename)` — print function names from a Python source file

---

## Coordinate projections (pyproj)

All projection functions use the modern `pyproj.Transformer` API.

| Function | Conversion |
|----------|------------|
| `get_utm_zone(lat, lon)` | Get EPSG code for UTM zone |
| `get_local_crs(lon, lat)` | Query projected CRSs near a point |
| `proj_latlon_to_utm` | WGS84 → UTM |
| `proj_utm_to_latlon` | UTM → WGS84 |
| `proj_latlon_to_itm` | WGS84 → Irish Transverse Mercator |
| `proj_itm_to_latlon` | ITM → WGS84 |
| `proj_itm_to_utm` | ITM → UTM |
| `proj_utm_to_itm` | UTM → ITM |
| `project_wgs_to_geoid` | Ellipsoid height → geoid (EGM2008) |
| `project_utm_to_geoid` | UTM + ellipsoid → geoid |
| `project_gk_to_latlon` | Gauss-Krüger → WGS84 |

UTM with an explicit zone number and hemisphere (pyproj, with a series
fall-back):

| Function | Description |
|----------|-------------|
| `utm_zone_from_latlon(lat, lon, override=None)` | `(zone, northern)` of one point |
| `latlon_to_utm_zn(lat, lon, zone, northern)` | WGS84 → easting, northing [m] in the given zone (any longitude; outside the zone it is "extended" UTM) |
| `utm_to_latlon_zn(E, N, zone, northern)` | the inverse |
| `utm_common_zone(lats, lons, override=None)` | One `(zone, northern)` for a whole survey: zone of the mean position (longitudes unwrapped, so the antimeridian is handled). Use it when sites lie on both sides of a zone boundary |
| `utm_central_meridian(zone)` | Central meridian of a zone [deg E] |
| `geo_to_latlon(pair, tag, zone=None)` | `(lat, lon)` from a tagged pair: `"latlon"` = `[lat, lon]`, `"lonlat"` = `[lon, lat]`; with `zone`, also `check_lon_in_zone` |
| `check_lon_in_zone(lat, lon, zone)` | `ValueError` if the position lies more than 30 deg of longitude from the zone's central meridian (usually lat / lon exchanged; not every exchange can be noticed) |
| `utm_scale_factor(lat, lon, zone)` | Approximate grid scale factor k, to judge how much a site far from the central meridian is distorted |

PROJ's `utm` (default Poder/Engsager algorithm) stays accurate far from the
central meridian.  The series fall-back used when the pyproj call fails is good
to about 1 cm up to 6 deg and about 0.2 m up to 9 deg from the central
meridian (0-47 deg latitude).

---

## File and string utilities

- `get_filelist(searchstr, searchpath)` — glob-like file listing
- `get_files(SearchString, SearchDirectory)` — simple file filter
- `strcount(keyword, fname)` — count keyword occurrences in a file
- `strdelete(keyword, fname_in, fname_out)` — delete lines containing keyword
- `strreplace(key_in, key_out, fname_in, fname_out)` — find-and-replace in file
- `symlink(src, dst)` — create symlink (`ln -sf`)
- `filecopy(src, dst)` — copy file/directory (`cp -f`)
- `make_pdf_catalog(workdir, pdflist, filename)` — merge PDFs into one catalog

---

## Archive unpacking and packing

- `unpack_compressed(directories, *, recurse=False, remove_archive=False, verbose=True)` — unpack all compressed archives found in one or more directories
- `pack_compressed(directories, method="zip", *, outdir=None, archive_name=None, recurse=False, remove_source=False, verbose=True)` — pack one or more directories into compressed archives

**`unpack_compressed`** — supported formats: `.zip`, `.tar`, `.tar.gz` / `.tgz`, `.tar.bz2` / `.tbz2`, `.tar.xz` / `.txz`, and single-file `.gz`, `.bz2`, `.xz`.  
Multi-file archives are extracted into the same directory as the archive; single-file compressed files are decompressed in-place.  
`recurse=True` walks sub-directories. `remove_archive=True` deletes each archive after successful extraction.  
Returns a `list[Path]` of successfully processed archives.

```python
# Unpack everything in two directories
unpack_compressed(["/data/raw", "/data/aux"])

# Recursive, clean up afterwards
unpack_compressed("/data/raw", recurse=True, remove_archive=True)
```

**`pack_compressed`** — each directory produces one archive named after that directory (or `archive_name` for single-directory calls). Archives land next to their source, or in `outdir` if given.

| `method` | Output suffix |
|----------|--------------|
| `"zip"`  | `.zip`       |
| `"tar"`  | `.tar`       |
| `"tgz"`  | `.tar.gz`    |
| `"tbz2"` | `.tar.bz2`   |
| `"txz"`  | `.tar.xz`    |

`recurse=True` includes sub-directories. `remove_source=True` deletes the source directory after successful packing.  
Returns a `list[Path]` of created archives.

```python
# Pack two directories as gzip-compressed tarballs
pack_compressed(["/data/raw", "/data/aux"], method="tgz")

# Pack into a specific output directory, recursive, named explicitly
pack_compressed("/data/survey", method="zip", outdir="/backup",
                archive_name="survey_2026", recurse=True)
```


---

## Script queue runner

- `run_queue(scripts, *, mode="strict", logfile=None, verbose=True)` — run a sequence of scripts or shell commands sequentially, with glob expansion and timestamped logging

Each entry in *scripts* may be a literal script path, a plain shell command string, or a glob pattern (e.g. `"./stage2_*.sh"`). Globs are expanded and sorted before execution. Output (stdout + stderr combined) is streamed live and written to the log.

| `mode`      | Behaviour on failure |
|-------------|----------------------|
| `"strict"`  | raises `RuntimeError` immediately (default) |
| `"lenient"` | logs the failure, continues with remaining scripts |

`logfile=None` auto-generates a timestamped name (`run_queue_YYYYMMDD_HHMMSS.log`). Pass `logfile=False` to disable file logging entirely.

Returns a dict with `"resolved"` (expanded script list), `"ok"`, `"failed"` (list of `(script, exit_code)` tuples), and `"logfile"`.

```python
# Run three scripts strictly; log to default timestamped file
run_queue(["./setup.sh", "./stage1_*.sh", "./finalize.sh"])

# Lenient mode, explicit log path
run_queue(["./prep.sh", "./jobs/step?.sh"], mode="lenient",
          logfile="job_run.log")

# Mix of script paths and plain commands
run_queue(["./init.sh", "python process.py --site A01", "./cleanup.sh"])
```
---

## Grid generation

- `gen_grid_latlon(LatLimits, nLat, LonLimits, nLon)` — equidistant lat/lon grid
- `gen_grid_utm(XLimits, nX, YLimits, nY)` — equidistant metric grid
- `gen_searchgrid(Points, XLimits, dX, YLimits, dY)` — bin points into a 2-D grid

---

## Geometry

- `point_inside_polygon(x, y, poly)` — point-in-polygon test
- `choose_data_poly(Data, PolyPoints)` — select data inside a polygon
- `choose_data_rect(Data, Corners)` — select data inside a rectangle
- `proj_to_line(x, y, line)` — project a point onto a line

---

## Numerical utilities

- `nan_like(a)` — NaN-filled array matching shape of `a`

> **Moved to `inverse.py`:** `KLD`, `dctn`, `idctn`,
> `fractrans`, `calc_lc_corner`, `curvature`, `circumradius`,
> `circumcenter`, `calc_resnorm`, `calc_rms`.
> Use `from inverse import <name>` directly.

---

## Rotation matrices

- `rot_x(angle_deg)`, `rot_y(angle_deg)`, `rot_z(angle_deg)` — single-axis rotation
- `rot_full(T, angle_deg_x, angle_deg_y, angle_deg_z)` — combined rotation of a tensor

---

## Other helpers

- `dd(lat, lon)` — DMS string to decimal degrees
- `stop(s)` — exit with message
- `unique(seq)` — unique elements preserving order
- `bytes2human(n)` — human-readable byte sizes
- `nearly_equal(a, b, sig_fig)` — approximate float comparison
- `check_env(envar)` — verify conda environment is active
- `dict_to_namespace(d)` — dict → `SimpleNamespace`
- `print_title(version, fname)` — print version and file info
- `splitall(path)` — split a path into all its components
- `dictget(d, *keys)` — multi-key dict lookup

---

## Plot title and colour bar settings

The
settings of the plot scripts for titles and colour bar position; the same
logic as `femtic_viz.resolve_title` / `check_cbar_location`, repeated here so
that the scripts that do not use `femtic_viz` (`scripts/general`,
`scripts/modem`) need no extra module.

- `resolve_title(spec, key=None, auto="", *, name="TITLE", **fields)` -- title
  text from a title setting. `"auto"` / `True` -> `auto`; `None` / `False` /
  `""` -> `""` (no title); a string -> used as given with `{key}` and the
  `fields` filled in (`str.format`; text that cannot be filled in is used as
  it stands and a note is printed); a dict `{key: spec, "default": spec}` ->
  the entry of `key` (as given, then `str(key)`), else `"default"`, else
  `"auto"`. The keyword names `spec`, `key`, `auto`, `name` cannot be used as
  placeholders.
- `check_cbar_location(location, *, name="cbar_location")` -- `None`, `""`,
  `"panel"`, `"default"` -> `None` (the plot's own placement); `"right"`,
  `"left"`, `"top"`, `"bottom"` -> that string; anything else raises
  `ValueError`.

```python
import util as utl

utl.resolve_title("MT {station}", "default", "auto text", station="site01")  # 'MT site01'
utl.resolve_title({"curves": None, "default": "auto"}, "curves", "x")        # ''
utl.check_cbar_location("Bottom")                                             # 'bottom'
```

Test: `test_util_titles.py` (16 tests).

---

## FT sign-convention correction (`ft_convention.py`)

A companion module — **not part of `util.py`** — for correcting the
Fourier-transform sign convention of MT transfer functions loaded from
instruments with the e⁺ⁱωᵗ convention (Phoenix MTU series).

`data_proc.load_edi` handles this automatically via the `manufacturer`
parameter.  `ft_convention.py` provides the same logic as standalone
functions for post-hoc correction of already-loaded dicts.

| Function | Description |
|----------|-------------|
| `correct_ft_convention(data_dict, *, from_convention, to_convention)` | In-place convention correction with full bookkeeping |
| `apply_conjugation(data_dict)` | Low-level conjugation of Z, T, and P |
| `is_corrected(data_dict)` | Returns `True` if dict is already in standard e⁻ⁱωᵗ convention |
| `correct_batch(sites, *, from_convention, to_convention)` | Apply correction to a list of site dicts |

Constants `CONV_STANDARD = "e-iwt"`, `CONV_PHOENIX = "e+iwt"`,
`PHOENIX_MANUFACTURERS`, `STANDARD_MANUFACTURERS` are exported for
use in scripts.

```python
import ft_convention

# Correct a Phoenix EDI that was loaded without the manufacturer flag
site = data_proc.load_edi("SITE_PHX.edi")        # loaded as Metronix → wrong Im
ft_convention.correct_ft_convention(site, from_convention="e+iwt")
print(site["ft_convention"])  # "e+iwt_corrected"

# Check before acting
if not ft_convention.is_corrected(site):
    ft_convention.correct_ft_convention(site, from_convention="e+iwt")

# Preferred: pass manufacturer at load time — no post-hoc fix needed
site = data_proc.load_edi("SITE_PHX.edi", manufacturer="phoenix")
```

---

## Petrophysical resistivity & permeability models

Standard models for relating fluid, rock, and electrical properties.
All resistivities in Ω·m; permeability internally in m², reported in mD;
grain diameter input in µm.

### Brine conductivity / resistivity

| Function | Description |
|----------|-------------|
| `brine_conductivity_sen_goode(salinity_ppm, temp_c)` | NaCl conductivity σ_w [S/m] via Sen & Goode (1992); valid 0–300 °C, 0–300 g/L |
| `brine_conductivity_sen_goode_mol(C, temp_c)` | Same model accepting molarity [mol/L] directly |
| `brine_resistivity_sen_goode(salinity_ppm, temp_c)` | Convenience wrapper returning Rw = 1/σ_w [Ω·m] |
| `brine_resistivity(salinity_ppm, temp_c)` | Legacy Arps/Hilchie empirical approximation (kept for back-compat) |

### Archie model (clean formation)

`archie(phi, Sw, Rw, *, m=2.0, n=2.0, a=1.0) → ArchieResult`

Implements Archie's first and second laws: F = a/φᵐ, Ro = F·Rw, Rt = Ro/Swⁿ.
Returns `ArchieResult` with fields `F`, `Ro`, `Rt`, `RI`, `Sw`, `Rw`.

`solve_Sw_archie(Rt, phi, Rw, *, m, n, a) → float` — closed-form inversion for Sw.

### Simandoux model (shaly sand)

`simandoux(phi, Sw, Rw, Vsh, Rsh, *, m=2.0, n=2.0, a=1.0) → SimandouxResult`

Adds a parallel clay conduction path to Archie.  Reliable for Vsh < 0.5.
Returns `SimandouxResult` with fields `F`, `Ro`, `Rt`, `RI`, `Sw`, `Vsh`, `Rw`.

`solve_Sw_simandoux(Rt, phi, Rw, Vsh, Rsh, *, m, n, a, tol, maxiter) → float` — Newton-Raphson inversion.

### Dual-porosity / fractured model

`dual_porosity(phi_matrix, Sw_matrix, Rw, phi_frac, *, Sw_frac=1.0, m_matrix=2.0, n_matrix=2.0, m_frac=1.3, n_frac=1.5, a_matrix=1.0, a_frac=1.0) → DualPorosityResult`

Warren-Root parallel resistivity network: matrix and fracture networks each
follow Archie's law with independent exponents; combined in electrical parallel.
Returns `DualPorosityResult` with per-system and combined Rt, Ro, RI, F fields.

### RGPZ permeability model

`rgpz(phi, d_geom_um, *, m=2.0, a_pack=8/3) → RGPZResult`

Derives permeability from porosity, cementation exponent, and geometric-mean
grain diameter following Glover et al. (2006): k = d̄²·φ^(3m) / (4·a·m²).
Returns `RGPZResult` with `k_m2`, `k_mD`, `F`, `S`, `tortuosity`.

`rgpz_from_formation_factor(F, phi, d_geom_um, *, a_pack) → RGPZResult` — derives m from a measured F then calls `rgpz`.

`kozeny_carman(phi, d_geom_um, *, tau=2.5) → float` — Kozeny-Carman permeability [mD] for comparison.

### Hashin-Shtrikman bounds

`hashin_shtrikman_two_phase(sigma_1, sigma_2, f1) → HSTwoPhaseResult`

Exact HS± conductivity bounds, HS geometric-mean mixing, Voigt, and Reuss for
a two-component composite. Returns both σ and R (= 1/σ) for all bounds.

`hashin_shtrikman_n_phase(sigmas, fractions) → HSNPhaseResult`

General N-phase HS bounds.  `sigmas` and `fractions` are equal-length sequences;
fractions must sum to 1.

```python
from util import (
    brine_resistivity_sen_goode, archie, simandoux,
    dual_porosity, rgpz, hashin_shtrikman_two_phase,
)

Rw = brine_resistivity_sen_goode(30_000, 60)   # 30 000 ppm NaCl, 60 °C
r  = archie(phi=0.20, Sw=0.70, Rw=Rw)
print(f"Rt = {r.Rt:.2f} Ω·m")

k  = rgpz(phi=0.20, d_geom_um=150.0, m=2.0)
print(f"k  = {k.k_mD:.3f} mD")
```

**References** — Archie (1942); Simandoux (1963); Warren & Root (1963);
Glover et al. (2006); Sen & Goode (1992); Hashin & Shtrikman (1962).

---

## Digital elevation models (DEM)

Tile names, download and cache, reading, mosaic, crop, thinning out and shaded
relief. These routines were `modules/dem.py` (merged into `util.py` on
2026-11-29; the code is unchanged). They are stateless: every option is an
argument, nothing is read from script settings.

### DEM dictionary

All readers return (and the other functions take) a dict:

| Key | Content |
|---|---|
| `lon` | 1-D, degrees, increasing |
| `lat` | 1-D, degrees, decreasing (row 0 = north) |
| `z` | `z[lat, lon]`, elevation in m, float32, NaN = no value |

A box is `(lon_min, lon_max, lat_min, lat_max)` in degrees.

### Example

```python
import matplotlib.pyplot as plt
import util as utl

box = (5.95, 6.20, 45.85, 46.05)                      # lon_min, lon_max, lat_min, lat_max
d = utl.load_dem("copernicus30", box, cache_dir="/data/dem_cache")
fig, ax = plt.subplots()
if d is not None:
    relief = utl.shade_dem(d, style="hillshade", azdeg=315.0, altdeg=45.0)
    kw = dict(cmap="Greys_r", vmin=0.0, vmax=1.0) if relief["kind"] == "gray" else {}
    ax.imshow(relief["img"], extent=utl.dem_extent(d), origin="upper", **kw)
    ax.set_aspect("auto")
    note = utl.dem_credit("copernicus30")             # the notice to put on the map
```

### Sources

| `source` | Data | Format | Needs |
|---|---|---|---|
| `"copernicus30"` | Copernicus DEM GLO-30 (1 arc second), AWS bucket `copernicus-dem-30m` | GeoTIFF (COG) | `rasterio` |
| `"copernicus90"` | Copernicus DEM GLO-90 (3 arc seconds), bucket `copernicus-dem-90m` | GeoTIFF (COG) | `rasterio` |
| `"skadi"` | AWS Terrain Tiles (Mapzen), a composite of several data sets | `.hgt.gz` | numpy |
| `"tiles"` | own tiles, URL or path pattern (`url_template`) | `.tif`, `.hgt` | `rasterio` for `.tif` |
| `"file"` | one file (`file`) | `.tif`, `.npz` (`lon`, `lat`, `z`), `.hgt` | `rasterio` for `.tif` |
| `"none"` | no DEM | | |

Tile patterns use the placeholders `{name}` (e.g. `N65W017`), `{NS}`, `{lat}`,
`{EW}`, `{lon}` (lower left corner of a 1 x 1 degree tile).

Notes on the data (check the terms of the provider for your use):

- The Copernicus DEM is a surface model (buildings, vegetation) with heights
  above the EGM2008 geoid. There are no tiles over the open ocean, and a few
  tiles of some countries are not public in GLO-30.
- The Copernicus licence asks for a notice (`COPERNICUS_NOTICE`, returned by
  `dem_credit`).
- Information on the AWS Terrain Tiles:
  https://registry.opendata.aws/terrain-tiles

### Functions

| Function | Purpose |
|---|---|
| `load_dem(source, box, *, file=None, url_template=None, cache_dir="dem_cache", download=True, timeout=60.0, max_tiles=16, fill=0.0, strict=False, max_pixels=1600, user_agent=USER_AGENT, say=say_default)` | main entry: DEM of a box from any source, cropped and thinned out |
| `shade_dem(dem, *, style="hillshade", azdeg=315.0, altdeg=45.0, vert_exag=1.0, cmap="gist_earth")` | dict(`kind`, `img`) for `imshow`: `"gray"` (intensity 0..1) or `"rgba"` (style `"terrain"`) |
| `dem_extent(dem)` | `(west, east, south, north)` of the pixel edges |
| `dem_credit(source, url_template=None, credit="auto")` | credit line of a map; `"auto"` = that of the source (none for own sources) |
| `crop_dem(dem, lon_min, lon_max, lat_min, lat_max)` | the part that covers a box |
| `decimate_dem(dem, max_pixels)` | every s-th pixel |
| `load_dem_file(path, box=None, max_pixels=None)` | `.npz`, GeoTIFF or one `.hgt` tile |
| `load_dem_raster(...)`, `load_dem_hgt(...)` | a box from GeoTIFF or `.hgt` tiles |
| `read_raster_window(path, lon_min, lon_max, lat_min, lat_max, *, max_pixels=None)` | window of a GeoTIFF; projected rasters are warped to lon / lat |
| `merge_dems(parts, *, fill_boxes=(), fill=0.0)`, `mosaic_tiles(tiles, *, fill=0.0, sea=())` | join windows or tiles |
| `fetch_tile(...)`, `fetch_raster_tile(...)` | one tile from the cache, a path or a URL |
| `tiles_for_extent(...)`, `tile_name(lat0, lon0)`, `tile_url(template, lat0, lon0)`, `dem_template(source, template)`, `tile_kind(template)`, `is_url(text)` | names and patterns |
| `parse_hgt(raw, label)`, `read_hgt_file(path)` | the `.hgt` format |
| `tile_report(status, *, fill, strict, say)`, `raster_errors()`, `say_default(msg)` | messages and errors |

Constants: `DEM_SOURCES`, `DEM_STYLES`, `DEM_PRESETS`, `COPERNICUS_NOTICE`,
`EARTH_RADIUS_M`, `HGT_EXTENSIONS`, `RASTER_EXTENSIONS`, `USER_AGENT`.

### Behaviour

- Tiles of a URL are downloaded once into `cache_dir` and read from there
  afterwards; `download=False` uses only what is there.
- A tile the server does not have (HTTP 403 / 404: open ocean) gets the value
  `fill` (`None` = no value). Other failures give a message and no value there;
  with `strict=True` they raise `RuntimeError`.
- `load_dem` returns `None` for `"none"` or if no tile could be had. It raises
  `ValueError`, `OSError`, `RuntimeError` or `ImportError` for an unusable source
  or file, a DEM that does not cover the box, failed tiles with `strict`, or a
  GeoTIFF without `rasterio`.
- Some error texts name `DEM_MAX_TILES`, `DEM_URL_TEMPLATE` and `DEM_STYLE`,
  the script settings for `max_tiles`, `url_template` and `style`.
- Extents that cross the antimeridian are not supported.

### Dependencies

numpy; `rasterio` (imported only when a GeoTIFF is read); matplotlib (only in
`shade_dem`). As part of `util.py` the routines also need what that module
imports (`h5py`, `pyproj`). `topo.py` is an older, separate SRTM helper and is
not used here.

---

## Polylines, images and figure helpers of the plot scripts

Moved in from `femtic_plot_sitemap.py` on 2026-12-19 (code unchanged; see the changelog). They need numpy, and
matplotlib, tifffile or Pillow, and pyproj only where the function says so; each is imported when it is used.

| Function | Purpose |
|---|---|
| `read_geometry_file(path)` | `(parts, geographic)` of a polyline file by its extension: `.geojson` / `.json`, `.kml` / `.kmz` (lon, lat; `geographic = True`), else text (GMT multi-segment). A part is `dict(xy, closed)` |
| `read_text_polylines(path)`, `read_geojson_polylines(path)`, `read_kml_polylines(path)` | the three readers |
| `clip_polyline(x, y, box, cum=None)`, `clip_polygon(x, y, box)` | the parts of a polyline, or the polygon, inside the box `(xa, xb, ya, yb)` |
| `read_geotiff_image(path)` | pixels (RGBA, uint8) and georeferencing of an RGB, RGBA, grey or palette GeoTIFF from its own tags (tifffile, else Pillow); elevation data, rotated, south-up or control-point images are refused with a message (`ValueError`) |
| `image_for_map(raster, bbox, max_pixels)` | the part of such an image for a map box, as `dict(img, extent)`; averaged in blocks when reduced, `None` if the image does not cover the box; a projected image is warped with pyproj |
| `geotiff_georef(tags, label)` | `dict(x0, y0, dx, dy, geographic, epsg)` from the GeoTIFF tags |
| `settle_layout(fig, passes=4)`, `layout_pass(fig)` | run the constrained layout until the axes no longer move, so that a saved figure is not cut |
| `save_figure(fig, stem, formats, dpi)` | `stem.<fmt>` for every format; returns the names |
| `wrap_credit(text, width_in, fontsize)`, `nice_length(target)`, `missing_fonts(family)` | a credit line broken to a width; the largest 1, 2, 5 x 10^k <= target; the names in `family` that matplotlib cannot find |
| `make_norm(values, *, vmin, vmax, reference, floor=0.0, name=..., say=print)` | `(norm, extend)`: a two-slope colour scale centred on `reference`, or a linear one; `extend` for the colour bar arrows |
| `add_sized_colorbar(fig, mappable, axes, *, location, shrink, extend, label, length_cm=None, width_cm=None, label_fontsize=None, tick_fontsize=None, ticks=None, say=print, say_once=None)` | a colour bar with a length and a width in cm (the figure is laid out and the bar made again until it is within 1 % of the size); class ticks with `ticks=(positions, texts)` |

---

## Provenance

Change history: [util_changelog.md](util_changelog.md)
