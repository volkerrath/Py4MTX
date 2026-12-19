# femtic_plot_sitemap -- changelog

Change history of `femtic_plot_sitemap.py` and its readme `femtic_plot_sitemap_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_plot_sitemap_readme.md`)

### Verification performed

**2026-12-05** (phase tensor ellipses): new test file `tests/test_sitemap_pt.py` (47
tests, all pass) on made-up impedances of 1-D, 2-D (strike 30 deg) and 3-D (skew
about 5 deg) sites, through a stand-in for `femtic.read_results_data`. Tensor and
azimuth against an SVD of Phi (random tensors, including det < 0); the ellipse
polygons against the image of the unit circle under Phi^-1 (exact, with the swap
of north and east), the lengths of the axes in km on a km and on a lon / lat map,
`PT_ROTATE_DEG`; the circular mean; the sign for exp(-i w t) data; the band averages
against `dimens.summarise_band`; the tensors of `PT` rows against those computed
from the `MT` rows (equal to 1e-10), `"auto"` with `PT` rows for some sites only,
incomplete and repeated rows; whole runs with every fill colour, `"obs"`, `"cal"`,
`"both"`, `PT_PAGE`, conjugated impedances with `"auto"` and a wrongly forced
convention, an ensemble with perturbed members (the warnings), `DATATYPES`, no `PT`
rows with `PT_SOURCE = "results"`, 17 wrong settings, the table values of the 1-D and 2-D
sites against their known band means, and a round tensor with cancelling azimuths.
Regression: the original script of the archive and this one were run on the same
made-up two-member ensemble with a profile and `SITE_MEASURES` `nrms`, `r_mae`,
`mean`, `ptdim`, `ptskew`, `ellipt`, `dim`: the 39 output files are identical (tables
byte by byte, PNG pixels) and so is the console text. Maps were looked at. **Not
tested**: a real results file, and any results file with `PT` rows (none was available;
`h5py` and `pyproj` were not installed, their imports in `util.py` were replaced by
stand-ins), so the component names, the units, the time convention and the sign of the
phase tensors of real FEMTIC output rest on the code of `femtic.py` and on the sign
check of `"auto"`; a DEM background with these maps; the `PT_SCALES` option beyond its
settings check. The earlier test files of this script were not available and have not
been run.

**2026-11-28 (b)** (dimensionality measures): 27 checks on made-up data (14 sites:
synthetic 1-D, 2-D, distorted 2-D and 3-D tensors and the four sample EDI files of
py4mt; two members) through a stand-in for `femtic.read_results_data`: sources
(results, EDI directory, EDI file, both sample collections, unmatched and missing
files), `DATATYPES` without MT, perturbed members, incomplete and repeated rows,
no MT data, settings errors, page options, titles, thresholds, colour bar places,
profile table, command line. Maps were looked at. For `SITE_MEASURES` without
these measures the outputs of three set-ups (47 files, console text) are identical
to those of the previous version (PNG pixels, other files byte by byte). The
earlier test files of this script were not available and have not been run. **Not
tested**: a real results file (`h5py` and `pyproj` not installed; `pyproj` and
`h5py` imports of `util.py` replaced by a stand-in), so the component names, the
units (Ohm) and the time convention of real FEMTIC output rest on the code of
`femtic.py`; a DEM background with these maps.

**2026-11-28** (halos off, measures, distortion strength): new test file
`test_femtic_plot_sitemap_measures.py` (90 tests) and the 816 tests of
`test_femtic_plot_sitemap.py` (two changed for the halo defaults); all pass on a
copy of the script with the run settings of the CONFIG block set back to their
defaults, on synthetic data. Every fit measure per site and global was compared
with a plain loop over the rows and independent formulas (`numpy`,
`scipy.stats`), the distortion strength with `numpy.linalg.norm`, the ensemble
statistics with `numpy`. Maps of a made-up ensemble were looked at. **Not
tested**: a real results file; the reading of a real `/distortion` group (`h5py`
not installed: stand-in with the documented fields) and a real
`distortion_iter<N>.dat`.

**2026-11-27** (`dem.py`, fonts, styles, cm sizes): the test file has 36 new tests
(own styles, fonts and panel size, the hints for overlays outside the map, the
module `dem.py`). All 816 tests pass on a copy of the script in which the run
settings of the CONFIG block that the tests depend on were set back to their
defaults (`WORK_DIR`, `RESULTS_PATH`, `RUN_PATHS`, `COMPONENTS`, `PROFILES`,
`PROFILE_MARK_SITES = True`, `DEM_STYLE`, `DEM_CREDIT`, `CMAP_NRMS`, `NRMS_VMIN`,
`NRMS_VMAX`, `CBAR_SHRINK`, `SITE_LABELS = False`, `OUTPUT_FORMATS = ["png"]`);
with other run values some tests fail. Maps with the Vuache profile, own styles
and other fonts were drawn from made-up data and looked at. `h5py`, `pyproj` and
`rasterio` were replaced by test stand-ins (not installed, no network). The
numbers below are those of the earlier versions.

What was checked, and how. `h5py` and `rasterio` were not available and there was
no network where the script was written.

- **Unit and run tests**: `scripts/general/test_femtic_plot_sitemap.py`, 779
  tests (about 75 s; the whole `scripts/general` suite: 1291 passed, 2 skipped, 112 s), on synthetic results files (the HDF5 reader replaced by a
  stand-in that returns the same structure) and synthetic tiles: names and URLs
  of tiles, the `.hgt` reader (both sizes, void values, the overlapping edge row
  and column), the mosaic and the cache, the download with a mocked `urlopen`
  (success, 403 / 404, other errors, `.part` files), DEM files, crop and
  thinning, hillshade, map extent and frames, colour scale, assignment of the
  sites (by position, by id, order, tolerance, HTF / NMT, co-located stations),
  bands and components against the engine, nRMS against a brute-force loop over
  all rows, drawing, pages, tables, settings, return codes and command line.
  Ensemble: the statistics against `numpy` (with missing values), the discovery of
  the members, every `ENS_STAT` through `run` against a brute-force nRMS of every
  member and site, the tables, `MEMBER_NRMS_MAX` (also: one member left, none left),
  unreadable members (also the first), members with other site ids, without a
  site or without a selection, messages printed once, titles, colour scales and
  colours of the icons, settings and command line.
  Profiles and lines: the UTM transform against an independent numerical meridian
  arc (agreement about 5e-11 m) and against the 100 real Krafla `site.dat` rows;
  the zone search, `"model"` coordinates in both frames; the readers (text, GeoJSON,
  KML, KMZ, with comments, holes, broken files); the projection of the sites on
  straight and bent profiles against a plain loop (along, offset, sign, ends,
  round joins); the swath (one patch, same pixel value in the overlap); ticks;
  the specs (every error path), drawing (z-order, styles, labels, rings,
  legend), the tables, the summary, the extent, `run` and the command line.
  DEM sources (2026-11-22): names, URLs and the notice of every source; the tile
  kind from the extension; the download into the cache (whole tile, `.part` file,
  403 / 404, other errors, a broken cached file loaded once more); the window
  reader against an analytic surface (window and margin, averaging to
  `DEM_MAX_PIXELS`, nodata, flipped axes, projected rasters through a stand-in
  `WarpedVRT`, rotated and south-up rasters refused); `merge_dems` (pixel sizes,
  first valid value wins, ocean boxes in whole pixels, so that the land pixels do
  not move); `load_dem_raster` (missing tiles, ocean fill, all tiles missing),
  files, settings, credit line and `run` with every source. `rasterio` is a
  stand-in in `sys.modules` (pickled rasters, a fake `urlopen` server).
- **Mutation testing**: about 70 hand-made changes of the main logic (comparison
  signs, constants, indices, ordering, dropped checks) and 106 of the ensemble
  code; every one that changes the behaviour is caught by a test (two of the 106
  are equivalent: a one-value std is NaN anyway, and all-missing columns are NaN
  anyway). For the profiles and lines 211 changes (UTM series and signs, zone
  search, readers, profile geometry, swath, projection, ticks, specs, drawing,
  tables, `run`, command line): 207 are caught; the last four have no effect on
  the result (the `%` comment test of the text reader, because a line that starts
  with `%` is no number anyway; the candidate zones taken from the extremes of
  the longitudes, which the mean +- 1 zone covers; the `min` in the tick position,
  which only removes a rounding error; `not overlays` against `overlays is None`
  with an empty dict). The 24 that survived the first round led to new tests.
  For the DEM code (2026-11-22) about 209 changes (tile names, URLs, kind of tile,
  cache and download, window and margin, averaging, nodata, warping, merging,
  ocean boxes, clipping, `load_dem_file`, settings, credit line, command line):
  about 205 are caught; the four that survive do not change the result (two
  latitude arguments of the window reader that only matter for rotated rasters,
  the order of two lookups in `load_dem_file`, a clip of the ocean boxes that the
  merge repeats, and `fill=None` in the merge with no box). Two real defects
  were found this way and are fixed: ocean boxes were not clipped to the map when
  no fill value was given, and boxes that were not a whole number of pixels wide
  shifted the land pixels.
- **Real data**: the script was run on the Krafla RTO member `krafla_rto_26`
  (iteration 8, 8608 data rows, 100 sites, 22 frequencies, MT only) with the real
  `templates/site.dat`; the HDF5 file was read with a libhdf5 reader written for the
  test (through `ctypes`), not with `h5py`. The global nRMS for all bands and
  components is 1.387, the RMS of iteration 8 in the `.cnv` file (1.3870); the
  values of iterations 1 and 7 also agree with the `.cnv` file (2.0337, 1.3906).
  The 100 site ids are matched by position (shift 7288933.8, 418059.5 m, largest
  distance 0.7 m) and agree with the matching by number (`SITE_ID_OFFSET = 1`).
  Two pairs of ids sit at the same position (ids 59 / 89 and 86 / 88): they get
  the two `site.dat` entries each. In this run no DEM was used (no network).
- **Real data, ensemble**: only one real member was available, so a pseudo-ensemble
  was made of its iterations 1, 7 and 8 (three member directories and one
  `templates/` with the real `site.dat`). The three members are found, read and
  matched (100 of 100 sites each); their nRMS of the iteration (2.034, 1.391, 1.387)
  agrees with the `.cnv` file, and the median and std maps and the tables were
  produced. This tests the reading, the aggregation and the figures on real
  data, not the statistics of a real RTO ensemble.
- **Real data, profiles**: on the Krafla member two profiles of the same line,
  one given in lon / lat and one in UTM (zone 28 N found from `site.dat`, median
  distance 0.05 m), gave the same 36 sites in a 2 km swath; a profile given by
  centre, azimuth and length gave 14 sites in a 1 km swath; a polygon (text and
  GeoJSON) and a two-part fault file were drawn with `DISPLAY_COORDS` `"km"` and
  `"latlon"`, and the figures were looked at. The files were made for the test.
- **Colour bar size and the cut of profiles and lines** (2026-11-22): tests on synthetic figures
  (`TestColorbarSize`: sizes at the four locations with length, width, both, and a length that is
  too long; extension triangles; with and without a title; no leftover bar; no fit pass without
  a size) and on synthetic geometry
  (`TestClipPolyline` against dense sampling of polylines, `TestClipPolygon` against a grid
  count, `TestCutBox`, `TestCutProfile`, `TestCutLine`, `TestCutDrawing`, `TestCutRun`;
  `TestProfileEndLabels`, `TestProfileEndMarker`). 116 mutations of the new code (clipping,
  cut box, cut of profiles and lines, drawing, end labels, validation, colour bar fit and
  its measure): 108 are caught by the tests; the 8 that are not are equivalent (redundant
  guards, e.g. the length check of a clipped part, a zero-length guard that no profile can
  reach, or early returns that only save time). The colour bar sizes were checked on
  matplotlib 3.11.2 only (the layout code of the colour bar differs between versions).
  Not looked at with real data.
- **Not tested**: the readers on files that come from GIS programs (QGIS, Google
  Earth, `ogr2ogr`; only hand-made files); `rasterio` itself (not installed where
  this was written: only the stand-in), so the reading of a real GeoTIFF / COG and
  the warping of a raster in a projected system (`WarpedVRT`) have not run; the
  download from the AWS buckets (no network; the file names are those of the bucket
  documentation); and a real DEM in the real-data run. The default `"copernicus30"`
  needs `rasterio` on your machine; `"skadi"` does not. The Krafla area (65.7 N) is
  north of the SRTM coverage, so the "skadi" tiles there come from the other sources
  of the composite; the Copernicus DEM covers it.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-21 | Claude Sonnet 5.5 (Anthropic) | Created. Per-site nRMS for bands x components as coloured icons on a shaded relief from SRTM-format tiles (download with a cache, or a DEM file, or none); tables and summary; `site.dat` searched in `TEMPLATES_DIR`, `WORK_DIR` and next to `WORK_DIR`; ids at one position get the co-located `site.dat` entries in the order of their numbers. AI-generated; review before use. Checked on synthetic data and on the Krafla RTO member (see "Verification performed"); the DEM download and the GeoTIFF reader were not run. |
| 2026-11-21 | Claude Sonnet 5.5 (Anthropic) | A full ensemble is read: `WORK_DIR` = ensemble root (members and `templates/`), or `RUN_PATHS`; `ENS_STAT` (mean, median, min, max, std, percentile) over the members for every site and selection; `MEMBER_NRMS_MAX`; unreadable members are skipped; new tables `_members.csv`, `_ens_stats.csv`; ensemble summary, titles, colour bar label and a sequential scale for the std; `--runs`, `--stat`. Single-run output unchanged. AI-generated; review before use. Checked on synthetic ensembles and on a pseudo-ensemble of three real Krafla iterations. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | Profile lines and other polylines: `PROFILES` (points, file, start + end, centre + azimuth + length; swath, ticks, end labels, the sites in the swath with `along_km` / `offset_km`) and `LINES` (points, segments, text / GMT, GeoJSON, KML, KMZ; polygons with fill); coordinates lonlat, latlon, utm (own Krueger series, zone found from `site.dat`) and model; legend (`LEGEND_LOC`); map extent with the profiles; new tables `_profiles.csv`, `_profile_sites.csv`; `--profile`, `--line`, `--no-overlays`. Without `PROFILES` and `LINES` the output is unchanged. AI-generated; review before use. Checked on synthetic data (417 tests) and on the real Krafla results; the readers were not tried on files from GIS programs. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | DEM: default Copernicus DEM GLO-30 (`DEM_SOURCE` `"copernicus30"`, also `"copernicus90"`, `"tiles"` with own URL or path pattern, GeoTIFF or `.hgt`); GeoTIFF / COG read with `rasterio` (window, averaging to `DEM_MAX_PIXELS`, warping of projected rasters), tiles merged, ocean tiles filled; the AWS Terrain Tiles are now `"skadi"` and `"srtm"` is refused; `DEM_URL_TEMPLATE` default None, `DEM_CACHE_DIR` default `dem_cache`; credit line = the licence notice; example lines for the GLO-30 (cache, colour relief, offline, own tile names, one GeoTIFF, Python). AI-generated; review before use. Checked with 596 tests and about 209 mutations on a `rasterio` stand-in; `rasterio`, the real GeoTIFF reading, the warping and the AWS download were not run. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | `CBAR_LENGTH`, `CBAR_WIDTH` [cm]: the size of the colour bar (the figure title is now set before the bar). Profiles and lines are cut at the map box made smaller by `OVERLAY_CUT_MARGIN_KM` (default 1 km): both ends of a cut profile are inside the map, end labels, swath, rings and ticks follow (ticks keep the distances of the whole profile). End labels in `start` / `end`: `start=(x, y, "A")`, `end=(x, y, "A'")`; `PROFILE_END_MARKER`. AI-generated, review before use. Checked with 779 tests and 116 mutations on synthetic data; not run on real results. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | `MAP_INCLUDE_PROFILES` now defaults to `False`: the map box (`"sites"`: sites + margin) is not enlarged by profiles that go beyond it; they are cut at that box (`OVERLAY_CUT_MARGIN_KM`). `True` gives the earlier behaviour. This changes the extent of maps with profiles that went beyond the sites. AI-generated, review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | All user settings are km: `SITE_MATCH_TOL` (`0.015`; before `15.0` m) and `"utm"` / `"model"` positions of `PROFILES` / `LINES` typed in the settings (before: m; the default profile is the same one written in km). Personal settings in metres must be converted; values that look like metres are refused. Coordinates read from files stay in m. `--profile` (degrees) is unchanged. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | (1) The DEM routines moved to the new module `modules/dem.py`. (2) Fonts are user settings (`FONT_FAMILY`, `FONT_RC`, sizes and weights). (3) Profiles and lines: the "Vuache fault" entry was not drawn because its (longitude, latitude) pairs were read with `coords="latlon"`; it is now `"lonlat"`, with `labels=False` and a legend label. Style settings and per-entry keys for profiles and lines; the warning for an overlay outside the map gives the ranges and a hint on swapped coordinates. (4) `PANEL_SIZE` is in cm (before: inch), default `(12.2, 11.2)`. AI-generated; review before use. Tested on synthetic data only. |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Halos off by default (`PROFILE_HALO`, `LINE_HALO` `False`; new `MAP_HALO` `False` for site names, scale bar and DEM credit). New `SITE_MEASURES`, `DISTORTION_FILE`, `MEASURE_SCALES`, `--measures`: maps and tables of the fit measures (`misfit_measures.py`) and of the galvanic distortion strength `\|C - I\|`. With `SHOW = False` every figure is closed once saved. AI-generated, review before use. Checked with synthetic data only (see "Verification performed"). |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Dimensionality of the observed impedances (new module `dimens.py`): measures `dim`, `ptdim`, `ptskew`, `ellipt`, `swift`, `bahr`, settings `DIM_*`, `--dim-source`, tables `_dimensionality.*`, class colour bar. Outputs of the other measures unchanged. AI-generated, review before use. Checked with made-up and sample data and a stand-in results reader only. |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Wording only: `DIM_ERROR_PERCENT` is a percentage of max(\|Re\|, \|Im\|) of each element, not of \|Z\|. AI-generated, review before use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | Documentation only: `"latlon"` / `"lonlat"` now mean the same in the slice scripts as here. AI-generated; review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | The DEM routines are imported from `modules/util.py`; `modules/dem.py` was merged into it and removed. No other change. AI-generated; review before production use. |
| 2026-12-05 | Claude Sonnet 5.5 (Anthropic) | New `SITE_MEASURES` entry `"pt"`: phase tensors of the sites as filled ellipses, one panel per frequency band (the bands of the dimensionality maps), read from the data type `PT` of the results file or computed from the impedances (`MT`); observed, calculated or both; fill colours phi_min, phi_max, beta, ellipticity, class. Settings `PT_*`, table `_phase_tensor.csv`, summary section, `_profile_sites.csv` columns, `--measures pt`. Other measures and their outputs are unchanged (39 files compared). AI-generated; review before production use. Tested on made-up data through a stand-in results reader; not run on a real results file. |

## From the module docstring (`femtic_plot_sitemap.py`)

```text
Changelog
---------
2026-11-21  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            created. Per-site nRMS for bands x components on an SRTM shaded
            relief, DEM download from the AWS Terrain Tiles with a cache.
            site.dat is searched in TEMPLATES_DIR, WORK_DIR and next to
            WORK_DIR (ensemble layout); ids at one position are given the
            site.dat entries at that position in the order of their numbers
            (two stations at one place in the Krafla data).
2026-11-21  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            a full ensemble is read. WORK_DIR = ensemble root (members and
            templates/) or RUN_PATHS; every member is read, matched to the
            sites and evaluated on its own; ENS_STAT (mean, median, min, max,
            std, percentile) over the members per site and selection;
            MEMBER_NRMS_MAX; unreadable members are skipped; new tables
            _members.csv and _ens_stats.csv; ensemble summary, titles ({M},
            {stat}), colour bar label and a sequential scale (CMAP_SPREAD) for
            the std; command line --runs, --stat. Output of a single run
            unchanged.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            profile lines and other polylines on the maps. PROFILES (points,
            file, start + end, or centre + azimuth + length_km; swath with the
            sites in it, ticks with distances, end labels) and LINES (points,
            segments, text / GMT, GeoJSON, KML, KMZ; polygons with fill),
            coordinates lonlat, latlon, utm (own Kruger series, zone from
            site.dat) or model (frame and shift of the site assignment);
            legend with the labelled items (LEGEND_LOC); the map extent can
            include the profiles (MAP_INCLUDE_PROFILES); new tables
            _profiles.csv and _profile_sites.csv; command line --profile,
            --line, --no-overlays. Without PROFILES and LINES the output is
            unchanged.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            the default DEM is the Copernicus DEM GLO-30 instead of the AWS
            Terrain Tiles. DEM_SOURCE "copernicus30" (default), "copernicus90",
            "skadi" (the former "srtm", now named for what the tiles are:
            "srtm" is refused with a hint), "tiles" (own URL or path pattern,
            GeoTIFF or .hgt), "file", "none". GeoTIFF tiles and files are read
            with rasterio, windowed and averaged down to DEM_MAX_PIXELS; a
            raster in a projected system is warped to lon / lat; tiles are
            merged (also with different pixel sizes; ocean tiles are filled
            over the map and a margin of three pixels only); credit line of the maps
            = the licence notice, wrapped to the width of the panel;
            DEM_URL_TEMPLATE is now None = the URL of the source;
            DEM_CACHE_DIR default "dem_cache" (was "srtm_cache"; tiles of the
            old cache can be copied there).
2026-11-22  Claude Sonnet 5.5 (Anthropic), later: example lines for the
            Copernicus GLO-30 in the CONFIG block, the Usage and the readme
            (cache, colour relief, offline, own tile names, one GeoTIFF).
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            CBAR_LENGTH, CBAR_WIDTH [cm] set the size of the colour bar (the
            length with the extension triangles; the figure is laid out without
            drawing and the bar made again until it has the size; CBAR_SHRINK
            as before without them; CBAR_SHRINK is checked, 0 < s <= 1).
            Profiles and lines are cut at the map box made smaller by
            OVERLAY_CUT_MARGIN_KM (default 1 km; None = not cut): both ends of
            a cut profile are inside the map, the end labels stand at the cut
            ends, the swath is flat there, rings and ticks follow, the ticks
            keep the distances of the whole profile (tables unchanged; message
            with the km shown). End labels in the start / end keys,
            start=(x, y, "A"), end=(x, y, "A'"); PROFILE_END_MARKER marks the
            ends with a symbol. Tests on synthetic data only.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            MAP_INCLUDE_PROFILES now defaults to False: the map box (MAP_EXTENT_MODE
            "sites": sites + margin) is not enlarged by profiles that go beyond it;
            they are cut at that box (OVERLAY_CUT_MARGIN_KM). True restores the
            earlier behaviour (box large enough for the profiles).

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              Settings in km: SITE_MATCH_TOL (0.015; before 15.0 m) and
              PROFILES / LINES positions with coords = 'utm' or 'model'
              typed in the settings; values that look like metres are
              refused. Coordinates read from files (site.dat, text files of
              a profile or line) stay in metres. Tested on synthetic files
              only. AI-generated; review before production use.

2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) The DEM functions moved to the new module modules/dem.py,
            which this script now needs. (2) Style of profiles and lines:
            new settings PROFILE_* and LINE_* (colour, width, style,
            opacity, order, halo, markers; end markers, texts, ticks,
            swath, rings; fill), each also a key of an entry of PROFILES
            / LINES; the warning for an overlay outside the map says
            where it is and hints at exchanged lon / lat. The default
            profile "Vuache fault" did not show: its points are
            (lon, lat) but coords was "latlon"; now "lonlat" (also
            labels=False and a legend entry). (3) Fonts are settings (see
            "Appearance"). (4) PANEL_SIZE is in cm (before: inch; the
            default (12.2, 11.2) is about the former (4.8, 4.4)); panels
            below 6 cm get a note. Tested on synthetic data only.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) Halos are off by default: PROFILE_HALO and LINE_HALO are now
            False; the halo of the site names, the scale bar and the DEM
            credit (before: always drawn) is the new setting MAP_HALO
            (False; MAP_HALO_COLOR, MAP_HALO_WIDTH). (2) New settings
            SITE_MEASURES, DISTORTION_FILE, MEASURE_SCALES and option
            --measures: maps, tables and summary sections of the fit
            measures of modules/misfit_measures.py and of the galvanic
            distortion strength |C - I|. With the default SITE_MEASURES =
            "nrms" the nRMS tables and summary are as before. (3) With
            SHOW = False every figure is closed as soon as it is saved.
            Tested on synthetic data only; the reading of a real /distortion
            group (h5py not installed) has not been run.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (b) Dimensionality of the observed impedances (new module
            modules/dimens.py): SITE_MEASURES "dim", "ptdim", "ptskew",
            "ellipt", "swift", "bahr", settings DIM_*, option --dim-source,
            tables <OUTPUT_BASENAME>_dimensionality.*; a colour bar of class
            names (turned by 45 deg on a horizontal bar). Outputs of the
            other measures are unchanged. Tested with synthetic and sample
            data through a stand-in for the HDF5 results reader (h5py not
            installed); not run on a real results file.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (c) Wording only: DIM_ERROR_PERCENT is a percentage of
            max(|Re|, |Im|) of each element, not of |Z|.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Comment only: the note that "latlon" meant [lon, lat] in the
              slice scripts is removed; since femtic.py of this date the
              tags "latlon" / "lonlat" mean the same there as here. No
              change of the code. AI-generated; review before production
              use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              The DEM functions are now imported from modules/util.py
              (modules/dem.py was merged into it and removed). No other
              change. AI-generated; review before production use.

2026-12-05  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            New SITE_MEASURE "pt": phase tensors of the sites as filled
            ellipses, one panel per frequency band (the bands of the
            dimensionality maps), read from the data type "PT" of the
            results file or computed from the impedances ("MT");
            observed, calculated or both. Settings PT_*, option
            --measures pt, table <OUTPUT_BASENAME>_phase_tensor.csv, a
            section in _summary.txt, columns in _profile_sites.csv. Fill
            colours: phi_min, phi_max, beta, ellipticity, class (ptdim).
            Other measures and their outputs are unchanged. Tested with
            synthetic data through a stand-in for the HDF5 reader; not run
            on a real results file.
```
