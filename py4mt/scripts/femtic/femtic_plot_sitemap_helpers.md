# femtic_plot_sitemap.py - helper functions: what can come from, or go to, the modules

Generated 2026-12-19 by Claude Sonnet 5.5 (Anthropic). AI-generated; review before use.

Request: "go through plot_sitemap, and check which reusable helper functions can be
taken from/put to modules (probably femtic or util) and imported from there."

This is a report with a proposal. NOTHING in the modules was changed, and the script
was not changed for this report. Say which items to carry out and I do them, with an
equivalence test for each.


## 0. Status after the second delivery (py4mt_sitemap_helpers_2026-12-19.zip)

You asked me to go on while you were away, so the items of this report that need no decision were carried out, in
copies of the modules (your tree is untouched). The script gives the same figures (pixel for pixel), tables and
messages as before in 37 runs, and the 13 test suites pass (576 checks).

```
Done                                         Where it is now
===========================================  ===========================================
A1  _case_name                               femtic_misfit.display_name
A6  decade_bands                             femtic_misfit.select_bands(label=...)
B1  GeoTIFF image reader (~300 L)            util (read_geotiff_image, image_for_map, ...)
B2  polyline readers (132 L)                 util
B3  clip_polyline, clip_polygon (84 L)       util
B4  settle_layout, save_figure, wrap_credit, util (nice_length, layout_pass are public)
    missing_fonts, _nice_length
B5  make_norm                                util (say= argument)
B6  add_colorbar, _cbar_size_in              util, as add_sized_colorbar (say=, say_once=)
B7  assign_sites, spread_colocated,          femtic_misfit
    find_site_dat
B8  row_residuals, nrms_pooled,               femtic_misfit
    nrms_per_site
D4  fm._NO_STATION_POSITION                  femtic_misfit.NO_STATION_POSITION (public)

Left for you to decide                       Why
===========================================  ===========================================
A2  phase tensor functions                   dimens needs public names / a decision on its API
A3  UTM functions                            util's take scalars only; real pyproj not testable here
A4  site.dat readers (three)                 lenient and strict readers differ; merge changes behaviour
A8  circular_mean                            the two definitions differ (see A8)
B9  ellipse_polygons                         no obvious module (data_viz or dimens)
B10 anchor, resolve_work_dir                 tiny; identical copy in femtic_ens_misfit.py
D1  modules/dem.py                           delete or archive: your decision
D2, D3                                       duplicates inside the modules
```

Placement: util already holds shared plot-script helpers (resolve_title, check_cbar_location: "so that scripts need no
femtic_viz"), and the script already imports util, so B1 to B6 went there; femtic_viz is large and was not imported
by the script before. The sections below are as written before the move.


## 1. Summary

```
Group  What                                          Script lines   Action
=====  ============================================  ============   =========================
A      Same job already done in a module                  ~ 190     import instead (needs
                                                                    small module changes)
B      Reusable, no counterpart in any module             ~ 900     move to a module
C      Script-specific (settings, CLI, drawing of         ~ 4700    stays
       panels, run logic)
D      Housekeeping found on the way (modules)                      see section 5
```

The script has 214 functions and classes (5767 lines). Most of it (the run logic
`_run` alone has 658 lines, `main` 164) is tied to the CONFIG block and stays.
The modules are used already for: the data set (femtic_misfit.build_dataset,
band_index, match_sites_by_coords, resolve_run, expand_paths), the fit measures
(misfit_measures), dimensionality (dimens, lazily), the DEM (util), distortion files
(femtic.read_distortion_file, read_results_distortion).

Nothing in the modules does what is in group B: no GeoJSON / KML reader, no 2-D
polyline clipping, no RGB GeoTIFF reader, no layout-settling or sized colour bar.


## 2. Group A - the module has it (or most of it)

Equivalence: T = compared numerically, R = both read, J = judged from name and
docstring only.

```
 #  Script function                  Module counterpart                 Eq  Verdict
==  ===============================  =================================  ==  ======================
A1  _case_name (6 L)                 femtic_misfit.display_name         R   Same logic. Use it:
                                     (name, case)                           fm.display_name(text,
                                                                            cfg["SITE_LABEL_CASE"]).
                                                                            Only difference: "" for
                                                                            an empty name.
A2  phase_tensor (15 L)              dimens._phase_tensor (zr, zi)      T   Identical (max diff 0.0)
    pt_parameters (19 L)             dimens._pt_invariants (+rot_deg)   T   Identical (1e-14), other
    pt_class_codes (8 L)             dimens._pt_class                   T   key names, rot_deg
    ft_sign (18 L)                   dimens._ft_sign (zr, zi)           T   argument forms differ
                                                                            (see below)
A3  utm_forward, utm_inverse,        util.latlon_to_utm_zn,             T   Agree to 0.8 mm / 8e-9
    _krueger (54 L), utm_zone_of     util.utm_to_latlon_zn,                 deg, BUT util takes
    (3 L)                            util.utm_zone_from_latlon              scalars only (see below)
A4  read_site_dat (30 L)             femtic.read_site_dat (73 L)        R   Three readers of one
                                     femtic_misfit._read_site_dat_xy        file; rules differ (below)
A5  find_site_dat (11 L)             the loop inside                    R   Pull the loop out of
                                     femtic_misfit.load_site_names          load_site_names
A6  decade_bands (21 L)              femtic_misfit.select_bands         T   Same bands; labels
                                                                            differ (below)
A7  parse_measures (36 L)            misfit_measures.site_measures      R   Script's is the superset
                                                                            (adds dim, pt, distortion
                                                                            names) and calls
                                                                            mm.site_measures: stays
A8  circular_mean (14 L)             dimens._angle_mean                 T   NOT equivalent (below)
A9  add_colorbar (70 L)              femtic_viz.add_colorbar (75 L)     R   Same name, different
                                                                            function (below)
```

Details.

A1 is a one-line change and safe.

A2 - phase tensor. The script's four functions say "as dimens" in their docstrings
and reproduce the private functions of dimens exactly: `phase_tensor` equals
`dimens._phase_tensor` to 0.0, `pt_parameters` equals `dimens._pt_invariants` at
rot_deg = 0 (phimax, phimin, beta, azimuth, ellipticity to 0.0; alpha to 1e-14),
`pt_class_codes` equals `dimens._pt_class` for the same thresholds, `ft_sign` gives
the same sign and share (-1, 0.54). Differences to settle before a swap:
dimens takes real and imaginary part as two arrays, the script one complex array;
dimens names the keys "pt_phimax_deg" ...; dimens adds `rot_deg` to alpha and azimuth;
`ft_sign` of the script takes a list of tensors and also returns n; where the real
part of Z is singular the script returns NaN in all four elements, dimens +-inf in some
(e.g. -inf -inf for Re Z = [[0, 0], [3, 0]]).
Proposal: make them public in dimens (`phase_tensor(z)` accepting a complex array,
`pt_parameters(pt, rot_deg=0.0)`, `pt_class`, `ft_sign`), keep the old private names
as aliases, and import them in the script. data_proc.compute_pt (phase tensor with
error propagation, Z of shape (n, 2, 2)) is a third phase tensor routine; I did not
compare it, it returns errors as well and has a different interface.

A3 - UTM. The script has a vectorised Krueger series (arrays of positions in one call);
util has scalar functions with a pyproj branch and a series fallback. Compared over
200 random points of one zone (+-3.2 deg around the central meridian, lat 40 to 60,
and one southern-hemisphere point): forward max 0.07 mm in easting and 0.76 mm in
northing, inverse 8e-9 deg in lon and 1.4e-9 deg in lat. IMPORTANT: pyproj is not
installed where I test, so util ran its built-in series fallback; the pyproj branch
of util was NOT compared. util's functions fail on arrays (float() of an array:
TypeError). So this is not a plain import: util's two functions would have to accept
arrays first (np.asarray, vectorised fallback), then the script's three functions
go. `utm_zone_of(lon)` equals `util.utm_zone_from_latlon` for the standard zones
(neither handles Norway / Svalbard).

A4 - site.dat. Three parsers:
  - femtic.read_site_dat: comma only; raises on a line that does not fit
    (FileNotFoundError, ValueError with file:line); `site_names` filter.
  - femtic_misfit._read_site_dat_xy: white space or comma; skips lines that do not
    fit; returns tuples (name, sitenum, easting, northing).
  - script read_site_dat: as the second, returns dicts, checks lat / lon range,
    ValueError if no site.
Proposal: one reader, femtic.read_site_dat(path, site_names=None, *, strict=True),
where strict=False gives the lenient behaviour (white space allowed, bad lines
skipped, range check); the other two become calls to it. Default behaviour of the
existing callers does not change.

A6 - bands. `decade_bands` calls `fm.band_index` and has the same selection logic
as `fm.select_bands`. The labels differ for periods of 1000 s and more: the script
writes "100 - 1000 s" (its `_num`), the module "100 - 1e+03 s" (format .3g). That is
presumably why the copy exists. Proposal: `select_bands(..., label=None)` taking a
label function, or fix `band_label`. Both keep the old output as the default.

A8 - circular mean. Do NOT swap. The script returns the direction of the mean unit
vector, in (-period/2, period/2]; dimens returns that centre plus the arithmetic
mean of the deviations wrapped around it, in [0, period). They agree to 0.07 deg for
the angles 10, 20, 170, 175 (period 180), and differ by 6 deg for a near-uniform
scatter (period 90). Which definition is wanted for the phase tensor azimuth is your
decision.

A9 - colour bar. The script's `add_colorbar` repeats layout passes until the bar has
the requested length and width in cm (CBAR_LENGTH, CBAR_WIDTH) and supports class
ticks; femtic_viz.add_colorbar sizes the bar in one step in inches. Same name,
different function: importing one over the other would change the figures. This is a
group B candidate (below), under a new name.


## 3. Group B - reusable, nothing like it in the modules

Each is stateless (or can be made so) once `cfg` and `_say` are replaced by arguments.
Convention of the modules (from util/dem): stateless functions, every option an
argument, nothing read from script settings, a `say` argument for messages.

```
 #  Functions (script lines)                         Target        Notes
==  ===============================================  ============  =========================
B1  geotiff_georef, read_geotiff_image,              util          Next to read_raster_window
    image_for_map, _rgba_from_array,                               and load_dem_file, which
    _read_pixels_tifffile / _pillow, _geokeys,                     read elevation with
    _block_mean_rgba, _resample_rgba,                              rasterio; these read RGB
    _ImageFormatError (~300 L)                                     images with tifffile or
                                                                   Pillow. The wrapper
                                                                   load_image_basemap(cfg)
                                                                   stays in the script.
B2  read_text_polylines, read_geojson_polylines,     util          No GeoJSON / KML reader
    read_kml_polylines, read_geometry_file (132 L)                anywhere in the modules.
B3  clip_polyline, clip_polygon (84 L)               util or       2-D clipping to a box.
                                                     femtic_viz    femtic_viz has only
                                                                   _clip_polyline_to_slab
                                                                   (3-D, plane slab).
B4  settle_layout, _layout_pass, save_figure,        femtic_viz    save_figure handles the
    wrap_credit, missing_fonts, _nice_length                       transparent inline face
    (~70 L)                                                        of IPython.
B5  make_norm (41 L)                                 femtic_viz    Two-slope colour scale
                                                                   with `extend`; the modules
                                                                   have PowerNorm only.
B6  add_colorbar + _cbar_size_in (95 L)              femtic_viz    As add_colorbar_sized;
                                                                   needs settle_layout (B4).
B7  assign_sites (63 L), spread_colocated (31 L),    femtic_misfit assign_sites already
    find_site_dat (11 L)                                           builds on
                                                                   match_sites_by_coords.
B8  row_residuals, nrms_pooled, nrms_per_site        femtic_misfit "Same arithmetic as
    (39 L)                                           or            site_nrms" (docstring):
                                                     misfit_measures  site_nrms could call
                                                                   row_residuals.
B9  ellipse_polygons (30 L)                          data_viz or   Pure geometry of phase
                                                     dimens        tensor ellipses; data_viz
                                                                   has add_pt (curves) only.
B10 anchor (4 L), resolve_work_dir (3 L)             util          anchor is IDENTICAL in
                                                                   scripts/femtic/
                                                                   femtic_ens_misfit.py.
```

Two things to know about B1:
  - util imports pyproj at the top (`import pyproj`, line 55), and the script imports
    util. So pyproj is already required to start the script. The image reader imports
    pyproj lazily and says "install pyproj or use gdalwarp" when it is missing; that
    branch can never be reached from this script. Harmless; it would go when B1 moves.
  - The GeoTIFF reader is tested (154 checks) against the script as a whole. After a
    move it needs the same checks against util.

Not examined in detail (judged from names and docstrings only; to be read before any
move): `band_average`, `aggregate_members` / `ens_statistic` / `parse_stat` (compare
with femtic.ensemble_stat_map), `profile_*` / `project_on_profile` (compare with
femtic_viz.sample_polyline), `read_run_distortion` / `distortion_per_site` (wrappers
around femtic.read_results_distortion), `to_lonlat` / `make_geo` / `local_km`.


## 4. Group C - stays in the script

The CONFIG block and everything driven by it: `settings`, `check_*`, the CLI (`main`),
`_run`, `run`, `run_sites`, `plot_page`, `draw_panel`, `draw_overlays`, `fit_to_maps`,
`panel_title*`, `label_text*`, `make_title`, the table writers, the overlay and
profile specs, `load_basemap` / `load_image_basemap` (the cfg adapters).


## 5. Group D - housekeeping in the modules, found on the way

1. modules/dem.py (750 lines, with dem_readme.md and dem_changelog.md) is a
   byte-identical copy of the DEM section of util.py (all 35 shared names identical);
   nothing imports it. util_changelog.md says dem.py was merged into util on
   2026-11-29. A leftover: delete or archive.
2. femtic_misfit._check_cbar_location duplicates femtic_viz.check_cbar_location (only
   the error text differs).
3. femtic_misfit._read_site_dat_xy is a third copy of the site.dat parser (A4).
4. The script uses a private name of femtic_misfit (`fm._NO_STATION_POSITION`) and
   reaches femtic through `fm.fem`. A public name / a direct `import femtic` is safer.
5. The tarball holds an older copy of femtic_plot_sitemap.py in scripts/femtic/ and
   a second tree in scripts/scripts/femtic/. That copy also has other values in its
   CONFIG block (PT_COLOR, SITE_SIZE, SITE_LABEL_SLICE, LABEL_BY_BLOCK sites, SHOW)
   than the version I deliver; I did not take them.


## 6. Suggested order, and how each step would be checked

```
Step  Items         Risk     Check
====  ============  =======  ============================================================
1     A1, D1, D4    none     test suites of the script; nothing else imports dem.py
2     A4, A5, B7    low      old and new readers on the same site.dat files (good, bad
                             lines, white space); assign_sites unchanged on a results file
3     A6, B8        low      band masks and labels identical for 1 and 4 per decade, with
                             periods from 1e-3 to 1e4 s; site_nrms values identical
4     A2            medium   dimens: public names + aliases; all dimens users still pass
5     A3            medium   util UTM functions on arrays; compare with real pyproj (not
                             possible where I work) before the script drops its series
6     B1, B2, B3    medium   the 154 image checks and the polyline checks run against util
7     B4, B5, B6    medium   pixel comparison of figures before / after; colour bar sizes
```

What I could NOT check: the pyproj branch of util (pyproj is not installed here), any
module code that needs h5py (stubbed), real FEMTIC results files, and any script of
yours outside the tarball. The modules in the tarball are identical to the ones I
tested the script against.

Method: all 1120 functions of the modules (without the dead dem.py) and the 211
functions of the script (and 989 functions of 79 other scripts of the tarball) were
indexed; compared by name, by fuzzy name, and by overlap of 6-token sequences of the
code (as written, and with identifiers neutralised), plus a search of the modules for
the concepts (UTM, phase tensor, polyline, clip, nRMS, site.dat, circular mean,
colour bar, fonts, GeoTIFF, scale bar, ...). The pairs found were then read, and
compared numerically where marked T. A function that is a copy with a different
name and different code would not have been found by this.
