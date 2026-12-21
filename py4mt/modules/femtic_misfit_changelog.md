# femtic_misfit -- changelog

Change history of `femtic_misfit.py` and its readme `femtic_misfit_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- site assignment and residual helpers moved in from femtic_plot_sitemap.py

Request: "afterwards go through plot_sitemap, and check which reusable helper functions can be taken from/put to modules (probably femtic or util) an imported from there." (carried out for the part of the report `femtic_plot_sitemap_helpers.md` that needs no decision.)

- New: `find_site_dat(spec, search_dirs)`, `spread_colocated(info, id_to_site, sites, tol)`,
  `assign_sites(ds, sites, *, match, tol, offset)` (index of the site.dat site for every row of a data set; uses
  `match_sites_by_coords`; several site ids at one place get the entries of site.dat in order),
  `row_residuals(ds)`, `nrms_pooled(r_re, r_im, mask)`, `nrms_per_site(r_re, r_im, mask, site_index, n_sites)`.
  The code is the script's; only the names of this module replace `fm.` (`NO_STATION_POSITION`, `REAL_ONLY_TYPES`,
  `match_sites_by_coords`).
- New public name `NO_STATION_POSITION` (the private `_NO_STATION_POSITION` stays as an alias).
- `select_bands(..., label=None)`: new keyword; `label` is a function `(k, per_decade, axis) -> text` for the band
  labels (default: `band_label`, as before). The script uses it for labels like "100 - 1000 s" (`band_label` gives
  "100 - 1e+03 s").
- Nothing else in the module was changed; `site_nrms` still has its own copy of the arithmetic of `row_residuals`
  (the two give the same numbers; not merged, to keep `site_nrms` as it is).
- Tested: with these functions imported, `femtic_plot_sitemap.py` gives the same figures (pixel for pixel), tables and
  messages as before in 37 runs (among them site matching by position and by id, with offset, and bands per decade
  and per half decade, period and frequency) and passes its 13 test suites.
- Not run: a real HDF5 results file (a stand-in reader was used), `test_femtic_misfit.py`.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_misfit_readme.md`)

### Verification

- Syntax and ASCII check of the three new files; `femtic`, `inverse`,
  `data_viz`, `femtic_viz` and `femtic_misfit` import in a clean interpreter
  (`python -I`).
- h5py is not installable in the authoring environment, so
  `femtic.read_results_data` was replaced by a synthetic stand-in (pickle files
  named `results_iterN.h5`; MT, APP_RES_AND_PHS and VTF rows with the VTF
  stations numbered 1001.., 6 sites x 8 frequencies, 3 iterations per run;
  8 ensemble members and 2 single runs). The real `femtic.py`, `inverse.py`,
  `data_viz.py` and `femtic_viz.py` were used otherwise.
- Results identical to `femtic_data_misfit.py` (tables byte for byte, PNG
  figures pixel for pixel) for singles and for an ensemble, methods
  crossplot, histogram, qq, curves and nrms; details in
  `femtic_ens_misfit_readme.md` and `femtic_mod_misfit_readme.md`.
- `test_femtic_misfit.py` (pytest, no h5py needed: synthetic reader): moments
  against `scipy.stats`, table columns, output-directory rules, site list with
  single pdf / jpg files, names in any case from a local `site.dat`, titles.
- `make_settings`: defaults are copies (changing one list does not change the
  next call), unknown names raise `KeyError`, there is no `RUN_MODE`.

### Changelog

#### 2026-11-27 -- choice of the plotted measures, sizes in cm (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- The measures of data fit that are plotted can be chosen: `PANEL_MEASURES` (panel boxes),
  `PANEL_MEASURES_FONTSIZE`, `HIST_SCALE_MEASURE` (red curve and blue lines of the histograms),
  `SITE_MEASURES` (outliers, curve titles, site map, ordering of sites) and
  `CURVES_MAP_MEASURE_RANGE`; see "Choosing the plotted measures". The defaults give the
  output of before (compared on synthetic data).
- `PANEL_SIZE`, `HIST_PANEL_SIZE`, `QQ_PANEL_SIZE` and `CURVES_PANEL_SIZE` are in **cm**
  (before: inch). Defaults: `8.382`, `7.62`, `7.62`, `(10.668, 8.636)`, i.e. the former
  `3.3`, `3.0`, `3.0`, `(4.2, 3.4)`. Multiply personal values by 2.54.
- New module `misfit_measures.py` (needed in `modules/`): `sample_moments`, `fit_measures` and
  `qq_quartile_line` moved there (still importable from `femtic_misfit`).
- New keywords of the plot functions: `measures`, `box_fontsize` (`plot_crossplot_datatype`,
  `plot_residual_histograms`, `plot_qq_bands`), `scale_measure` (histograms); `measure` of
  `select_sites`, `site_map_data` and `find_site_outliers`; `measures` of `format_site_nrms`.
  The `panel_size` arguments of these functions are still in inches.
- Tests: `scripts/general/test_femtic_misfit_measures.py` (synthetic data).

#### 2026-11-26 -- site tolerances in km (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- All user settings are in km, as in the other scripts: `SITE_MERGE_TOL` `0.001` (before `1.0` m) and
  `CURVES_SITE_TOL` `0.015` (before `15.0` m). A personal setting in metres must be converted; a value
  of 1 or more is refused with a message and the run stops.
- Site coordinates read from `site.dat` and from the results file stay in metres.
- `run_models` / `run_ensemble` return 1 for such a value. `build_dataset` (`site_merge_tol`) and the
  matching functions of the library still take metres; the settings are converted on the way in.
- Tested on synthetic files only.

#### 2026-11-26 -- optional single-panel figures (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New setting `SINGLE_PANELS` (default `False`, figures as before): `process_runs`, `run_curves`
  and `run_outliers` draw one figure per panel; shorter titles; tables unchanged. With
  `PANEL_TITLES = False` the panel label is a title line of its own; the saved page is fitted
  to the drawing (`_save(..., tight=True)`).
- New keywords `bands` (`plot_residual_histograms`, `plot_qq_bands`) and `parts`
  (`plot_site_outliers`); title placeholders `{panel}`, `{band}`.
- `femtic_ens_misfit.py` does not set it, so ensemble runs are unchanged.

#### 2026-11-22 -- method "outliers": sites outside the nRMS limits (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New method `"outliers"` (add it to `METHODS`): the sites whose nRMS (the value of
  `<prefix>_site_nrms.txt`) is outside the limits of the distribution of the site nRMS values.
  `OUTLIER_METHOD` `"quantile"` (default: the 2.275 / 97.725 % quantiles, the 2-sigma tail levels),
  `"sigma"` or `"mad"`; `OUTLIER_SIGMA`, `OUTLIER_SIDE`, `OUTLIER_LOG10`, `OUTLIER_MIN_N`,
  `OUTLIER_PLOT`. Writes `<prefix>_site_outliers.txt` (the sites outside), `.csv` (every site with
  its flag) and a figure. `CURVES_SITES = "outliers"` draws the curves of these sites only.
- `femtic_misfit.py`: new `normal_tail`, `outlier_limits`, `find_site_outliers`,
  `format_site_outliers`, `format_site_csv`, `plot_site_outliers`, `run_outliers`,
  `outlier_summary`, `named_site_info` (the site names that `run_curves` read in its body, now shared)
  and `_site_search_dirs` (the search directories for `site.dat`, moved out of `process_runs`).
  `process_runs` runs `"outliers"` before `"curves"` (which ends the run); the drivers count it as a
  method. The other methods and their output are unchanged.
- The quantile limits flag the extreme sites by construction (see "Site outliers"); this is the
  definition asked for, `"mad"` and `"sigma"` are there for the other question.
- Tested on synthetic per-site tables and datasets (117 tests in `test_femtic_site_outliers.py`:
  the limits of the three methods, flags, one-sided and log10 variants, table, CSV, figure,
  the run with its files, `CURVES_SITES = "outliers"` with the plotting replaced, the dispatch in
  `process_runs`, the defaults of the two scripts; 71 hand-made code changes, 70 caught, the other has no
  effect on the result). **Not run on results of a real run.**

#### 2026-11-21c -- site map in an own row, size in cm (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- `CURVES_MAP_PLACEMENT` `"top"` / `"bottom"` (also spelled `"above"` / `"below"`, as in `CURVES_LEGEND_LOC`): the map
  gets an own row above / below the panels, across the whole width of the figure, like the own column of `"right"` /
  `"left"`. The figure gets higher by `CURVES_MAP_SIZE`, and the row is as high as asked: the margins of the figure
  (title, axis labels, legend below the panels) are measured in one layout pass (no drawing) and taken into account,
  so the panels give up the room, not the map. New constant `MAP_PLACEMENT_ALIASES`, new functions `map_size_in` and
  `_fit_map_row`.
- **`CURVES_MAP_SIZE` is now in cm** (it was in inches; default `4.3` = 1.7 in, so the default figure is the same).
  A value in inches from the first version of the map (`1.7`) would give a map of 1.7 cm: multiply by 2.54.
- Without the map (`CURVES_MAP = False`) and with the placements `"right"`, `"left"` and the four corners the code
  is the same as in 2026-11-21b.
- Checked with `scripts/general/test_femtic_misfit_map.py` (95 tests, stand-in for `femtic.read_results_data`):
  row outside the panels and across their width, figure higher and not wider, row height = `CURVES_MAP_SIZE` (3.0, 4.5,
  5.5 cm, with and without the legend below), panels keep their height within 25 %, observed only, same points and
  colours as the column, `"above"` / `"below"` spelling, size in cm for column, row and inset, no map = default
  figure, no layout measurement possible (old Matplotlib) = ratios as set. Deliberately broken copies of the new
  code (flag swapped, ratios swapped, no conversion to inches, wrong constant, old default, aliases swapped, fit not
  called or never applied) are all caught. Looked at: `"top"` and `"bottom"` with two panels and the default legend.

#### 2026-11-21b -- site map in the curves figures (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- "curves": optional small map of the sites in every figure, the current site marked, all sites coloured by their
  nRMS on one colour scale for all pages; model coordinates in km or none; own column (`"right"`, `"left"`) or inset
  in a corner of a panel. New settings `CURVES_MAP`, `CURVES_MAP_PLACEMENT`, `CURVES_MAP_SIZE`, `CURVES_MAP_TICKS`,
  `CURVES_MAP_AXES`, `CURVES_MAP_CMAP`, `CURVES_MAP_NRMS_RANGE`, `CURVES_MAP_MARKER_SIZE`; new functions
  `site_map_data`, `site_map_style` and `_add_site_map`; `plot_site_curves` got the keyword `site_map` (`None` = as
  before). The axes of the map carry the `gid`s `site_map`, `site_map_colorbar` and `site_map_block`.
- With `CURVES_MAP = False` (default) the output is unchanged: crossplot, histogram, Q-Q and curves figures and all
  tables of a single run, an ensemble (bands, curves, density), observed only, and `.pdf` + `.png` together are
  byte-identical to the previous version (png and text files compared; pdf files carry a date).
- Checked with `scripts/general/test_femtic_misfit_map.py` (64 tests, stand-in for `femtic.read_results_data`,
  no h5py): settings, positions and frames, colour scale, own column and corner insets (position, size,
  inside the panel), marker colours from the nRMS, observed only, ticks on / off, profile window, end to end for a
  single run and an ensemble, invalid settings, results without positions. The tests were run against deliberately
  broken copies of the code (frame swapped, ring hidden, wrong colour, wrong side, no minimum window, scale
  changed): each one is caught. The 25 `femtic_misfit` tests of `test_phase_wrap_plotters.py` still pass.
  Looked at: single run and ensemble, all six placements, ticks on / off, a long thin profile, one site, a site
  without position, `.png` and a page of a multi-page `.pdf`.
- **Not run against real `results_iterN.h5` files** (no h5py here): the figures were rendered from synthetic data.
  That `site_x` is north and `site_y` east in your files (`CURVES_MAP_AXES = "ne"`) is the FEMTIC convention, but
  was not checked on a real file; the method prints which coordinate is horizontal, and if the map looks mirrored
  or rotated, `CURVES_MAP_AXES = "en"` swaps the two.

#### 2026-11-20 -- phase curves that leave the +-180 deg window (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- "curves": a phase curve that jumps by more than 180 deg between two periods is interrupted there and the two points
  are joined by a dotted line (`data_viz.add_phase`, new `data_viz.mark_phase_wraps`); percentile bands are cut at the
  wrap (one fill per piece), the density skips the interval member by member. The observed data (markers only) are
  not connected. New settings `CURVES_PHASE_WRAP_MODE` (`"direct"` default | `"short"` | `"off"` = as before),
  `CURVES_PHASE_WRAP_STYLE` (dict of line properties; `None` = dotted; `False` = gap only), `CURVES_PHASE_WRAP_RANGE`.
  `draw_density` / `draw_bands` got the keyword `wrap_range` (`None` = as before); `_draw` takes `wrap` (phase panel only,
  the other plotters would hand the keywords on to Matplotlib) and does not put the marker on the connection lines.
  Needs the `data_viz.py` of the same date.
- Tests: `scripts/general/test_phase_wrap_plotters.py` (49 tests with the other plotters, synthetic data).

#### 2026-11-11c -- nRMS2 switched off (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- No modelling error is used, so RMS2 (observed plus synthesized error, Baba 2023) is no longer shown. New setting
  `SHOW_RMS2`, default `False`. With `False`: the crossplot panels show `nRMS` only (was `nRMS1` and `nRMS2` for an
  ensemble); the histograms and Q-Q plots use the conventional RMS1 normalization (bars / dots = RMS1, no orange RMS1
  outline, no `slope2`); the statistics tables, which list what is plotted, drop the `err+syn` rows and the `2`
  columns, and their header notes no longer mention RMS2. `SHOW_RMS2 = True` gives the former output for an ensemble.
- The crossplot y label stays `calculated (ensemble mean)` for M > 1 (new keyword `ensemble_mean` of
  `plot_crossplot_datatype`). A single run never shows RMS2. The old `femtic_data_misfit.py` is not changed.
- Tests: `test_femtic_misfit_rms2.py` (9 tests, synthetic data) and three runs through `run_ensemble` / `run_models` in `test_femtic_misfit.py`.

#### 2026-11-11b -- titles and colour bar position (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New `FIGURE_TITLE` (`"auto"` = the titles of before; `None` / `False` / `""` = no figure title; text with
  `{placeholders}`; dict per kind of figure `"crossplot"` / `"histogram"` / `"qq"` / `"curves"` with `"default"`),
  `PANEL_TITLES` (`False` = no panel titles) and `CROSSPLOT_CBAR_LOCATION` (`None` = at the right as before, or
  `"right"` / `"left"` / `"top"` / `"bottom"`) with `CROSSPLOT_CBAR_SHRINK` (`0.85` as before). Same forms as in
  all other plot scripts (`femtic_viz.resolve_title`); the plot functions have the matching keywords
  `figure_title`, `panel_titles`, `cbar_location`, `cbar_shrink`.
- Placeholders: `{key}` (the kind of figure) and `{title}` (run title) everywhere; `{datatype}` (crossplot);
  `{group}`, `{axis}`, `{per_decade}` (histogram, Q-Q); `{site}`, `{sid}`, `{nrms}` (curves; `{nrms}` is text, so
  no format specifier).
- The defaults give the figures of before. The thickness of the colour bar is not offered because the figures use
  `constrained_layout`. Tests: `test_femtic_misfit_titles.py` (28 tests, synthetic data).

#### 2026-11-11 -- direction of the period / frequency axis (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- `CURVES_INVERT_X` now defaults to `False`: the response curves have the period increasing from left to right
  (a frequency axis would decrease to the right). It was `True` (period decreasing to the right, the `data_viz`
  orientation); `True` still gives that.
- The band panels of the residual histograms and Q-Q plots follow the same rule: with `HIST_BAND_AXIS` /
  `QQ_BAND_AXIS = "frequency"` they now run from high to low frequency (were low to high), i.e. from short to
  long period like the `"period"` bands. This changes the panel order and the row order of the `*_hist_stats.txt`
  and Q-Q tables, not their content.
- Checked with `test_femtic_misfit_axes.py` (curves rendered with synthetic series; band order); the tests fail on
  the previous version.

#### 2026-11-10 -- site list, higher moments, output directory (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- `"curves"`: a list in `CURVES_SITES` (ids and/or names of the local
  `site.dat`, case-insensitive) gives one file per site and format, pdfs
  included: `CURVES_MULTIPAGE` is `None` (auto) by default. The `"auto"`
  search for `site.dat` also tries the current directory (last). New
  `CURVES_NAME_CASE`; the figure title reads `site NAME (site#)` (before:
  `site NAME (id site#, x=..., y=...)`), then `, x=..., y=...`.
- Statistics: `std`, `skew`, excess kurtosis (`kurt`) in the fit-measure,
  histogram and crossplot tables; `skew` / `kurt` in the Q-Q table.
- `OUT_PREFIX` is the name of the output directory while `OUT_DIR` is `None`:
  `<base>/<OUT_PREFIX>/`, made if missing (`OUT_PREFIX_DIR = False` = as
  before). An `OUT_DIR` that is set is used as given.
- Behaviour change: with a list in `CURVES_SITES` the pdfs are now single
  files unless `CURVES_MULTIPAGE = True` is set.

#### 2026-11-09 -- created
- Engine of `femtic_data_misfit.py` as a module with a `Settings` class and the
  entry points `run_models` / `run_ensemble` / `run`.

## From the module docstring (`femtic_misfit.py`)

```text
Changelog
---------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) The plotted measures of data fit can be chosen: new
            settings PANEL_MEASURES, PANEL_MEASURES_FONTSIZE,
            HIST_SCALE_MEASURE, SITE_MEASURES, CURVES_MAP_MEASURE_RANGE;
            new keywords measures / box_fontsize of the plot functions
            (histograms also scale_measure); "curves" titles also know
            {fit} and one field per measure; <prefix>_site_nrms.txt gets
            a column per further site measure. sample_moments(),
            fit_measures() and qq_quartile_line() moved to the new module
            misfit_measures.py (still importable from here). (2) The
            settings PANEL_SIZE, HIST_PANEL_SIZE, QQ_PANEL_SIZE and
            CURVES_PANEL_SIZE are in cm (before: inch; defaults
            converted); the panel_size arguments of the plot functions are
            still inches. With the default settings the output is
            unchanged. Tested on synthetic files only.
2026-11-26b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            The settings SITE_MERGE_TOL (0.001) and CURVES_SITE_TOL (0.015)
            are km (before: 1.0 and 15.0 m); run_models() / run_ensemble()
            return 1 for a value of 1 or more. build_dataset() and the
            matching functions still take metres. Tested on synthetic files
            only. AI-generated; review before production use.
2026-11-26  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            optional single-panel figures, new setting SINGLE_PANELS (default
            False = figures as before). True: one figure per crossplot panel,
            per histogram / Q-Q band, per site and quantity of "curves", and
            scatter and histogram of "outliers" separately; shorter two-line
            titles, new title placeholders {panel} and {band}; with
            PANEL_TITLES = False the panel label is a title line of its own.
            The saved page of a single figure is fitted to the drawing.
            plot_residual_histograms and plot_qq_bands: new keyword bands;
            plot_site_outliers: new keyword parts. Tables are unchanged.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            new method "outliers": the sites whose nRMS (conventional RMS1
            normalization, the value of <prefix>_site_nrms.txt) is outside the
            limits of the distribution of the site nRMS values. OUTLIER_METHOD
            "quantile" (default; the tail levels of OUTLIER_SIGMA = 2, i.e. the
            2.275 / 97.725 % quantiles), "sigma" (mean +- k std) or "mad"
            (median +- k 1.4826 MAD); OUTLIER_SIDE "both" | "high" | "low";
            OUTLIER_LOG10, OUTLIER_MIN_N, OUTLIER_PLOT. Output
            <prefix>_site_outliers.txt (the sites outside, worst first),
            <prefix>_site_outliers.csv (every site with its flag) and a figure
            <prefix>_site_outliers.<fmt>. CURVES_SITES = "outliers" draws the
            response curves of these sites only. New functions normal_tail,
            outlier_limits, find_site_outliers, format_site_outliers,
            format_site_csv, plot_site_outliers, run_outliers, named_site_info
            (the site names of run_curves, shared) and _site_search_dirs; the
            methods "crossplot", "histogram", "qq", "curves" and "nrms" are
            unchanged.
2026-11-21c Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            "curves": CURVES_MAP_PLACEMENT "top" / "bottom" (also "above" /
            "below", as in CURVES_LEGEND_LOC): the site map gets an own row
            above / below the panels, across the whole width of the figure,
            like the own column of "right" / "left"; the figure gets higher by
            CURVES_MAP_SIZE, which is the height of the row; the row is as high
            as asked (the margins of the figure are taken into account). New
            constant MAP_PLACEMENT_ALIASES. CURVES_MAP_SIZE is now in cm (was
            inches; default 4.3 cm = 1.7 in, so the default figure is the
            same); new function map_size_in. Other placements and the figure
            without a map are unchanged.
2026-11-21b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            "curves": optional small map of the sites in every figure. All
            sites are points coloured by their site nRMS (the same nRMS as in
            <prefix>_site_nrms.txt; one colour scale for all pages: smallest /
            largest site nRMS, or CURVES_MAP_NRMS_RANGE; single-hue blue ramp,
            light = low, or CURVES_MAP_CMAP), the current site has a larger
            marker with a dark ring; with CURVES_OBSERVED_ONLY the points are
            grey and there is no colour bar; a site without nRMS is hollow, a
            site without a position (e.g. HTF / NMT only) is left out. Axes in
            model coordinates [km] (site_x / site_y of the results file; east
            horizontal, north vertical; CURVES_MAP_AXES says which of the two
            is which, "ne" = FEMTIC convention), or none (CURVES_MAP_TICKS =
            False); equal scale, the window is never flatter than 0.4 : 1.
            Placement CURVES_MAP_PLACEMENT: "right" / "left" = an own column
            next to the panels (figure wider by CURVES_MAP_SIZE), "upper
            right" / "upper left" / "lower right" / "lower left" = inset in the
            corner of the last / first panel (CURVES_MAP_SIZE cm square,
            smaller for a flat window, drawn on top of the curves). New
            settings CURVES_MAP, CURVES_MAP_PLACEMENT, CURVES_MAP_SIZE,
            CURVES_MAP_TICKS, CURVES_MAP_AXES, CURVES_MAP_CMAP,
            CURVES_MAP_NRMS_RANGE, CURVES_MAP_MARKER_SIZE; new functions
            site_map_data, site_map_style, _add_site_map; plot_site_curves got
            the keyword site_map (None = as before). With CURVES_MAP = False
            (default) all output is unchanged.
2026-11-20  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            "curves": phase curves that leave the +-180 deg window. Where a
            phase curve jumps by more than 180 deg between two periods, the
            line is interrupted and the two points are joined by a dotted
            line (data_viz.add_phase, mark_phase_wraps); the percentile
            bands are split there and the density skips the interval, member
            by member. New settings CURVES_PHASE_WRAP_MODE ("direct" |
            "short" | "off"), CURVES_PHASE_WRAP_STYLE (dict of Matplotlib
            line properties of the connection, None = data_viz default,
            False = gap only) and CURVES_PHASE_WRAP_RANGE. Needs the
            data_viz.py of the same date. draw_density / draw_bands got the
            keyword wrap_range (None = as before).
2026-11-11c Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            nRMS2 switched off. No modelling error is used, so RMS2 (observed
            plus synthesized error, Baba 2023) is no longer shown: new setting
            SHOW_RMS2, default False. With False the crossplot panels show
            "nRMS" only, the histograms and Q-Q plots use the conventional
            RMS1 normalization (no RMS2 bars / dots, no RMS1 outline, no
            slope2), and the statistics tables, which list what the plots
            show, drop the err+syn rows / "2" columns. SHOW_RMS2 = True gives
            the former output for an ensemble (M > 1). The y label of the
            crossplot still reads "calculated (ensemble mean)" for M > 1
            (new keyword ensemble_mean of plot_crossplot_datatype).
2026-11-11b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            titles and colour bar position, in the form of all plot scripts.
            New settings FIGURE_TITLE ("auto" = the titles of before; None /
            False / "" = no figure titles; text with {placeholders}; a dict
            per kind of figure "crossplot" / "histogram" / "qq" / "curves"),
            PANEL_TITLES (False = no panel titles of the crossplot, histogram
            and Q-Q panels), CROSSPLOT_CBAR_LOCATION (None = at the right as
            before; "right", "left", "top", "bottom") and
            CROSSPLOT_CBAR_SHRINK (0.85 as before). The plot functions have
            the matching keywords figure_title, panel_titles, cbar_location,
            cbar_shrink with defaults that give the figures of before.
2026-11-11  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            direction of the period / frequency axis. CURVES_INVERT_X now
            defaults to False: the response curves have the period increasing
            from left to right (a frequency axis would decrease to the right).
            It was True (period decreasing to the right, the data_viz
            orientation); True still gives that. The band panels of the
            residual histograms and Q-Q plots follow the same rule: with
            *_BAND_AXIS = "frequency" they now run from high to low frequency
            (were low to high), i.e. from short to long period like the
            "period" bands; this changes the panel order and the row order
            of the histogram / Q-Q tables.
2026-11-10  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) "curves": a list in CURVES_SITES (site ids and/or names of the
            local site.dat, case-insensitive, merged-away ids resolved, a name
            shared by several ids selects all of them, a single "A01, A02"
            string accepted) now gives one file per site, pdfs included:
            CURVES_MULTIPAGE is None (auto) by default = multi-page pdf for
            all / N sites, single files for a list; True / False force. The
            "auto" search for site.dat also tries the current directory, last.
            New CURVES_NAME_CASE (None / "upper" / "lower") for the names in
            the figure title and the file names; the title reads
            "site NAME (site#)" (was "site NAME (id site#, x=..., y=...)"),
            "site site#" without a name, then ", x=..., y=...".
            (2) fit_measures() and the tables: std, skew and excess kurtosis
            (new sample_moments()) in the fit-measure, histogram and
            crossplot tables, skew / kurt of the plotted residuals in the
            Q-Q table.
            (3) OUT_PREFIX is the name of the output directory while OUT_DIR is
            None: <run dir (ensemble: common parent)>/<OUT_PREFIX>/, made if
            missing (resolve_out_dir(); OUT_PREFIX_DIR = False switches it
            off). OUT_DIR, if set, is used as given.
2026-11-09  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            created. The engine of femtic_data_misfit.py moved into this
            module; settings passed as ``opts`` (``make_settings``) instead of
            module globals; drivers ``run_models`` (list of single runs),
            ``run_ensemble`` (one ensemble) and ``run``. Functions, outputs
            and messages (prefix "femtic_misfit:") otherwise unchanged;
            femtic_data_misfit.py itself is not touched.
```
