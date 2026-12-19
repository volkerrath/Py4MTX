# femtic_ens_misfit -- changelog

Change history of `femtic_ens_misfit.py` and its readme `femtic_ens_misfit_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_ens_misfit_readme.md`)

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
- **Equivalence with `femtic_data_misfit.py`** (`RUN_MODE = "ensemble"`, the
  unchanged script run on the same stand-in data and settings): (a) methods
  crossplot, histogram, qq and curves, ensemble of 8 members: 6 text tables
  identical byte for byte, 15 PNG figures (incl. 6 curves figures) identical
  pixel for pixel; (b) method `nrms` alone (from `NRMS_CSV`, 40 members): table
  and figure identical; (c) all five methods together: 7 tables and 16 figures
  identical, console output identical apart from the `femtic_data_misfit:` /
  `femtic_misfit:` message prefix.
- Edge cases: empty `RUN_PATHS` (message, return code 1), only a non-existent
  member (message, return code 1; same as the original), `METHODS = ("nrms",)`
  with no source set (message, return code 0), paths from the command line
  override `RUN_PATHS`, `make_settings` rejects unknown names, `settings()`
  warns about a stray uppercase name.
- **WORK_DIR (2026-11-21)**, same stand-in situation (no h5py): (a) with the default `WORK_DIR`, of 93 settings
  handed to the engine only three differ from the previous version, the intended ones (`OUT_DIR`, `NRMS_RESULTS`,
  `CURVES_SITE_DAT`; see the changelog); `RUN_PATHS` is the identical string, and the other 89 settings are too;
  (b) 30 checks of the path rules (relative / absolute / `~` / glob / trailing `/`, `"auto"` and `None` kept,
  `-w` and `--work-dir`, `WORK_DIR = None`, missing `WORK_DIR` -> return code 2, current directory = `WORK_DIR`
  during the run and restored afterwards, also after an exception); (c) real engine, run from a different
  directory: method `nrms` from a synthetic `NRMS_CSV` wrote `<WORK_DIR>/<OUT_DIR>/..._nrms_hist.pdf` and
  `..._nrms_stats.txt` and nothing else anywhere; the glob `ens/kra*/` was expanded under `WORK_DIR` and
  `-w` replaced a `WORK_DIR` setting. The crossplot / histogram / Q-Q / curves methods were not run in this check.
- **Not run against real `results_iterN.h5` files** (no h5py here). The unit of
  the APP_RES_AND_PHS phase (degrees assumed, `CURVES_APPRES_PHASE_DEG`) and the
  run time of `"curves"` for a large ensemble with many sites are unchecked.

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
- Needs `femtic_misfit.py` of the same date and the new module `misfit_measures.py`.

#### 2026-11-26 -- site tolerances in km (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- All user settings are in km, as in the other scripts: `SITE_MERGE_TOL` `0.001` (before `1.0` m) and
  `CURVES_SITE_TOL` `0.015` (before `15.0` m). A personal setting in metres must be converted; a value
  of 1 or more is refused with a message and the run stops.
- Site coordinates read from `site.dat` and from the results file stay in metres.
- Needs `femtic_misfit.py` of the same date. Results are the same as before for the same tolerances.

#### 2026-11-22b -- method "outliers" (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New method `"outliers"` (add it to `METHODS`) and the settings `OUTLIER_METHOD` (`"quantile"` = the
  2.275 / 97.725 % quantiles of the site nRMS, default; `"sigma"`; `"mad"`), `OUTLIER_SIGMA` (2),
  `OUTLIER_SIDE`, `OUTLIER_LOG10`, `OUTLIER_MIN_N`, `OUTLIER_PLOT`: the sites whose nRMS is outside
  the limits are listed in `<prefix>_site_outliers.txt` / `.csv` and drawn in
  `<prefix>_site_outliers.<fmt>`. `CURVES_SITES = "outliers"` draws their response curves only.
  The work is done in `femtic_misfit.py` of the same date; nothing else changes.
  Tested on synthetic data only (`test_femtic_site_outliers.py`); **not run on results of a real run.**

#### 2026-11-22 -- summary with the contents of the results file (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New `femtic_ens_misfit_summary.md` (the settings of the run) after a successful run
  (return code 0), in `OUT_DIR` if set, else in `WORK_DIR`; with the method `"nrms"` and
  `NRMS_RESULTS` set it ends with the list of the arrays in that `.npz` (key, shape, type,
  meaning; `fem.append_results_contents()`, `femtic.py` of the same date).
  `write_summary()` is new in the script; `main()` calls it after `fm.run_ensemble()`.
  A failure is printed and never stops the run. Nothing else changes; `femtic_misfit.py`
  is unchanged.
- Tested with the engine `run_ensemble()` replaced (summary written / not written for
  return codes 0, 1 and 2, with and without `OUT_DIR`, `NRMS_RESULTS`, the method
  `"nrms"`, with a prefix, with a failing `write_param_summary()`): 10 tests in
  `test_femtic_results_contents.py`. Not run on member directories.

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

#### 2026-11-21 -- all paths refer to a WORK_DIR (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New setting `WORK_DIR` (as in `femtic_clean.py`) and option `-w` / `--work-dir DIR`. Relative `RUN_PATHS`,
  `OUT_DIR`, `NRMS_RESULTS`, `NRMS_CSV`, `NRMS_HIST_FILE`, `CURVES_SITE_DAT` and command-line paths are taken from it,
  absolute ones as given; see "Working directory". The paths in the settings block are now written relative to
  `WORK_DIR`, which is the ensemble directory `.../krafla2026/krafla_fine/krafla_ens_fine/` (the parent of the
  members). `RUN_PATHS` resolves to the same members as before. **Three settings changed:** `OUT_DIR` is `results/`
  under `WORK_DIR` (was `krafla_ens_fine_paired/results/`, now the commented alternative `../krafla_ens_fine_paired/results/`);
  `NRMS_RESULTS` (was a file in `annecy2026`) is `None`, so the method `"nrms"` is skipped with a message; and
  `CURVES_SITE_DAT` (also `annecy2026`) is `"auto"`. Set the last two to files of this ensemble.
- The script changes into `WORK_DIR` for the run and back afterwards; the last place of the `"auto"` `site.dat`
  search is therefore `WORK_DIR` (was: the directory the script was started from).
- **Changed behaviour:** paths on the command line are relative to `WORK_DIR`, no longer to the current directory.
  Return code 2 if `WORK_DIR` is not a directory. `settings()` takes an optional `work_dir`.
- `femtic_misfit.py` is unchanged; the paths are resolved in this script before the settings are handed over.

#### 2026-11-20 -- phase curves that leave the +-180 deg window (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- The interrupted line with a dotted connection (bands and density cut / skipped too) is done in `femtic_misfit.py` and
  `data_viz.py` of the same date. New settings `CURVES_PHASE_WRAP_MODE` (`"direct"` | `"short"` | `"off"`),
  `CURVES_PHASE_WRAP_STYLE` and `CURVES_PHASE_WRAP_RANGE`; see the table above.

#### 2026-11-11c -- nRMS2 switched off (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- No modelling error is used, so RMS2 (observed plus synthesized error, Baba 2023) is no longer shown. New setting
  `SHOW_RMS2`, default `False`. With `False`: the crossplot panels show `nRMS` only (was `nRMS1` and `nRMS2` for an
  ensemble); the histograms and Q-Q plots use the conventional RMS1 normalization (bars / dots = RMS1, no orange RMS1
  outline, no `slope2`); the statistics tables, which list what is plotted, drop the `err+syn` rows and the `2`
  columns, and their header notes no longer mention RMS2. `SHOW_RMS2 = True` gives the former output for an ensemble.
- The crossplot y label stays `calculated (ensemble mean)` for M > 1 (new keyword `ensemble_mean` of
  `plot_crossplot_datatype`). A single run never shows RMS2. The old `femtic_data_misfit.py` is not changed.
- The work is done in `femtic_misfit.py` of the same date. Tests: `test_femtic_misfit_rms2.py` and `test_femtic_misfit.py`.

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
  (it was `True`: period decreasing to the right; `True` still gives that). The `"frequency"` band panels of
  the histograms and Q-Q plots now run from high to low frequency (were low to high). The work is done in
  `femtic_misfit.py` (see its readme).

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
- Split off from `femtic_data_misfit.py` (ensemble mode). The engine of that
  script was moved unchanged into `modules/femtic_misfit.py`; its settings
  became a `Settings` class there, the functions take them as an argument
  (`opts`). `femtic_data_misfit.py` itself was not changed.

## From the module docstring (`femtic_ens_misfit.py`)

```text
Changelog
---------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            New settings PANEL_MEASURES, PANEL_MEASURES_FONTSIZE,
            HIST_SCALE_MEASURE, SITE_MEASURES and
            CURVES_MAP_MEASURE_RANGE choose the measures of data fit that
            are plotted (default: as before). PANEL_SIZE,
            HIST_PANEL_SIZE, QQ_PANEL_SIZE and CURVES_PANEL_SIZE are in
            cm (before: inch; multiply own values by 2.54). Needs
            femtic_misfit.py of the same date and the new module
            misfit_measures.py. Tested on synthetic files only.
2026-11-26  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            SITE_MERGE_TOL and CURVES_SITE_TOL are km (0.001, 0.015; before:
            1.0 and 15.0 m). A value of 1 or more is refused. Needs
            femtic_misfit.py of the same date. Tested on synthetic files only.
            AI-generated; review before production use.
2026-11-22b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            new method "outliers" (add it to METHODS): the sites whose nRMS is
            outside the limits of the distribution of the site nRMS values;
            OUTLIER_METHOD "quantile" (default; the 2.275 / 97.725 % quantiles
            = the tails of +-OUTLIER_SIGMA = 2), "sigma" or "mad", OUTLIER_SIDE,
            OUTLIER_LOG10, OUTLIER_MIN_N, OUTLIER_PLOT. Writes
            <prefix>_site_outliers.txt / .csv and a figure. CURVES_SITES =
            "outliers" draws the curves of these sites only. The work is done
            in femtic_misfit.py of the same date; nothing else changes.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            femtic_ens_misfit_summary.md (new; the settings of the run, as
            written by the other femtic_ens_* scripts) is written after a
            successful run, into OUT_DIR if set, else into WORK_DIR. If the
            method "nrms" ran and NRMS_RESULTS is set, the summary ends with
            the contents of that results .npz: every key with shape, type and
            meaning (fem.append_results_contents(), femtic.py of the same
            date). write_summary() is new; nothing else changes.
2026-11-21c Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            CURVES_MAP_PLACEMENT "top" | "bottom" (also "above" | "below"):
            the site map in an own row above / below the panels, across the
            width of the figure (the figure gets higher by CURVES_MAP_SIZE).
            CURVES_MAP_SIZE is now in cm (default 4.3 cm = 1.7 in; was in
            inches). The work is done in femtic_misfit.py of the same date.
2026-11-21b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            "curves": optional small map of the sites in every figure, the
            current site marked, all sites coloured by their nRMS (one
            colour scale for all pages; grey and no colour bar with
            CURVES_OBSERVED_ONLY). New settings CURVES_MAP (False),
            CURVES_MAP_PLACEMENT ("right" | "left" = own column; "upper
            right" | "upper left" | "lower right" | "lower left" = inset in
            a corner of the last / first panel), CURVES_MAP_SIZE,
            CURVES_MAP_TICKS (model coordinates in km, or none),
            CURVES_MAP_AXES, CURVES_MAP_CMAP, CURVES_MAP_NRMS_RANGE and
            CURVES_MAP_MARKER_SIZE. With CURVES_MAP = False the output is
            unchanged. The work is done in femtic_misfit.py of the same date
            (see its changelog).
2026-11-21  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            all paths refer to a WORK_DIR (new setting, as in femtic_clean.py):
            relative RUN_PATHS, OUT_DIR, NRMS_RESULTS, NRMS_CSV, NRMS_HIST_FILE,
            CURVES_SITE_DAT and command-line paths are taken from it, absolute
            ones as given. New option -w / --work-dir DIR (replaces WORK_DIR).
            The script changes into WORK_DIR for the run, so the "auto" site.dat
            search ends there instead of in wherever the script was started.
            CHANGED: paths on the command line are no longer relative to the
            current directory but to WORK_DIR. The paths in the settings block
            are written relative to WORK_DIR (the ensemble directory
            krafla_ens_fine, the parent of the members); femtic_misfit.py is
            unchanged. RUN_PATHS resolves to the same members as before.
            CHANGED: OUT_DIR is "results/" under WORK_DIR (was the
            krafla_ens_fine_paired/results/ directory, now the commented
            alternative); NRMS_RESULTS (was a file in annecy2026) is None, so
            the method "nrms" is skipped, and CURVES_SITE_DAT (same) is
            "auto"; set both to files of this ensemble.
2026-11-20  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            phase curves that leave the +-180 deg window are interrupted
            and the two points joined by a dotted line (bands and density
            skip the jump). New settings CURVES_PHASE_WRAP_MODE ("direct" |
            "short" | "off"), CURVES_PHASE_WRAP_STYLE (dict of Matplotlib
            line properties; None = dotted; False = gap only) and
            CURVES_PHASE_WRAP_RANGE. The work is done in femtic_misfit.py
            and data_viz.py of the same date (see their changelogs).
2026-11-11c Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            nRMS2 switched off: no modelling error is used. New setting
            SHOW_RMS2 (default False): the crossplot panels show "nRMS" only,
            the histograms and Q-Q plots use the conventional RMS1
            normalization, and the tables drop the err+syn rows. True gives
            the former output (RMS1 and RMS2). The work is done in
            femtic_misfit.py of the same date (see its changelog).
2026-11-11b Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            titles and colour bar position, in the form of all plot scripts:
            FIGURE_TITLE ("auto" = as before; None / False / "" = none; text
            with {placeholders}; dict per kind of figure), PANEL_TITLES,
            CROSSPLOT_CBAR_LOCATION (None = at the right as before; "right",
            "left", "top", "bottom"), CROSSPLOT_CBAR_SHRINK. The work is done
            in femtic_misfit.py of the same date (see its changelog).
2026-11-11  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            CURVES_INVERT_X now defaults to False: the response curves have
            the period increasing from left to right (it was True: period
            decreasing to the right, the data_viz orientation; True still
            gives that). The band panels of the histograms / Q-Q plots with
            *_BAND_AXIS = "frequency" now run from high to low frequency
            (were low to high). The work is done in femtic_misfit.py (see its
            changelog).
2026-11-10  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            output goes to the directory <common parent>/<OUT_PREFIX>/ unless
            OUT_DIR is set (new OUT_PREFIX_DIR); CURVES_SITES list -> single
            pdf / jpg files (CURVES_MULTIPAGE = None = auto), names from the
            local site.dat in any case; new CURVES_NAME_CASE, title "site NAME
            (site#)"; std, skew and excess kurtosis in the statistics tables.
            The work is done in femtic_misfit.py (see its changelog).
2026-11-09  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            created. Ensemble half of femtic_data_misfit.py (RUN_MODE = "ensemble"): same
            settings, same output; RUN_MODE is gone, the script is the ensemble mode.
```
