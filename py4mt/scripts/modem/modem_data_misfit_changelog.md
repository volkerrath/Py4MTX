# modem_data_misfit -- changelog

Change history of `modem_data_misfit.py` and its readme `modem_data_misfit_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_data_misfit_readme.md`)

### Verification

- `ast.parse()` passes; no non-ASCII characters in the source (both
  `modem_data_misfit.py` and the `modem.py` additions).
- netCDF4/numba/h5py were not installable in the authoring environment.
  `modem.py`'s new routines were smoke-tested directly (netCDF4/numba
  stubbed, since neither is used by these routines) against synthetic
  two-datatype (Full_Impedance + Phase_Tensor), two-site, three-period
  observed/calculated file pairs: column-count-based real/complex
  detection, block-header DataType tracking, row matching (including an
  unmatched extra calculated row and a malformed line), and the
  shared-error convention were all checked.
- `modem_data_misfit.py` itself was then run end-to-end (matplotlib's
  "Agg" backend, netCDF4/numba stubbed as above) against a larger
  synthetic dataset (2 data types x 4/4 components x 3 sites x 8 periods):
  - **single mode**, `ITERATION = "best"`, `calc` given as a directory
    containing four candidate `..._NLCG_010/020/030/040.dat` files with
    known, different biases -- confirmed the file with the smallest
    injected bias (0.02) was selected as "best", and its iteration number
    (30) appears correctly in plot titles and the `_runs.txt` table.
  - **ensemble mode**, 4 members via matching `obs`/`calc` globs
    (`expand_run_pairs()`) -- confirmed M=4 in the dataset summary, RMS1
    vs. RMS2 both reported (`has_syn = True`), and all three methods'
    plots and tables were written.
  - All crossplot/histogram/Q-Q PDF files were confirmed non-empty and
    (for one crossplot and one Q-Q figure) rendered to PNG and inspected:
    panel layout, 1:1/ideal lines, colour bar, per-band titles and the
    run-name/iteration annotation ("single_dir, iteration 30") all
    appeared as expected, with the observed-vs-calculated offset matching
    the synthetic bias injected into the test data.
- **Not yet run against real ModEM output.**

- **Curves, synthetic tests only** (stubbed `modem` reader, synthetic pickled
  data standing in for ModEM files): the crossplot/histogram/Q-Q text and
  PNG outputs are byte-identical to the previous version (single and
  5-member ensemble); curves were run for a single run, an ensemble in
  auto / density+bands / observed-only modes, PDF output, site selection
  by code (with an unknown code), invalid `CURVES_Z_UNITS` / `CURVES_WHAT`
  (exit code 1), and the unit conversion (field units vs. SI agree to
  machine precision). Figures were inspected visually. Not run on real
  ModEM files or with the real `modem.py`.

### Changelog

#### Changelog (2026-09-26) --- initial version

Claude Sonnet 5 (Anthropic), 2026-09-26: initial version, using
`femtic_data_misfit.py` (2026-09-21d) as the template. Added to
`modem.py`: `read_data_rows`, `read_data_calc`, `match_data_rows`,
`read_data_misfit`, `modem_is_real_only_datatype`,
`MODEM_REAL_ONLY_DATATYPES`, `MODEM_COMPLEX_DATATYPES`. Added to this
script: obs/calc pair run resolution (`resolve_run`, `_iter_from_name`,
`data_rms`, `expand_run_pairs`) and dataset building
(`build_dataset`/`_row_keys` adapted to string datatype/site/component
keys); crossplot/histogram/Q-Q plotting, fit measures and table
formatting carried over unchanged from `femtic_data_misfit.py`.

#### Changelog (2026-10-01) --- optional response curves

Claude (Anthropic), 2026-10-01. AI-generated code -- please review.
Method `"curves"` ported from `femtic_data_misfit.py` (2026-09-30c): per-site
observed/calculated curves, ensemble curves / density / bands / median,
observed-only mode (`CURVES_OBSERVED_ONLY`), per-site nRMS table.
`build_dataset()` also keeps the per-member responses (`cal_re_m`,
`cal_im_m`) and site coordinates (`site_x`, `site_y`, NaN if absent). The
other three methods are unchanged.

#### Changelog (2026-10-08) --- usage examples

Documentation only: explicit `single` and `ensemble` usage examples (config
block and command line) added to Usage and to the script docstring. Claude
(Anthropic), AI-generated, review before production use.

#### Changelog (2026-10-09) --- separate plot directory

Claude (Anthropic), 2026-10-09. AI-generated code -- please review.
New option `PLOT_DIR` (default `"plots"`): all figures (crossplot, histogram,
Q-Q and, if enabled, curves incl. the per-site files/sub-directory) are
written there; text tables (`*_stats.txt`, `*_fit_measures.txt`,
`*_runs.txt`, `*_site_nrms.txt`) stay in the output directory (`OUT_DIR`).
`None` restores the old behaviour (figures next to the tables); a relative
name is a sub-directory of the output directory, so several singles each get
their own; an absolute path collects everything in one directory (file names
stay distinct through the prefix). New helper `resolve_plot_dir()`.

#### Changelog (2026-11-11) --- direction of the period / frequency axis
- `CURVES_INVERT_X` now defaults to `False`: the response curves have the period increasing from left to right
  (a frequency axis would decrease to the right). It was `True` (period decreasing to the right, the `data_viz`
  orientation); `True` still gives that.
- The `"frequency"` band panels of the residual histograms and Q-Q plots (`HIST_BAND_AXIS` / `QQ_BAND_AXIS`) now
  run from high to low frequency (were low to high), i.e. from short to long period like the `"period"` bands;
  panel order and table row order change, not the content.
- AI-generated (Claude Sonnet 5.5, Anthropic); review before production use. Same change as in
  `femtic_misfit.py`, whose test `test_femtic_misfit_axes.py` covers the shared logic.

#### Changelog (2026-11-11b) --- titles and colour bar position (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New `FIGURE_TITLE` (`"auto"` = the titles of before; `None` / `False` / `""` = no figure title; text with
  `{placeholders}`; dict per kind of figure `"crossplot"` / `"histogram"` / `"qq"` / `"curves"` with `"default"`),
  `PANEL_TITLES` (`False` = no panel titles) and `CROSSPLOT_CBAR_LOCATION` (`None` = at the right as before, or
  `"right"` / `"left"` / `"top"` / `"bottom"`) with `CROSSPLOT_CBAR_SHRINK` (`0.85` as before). Same forms as in
  all other plot scripts (`resolve_title`; the script keeps its own copy and needs no `femtic_viz`); the plot functions have the matching keywords
  `figure_title`, `panel_titles`, `cbar_location`, `cbar_shrink`.
- Placeholders: `{key}` (the kind of figure) and `{title}` (run title) everywhere; `{datatype}` (crossplot);
  `{group}`, `{axis}`, `{per_decade}` (histogram, Q-Q); `{site}`, `{sid}`, `{nrms}` (curves; `{nrms}` is text, so
  no format specifier).
- The defaults give the figures of before. The thickness of the colour bar is not offered because the figures use
  `constrained_layout`. Tests: `test_modem_data_misfit_titles.py` (29 tests, synthetic data).

#### Changelog (2026-11-11c) --- nRMS2 switched off (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- No modelling error is used, so RMS2 (observed plus synthesized error, Baba 2023) is no longer shown. New setting
  `SHOW_RMS2`, default `False`. With `False`: the crossplot panels show `nRMS` only (was `nRMS1` and `nRMS2` for an
  ensemble); the histograms and Q-Q plots use the conventional RMS1 normalization (bars / dots = RMS1, no orange RMS1
  outline, no `slope2`); the statistics tables, which list what is plotted, drop the `err+syn` rows and the `2`
  columns, and their header notes no longer mention RMS2. `SHOW_RMS2 = True` gives the former output for an ensemble.
- The crossplot y label stays `calculated (ensemble mean)` for M > 1 (new keyword `ensemble_mean` of
  `plot_crossplot_datatype`). A single run never shows RMS2.
- Tests: five more in `test_modem_data_misfit_titles.py` (34 tests, synthetic data).

#### Changelog (2026-11-20) --- phase curves that leave the +-180 deg window (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- "curves": a phase curve that jumps by more than 180 deg between two periods is interrupted and the two points are
  joined by a dotted line (`data_viz.add_phase`, `data_viz.mark_phase_wraps`); percentile bands are cut at the wrap,
  the density skips the interval member by member. New settings `CURVES_PHASE_WRAP_MODE`, `CURVES_PHASE_WRAP_STYLE`,
  `CURVES_PHASE_WRAP_RANGE`; `draw_density` / `draw_bands` got `wrap_range`. Needs the `data_viz.py` of the same date.
- Tests: `scripts/general/test_phase_wrap_plotters.py`.

#### Changelog (2026-11-27) --- choice of the fit measures, sizes in cm (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- The measures of data fit that are plotted can be chosen: `PANEL_MEASURES`, `PANEL_MEASURES_FONTSIZE`,
  `HIST_SCALE_MEASURE`, `SITE_MEASURES`; see "Choosing the plotted measures". The defaults give the output
  of before (compared on synthetic data).
- The measure routines come from the new module `misfit_measures.py` (needed in `modules/`);
  `fit_measures()` now also returns `std`, `skew`, `kurt`.
- `PANEL_SIZE`, `HIST_PANEL_SIZE`, `QQ_PANEL_SIZE` and `CURVES_PANEL_SIZE` are in **cm** (before: inch);
  the new defaults are the former ones converted. Multiply personal values by 2.54.
- Tests: `scripts/modem/test_modem_data_misfit_measures.py` (synthetic data); not run on real ModEM files.

## From the module docstring (`modem_data_misfit.py`)

```text
Verification
------------
- ast.parse() passes; no non-ASCII characters in the source.
- netCDF4/numba/h5py were not installable in the authoring environment;
  modules/modem.py's new routines (read_data_rows, read_data_calc,
  match_data_rows, read_data_misfit, modem_is_real_only_datatype) were
  smoke-tested directly (netCDF4/numba stubbed, since neither is used by
  these routines) against synthetic two-datatype (Full_Impedance +
  Phase_Tensor), two-site, three-period observed/calculated file pairs:
  column-count-based real/complex detection, block-header DataType
  tracking, row matching (including an unmatched extra calculated row and
  a malformed line), and the shared-error convention were all checked.
- This script's own dataset/panel/plotting machinery is carried over
  unchanged from femtic_data_misfit.py, whose synthetic-data verification
  is documented in femtic_data_misfit_readme.md; it was not re-run here.
- **Not yet run against real ModEM output.** In particular, the assumed
  canonical DataType spelling ("Full_Impedance", "Phase_Tensor", ...) and
  the default CALC_PATTERN ("*_NLCG_*.dat") should be checked against your
  actual files -- both are flagged as unverified assumptions in
  modem_data_split_readme.md for the same reasons.

Changelog
---------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            New settings PANEL_MEASURES, PANEL_MEASURES_FONTSIZE,
            HIST_SCALE_MEASURE and SITE_MEASURES choose the measures of
            data fit that are plotted (default: as before); "curves"
            titles also know {fit} and one field per measure. The measure
            routines come from the new module misfit_measures.py (needed
            in modules/); fit_measures() now also returns std, skew and
            kurt. PANEL_SIZE, HIST_PANEL_SIZE, QQ_PANEL_SIZE and
            CURVES_PANEL_SIZE are in cm (before: inch; multiply own
            values by 2.54). Tested on synthetic files only.
2026-11-20  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            "curves": phase curves that leave the +-180 deg window. Where a
            phase curve jumps by more than 180 deg between two periods, the
            line is interrupted and the two points are joined by a dotted
            line (data_viz.add_phase, mark_phase_wraps); the percentile
            bands are split there and the density skips the interval, member
            by member. New settings CURVES_PHASE_WRAP_MODE ("direct" |
            "short" | "off"), CURVES_PHASE_WRAP_STYLE (dict of Matplotlib
            line properties of the connection, None = data_viz default,
            False = gap only) and CURVES_PHASE_WRAP_RANGE (set it to
            (-3.14159, 3.14159) for phases in radians). Needs the data_viz.py
            of the same date. draw_density / draw_bands got the keyword
            wrap_range (None = as before).
2026-11-11c Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            nRMS2 switched off: no modelling error is used. New setting
            SHOW_RMS2 (default False): the crossplot panels show "nRMS" only,
            the histograms and Q-Q plots use the conventional RMS1
            normalization, and the tables drop the err+syn rows. True gives
            the former output (RMS1 and RMS2, ensemble with M > 1). The y
            label of the crossplot still reads "calculated (ensemble mean)"
            for M > 1 (new keyword ensemble_mean of plot_crossplot_datatype).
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
2026-10-09  Claude (Anthropic), AI-generated, review before use: new option
            PLOT_DIR puts all figures (crossplot, histogram, Q-Q, curves)
            into a separate directory (None = with the tables; relative
            name = sub-directory of the output directory; absolute path =
            one directory for all). Text tables stay in the output
            directory. New helper resolve_plot_dir().
2026-10-08  Claude (Anthropic), AI-generated, review before use: documentation
            only -- explicit "single" and "ensemble" usage examples (config
            block and command line) added to the Usage section and readme.
2026-10-01  Claude (Anthropic): optional method "curves" ported from
            femtic_data_misfit.py (response curves per site, ensemble
            curves/density/bands, CURVES_OBSERVED_ONLY); build_dataset()
            also keeps the per-member responses (cal_re_m, cal_im_m) and
            site coordinates (site_x, site_y; NaN if the rows carry none).
            The other three methods are unchanged.
2026-09-26  Claude Sonnet 5 (Anthropic): initial version, using
            femtic_data_misfit.py (2026-09-21d) as the template; obs/calc
            file-pair run resolution and dataset building added on top of
            the new modules/modem.py routines (read_data_rows,
            read_data_calc, match_data_rows, read_data_misfit,
            modem_is_real_only_datatype); crossplot/histogram/Q-Q plotting,
            fit measures and table formatting carried over unchanged.
```
