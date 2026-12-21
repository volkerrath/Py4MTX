# mt_data_processor -- changelog

Change history of `mt_data_processor.py` and its readme `mt_data_processor_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-21 (d)  Claude Sonnet 5.5 (Anthropic)

Request: "after rotation, phases end up in the wrong quadrant", then "for the plots, mark the points with markers (configurable)".

- **Finding.**  The rotation is not the cause.  On `ANNE.edi` (Phoenix-style, xy in Q1, yx in Q3) the script gave xy in Q4 and yx in Q2 at every
  angle, 0 degrees included (angles 0, 11, 30, 45, 90 run through the script; Z of the output = conjugate of the input).  The script
  converts the data to e-iwt on reading (`MANUFACTURER = "auto"`, ANNE detected as e+iwt), runs all stages in e-iwt, and wrote
  the files and plots in e-iwt, so every phase came out mirrored.  `rotate_data` keeps the convention and the quadrants (the check
  that rotation and conversion commute is in the tests).  The same holds for the phase tensor: `P = inv(Re Z) Im Z` is negative in
  e-iwt; the docstring of `correct_ft_convention` said it was convention-invariant, which is wrong.
- **New setting `OUTPUT_CONVENTION`** (default `"e+iwt"`; `"e-iwt"`; `None` = as in the loop, the output of before): the files (EDI, NPZ,
  HDF, MAT, NCD), the collection NPZ and the plots are written in it, by `data_proc.convert_ft_convention`.  `Z`, `T`, `Zdet`, `Zavg`
  are conjugated, `P` and `phi` change sign; `rho`, `Zssq`, errors are unchanged.  The EDI states the convention in `>INFO`.  The
  stages still run in e-iwt, and `observe.dat` is still written from the loop data (e-iwt): unchanged, checked
  (identical observe rows for `"e+iwt"` and `None`, Zxy in Q4).  **The default changes the files written**: NPZ/EDI `Z` and
  `P` have the other sign than before, and phases of `Zdet` in the collection NPZ are in the first quadrant (what the
  `YLIM_PHASE = (0, 90)` of `mt_get_averages.py` expects).  Set `OUTPUT_CONVENTION = None` for the old output (identical to the
  previous script: EDI blocks Z, RHO, PHASE, PT, and NPZ Z, phi, rho compared).  With the default and `WORKFLOW = None`, an
  e+iwt input comes back with the `Z` it had (checked on ANNE).  Needs the `data_proc.py` of this date.
- **Plot markers** `PLOT_MARKERS` (a symbol for all panels, or a dict `"rho"`, `"phase"`, `"tipper"`, `"pt"`; default `"o"` on rho and phase,
  none given for tipper and pt, which keep their own symbols) and `PLOT_MARKER_KW` (default `{"markersize": 3}`).  A wrong panel name
  or symbol stops the script.  The plots were looked at for the default, one symbol for all panels, and none.
- Tested (`test_output_convention.py`, new; `test_anne.py` and `test_workflow_e2e.py` rerun with `OUTPUT_CONVENTION = None`, all passed): conversion of
  every key, round trip, input unchanged, consistency with `compute_pt`, `compute_zdet`, `compute_zavg`, `compute_rhophas` of the converted `Z`;
  the script on ANNE.edi at 0, 11, 30, 90 degrees (EDI Z and PHASE blocks, npz, collection, `P`, `Zdet`); marker settings and their errors.
  NOT tested: other instruments than the ANNE file (an e-iwt input with the default conjugates it), HDF/MAT/NCD writers (the converted
  dictionary goes to them like the old one; h5py was not available), the real observe.dat chain with `site.dat` (the loop data
  and the observe rows were compared instead), plots of data with a tipper.
AI-generated; review before use.

## 2026-12-21 (c)  Claude Sonnet 5.5 (Anthropic)

- `"rhophas"` removed from the `WORKFLOW` list of the script (it had been added in (b) to keep the former output): the list is
  `[("smooth", {"method": "gcv"}), "interpolate", "derived"]` again, and no rho/phi stage runs unless it is listed.  Without the
  stage the NPZ has no `rho`, `phi`, `rho_err`, `phi_err`, and the EDI has no `RHO*.VAR` / `PHASE*.VAR` blocks.  `save_edi`
  still writes the RHO/PHASE value blocks from `Z` (data_proc.py, unchanged).
- New WARNING before `observe.dat` is written: the number of negative values in `Z_err` (they are clamped to 0 by the writer,
  `SE = 0`, and FEMTIC does not use these components).  The NOTE for exact zeros stays.  Reason: user file `ANNE.edi`, processed with
  a rotation of 11 deg, gave `observe.dat` with zero SE in 16 of 116 (frequency, component) pairs.  Cause found by test: the
  variances of the processed EDI follow the old `rotate_data` formula `R V R^T` (agreement 4e-7); with the `data_proc.py` of
  2026-12-21 (b) they are never negative.  Re-running the script on `ANNE.edi` with the old `data_proc.py` reproduces the user's
  EDI and `observe.dat` exactly (data and SE, after sorting by frequency); with the current one there is no zero SE.
- Readme: section "Invalid data" of the observe export: zeros in the SE columns; stage table: what the delivered list is.
AI-generated; review before use.

## 2026-12-21 (b)  Claude Sonnet 5.5 (Anthropic)

**Only the stages listed in `WORKFLOW` are run.**  `WORKFLOW = None` (and `[]`) now means that nothing is done to the data:
they are read and written (`OUT_FILES`, `PLOT`, `observe`, collection NPZ) as they are; the script prints
`Processing sequence: none`.  Behaviour change, not a compatible one: with the former default (`WORKFLOW = None`) the
script interpolated, derived quantities, errors and rotation from the switches.

- Fixed-order mode and its switches removed: `INTERPOLATE`, `SET_ERRORS`, `ROTATE` (a leftover line in a user copy is
  ignored; the old "switch is not used" notes are gone).  Kept as settings of stages: `PHAS_TENS`, `INVARS` ("derived"),
  `ANGLE` (default of the angle of "rotate"), `ADD_NOISE`, `err_pars`, `interp_pars`, `smooth_pars`, `decim_pars`.
- New stages `"rhophas"` (apparent resistivity and phase, was always done at the end; switch `RHOPHAS`) and `"dplus"` (D+/rho+ test,
  was `DPLUS`; also decides the D+ panel in the plots).  Their code is the former output-stage code, moved into the helpers
  `_rhophas` and `_dplus`.  The former default is `["interpolate", "derived", "set_errors", "rhophas"]` (+ `"dplus"`).
- `"derived"` is no longer appended automatically.  Without it the output has no `P`, `Zdet`, `Zssq`, `Zavg`, and
  `mt_get_averages.py` skips such stations of the collection NPZ ("key absent").
- Order checks before any station is processed: `derived` after `interpolate`/`smooth`/`decimate` (error), `rhophas`/`dplus` after
  those and after `rotate` (error); warning if `rhophas`/`dplus` come before `set_errors`; note if `dplus` has no earlier
  `derived`.  An empty list is allowed.
- The workflow list of this copy got `"rhophas"` so that its output stays what it was (`RHOPHAS` was always on).
- `ESTIMATE_ERRORS` (work in progress, stops the script if `True`) is unchanged and has no stage; its branch in the stage loop
  is unreachable.
- Not changed: `save_edi` writes the RHO/PHASE (and PT) blocks from `Z` whatever the stages are, and the plots compute rho/phase
  from `Z`, so neither depends on `"rhophas"`.
- Readme: sections "Settings and switches", "Processing sequence", "Rotation", the plot table and the stage headings updated.
- Tested on 4 synthetic EDI files (different bands) with stubs for `h5py` and `pyproj` (HDF output and coordinate transforms
  not exercised): `None` and `[]` leave `Z`, `Z_err`, `freq`, `T` as read and write no derived keys; the former default and the
  workflow list of this copy give the same files as the script before the change (EDI byte for byte for the former default; NPZ keys
  all equal except `P_err`, `Zdet_err`, `Zssq_err`, `Zavg_err`); each of `rotate`, `derived`, `rhophas`, `interpolate` alone does only
  its own job; the order errors and warnings fire.  Those four error arrays are bootstrap estimates (`err_method="bootstrap"`,
  `nsim=200`, unseeded generator in `compute_pt`, `compute_zdet`, `compute_zssq`, `compute_zavg`) and differ from run to run
  also between two runs of the same script, so results are not bit-reproducible.
AI-generated; review before use.

## 2026-12-21  Claude Sonnet 5.5 (Anthropic)

The `WORKFLOW` block (header comment and list) moved from behind the `decim_pars` block to the top of the configuration,
directly below the "Configuration" header, so that the processing sequence is the first thing to set.  The code lines are
unchanged: the list is a literal, and its first use (`_stage_sequence`) comes after the whole configuration has been read.
Comment changes inside the block: the defaults it refers to are "defined further down"; the stage parameters replace the
defaults key by key; the key of the stage `"rotate"` is `"angle"` (lower case, as in `rotate_data`), what the position of
`"rotate"` before or after `"set_errors"` means for the errors, and the advice to rotate once with the total angle; one rotate
example; "switches above" now reads "switches below".  Readme: sections "Processing sequence" and "Rotation" extended
accordingly.  Needs the `data_proc.py` of the same date: `rotate_data` there no longer rotates the error arrays like tensors
(wrong, even negative errors) but propagates them, see `data_proc_changelog.md`.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_data_processor_readme.md`)

### Provenance table (readme)

| Modified | 2026-03-07 — unified save_xxx(**data_dict, path=...) calling convention |
| Modified | 2026-03-16 — freq_order, D+/rho+ test (DPLUS), add_rhoplus plot; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-03-18 — add_noise option in SET_ERRORS (mode='fix' only), random_state passthrough; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-03-30 — adapt plot block to updated data_viz: per-call ylim overrides (no PLTARGS mutation), DPLUS subplot row, removed bogus required-key guard from add_tipper/add_pt; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-12 — `correct_ft_convention` imported from `data_proc`; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — `compute_zavg` added to `INVARS` block (`Zavg`, `Zavg_err`); Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-11-20 — one preset frequency grid for all stations (`freq_range`, `anchor`, `extrap_decades`), each station on the part of it that its band covers, interpolation first; `MANUFACTURER = "auto"` (FT convention detected from the data); `observe` token in `OUT_FILES` (FEMTIC `observe.dat` with dummy VTF stations); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use |
| Modified | 2026-12-02 -- new stage `EDIT_DATA`: delete sites / frequencies / data types, given as lists, from an existing FEMTIC `observe.dat` or ModEM data file (new module `data_edit.py`); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use |
| Modified | 2026-12-02 (b) -- `EDIT_DUMMY_VTF = "add" | "remove"`: add the dummy VTF stations of the FEMTIC manual to an `observe.dat` or remove them (engine of `femtic_add_dummy_vtf.py`, now in `data_edit.py`); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use |
| Modified | 2026-12-15 -- `WORKFLOW`: the processing stages (interpolate, smooth, decimate, rotate, derived, set_errors) in an order and with parameters given as a list; new stages `smooth` (`smooth_data`) and `decimate` (`decimate_data`); `smooth_pars`, `decim_pars`; `WORKFLOW = None` gives the old result; Claude Sonnet 5.5 (Anthropic), AI-generated, review before use |

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` for the station figures (see *Diagnostic plots*). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-20 (frequency grid, FT detection, observe.dat)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

- **One preset frequency grid**: `interp_pars` has `freq_range` ("survey" default,
  "common", or a band), `anchor`, `extrap_decades`; the grid is built once by
  `data_proc.common_freq_grid`, and every station is written on the part of it
  that its band covers.  Before, `freq_per_dec` gave a `linspace` between the lowest
  and highest frequency of each station.  A coverage report and
  `<COLL_NAME>_freq_coverage.csv` replace the former "identical frequencies" check.
- **Interpolation first**: the derived quantities were left on the old grid, the
  D+ block used stale Z and errors, and the `freq_order` tag did not match the
  array; all fixed.
- **`MANUFACTURER = "auto"`**: FT convention from the data, summary table.
- **`observe` token**: FEMTIC `observe.dat` with dummy VTF stations.
- `PLOT_DIR` is only created when `PLOT = True` (it raised a `NameError` otherwise);
  the EDI list is sorted.
- Tests: `test_data_proc_freq_ft.py` (82 cases, synthetic layered Earth; they pass).
  The script was run end to end on a synthetic survey of 5 stations with different
  bands and mixed conventions (with stand-ins for `h5py` and `pyproj`, which were
  not installed where this was written); not yet run on your data.

### Changes 2026-11-20 (c) (invalid data in observe.dat)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  `OBS_INVALID`
("drop" as before, or "mark") and `OBS_INVALID_SE`; see *FEMTIC observe.dat*.
`femtic.edi_list_to_observe_dat` also treats 1e32 markers as invalid (before they were
written as huge valid numbers) and no longer writes `nan` errors.

### Changes 2026-11-20 (e) (exactly N frequencies)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New `interp_pars`
key `n_freq` (see *Interpolation*); `freq_per_dec` and `n_freq` are alternatives.
Needs the `data_proc.py` of the same date (`make_freq_grid_n`, `common_freq_grid(n_freq=...)`).
Tests: `test_data_proc_freq_ft.py` (124 cases now); ran end to end on a synthetic
survey of 5 stations (explicit limits: every station exactly N identical
frequencies; "survey": subsets of one N-point grid; both / neither set: the script
stops with a message).

### Changes 2026-11-20 (d) (phase wrap-around in the plots)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  `PHASE_WRAP_MODE`
and `PHASE_WRAP_STYLE` (plot configuration) are passed to `data_viz.add_phase`; see
*Diagnostic plots*.  Needs the `data_viz.py` of the same date.  Ran end to end on a
synthetic survey (plots written); the phase-wrap logic itself is covered by
`test_data_viz_phase_wrap.py`.

### Changes 2026-11-27 (figure size in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New settings of the plot
block: `FIG_SIZE = (20.32, 35.56)` [cm] (width, height of a figure with three rows
of panels) and `FIG_ROW_HEIGHT = 10.16` [cm] (added for each further row).
Before, these were fixed in the code in inch; the defaults give the same figures.

### Changes 2026-12-02 (delete sites / frequencies / data types)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New stage `EDIT_DATA` (settings
`EDIT_*`, see *Deleting sites / frequencies / data types from a data file*) and new module
`data_edit.py` (+ `data_edit_readme.md`).  The script only gained the settings, the function
`run_edit_stage()` and two calls; with `EDIT_DATA = False` (default) nothing else changed.
Tests: `test_data_edit.py` (97 checks, synthetic FEMTIC and ModEM files).  The script was run in
`EDIT_ONLY` mode on a synthetic FEMTIC and a synthetic ModEM file (with stand-ins for `h5py`
and `pyproj`, which were not installed where this was written), and on an empty EDI folder
with `EDIT_DATA = False`, where its output is the same as before.  `run_edit_stage()` was
also called with `EDIT_ONLY = False` (the file `OBSERVE_FILE`), but the complete EDI
pipeline followed by the stage was not run.  Not tried on your data.

### Changes 2026-12-02 (b) (dummy VTF stations)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  `EDIT_DUMMY_VTF = "add" | "remove"` and the
settings `EDIT_SITE_TYPE`, `EDIT_DUMMY_ID_OFFSET`, `EDIT_DUMMY_REUSE`, `EDIT_DUMMY_RENUMBER`,
`EDIT_DUMMY_IMPROVE_ALL`, `EDIT_DUMMY_MATCH_TOL_KM`, `EDIT_OWNER_COLUMN`, `EDIT_HAS_OWNER`, `EDIT_HAS_ELEC` (see
*Editing a data file*).  The adding is the engine of `femtic_add_dummy_vtf.py`, ported into `data_edit.py`
(that script is unchanged); the removing is new.  Tests: `test_data_edit_dummy.py` (1587 checks; the output of
"add" equals that of the script in 512 combinations), `test_data_edit.py` (97).  Run through the script in
`EDIT_ONLY` mode on a synthetic file: add (seafloor), add together with a deleted site and frequency, remove;
a ModEM file with `EDIT_DUMMY_VTF` stops with a message.  Not tried on your data.

### Changes 2026-12-13 (station plots)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

- `PLTARGS["xlim"]` sets the period range of all panels; `None` (or a `None` end) = full decades
  around the station's periods.  Before, the plot calls overwrote it with `(1e-4, 1e3)`.
- `PLOT_YLIM` holds the y limits per panel type (`rho`, `phase`, `tipper`, `pt`); a
  `PLTARGS["ylim"]` other than `None` applies to all panels.
- The D+ test gets standard deviations (it got variances).
- Error bands: see `data_viz_readme.md`, 2026-12-13.

### Changes 2026-12-13 (b) (interpolation method)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  `interp_pars["interp_method"]`:
`"gcvspline"` (default, unchanged results), `"pchip"` (interpolation through the data) or `"gcv_full"`
(GCV minimum searched over the whole lambda range); table in `data_proc_readme.md`.  An unknown value stops the
script before the station loop.

### Changes 2026-12-15 (processing sequence, smoothing, decimation)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

- New list `WORKFLOW` (default `None` = the old fixed order) and the stages `smooth` and `decimate`; parameters in `smooth_pars`
  and `decim_pars`.  Details and rules above, functions in `data_proc_readme.md`.
- `interp_pars`, `err_pars` and `ANGLE` are always defined (they were only set when their switch was on), so that the stages can
  be used from the list.
- The coverage table needs a grid; with a list without `interpolate` it is not printed.

## From the module docstring (`mt_data_processor.py`)

```text
@modified:  2026-03-16 — freq_order, D+/rho+ test (DPLUS), add_rhoplus plot; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-03-18 — add_noise option in SET_ERRORS (mode='fix' only); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-03-25 — FT_CORRECTION block (manufacturer, from/to convention); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-03-30 — adapt plot block to updated data_viz: per-call ylim overrides (no PLTARGS mutation), DPLUS subplot row, remove bogus required-key guard from add_tipper/add_pt; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-12 — correct_ft_convention imported from data_proc (absorbed from mt_ft_convention); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — compute_zavg added to INVARS block (Zavg, Zavg_err); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-11-11 -- FIGURE_TITLE: title of the station figures ("auto" = station | name as before; None / "" = none; text with {station}, {name_str}; dict per station); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 -- (1) INTERPOLATE: one frequency grid for all stations (freq_per_dec points per decade on absolute decades, band = common band of all stations or an explicit range); the interpolation now runs first, so PT, invariants, errors and rho/phi live on the new grid (they were left on the old one); the DPLUS block reads Z/Z_err from data_dict. (2) MANUFACTURER = "auto": FT convention (exp(-iwt) / exp(+iwt)) detected per station from the data (data_proc.detect_ft_convention) with a summary table; the notes on FT_CORRECTION corrected (load_edi has already converted Phoenix data). (3) OUT_FILES token "observe": one FEMTIC observe.dat for all stations, optionally with the dummy VTF stations (femtic.edi_list_to_observe_dat). (4) PLOT_DIR is only created when PLOT is set; EDI list sorted. Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 (b) -- INTERPOLATE: the grid is preset for the whole survey (freq_range "survey" = band of all stations, default; "common" = intersection; or (fmin, fmax)) and every station is written on the part of it that its own band covers; extrap_decades (1/x decade) allows extrapolation just outside the band (flag data_dict["extrapolated"]); stations with no grid frequency are skipped; the old "identical frequencies" check is replaced by a coverage report and a <COLL_NAME>_freq_coverage.csv; allow_extrapolation removed. Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 (c) -- INTERPOLATE: new interp_pars key n_freq = exactly N frequencies, log-spaced between the limits of freq_range ('survey', 'common' or (fmin, fmax)) with both limits as grid points (data_proc.make_freq_grid_n); freq_per_dec and n_freq are alternatives (exactly one must be set); n_freq is popped before interpolate_data. Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 (c) -- observe.dat: OBS_INVALID = "drop" | "mark" (and OBS_INVALID_SE) chooses how invalid data are written: the frequency is left out ("drop", as before) or only the bad component is written with a negative error, which FEMTIC does not use ("mark"); the per-station counts are printed. Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 (d) -- phase panels: where a phase curve leaves the +-180 deg window the solid line is interrupted and the jump is drawn as a dotted connection; PHASE_WRAP_MODE ('direct', 'short', 'off') and PHASE_WRAP_STYLE (dict of Line2D keywords, False = no connection) in the plot configuration, passed to data_viz.add_phase; Claude Sonnet 5.5 (Anthropic); AI-generated, review before use
@modified:  2026-11-27 -- new plot settings FIG_SIZE and FIG_ROW_HEIGHT [cm] (before: fixed in the
            code, in inch; the defaults give the same figures);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-02 -- new stage EDIT_DATA: delete sites / frequencies (single values or bands) /
            data types, given as lists, from an existing FEMTIC observe.dat or ModEM data file and
            write the reduced file under a new name (the input is not changed); new module
            data_edit.py; EDIT_ONLY runs the stage alone (no EDI files needed), otherwise it runs
            after the EDI processing (default input: the observe.dat written there); with
            EDIT_DATA = False nothing changes;
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-02 (b) -- EDIT_DATA stage: EDIT_DUMMY_VTF = "add" | "remove" adds the dummy VTF
            stations of the FEMTIC manual (slides 55-58; the engine of femtic_add_dummy_vtf.py,
            now in data_edit.py) to an observe.dat or removes them again (after the deletions);
            settings EDIT_SITE_TYPE, EDIT_DUMMY_ID_OFFSET, EDIT_DUMMY_REUSE, EDIT_DUMMY_RENUMBER,
            EDIT_DUMMY_IMPROVE_ALL, EDIT_DUMMY_MATCH_TOL_KM, EDIT_OWNER_COLUMN, EDIT_HAS_OWNER,
            EDIT_HAS_ELEC; Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-13 -- plots: PLTARGS["xlim"] / ["ylim"] are used (the plot calls overwrote
            them with fixed values); xlim None = decades of the station; per-panel y limits in
            PLOT_YLIM; D+ gets standard deviations instead of variances;
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-13 (b) -- INTERPOLATE: interp_pars["interp_method"] = "gcvspline" (as before),
            "pchip" or "gcv_full" (see data_proc.interpolate_data);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-15 -- WORKFLOW: the stages (interpolate, smooth, decimate, rotate, derived,
            set_errors) run in the order of a list, each with its own parameters, and a stage can
            be repeated; None = the fixed order of the switches as before (same results).  New
            stages "smooth" (data_proc.smooth_data: GCV spline of Z normalised by its envelope, or
            Savitzky-Golay) and "decimate" (data_proc.decimate_data); smooth_pars, decim_pars.
            The processing runs stage by stage over all stations instead of station by station;
            interp_pars, err_pars and ANGLE are always defined; the extrapolation flag survives
            a second interpolation;
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
