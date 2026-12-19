# femtic_rto_prep -- changelog

Change history of `femtic_rto_prep.py` and its readme `femtic_rto_prep_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_rto_prep_readme.md`)

### Changes from previous version

- `MOD_SLICES` updated from `{"type": "map", ...}` to
  `dict(kind="map", ...)` — the `"type"` key is no longer accepted by
  `fviz.plot_model_slices`.
- `depth_km=True`, `horiz_km=True` added to the `plot_model_slices` (QC)
  call. **Correction (2026-07-25):** these were also mistakenly being
  passed to the `plot_ensemble_slices` call, which does not accept them
  (no km-scaling support there) — that call would have raised `TypeError`
  the first time `PLOT_SLICES_ENS` was set `True`. Removed from that call;
  `plot_ensemble_slices` output remains in plain metres.
- 2026-07-25 (Claude Sonnet 5, Anthropic): Added `RANDOM_SEED` for
  optional reproducible ensembles. Fixed a reproducibility gap where
  `generate_data_ensemble` silently used its own unseeded generator even
  when the model-perturbation `rng` was seeded — it now accepts and
  forwards `rng` to `femtic.modify_data`.
- 2026-07-25 (Claude Sonnet 5, Anthropic): Added `MOD_TICK_FONTSIZE`/
  `MOD_LABEL_FONTSIZE` (QC/model slice plots) and `ENS_TICK_FONTSIZE`/
  `ENS_LABEL_FONTSIZE` (ensemble slice plot) — axis tick/label font sizes
  were previously fixed at `femtic_viz.py`'s internal defaults with no way
  to override them here.
- 2026-07-25 (Claude Sonnet 5, Anthropic): Added `MOD_SHOW_IN_SPYDER`
  (default `True`): when running inside Spyder, every saved figure is
  also displayed inline via `plt.show()`, without changing what gets
  saved to disk. No effect outside Spyder.
- 2026-08-13 (Claude Sonnet 5, Anthropic): Added
  `femtic_rto_prep_summary.md` output at end of run: writes user-set
  (UPPERCASE) parameters, script path, and run date/time.
- 2026-09-06 (Claude Sonnet 5, Anthropic): Added `MOD_SHOW_MODEL_CENTRE`
  (default `True`): marks the model origin on `"map"` panels whenever
  `MOD_DISPLAY_COORDS` is `"utm"`/`"latlon"`, via
  `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override
  style with a `MOD_MAP_MARKERS` entry carrying `"is_model_centre": True`.
- 2026-09-19 (Claude Sonnet 5, Anthropic): Plot extent made consistent with
  `femtic_ens_post.py`: added `MOD_ROI_AUTO` / `MOD_ROI_PAD_XY` / `MOD_ROI_ZLIM`
  (same names, defaults and semantics). `MOD_XLIM`/`MOD_YLIM` now come from the
  site bounding box + padding and `MOD_ZLIM` from `MOD_ROI_ZLIM` whenever sites
  are available, for QC/model and ensemble slice plots alike (`ENS_*LIM` were
  plain aliases of `MOD_*LIM` and are re-linked to the result unless given a
  separate value). The origin/site-resolution block now also runs for
  `PLOT_SLICES_ENS`, so the ensemble plot gets the ROI even when
  `PLOT_MODEL`/`PLOT_SLICES_QC` are off.
- 2026-10-21 (Claude Sonnet 5.5, Anthropic): **RTO prior perturbation
  corrected** (ensemble spreads were far too small compared with GST).
  (1) The randomized-SVD sampler kept the roughest instead of the smoothest
  modes (0.1-0.5 % of the prior variance in a lattice test); replaced by exact
  sampling (`ens.sample_rto_prior`). (2) The perturbation had an implicit
  alpha = 1 (`MOD_MU`/`MOD_PDF` were defined but never passed on); `MOD_ALPHA`
  (or `MOD_ALPHA_CNV`) is now required. New `MOD_ALGO` values, `MOD_LAM_ALPHA`,
  `MOD_RTOL`, `MOD_START_FROM_PERTURBED`, `MOD_REMOVE_MEAN`; the run prints the
  RMS std and the energy ratio (expect ~1) of the draws. AI-generated; review
  before production use. Details: `ensembles_readme.md`, changelog 2026-10-21.
  `femtic_rto_prep.py` itself could not be run end to end here (`femtic_viz`
  was not available); the alpha block and `ens.generate_rto_model_ensemble`
  were tested separately (`rto_integration_test.py`).
- 2026-11-17 (Claude Sonnet 5.5, Anthropic): **fixed `NameError` when plots are
  switched off** (first `VIZ_N_SAMPLES` in `_n_viz = min(VIZ_N_SAMPLES, ...)`, behind
  it `PLOT_STR`, `DAT_*`, `MOD_*`, `PLOT_SLICES_QC/ENS`, which were all only defined
  inside blocks that run when a plot is requested). `PLOT_DATA`, `PLOT_MODEL`,
  `PLOT_SLICES_QC`, `PLOT_SLICES_ENS` and `VIZ_N_SAMPLES` are now set once at the top
  of the plot section; the model-plot block runs if `PLOT_MODEL`, `PLOT_SLICES_QC` or
  `PLOT_SLICES_ENS` is set (so the two slice figures no longer need `PLOT_DATA` or
  `PLOT_MODEL` to be on, as they did before). The `VIZ_SAMPLES` draw stays unconditional: it uses the
  same random generator, so for a given `RANDOM_SEED` the perturbed files do not
  depend on the plot switches. Also guarded: `PERTURB_DAT = False` and
  `PERTURB_MOD = False` (no ensemble is generated; with `PERTURB_MOD = False` the
  plots use `<TEMPLATES>/referencemodel.dat`; before, `MOD_REF_BASE` was `None`).
  Tested: `rto_prep_flagmatrix.py` (11 switch combinations, each a fresh run of
  the whole script on a mock ensemble, with the `femtic_viz` plot functions
  replaced by no-ops; identical `referencemodel.dat` for all plot settings with the
  same seed; the old script fails the plots-off cases), `rto_prep_smoke.py` (now five
  cases, no plot names pre-defined) and `rto_iter0_test.py` (94 checks). The real
  plot functions were not run. AI-generated; review before production use.
- 2026-11-16, second change (Claude Sonnet 5.5, Anthropic): homogeneous random
  starting model. New `MOD_ITER0_HOMOGENEOUS` (default `False`) and
  `MOD_ITER0_RANGE = [lo, hi]` (log10 Ohm.m), passed to
  `ens.generate_rto_model_ensemble(iter0_const_range=...)`: the iter0 file of every
  member is filled with one constant, drawn per member, uniform in log10(rho) in the
  range. Exclusive with `MOD_PERTURB_ITER0` and `MOD_START_FROM_PERTURBED`; checks
  before any directory is created. Needs the `ensembles.py` of the same date.
  Tested with `rto_iter0_test.py` (94 checks in total, mock lattice) and
  `rto_prep_smoke.py` (whole script, three modes). Not run with real data / mesh.
  AI-generated; review before production use.
- 2026-11-16 (Claude Sonnet 5.5, Anthropic): optional independent perturbation of
  the starting model. New `MOD_PERTURB_ITER0` (default `False`) and `MOD_ITER0_FILE`,
  passed to `ens.generate_rto_model_ensemble(perturb_iter0=..., iter0_file=...)`; see
  the table above and `ensembles_readme.md`, changelog 2026-11-16. Checks of the
  option combination run before any directory is created. Fixed a `SyntaxError` in the
  uploaded copy: `ENS_LIST = np.arange{50)` -> `np.arange(50)`. Needs the
  `ensembles.py` of the same date. Tested: `rto_iter0_test.py` (59 checks at the time, mock
  lattice) and `rto_prep_smoke.py` (whole script on a mock ensemble, data
  perturbation and plots switched off, option on and off). Not run with real
  data / mesh. AI-generated; review before production use.
- 2026-10-28 (Claude Sonnet 5.5, Anthropic): `femtic_rto_prep_summary.md`
  is now written to `ENSEMBLE_DIR` (the working directory set in the
  script) instead of next to the script: `utl.write_param_summary(fname,
  out_dir=ENSEMBLE_DIR)`. Needs the `util.py` of the same date.
  AI-generated; review before production use.
- 2026-11-01 (Claude Sonnet 5.5, Anthropic): fixed `ValueError:
  resolve_pos_point: 'point' must have 3 elements, got 2` raised by
  `fem.resolve_slice_positions()`: the `kind="plane"` entry in `MOD_SLICES`
  now has a 3-element `point`. `_slices_km_to_m()` now also converts `point`,
  `p1`, `p2`, `z_top`, `z_bot` from km to m (for CRS-tagged `utm`/`latlon`
  positions only `z` is scaled); before, only `x0`/`y0`/`z0` were converted,
  so a plane `point` would have been 1000x too small. Tested the conversion
  and `fem.resolve_slice_positions()` on the changed specs (femtic.py with a
  stubbed `ensembles`); the full script was not run here (no site/mesh data).
  AI-generated; review before production use.
- **2026-11-11 (Claude Sonnet 5.5 (Anthropic)):** Titles and colour bars of the slice figures: `MOD_TITLE` / `ENS_TITLE`, `MOD_PANEL_TITLES` / `ENS_PANEL_TITLES`, `MOD_CBAR_LOCATION` / `ENS_CBAR_LOCATION`, `MOD_CBAR_SHRINK` / `ENS_CBAR_SHRINK`, `MOD_CBAR_THICKNESS` / `ENS_CBAR_THICKNESS` (see *Titles and colour bars of the slice figures* above). `_plot_member_slices()` got the arguments `kind` and `index` for the title placeholders. Defaults: figures unchanged. Needs the `femtic_viz.py` of the same date. Not run end to end (no site / mesh data); the changed calls were compile-checked. AI-generated; review before production use.
- **2026-11-12 (Claude Sonnet 5.5 (Anthropic)):** Fault trace in the slice figures. `ENS_SLICES` / `MOD_SLICES` may contain a fault from two surface points (`kind="profile"` with `p1`, `p2` (km here), `dip`; `overlay=True`, optionally `panel=False` for the trace without a fault panel). `ENS_SLICES` are resolved with `fem.resolve_slice_positions()` for `plot_ensemble_slices` only when an entry is a `"profile"` or has `overlay` / `panel=False` (otherwise unchanged). Needs `femtic.py` / `femtic_viz.py` of the same date; see `femtic_viz_readme.md`, "Fault planes". Script not run here (syntax check and a synthetic-mesh test of the plot function). AI-generated; review before production use.
- **2026-11-20 (Claude Sonnet 5.5 (Anthropic)):** Phase curves of the data plots that leave the +-180 deg window are interrupted and the two points joined by a dotted line: new `DAT_PHASE_WRAP_MODE` / `DAT_PHASE_WRAP_STYLE`, passed to `fviz.plot_data_ensemble`. Needs `femtic_viz.py` / `data_viz.py` of the same date. AI-generated; review before use.
- **2026-11-26 (Claude Sonnet 5.5 (Anthropic)):** All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N`, `"utm"` positions, profiles and per-panel limits of `MOD_SLICES` / `ENS_SLICES` (plane panels included; before: metres). The local slice converter is replaced by `fem.slices_km_to_m`; the default slices give the same specs as before. Plot limits and projection distance were km already and are now checked too. A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use.
- **2026-11-29 (Claude Sonnet 5.5 (Anthropic)):** `"latlon"` = `[lat, lon]`, new `"lonlat"` = `[lon, lat]`. **Breaking:** `[lon, lat]` pairs tagged `"latlon"` in `MOD_SLICES` / `ENS_SLICES` need `"lonlat"`. Needs `femtic.py`, `femtic_viz.py`, `util.py` of the same date. AI-generated; review before production use.
- **2026-12-02 (Claude Sonnet 5.5 (Anthropic)):** Added `PLOT_ONLY` (default `False`), as in `femtic_gst_prep.py`: forces `PERTURB_MOD` / `PERTURB_DAT` off, skips `generate_directories()` (it would overwrite the perturbed member files with the template copies) and re-plots the member files on disk; see *Plot-only mode*. Missing member files are now warned about and skipped in the data plot (`observe.dat`) and in the joint ensemble figure (members left out), which used to stop with an error. With `PLOT_ONLY = False` and all member files present the script behaves as before. Tested on a synthetic ensemble (tests/test_rto_plot_only.py, 55 checks: whole script, original vs modified, default run identical in member files, plot calls and output; plot-only run leaves all member files untouched and plots the same members for the same `RANDOM_SEED`; missing files; no members; all plots off), with `femtic_viz` replaced by a recording stub and no real mesh; the plot functions themselves were not run here. AI-generated; review before production use.
- **2026-12-12 (Claude Sonnet 5.5 (Anthropic)):** Repair: patches had been applied twice; removed the duplicated changelog entries, `COMPARE_*` settings block, site-selection block and `PLOT_SLICES_COMPARE` plot section (compare figures were computed and written twice). Figures are unchanged. AI-generated; review before production use.

### 2026-12-13 -- compare figure replaces the single-model figures

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)

- `PLOT_SLICES_COMPARE = True` switches `PLOT_MODEL` and `PLOT_SLICES_QC` off.
- The figure `<member>/rto_compare<PLOT_STR>.pdf` is drawn like the
  single-model figures (km axes, equal aspect, sites): one row per entry of
  `COMPARE_SLICES`, one column per model (reference model, perturbed prior,
  initial model). It follows the `MOD_*` settings (before: `ENS_*`).
- `COMPARE_SLICES` default: maps at 1, 3 and 5 km (below model z = 0) and the
  W-E section through IDDP1 (lat 65.71588). `COMPARE_MARKERS` marks IDDP1
  (lon -16.76452).
- Fixed: lat/lon positions in `COMPARE_SLICES` raised `TypeError`.
- Data figures (also `femtic_gst_prep.py`): the legend lists every component
  as original and as perturbed data.

#### 2026-12-13 -- memory of the slice figures

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
Each slice figure is freed before the next one is drawn (`gc.collect()`).

#### 2026-12-15 -- error floor and ceiling (`RESET_ERRORS`)

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
`ERR_FLOOR`, `ERR_CEIL` and `ERR_LIMIT_REF` in the `RESET_ERRORS` block, passed to `ens.generate_data_ensemble`:

- **Layout.** `[MT, VTF, PT]` like `errors`; each entry is `[]` (no limit), `[x]` (all components) or one value per column
  (8 for MT, 4 for VTF and PT; the Re and Im column of a pair get the same value). `None` for a column = no limit there.
  `sigma := min(max(sigma, floor), ceil)`.
- **Units.** MT: fraction of `sqrt(|Zxy| * |Zyx|)` of the same site and frequency, from the as-read data
  (`err_limit_ref = "offdiag"`, default; `[0.03]` = 3 % of that amplitude for every impedance component, the usual floor of
  MT inversion; it follows the frequency dependence of Z), or ohm (`err_limit_ref = "abs"`; observe.dat holds SI impedance,
  1 mV/km/nT = 4*pi*1e-4 ohm). VTF and PT: always absolute (dimensionless). A frequency without off-diagonal
  amplitude is left as it is.
- **Order.** The limits act on the errors after the reset from `errors` (or on the errors read from the file where `errors`
  is empty) and before the perturbation, so the written error column and the drawn noise both follow them. `scalfac`
  scales only the perturbation.
- **Unused data.** Errors that are not finite or <= 0 (FEMTIC does not use these components; also data that are exactly
  zero after the reset) are never changed, so a limit cannot bring them back.
- A floor above the ceiling of the same column, a negative or infinite limit, a wrong length and an unknown
  `err_limit_ref` raise `ValueError`. With `out=True` the number of errors raised / lowered is printed per block.

```python
RESET_ERRORS = True
ERR_FLOOR = ([0.03], [0.02], [0.02])   # MT: 3 % of sqrt(|Zxy*Zyx|); VTF, PT: absolute
ERR_CEIL  = ([0.50], [], [])           # MT: at most 50 % of it; none for VTF, PT
```

Defaults give the same member files as before. The reset (and with it the limits) runs inside the data perturbation, so
it needs `PERTURB_DAT = True`; the script prints a note if `RESET_ERRORS = True` and `PERTURB_DAT = False`. Needs
`femtic.py` and `ensembles.py` of the same date. Tested on synthetic observe.dat files only.

## From the module docstring (`femtic_rto_prep.py`)

```text
Provenance:
    2025-04-30  vrath   Created.
    2026-03-03  Claude  Renamed user-set parameters to UPPERCASE.
    2026-03-24  Claude  Added visualization config blocks (data + model
                        ensemble plots); helper functions live in
                        femtic_viz.plot_data_ensemble and
                        femtic_viz.plot_model_ensemble.
    2026-03-28  Claude  Moved visualization blocks into their respective
                        perturbation sections; matplotlib imported at top
                        level; VIZ_SAMPLES moved to base setup.
    2026-03-29  Claude  Consolidated all visualization parameters into a
                        single Visualization config section; replaced fixed
                        VIZ_SAMPLES list with VIZ_N_SAMPLES (random draw);
                        added VIZ_N_SITES for random site sub-sampling in
                        plot_data_ensemble.
    2026-03-30  Claude  Fixed rho_a unit mismatch (Z in SI Ohm vs mV/km/nT);
                        changed DAT_SHOW_ERRORS to False (raw template errors
                        are noisy at long periods); switched to per-curve
                        show_errors_orig/show_errors_pert flags so perturbed
                        curves show reset relative-error envelopes only.
    2026-03-31  Claude  Pass R directly (not Q=R^T R); randomized SVD replaces
                eigsh in low-rank branch; new MOD_N_EIG / MOD_N_OVERSAMPLING /
                MOD_N_POWER_ITER / MOD_SIGMA2_RESIDUAL config params; full-rank
                params MOD_LAM / MOD_LAM_MODE / MOD_LAM_ALPHA / MOD_SOLVER /
                MOD_PRECOND exposed; MOD_R sentinel variable removed.
    2026-04-01  Claude  Moved MOD_REF_BASE inside PERTURB_MOD block; added
                MOD_REF = MOD_REF_BASE = None in else-branch to prevent
                NameError when PERTURB_MOD = False.
    2026-04-02  Claude  Added MOD_XLIM / MOD_YLIM / MOD_ZLIM to visualization
                config; wired into plot_model_ensemble call.
    2026-04-03  Claude  Added DAT_ALPHA_ORIG / DAT_ALPHA_PERT to data-plot
                config; added MOD_MESH_LINES / MOD_MESH_LW / MOD_MESH_COLOR
                to model-plot config; wired all into their respective
                plot_data_ensemble / plot_model_ensemble calls.
    2026-04-12  Claude  Added DAT_COMP_MARKERS / DAT_MARKERSIZE / DAT_MARKEVERY
                to data-plot config (different symbols for ii, ij and invariant
                components); added DAT_ERROR_STYLE_ORIG / DAT_ERROR_STYLE_PERT
                for independent control of error rendering (shade / bar / both)
                on original vs. perturbed curves (no shared fallback variable).
                DAT_WHAT changed to a list to support multi-panel layouts
                (e.g. ["rho", "phase", "tipper"]); DAT_COMPS changed to a
                parallel list (one entry per panel; single string still
                accepted and broadcast to all rho/phase panels).
    2026-04-12  Claude  Per-sample plot loop: both PLOT_DATA and PLOT_MODEL
                now iterate over VIZ_SAMPLES, calling plot_data_ensemble /
                plot_model_ensemble with sample_indices=[i] and saving
                rto_data<PLOT_STR>.pdf / rto_model<PLOT_STR>.pdf into each
                member's own subdirectory (not the shared plots/ dir).
                Removed shared PLOT_DIR save paths for these figures.
                Fixed PLOT_DIR path (os.makedirs replacing os.mkdir).
    2026-04-12  Claude  Added DAT_PERLIMS / DAT_RHOLIMS / DAT_PHSLIMS /
                DAT_VTFLIMS / DAT_PTLIMS to data-plot config; wired into
                plot_data_ensemble call (perlims / rholims / phslims /
                vtflims / ptlims kwargs).
    2026-04-12  Claude  Replaced DAT_SHOW_ERRORS with DAT_SHOW_ERRORS_ORIG /
                DAT_SHOW_ERRORS_PERT for independent per-curve error-envelope
                control; removed hardcoded show_errors_orig=True from the
                plot_data_ensemble call; fixed PLOT_DIR path (was erroneously
                prepended with ENSEMBLE_DIR).
    2026-04-27  Claude  Renamed ens.generate_model_ensemble call to
                ens.generate_rto_model_ensemble for consistency with the
                new ens.generate_gst_model_ensemble.
    2026-05-13  Claude  Added ensemble slice plot block (PLOT_SLICES_ENS):
                ENS_SLICES / ENS_CMAP / ENS_CLIM / ENS_STAT_ROWS config;
                calls fviz.plot_ensemble_slices for exact tet-plane
                intersection figure.  Requires PLOT_DATA or PLOT_MODEL True.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                Added QC slice plot step after model ensemble generation:
                PLOT_SLICES_QC / QC_SLICES / QC_CMAP / QC_CLIM / QC_XLIM /
                QC_YLIM / QC_ZLIM / QC_OCEAN_COLOR / QC_DPI config vars;
                calls fviz.plot_model_slices per member, saves rto_qc*.pdf
                in each member's subdirectory.
    2026-05-31  vrath / Claude Sonnet 4.6   MOD_SLICES updated to use
                "kind" key ("map"/"ns"/"ew") instead of "type".
                depth_km=True, horiz_km=True added to plot_model_slices
                and plot_ensemble_slices QC/ENS calls.
    2026-05-28  Claude Sonnet 4.6 (Anthropic)
                Added RELATIVE_LINKS config variable (default True); passed as
                relative_links to ens.generate_directories.  Relative symlinks
                survive tgz/copy to another machine; set False for legacy
                absolute-path behaviour.
    2026-06-07  Claude Sonnet 4.6 (Anthropic)
                Replaced MOD_MODE/MOD_LOG10/MOD_MESH_LINES/MOD_MESH_LW/
                MOD_MESH_COLOR and QC_SLICES/QC_CMAP/QC_CLIM/QC_XLIM/YLIM/
                ZLIM/QC_OCEAN_COLOR/QC_DPI with full femtic_mod_plot_slice
                config block (MOD_UTM_ORIGIN_*, MOD_DISPLAY_COORDS,
                MOD_SITE_DAT, MOD_SITE_NAMES, MOD_SITE_NUMBER,
                MOD_PLOT_SITES_MAPS/SLICES, MOD_PROJECTION_DIST,
                MOD_SITE_MARKER/SLICES, MOD_MAP_MARKERS, MOD_ORIGIN_METHOD,
                MOD_DPI, MOD_OCEAN_COLOR, MOD_AIR_COLOR/BGCOLOR,
                MOD_ALPHA_FILE/MODE/BLANK_THRESH, MOD_EQUAL_ASPECT,
                MOD_DEPTH_KM, MOD_HORIZ_KM, MOD_NROWS/NCOLS,
                MOD_PANEL_HEIGHT/WIDTH/FIGSIZE).
                PLOT_MODEL and PLOT_SLICES_QC execution blocks replaced by a
                shared _plot_member_slices() helper calling
                fviz.plot_model_slices with UTM-origin resolution, CRS-aware
                slice positions (fem.resolve_slice_positions), and site
                overlay — matching the femtic_mod_plot_slice workflow exactly.
                ENS_* variables now default-assigned from MOD_* counterparts.
    2026-06-10  Claude Sonnet 4.6 (Anthropic)
                Renamed FROM_TO → ENS_LIST; semantics: None = all members,
                list = explicit member indices.  Range semantics ([start, stop])
                removed.  Matching change in ensembles.py (_resolve_fromto).
    2026-06-10  Claude Sonnet 4.6 (Anthropic)
                Fixed bug: VIZ_SAMPLES was drawn from range(N_SAMPLES) instead
                of the active member index set, causing FileNotFoundError when
                ENS_LIST restricts the run to a subset of members.
                ENS_MEMBERS computed via ens._resolve_fromto(ENS_LIST, N_SAMPLES)
                immediately after generate_directories; VIZ_SAMPLES now drawn
                from ENS_MEMBERS.  File lists (dat_ens_files, _qc_files,
                _mod_files, _ens_block_files/_ens_labels) all changed to cover
                ENS_MEMBERS only: _qc_files/_mod_files are now dicts keyed by
                member index (direct lookup replaces positional indexing);
                dat_ens_files is an ordered list over ENS_MEMBERS with a
                companion _ens_pos dict for sample_indices translation.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added RANDOM_SEED (default None): when set to an integer,
                rng = np.random.default_rng(RANDOM_SEED) instead of a fresh
                OS-entropy generator. The model-perturbation path
                (generate_rto_model_ensemble) already accepted and used
                rng; the data-perturbation call (generate_data_ensemble)
                did not forward it at all, so PERTURB_DAT draws were never
                reproducible even when the model draws were — fixed by
                passing rng=rng there too (ensembles.generate_data_ensemble
                gained an rng parameter for this, forwarded to
                femtic.modify_data). VIZ_SAMPLES also derives from the
                same shared rng, as before. Resolved seed is echoed to the
                console at startup.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_TICK_FONTSIZE / MOD_LABEL_FONTSIZE (defaults 7/8,
                matching fviz.plot_model_slices' own defaults) and
                ENS_TICK_FONTSIZE / ENS_LABEL_FONTSIZE (defaults 6/7,
                matching fviz.plot_ensemble_slices' own defaults, and
                independent of the MOD_* pair since the joint member x
                slice grid needs smaller text to stay readable). Wired into
                the PLOT_SLICES_QC/PLOT_MODEL call (_plot_member_slices)
                and the PLOT_SLICES_ENS call respectively. Also removed
                depth_km=True/horiz_km=True from the plot_ensemble_slices
                call — that function does not accept those parameters (no
                km-scaling support), so the call would have raised
                TypeError the first time PLOT_SLICES_ENS was set True;
                dormant until now since it defaults to False.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_IN_SPYDER (default True): when this script
                is running inside Spyder (detected once via
                utl.runtime_env() == "spyder"), every saved figure (QC,
                model, ensemble slice plots) is also displayed inline via
                plt.show() (fviz.plot_model_slices' / plot_ensemble_
                slices' new show= parameter), without changing what gets
                saved to disk. No effect outside Spyder. Set
                MOD_SHOW_IN_SPYDER=False to disable even under Spyder.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Homogenized spatial config parameters to km: MOD_XLIM /
                MOD_YLIM / MOD_ZLIM, ENS_XLIM / ENS_YLIM / ENS_ZLIM, and
                MOD_PROJECTION_DIST are now specified in km instead of
                metres (values and comments updated accordingly, e.g.
                MOD_XLIM = [-25., 25.] instead of [-25000., 25000.]).
                femtic_viz.py itself is unchanged and still expects
                metres (matching mesh.dat); new module-level helpers
                _km_to_m() / _lim_km_to_m() convert these config values
                to metres at each fviz.plot_model_slices /
                plot_ensemble_slices call site. MOD_UTM_ORIGIN_E/N left
                in metres (absolute UTM geodetic convention, not a
                model-local span).
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the MOD_SLICES /
                ENS_SLICES slice-spec dicts, which were missed in the
                earlier passes: numeric x0/y0/z0 values (e.g.
                dict(kind="map", z0=1.0)) are now km instead of metres.
                (value, "latlon")-tuple entries (e.g. x0=(-71.5,
                "latlon")) are unaffected -- those are degrees, resolved
                by fem.resolve_slice_positions(). New helper
                _slices_km_to_m() walks the list of dicts, scaling any
                plain-numeric x0/y0/z0 by 1000 and leaving tuples/other
                keys untouched; applied right before
                fem.resolve_slice_positions(MOD_SLICES, ...) and at the
                plot_ensemble_slices(slices=ENS_SLICES, ...) call.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Fixed a crash when MOD_ORIGIN_METHOD is set but
                MOD_SITE_DAT is unavailable/empty *and* no hard-coded
                MOD_UTM_ORIGIN_LAT/LON was actually provided: the
                script printed a "using hard-coded origin" warning but
                then unconditionally called
                utl.utm_zone_from_latlon(None, None, ...), raising
                TypeError: float() argument must be ... 'NoneType'
                deep inside util.py. Now guarded exactly like the
                equivalent block in femtic_ens_post.py /
                femtic_nss.py: the call only runs if both lat and lon
                resolved to real values; otherwise
                _mod_utm_zone/_mod_utm_northern stay None (any
                ("latlon")-tuple MOD_SLICES/ENS_SLICES entries are
                then skipped downstream by
                fem.resolve_slice_positions, same as in those two
                scripts) and a clear warning is printed naming the fix
                (set MOD_UTM_ORIGIN_LAT/LON or fix MOD_SITE_DAT).
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_rto_prep_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-09-02  Claude Sonnet 5 (Anthropic)
                Fixed PLOT_SLICES_QC / PLOT_SLICES_ENS: both hardcoded the
                literal filename "resistivity_block_iter0.dat" for the
                per-member file to plot, but generate_rto_model_ensemble()
                writes the actual RTO-perturbed model to
                {member_dir}/{MOD_REF_BASE} (i.e. referencemodel.dat, per
                the refmod=MOD_REF_BASE argument). Since
                resistivity_block_iter0.dat is a shared, unperturbed
                symlink (LINK_LIST) identical across every member, QC
                plots and the ensemble slice panel were showing the same
                unperturbed prior N times over -- never the actual
                perturbation. Both now use {MOD_REF_BASE}, matching the
                pattern PLOT_MODEL already used correctly. Confirms (per
                Volker, 2026-09-02) that the reference model file itself
                must never be modified in place: this fix does not touch
                that invariant -- referencemodel.dat is in COPY_LIST (a
                real per-member file, not a symlink to the shared
                template), so generate_rto_model_ensemble's per-member
                perturbation writes only ever land on that member's own
                copy, never on TEMPLATES/referencemodel.dat.
    2026-09-06  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_MODEL_CENTRE (default True): marks the
                model origin on "map" panels whenever MOD_DISPLAY_COORDS
                is "utm"/"latlon" via fviz.plot_model_slices'
                show_model_centre parameter; override style with a
                MOD_MAP_MARKERS entry carrying "is_model_centre": True.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Fixed RESET_ERRORS/ERRORS: the MT relative-error row used
                [0.15,.05,.05,0.15] * 2 (list concatenation), which does
                NOT duplicate each value onto its (Re, Im) pair -- given
                the interleaved Zxx_re,Zxx_im,Zxy_re,Zxy_im,... column
                order, it silently gave the Re and Im column of the same
                complex component different, mismatched relative errors
                (e.g. Zxx: re=0.15, im=0.05). Replaced with
                [v for v in _mt_rel for _ in range(2)], which duplicates
                each value so Re and Im of a pair share one relative
                error; same fix applied to the VTF row (numerically inert
                there since both original VTF values were 0.05, but the
                same trap applies if they ever differ). PT is unaffected
                -- its 4 columns (PTxx,PTxy,PTyx,PTyy) are independent
                real numbers, not Re/Im pairs. Companion fix in
                femtic.modify_data (see femtic_readme.md) now derives the
                MT/VTF reset sigma from each pair's complex magnitude and
                applies it to both columns, and warns if a caller still
                passes mismatched Re/Im values for a pair.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Added DERIVE_PT_FROM_Z (default False), wired through
                ens.generate_data_ensemble's new derive_pt_from_z parameter
                to femtic.modify_data. When True and observe.dat has both
                an MT and a PT block, each member's PT data is overridden
                by the phase tensor of that same member's own
                already-perturbed Z (matched by site name and frequency)
                rather than being perturbed independently of Z; PT's error
                column is unaffected. Picked up automatically by the
                existing UPPERCASE parameter summary (utl.write_param_
                summary) -- no separate wiring needed there.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Fixed RESET_ERRORS=False branch: ERRORS = [] crashed
                femtic.modify_data with IndexError as soon as it read any
                data block (errors[0]/[1]/[2] indexed unconditionally by
                obs_type). ERRORS is now set to ([], [], []) in that
                branch -- the length-3 [MT, VTF, PT] shape modify_data
                actually expects for "no reset". modify_data itself was
                also hardened to fetch each slot defensively rather than
                indexing directly, so a bare [] no longer crashes even if
                passed here again by mistake.
    2026-09-19  Claude Sonnet 5 (Anthropic)
                Made the plot extent consistent with femtic_ens_post.py:
                added MOD_ROI_AUTO / MOD_ROI_PAD_XY / MOD_ROI_ZLIM (same
                names, defaults and semantics). With MOD_ROI_AUTO=True and
                site positions available, MOD_XLIM/MOD_YLIM are derived from
                the site bounding box + MOD_ROI_PAD_XY and MOD_ZLIM from
                MOD_ROI_ZLIM, overriding the literal MOD_XLIM/YLIM/ZLIM;
                applied once, right after the site positions are read, and
                picked up by every plot_model_slices call (QC and model
                plots). ENS_XLIM/YLIM/ZLIM were plain config-time aliases of
                MOD_*, so they would have kept the literal values; they are
                now re-linked to the ROI result unless they were given their
                own separate value. Widened the origin/site-resolution gate
                to also run for PLOT_SLICES_ENS, so the ensemble-slice plot
                sees the same extent even when PLOT_MODEL/PLOT_SLICES_QC are
                off. Falls back to the literal limits if no sites are found.
    2026-10-21  Claude Sonnet 5.5 (Anthropic)
                RTO prior perturbation corrected (ensemble spreads were far
                too small compared with GST). Removed the dead MOD_MU /
                MOD_PDF (defined, never passed on: the draw used an implicit
                alpha = 1) and the randomized-SVD options MOD_N_EIG /
                MOD_N_OVERSAMPLING / MOD_N_POWER_ITER / MOD_SIGMA2_RESIDUAL
                (that sampler kept the roughest instead of the smoothest
                modes, ~0.1-0.5 % of the prior variance). New REQUIRED
                MOD_ALPHA = regularisation weight of the member inversions
                (prior covariance (alpha R^T R)^-1), or MOD_ALPHA_CNV = a
                femtic.cnv whose last-row Alpha is used (the script prints
                a check of ObjFunc = Misfit + Alpha*Roughness); the script
                exits before touching any directory if neither is given.
                MOD_ALGO is now "auto" | "splu" | "cg"; new MOD_LAM_ALPHA,
                MOD_RTOL, MOD_START_FROM_PERTURBED (default False),
                MOD_REMOVE_MEAN (default False; drops the global-offset mode
                whose variance is set by the arbitrary shift lam).
                ens.generate_rto_model_ensemble now prints the RMS std and
                the energy ratio of the prior draws (expect ~1).
                See RTO_AUDIT_2026-10-21.md.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_rto_prep_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-01  Claude Sonnet 5.5 (Anthropic)
                Fixed crash in fem.resolve_slice_positions():
                "resolve_pos_point: 'point' must have 3 elements, got 2".
                The kind="plane" entry in MOD_SLICES now has a 3-element
                point [x, y, z] (km). _slices_km_to_m() also converts
                point, p1, p2 (kind="profile") and z_top, z_bot from km
                to m (CRS-tagged utm/latlon: only z is scaled); before,
                only x0/y0/z0 were converted, so a plane point would have
                been 1000x too small.
                AI-generated; review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                Titles and colour bar position of the slice figures. New
                settings MOD_TITLE / ENS_TITLE ("auto" = as before: the model
                file name / "Ensemble (N members)"; None, False or "" = no
                title; text with {placeholders}; dict per figure),
                MOD_PANEL_TITLES / ENS_PANEL_TITLES, MOD_CBAR_LOCATION /
                ENS_CBAR_LOCATION (None = one colour bar per panel as before;
                "right", "left", "top", "bottom" = joint bar(s)),
                MOD_CBAR_SHRINK / ENS_CBAR_SHRINK, MOD_CBAR_THICKNESS /
                ENS_CBAR_THICKNESS [cm]; passed to fviz.plot_model_slices and
                (new arguments, femtic_viz.py of the same date)
                fviz.plot_ensemble_slices. Defaults give the same figures as
                before. _plot_member_slices() got the arguments kind and
                index for the title placeholders.
                AI-generated; review before production use.
    2026-11-12  Claude Sonnet 5.5 (Anthropic)
                Fault trace in the slice figures. ENS_SLICES (like
                MOD_SLICES) may contain a fault from two surface points:
                dict(kind="profile", p1=..., p2=..., dip=70.0, overlay=True,
                panel=False) -- the line in which the fault plane meets every
                other slice is drawn in all panels (trace on maps, dipping
                line on sections); without panel=False the fault is a panel
                too. The ensemble figure (plot_ensemble_slices) needs
                resolved positions for that: ENS_SLICES are now resolved with
                fem.resolve_slice_positions(), like MOD_SLICES, but ONLY if an
                entry is a "profile" or has `overlay` / `panel=False`;
                otherwise the call is unchanged. Needs femtic.py and
                femtic_viz.py of the same date. Not run here (syntax and a
                synthetic-mesh test of the plot function only).
                AI-generated; review before production use.
    2026-11-16  Claude Sonnet 5.5 (Anthropic)
                Optional independent perturbation of the starting model.
                New MOD_PERTURB_ITER0 (default False) and MOD_ITER0_FILE
                (default "resistivity_block_iter0.dat"), passed to
                ens.generate_rto_model_ensemble(perturb_iter0=..., iter0_file=...).
                With MOD_PERTURB_ITER0 = True every member's iter0 file gets
                its own RTO prior draw x0 ~ N(0, (MOD_ALPHA R^T R)^-1) --
                same procedure, alpha, lam and solver as the draw of
                referencemodel.dat, but statistically INDEPENDENT of it --
                added to the template iter0 model; the shared symlink is
                replaced by a real file (template untouched), the
                unperturbed model is kept as <iter0>_orig.dat.  Exclusive
                with MOD_START_FROM_PERTURBED (which copies the SAME draw);
                checked, with the file name and the template, before any
                directory is touched.  The reference-model draws do not
                depend on the option for a given RANDOM_SEED.  Needs
                ensembles.py of the same date (also: put_files no longer
                fails when it re-links an iter0 file that an earlier run had
                replaced by a real file).  The QC / model plots still show
                {MOD_REF_BASE}, not the perturbed iter0 file.
                Fixed a SyntaxError in the file as uploaded:
                "ENS_LIST = np.arange{50)" -> "np.arange(50)" (members 0-49
                of N_SAMPLES = 128; check that this is what you want).
                AI-generated; review before production use.
    2026-11-16  Claude Sonnet 5.5 (Anthropic)
                Second starting-model option: homogeneous random iter0.
                New MOD_ITER0_HOMOGENEOUS (default False) and MOD_ITER0_RANGE
                = [lo, hi] (log10 Ohm.m), passed to
                ens.generate_rto_model_ensemble(iter0_const_range=...).  With
                MOD_ITER0_HOMOGENEOUS = True the iter0 file of every member is
                filled with ONE constant (all free regions; air / ocean / fixed
                regions kept), drawn independently per member, uniformly in
                log10(rho) in [lo, hi].  Same file handling as
                MOD_PERTURB_ITER0.  Exclusive with MOD_PERTURB_ITER0 and
                MOD_START_FROM_PERTURBED; range, file and template checked
                before any directory is touched.  The constants are drawn
                after the prior draws, so the draws for referencemodel.dat do
                not depend on the option for a given RANDOM_SEED.  Needs the
                ensembles.py of the same date.
                AI-generated; review before production use.
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Fixed NameError (VIZ_N_SAMPLES, then PLOT_STR, DAT_*, MOD_*, ...)
                when plots are switched off.  The switches PLOT_DATA, PLOT_MODEL,
                PLOT_SLICES_QC, PLOT_SLICES_ENS and VIZ_N_SAMPLES (default
                N_SAMPLES) are now defined once, at the top of the plot section,
                before anything reads them (PLOT_SLICES_QC / PLOT_SLICES_ENS had
                been defined only inside the PLOT_DATA/PLOT_MODEL block).  The
                model-plot block runs if PLOT_MODEL or PLOT_SLICES_QC or
                PLOT_SLICES_ENS is set; the ensemble slice figure only if
                PLOT_SLICES_ENS.  The draw of VIZ_SAMPLES stays unconditional, so
                the random-number stream, and with it every perturbed file for a
                given RANDOM_SEED, does not depend on the plot switches.
                Also guarded: PERTURB_DAT = False and PERTURB_MOD = False now
                run through (no data / model ensemble is generated; data_ensemble
                and model_ensemble are None); with PERTURB_MOD = False MOD_REF /
                MOD_REF_BASE point to <TEMPLATES>/referencemodel.dat (they were
                None) so the slice plots can find the model.
                AI-generated; review before production use.
    2026-11-20  Claude Sonnet 5.5 (Anthropic)
                Data plots: phase curves that leave the +-180 deg window are
                interrupted and the two points joined by a dotted line (new
                DAT_PHASE_WRAP_MODE / DAT_PHASE_WRAP_STYLE, passed to
                fviz.plot_data_ensemble; default "direct" / dotted; "off" =
                as before). Needs the femtic_viz.py / data_viz.py of the same
                date. AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N, MOD_SLICES / ENS_SLICES (UTM positions, profiles,
              per-panel limits) and MOD_MAP_MARKERS. The local slice
              converter is replaced by fem.slices_km_to_m(). Needs femtic.py
              of the same date. Tested on synthetic files only.
              AI-generated; review before production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Geographic CRS tags: "latlon" = [lat, lon], new "lonlat" =
              [lon, lat]. BREAKING: [lon, lat] pairs or triples tagged
              "latlon" in MOD_SLICES / ENS_SLICES need "lonlat". Comments
              only here; needs femtic.py, femtic_viz.py, util.py of the same
              date. AI-generated; review before production use.

2026-12-02  Claude Sonnet 5.5 (Anthropic)
              Added PLOT_ONLY (default False), as in femtic_gst_prep.py
              (2026-08-24). With PLOT_ONLY = True PERTURB_MOD and PERTURB_DAT
              are forced off (with a note), generate_directories() is
              skipped (it would re-copy COPY_LIST, i.e. referencemodel.dat
              and observe.dat, from TEMPLATES over the perturbed member
              files), and PLOT_DATA / PLOT_MODEL / PLOT_SLICES_QC /
              PLOT_SLICES_ENS re-plot the member files already on disk. The
              checks of the PERTURB_MOD block (MOD_ALPHA, R_FILE, iter0
              options) are not run then. Missing member files are warned
              about and skipped: also in PLOT_DATA (observe.dat; was an
              error inside fviz.plot_data_ensemble) and PLOT_SLICES_ENS
              (the joint figure is made from the members found; was an error
              in fviz.plot_ensemble_slices). PLOT_ONLY = False: nothing
              changes when all member files exist. The VIZ_SAMPLES draw is
              the first use of rng, so with the RANDOM_SEED of the
              generating run (and the same N_SAMPLES, ENS_LIST,
              VIZ_N_SAMPLES) a plot-only run plots the same members.
              AI-generated; review before production use.

2026-12-03  Claude Sonnet 5.5 (Anthropic)
              New PLOT_SLICES_COMPARE (default False): per selected member
              one figure with the reference model (TEMPLATES/
              referencemodel.dat), the perturbed prior (the member's
              referencemodel.dat) and the initial model (the member's
              MOD_ITER0_FILE: the perturbed initial model with
              MOD_PERTURB_ITER0 / MOD_START_FROM_PERTURBED /
              MOD_ITER0_HOMOGENEOUS; the shared template otherwise) side by
              side, one column per model, one row per slice
              (COMPARE_SLICES), saved as rto_compare<PLOT_STR>.pdf in the
              member's subdirectory. Settings COMPARE_*; limits, colour map,
              ocean colour, fonts and colour-bar thickness are those of
              ENS_*. Works with PLOT_ONLY (labels from the files: a symlink
              = shared template, a copy of the perturbed prior, else
              perturbed). Uses fviz.plot_ensemble_slices(transpose=True):
              needs femtic_viz.py of the same date. Default False: nothing
              changes. Tested on a mock mesh only.
              AI-generated; review before production use.

2026-12-03 (b)  Claude Sonnet 5.5 (Anthropic)
              Data plots: new DAT_LAYOUT (default "site"), VIZ_SITE_NAMES and
              VIZ_SITE_SEED. Layout "site": per selected member one figure with
              one ROW per MT site (VIZ_N_SITES rows, or the VIZ_SITE_NAMES) and
              one column per panel (DAT_WHAT); each axes shows one site, its
              original data with errors (solid) and its perturbed data with
              errors (dashed), same colour per component. Before, VIZ_N_SITES
              indices were drawn from the flat list of the MT, VTF and PT
              entries of observe.dat, so a figure could show fewer than
              VIZ_N_SITES MT sites (or none), all sites sat in one axes and
              every member figure had other sites. Now the sites are chosen
              ONCE per run (fviz.select_data_sites; seed VIZ_SITE_SEED, else
              RANDOM_SEED) among the sites with MT data and are the same in all
              member figures; a perturbed site is found by its station name.
              DAT_ERROR_STYLE_* "bar" / "both" draw error bars in this layout
              (before: fell back to "shade" with a warning). DAT_LAYOUT =
              "sample" gives the earlier figure. Needs the femtic_viz.py of the
              same date. Tested on synthetic observe.dat files only.
              AI-generated; review before production use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Repair: patches had been applied twice. Removed the second copy of
              the two 2026-12-03 changelog entries, of the COMPARE_* settings
              block, of the site selection before the data plots and of the whole
              PLOT_SLICES_COMPARE plot section (with PLOT_SLICES_COMPARE = True
              every compare figure was computed and written twice). Figures are
              unchanged. AI-generated; review before production use.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
              PLOT_SLICES_COMPARE = True now replaces the single-model slice
              figures (PLOT_MODEL / PLOT_SLICES_QC are switched off). The
              compare figure is drawn like them (km axes, equal aspect, sites;
              MOD_* settings instead of ENS_*; COMPARE_DPI = MOD_DPI), with
              fviz.compare_panel_slices + plot_model_slices. COMPARE_SLICES:
              maps at 1, 3, 5 km and the W-E section through IDDP1; new
              COMPARE_MARKERS (IDDP1). Fixed: a lat/lon position in
              COMPARE_SLICES raised TypeError (positions were resolved only
              for faults / overlays). Data plots: legend names original and
              perturbed data (femtic_viz.py of the same date). Tested on a
              synthetic mesh only. AI-generated; review before production use.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
              Memory: gc.collect() after each slice figure; closed figures
              piled up over the members. AI-generated; review before
              production use.

2026-12-15  Claude Sonnet 5.5 (Anthropic)
              RESET_ERRORS: new ERR_FLOOR, ERR_CEIL and ERR_LIMIT_REF, a lower
              and an upper limit of the errors (MT: fraction of sqrt(|Zxy*Zyx|)
              or ohm; VTF, PT: absolute), applied after the reset and before the
              perturbation; passed to ens.generate_data_ensemble. Default: no
              limits, results unchanged. A note is printed when RESET_ERRORS =
              True but PERTURB_DAT = False (the reset only runs together with the
              perturbation). Needs femtic.py and ensembles.py of the same date.
              Tested on synthetic observe.dat files only. AI-generated; review
              before production use.
```
