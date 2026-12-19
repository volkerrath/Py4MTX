# femtic_ens_post -- changelog

Change history of `femtic_ens_post.py` and its readme `femtic_ens_post_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_ens_post_readme.md`)

### Bug fix vs. femtic_rto_post.py

The original script computed mean, variance, and median with `axis=1`,
which reduced over the **free-parameter** axis rather than the **member**
axis.  The ensemble matrix has shape `(N_members, N_free)`, so the
correct reduction axis is `axis=0`.  All aggregate statistics are now
correct.

### Changelog

| Date | Author | Change |
|---|---|---|
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | **Split into a calculation script and plot scripts.** `femtic_ens_post.py` now only scans, computes and writes the results `.npz`, the nRMS CSV and the parameter summary with the scan report (in `ENSEMBLE_DIR`, no longer next to the script); all plotting (`MOD_QC`, `MOD_STATS*`, `MOD_SLICES`, `MOD_BH*`, `MOD_REF_*`, the other `MOD_*` plot settings, `SENS_ROI_NORMALIZE`, the nRMS histogram) and `PLOT_ONLY` / `PLOT_ONLY_NPZ` / `PLOT_ONLY_TEMPLATE` were removed; the plot scripts `femtic_ens_plot_slices.py` and `femtic_ens_plot_bh.py`, and the nRMS histogram (method `"nrms"` of `femtic_data_misfit.py`), read the `.npz`. Reusable code moved to `femtic.py` (section 6c: `read_ensemble_results`, `resolve_results_template`, `write_nrms_table`, alpha helpers, `ReferenceModel`, `BoreholeMesh`, `build_scan_report`, ...) and `femtic_viz.py` (`plot_nrms_histogram`, `plot_boreholes`, `draw_borehole_figures`, ...). New keys in the `.npz`: `<P>_nrms_table`, `<P>_nrms_max`. **New option: random subsample** (`ENS_SUBSAMPLE_N`, `ENS_SUBSAMPLE_SEED`, `ENS_SUBSAMPLE_SUFFIX`): N members drawn at random without replacement from the accepted members; everything is computed from the draw; new keys `<P>_subsample_idx`, `<P>_subsample_n_accepted`, `<P>_subsample_seed`; output names get the suffix. The duplicate scan-report helpers in `femtic_ens_repair.py` were replaced by the shared `femtic.build_scan_report` / `femtic.append_scan_report`. |
| 2025-04-30 | vrath | Created as `femtic_rto_post.py`. |
| 2026-03-03 | Claude (Anthropic) | Renamed user-set parameters to UPPERCASE; generated README. |
| 2026-05-27 | vrath / Claude Sonnet 4.6 (Anthropic) | Added `femtic_viz` import; `PLOT_QC` block with minimal `plot_model_slices` call. |
| 2026-06-11 | vrath / Claude Sonnet 4.6 (Anthropic) | Renamed → `femtic_ens_post.py`; fixed `axis` bug in mean/var/median/MAD; replaced thin `PLOT_QC` block with full CRS-aware `_plot_slice()` helper; added `PLOT_STATS` block (writes block files + figures for avg/var/med/MAD); added `ENSEMBLE_PREFIX` config var for generic naming. |
| 2026-07-07 | vrath / Claude Sonnet 5 (Anthropic) | Renamed the entire plotting config surface to match `femtic_gst_prep.py` / `femtic_rto_prep.py` exactly (`MOD_*` prefix throughout: mesh, ocean/air, UTM origin, display coords, site overlay, slice specs, colormap/limits, figure layout). Added `MOD_OCEAN`/`MOD_AIR_RHO`, `MOD_SITE_NUMBER` (observe.dat fallback), `MOD_AIR_COLOR`, `MOD_ALPHA_FILE/MODE/BLANK_THRESH`, `MOD_PANEL_WIDTH`, `MOD_FIGSIZE`. Removed a latent duplicate `MOD_XLIM/YLIM/ZLIM` assignment that silently discarded the first (non-`None`) values. A config block can now be copied between `femtic_ens_post.py` and the ensemble-generation scripts with no renaming. |
| 2026-07-09 | vrath / Claude Sonnet 5 (Anthropic) | Merged `MOD_QC_DPI` / `MOD_STATS_DPI` into a single `MOD_DPI` knob, matching `femtic_gst_prep.py` and `femtic_nss.py` (one figure-DPI setting per script, not one per plot type). `_plot_slice()` no longer takes a `dpi` argument; it reads `MOD_DPI` directly. |
| 2026-07-17 | Claude Sonnet 5 (Anthropic) | `scipy.sparse`: migrated from legacy matrix to array-equivalent API — `scs.csr_matrix(tmp)` → `scs.csr_array(tmp)` when building the sparsified empirical covariance (`ens_covs`). No functional change; `ens_covs` is only used for its `.nnz` count. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `COMPUTE_COV` (skip covariance entirely) and `COV_METHOD="low_rank"` (exact thin-SVD factorisation of the centred ensemble, avoiding the dense `N_free × N_free` matrix — see Covariance section). `MOD_STATS` now also writes a block file and slice figure for each `PERCENTILES` level (`p2_3`, `p50`, `p97_7`, …), included by default in `MOD_STATS_WHAT`. Added `<P>_prc_levels` to the `.npz` output. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_STATS_CLIM` for per-statistic colour scaling (`VAR`/`MAD`/`QDIFF` default to a fixed `[-2, 2]` range instead of silently reusing `MOD_CLIM`, which made them blank; set a key to `None` for auto per-panel scaling instead). Added `QDIFF_PAIRS` (default `[(15.9, 84.1)]`): percentile-difference spread statistics, saved to the `.npz` and plottable via `MOD_STATS`. Added `MOD_ROI_AUTO`/`MOD_ROI_PAD_XY`/`MOD_ROI_ZLIM`: automatic `MOD_XLIM`/`MOD_YLIM`/`MOD_ZLIM` from the site bounding box, which also activates `femtic_viz.py`'s existing aspect-ratio panel-width logic so map/ns/ew panels size themselves differently. Changed `MOD_NROWS`/`MOD_NCOLS` defaults to `2`/`2`. Also fixed a sign bug in `femtic_viz.py`'s `plot_model_slices` (ns/ew curtain panels rendered blank/upside down whenever `MOD_ZLIM` was set) — the bug was dormant under the old `MOD_ZLIM=None` default and is fixed as part of enabling `MOD_ROI_AUTO`. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_TICK_FONTSIZE` / `MOD_LABEL_FONTSIZE`, passed through to every `_plot_slice()` call (`MOD_QC` and `MOD_STATS`). Axis tick labels, axis labels, panel titles, and colourbar text were previously fixed at `plot_model_slices`' internal defaults with no way to override them from this script. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_IN_SPYDER` (default `True`): when running inside Spyder, every saved figure is also displayed inline via `plt.show()` (`fviz.plot_model_slices`' new `show=` parameter), without changing what gets saved to disk. No effect outside Spyder. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `(2.3, 97.7)` to the default `QDIFF_PAIRS` (alongside `(15.9, 84.1)`), giving both 1-sigma- and 2-sigma-equivalent spread statistics. Added `<P>_err = sqrt(var)`: `MOD_STATS_WHAT`'s default now plots `"err"` instead of `"var"`, since `var` (in (log10 Ω·m)²) was never on the same scale as `MAD`/`QDIFF` (log10 Ω·m); `var` remains available on request. Added `BOOTSTRAP_VAR`/`BOOTSTRAP_N`/`BOOTSTRAP_SEED` and the new `_bootstrap_variance()` helper: an alternative bootstrap estimate of the ensemble variance (resample members with replacement, average the plug-in variance of each replicate), reporting `var_boot`, `err_boot` (added to `MOD_STATS_WHAT` automatically when enabled), and `var_boot_se` (the bootstrap estimate's own standard error, an estimator-noise diagnostic). See the new "Bootstrap variance estimation" section. |
| 2026-08-10 | Claude Sonnet 5 (Anthropic) | `femtic_viz.py` fix: `"N-S"` curtain panels (`MOD_SLICES` entries with `kind="ns"`) were plotting mirrored left-right relative to true geography — verified against two real ensemble QC figures where a resistive body sitting north-central in the `"map"` panels appeared on the `"S"` side of the `"N-S"` panel. Root cause and fix are entirely inside `fviz.plot_model_slices`' internal `_axis_slice_params()` helper (see `femtic_viz_readme.md` for details); no changes needed in this script beyond picking up the updated `femtic_viz.py`. `"ew"` and `"map"` panels were unaffected. Also added `MOD_TICK_DECIMALS` (default `None` = unchanged formatting): controls the number of decimal digits shown on depth / easting-northing / lat-lon axis tick labels, passed through to `fviz.plot_model_slices`' new `tick_decimals` parameter in `_plot_slice()`. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Step (1)'s scan loop now checks `os.path.isdir(d)` before looking for `femtic.cnv`/the model file inside it. `dir_list` comes from a glob-style match (`utl.get_filelist(searchstr=[ENSEMBLE_NAME+"*"])`) against `ENSEMBLE_DIR`, which can in principle return non-directory matches (e.g. a stray file sharing the `ENSEMBLE_NAME` prefix); previously such an entry fell through to the `femtic.cnv` check and got printed as a skipped ensemble member as if it were a failed inversion run. Non-directory matches are now skipped immediately with their own log message. No change for genuine run directories. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | A convergence diagnostic (nRMS bar chart / binned histogram over all scanned directories) and a REPAIR procedure (rebuild non-converged directories with a starting model averaged from 2 random converged members, for a restart) were prototyped in this script across several iterations today, then moved out into a new standalone script, `femtic_ens_repair.py` (see `femtic_ens_repair_readme.md`), once the design settled — keeping this script focused on its original scope (summary statistics, covariance, QC/statistics slice plots). No `MOD_CONV*`/`MOD_REPAIR*` config or related step remains here. `fviz.plot_convergence_bar()` / `fviz.plot_convergence_histogram()` (added to `femtic_viz.py` during the same work; see `femtic_viz_readme.md`) are unaffected and now used by `femtic_ens_repair.py` instead. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_ens_post_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-08-21 | Claude Sonnet 5 (Anthropic) | Added `COMPUTE_VAR_REDUX` (default `True`): the scan loop now also reads each accepted member's iter0 (prior) model into `ens_matrix_prior`, from which `<P>_var_prior` (variance of the prior ensemble) and `<P>_var_redux = 1 - var/var_prior` (fractional variance reduction from the inversion) are computed and saved to the `.npz`. Computed only if every accepted member's `resistivity_block_iter0.dat` is found; otherwise skipped with a warning, with no effect on the rest of the run. `"var_redux"` is added to `MOD_STATS_WHAT` automatically (same pattern as `err_boot` for `BOOTSTRAP_VAR`), with `MOD_STATS_CLIM` defaults `var_prior: [-.0, .5]` (matching `var`) and `var_redux: [0.0, 1.0]` (bounded fraction; override to `None` for auto-scaling). |
| 2026-08-21 | Claude Sonnet 5 (Anthropic) | Added `MOD_STATS_BLANK_BY_REDUX` (default `False`) + `REDUX_EPS` (default `0.1`): when enabled, free parameters with `var_redux < REDUX_EPS` are blanked (`MOD_STATS_BLANK_MODE`, default `"blank"`) in every `MOD_STATS` plot except `var_redux`'s own, using the same alpha/blanking mechanism as `MOD_ALPHA_FILE`/`MOD_ALPHA_MODE`/`MOD_ALPHA_BLANK_THRESH` but sourced from the in-memory `var_redux` array. `_plot_slice()` now accepts optional per-call `alpha_file`/`alpha_mode`/`alpha_blank_thresh` overrides (`None` = fall back to the existing module-level `MOD_ALPHA_*` settings), so `MOD_QC` and any run with the new option left off are unaffected. |
| 2026-08-24 | Claude Sonnet 5 (Anthropic) | Step (1)'s best-iteration selection fixed: (a) `dir_list` is now filtered to `os.path.isdir()` entries immediately after `utl.get_filelist()`, since that function matches on filename only (`fnmatch` over `os.listdir`) and can return non-directory hits — folding the earlier 2026-08-12 inline `os.path.isdir(d)` check into an upfront filter rather than a per-iteration skip. (b) The "best" iteration for each ensemble member is now the one with the **smallest nRMS across the entire `femtic.cnv` convergence history**, not simply the last row — FEMTIC does not guarantee monotonic nRMS reduction, so the last iteration was not necessarily the best. `iter0` (prior/starting model) is excluded from eligibility; a `WARNING` is printed if `iter0`'s nRMS is `<=` the best eligible `iter>0` nRMS, since that indicates the inversion did not improve on the starting model. Ties (identical minimum nRMS at two-plus iterations) resolve to the first (lowest-iteration) occurrence. Runs with no eligible `iter>0` row are skipped with a message rather than raising. |
| 2026-09-02 | Claude Sonnet 5 (Anthropic) | Fixed the best-iteration column lookup: replaced the `"4.3"`/`"5."` version-string switch on `nrms_col` (`6` vs `8`) with `fem.read_cnv()`, which reads column positions from `femtic.cnv`'s own header row. The `Beta`/`Distortion` columns only appear when distortion parameters are being inverted, shifting `RMS`'s column independently of FEMTIC version -- a 4.3 run *with* distortion has `RMS` at the same column as a typical 5.x run, not at plain 4.3's position, so the version-only switch silently read the wrong column (`Roughness` instead of `RMS`) for that combination. The now-unused `FEMTIC` config variable was removed. Iteration/nRMS selection logic (iter0 exclusion, tie-breaking, the iter0-nRMS warning) is unchanged. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_MODEL_CENTRE` (default `True`): marks the model origin on `"map"` panels whenever `MOD_DISPLAY_COORDS` is `"utm"`/`"latlon"`, via `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override style with a `MOD_MAP_MARKERS` entry carrying `"is_model_centre": True`. |
| 2026-09-08 | Claude Sonnet 5 (Anthropic) | Added a "Sensitivity statistics" section (new config block, between `REDUX_EPS` and Covariance) mitigating the ambiguity that low ensemble spread (`VAR`/`ERR`/`MAD`) can mean either genuine data control or a regularisation-collapsed null-space cell. Two independent diagnostics, each separately switchable: (1) `COMPUTE_SENS` — per-member linearised cumulative sensitivity (Christiansen & Auken, 2012, doi:10.1190/geo2011-0393.1), read from each accepted member's Jacobian via the new `fem.read_h5_sensitivity()` (`SENS_H5_PATTERN="model_iter{numit}.h5"`, schema-provisional — see `femtic_readme.md`), aggregated across the ensemble (`sens_mean`/`_median`/`_min`/`_max`/`_std`/`_cv`); large `sens_cv` flags cells where the linearised sensitivity is itself model-dependent (nonlinear regime), where (2) should be trusted instead. (2) `COMPUTE_SIMRC` — ensemble-native "SimRC" sensitivity (Bobe, Keller & Van De Vijver, 2021, doi:10.1111/1365-2478.13068): per-member forward ("cal") responses collected via the new `fem.collect_forward_response()` (`SIMRC_RESULT_FILES`, `SIMRC_SITE_FILE`) into a data ensemble, then cumulative `\|regression coefficient\|`/`\|correlation\|` against the model ensemble computed in `SIMRC_CHUNK`-sized data-column chunks (no Jacobian needed). Model rows are matched to exactly the members that also produced a forward-response row (`simrc_keep_idx`), since `COMPUTE_SENS`/`COMPUTE_VAR_REDUX` can drop different members than `COMPUTE_SIMRC` does. Both diagnostics degrade gracefully (printed warning, `.npz` keys and `MOD_STATS_WHAT` entries omitted) when required per-member files are missing, following the existing `COMPUTE_VAR_REDUX` pattern. Added `COMPUTE_NULL_SPACE_FLAG` (default `True`): flags cells with `ERR` below its own `FLAG_SPREAD_PERCENTILE` **and** low sensitivity by every available measure (`AND`, not `OR` — conservative) as `<P>_flag_null_space`, plottable via `MOD_STATS` the same way `var_redux` is. New `.npz` keys: `<P>_sens_mean/_median/_min/_max/_std/_cv/_low_mask`, `<P>_simrc_coef/_corr/_low_mask`, `<P>_flag_null_space`. New auto-added `MOD_STATS_WHAT` entries: `"sens_mean"`, `"sens_cv"`, `"simrc_corr"`, `"flag_null_space"`. |
| 2026-09-17 | Claude Sonnet 5 (Anthropic) | Generalised the `MOD_STATS` blanking/fading scheme: replaced the single hardcoded `MOD_STATS_BLANK_BY_REDUX` boolean with `MOD_STATS_BLANK_SOURCES`, a list of `(source_name, direction, thresh)` triples so `sens_mean`, `sens_cv`, `simrc_corr`, and `flag_null_space` can each be used as a blanking source (singly or combined via the new `MOD_STATS_BLANK_COMBINE`, `"and"`/`"or"`, default `"and"`, with a printed warning whenever more than one source is listed). `direction` is `"below"` (var_redux/sens_mean/simrc_corr: low means poorly resolved), `"above"` (sens_cv: high means the linearised sensitivity itself is untrustworthy there — a different question from resolution, per Bobe, Keller & Van De Vijver, 2021, doi:10.1111/1365-2478.13068, on differential-vs-regression sensitivity divergence under nonlinearity), or `"flag"` (flag_null_space is already boolean). Default is an empty list (blanking off), matching the previous default. Internally each source becomes a plain boolean mask in Python before being combined and written as one 0/1 alpha-block file, so `femtic_viz.py`'s existing alpha mechanism is untouched. Added `SENS_CV_HIGH_THRESH` (default `1.0`) and `NULL_SPACE_COMBINE` (`"and"`/`"or"`, default `"and"`, matching prior hardcoded behaviour), generalising `flag_null_space`'s own `sens_low_mask`/`simrc_low_mask` combination the same way. |
| 2026-09-16 | Claude Sonnet 5 (Anthropic) | Adapted `COMPUTE_SENS` to FEMTIC's settled (2026-09-13) HDF5 schema: `model_iterX.h5`/`data_iterX.h5` were merged into one `results_iterX.h5` per iteration (sibling `/model`, `/data`, `/distortion` groups), with the per-block cumulative sensitivity now precomputed by FEMTIC itself at `/model/sensitivity/{raw,volume_normalised}` — no Jacobian assembly needed. `SENS_H5_PATTERN` changed from `"model_iter{numit}.h5"` to `"results_iter{numit}.h5"` (older, pre-2026-09-13 ensembles are no longer supported by this script). Replaced the hardcoded `SENS_CUMSENS_KEY` with `SENS_KIND` (`"raw"` \| `"volume_normalised"`), matching `fem.read_h5_sensitivity()`'s updated `cumsens_key` default and automatic `model/sensitivity` group fallback (`femtic.py`, same date). No fallback to `jacobian.h5` if a member's `results_iter{numit}.h5` lacks sensitivity for that iteration (by design — `jacobian.h5` is a separate, fixed-name file that may hold a different iteration entirely): that member is skipped for sensitivity with a printed warning, same as before. Updated stale `model_iterX.h5` wording throughout this README and the script's comments/warnings to match. |
| 2026-09-19 | Claude Sonnet 5 (Anthropic) | Plot-extent consistency with `femtic_rto_prep.py` / `femtic_gst_prep.py`: no functional change to this script. Its `MOD_ROI_AUTO`/`MOD_ROI_PAD_XY`/`MOD_ROI_ZLIM` block is the reference; the two prep scripts now carry the same variables with the same defaults and semantics. Corrected stale unit/default statements for `MOD_XLIM`/`YLIM`/`ZLIM`, `MOD_ROI_PAD_XY` and `MOD_ROI_ZLIM` in this README (values are km, not metres; defaults `2.0` and `[-1.0, 7.0]`). |
| 2026-09-22 | Claude Sonnet 5 (Anthropic) | Added a simple, max-normalised "small spread" blanking option alongside the existing sensitivity one: `SPREAD_LOW_THRESH_FRAC` (default `0.05`, mirroring `SENS_LOW_THRESH_FRAC`) and `spread_low_mask` (`ens_err < SPREAD_LOW_THRESH_FRAC * max(ens_err)`, always computed, saved as `<P>_spread_low_mask`). Registered as `source_name="err"` in `MOD_STATS_BLANK_SOURCES` (keyed to match the `"err"` entry in the internal stat map, so it's correctly excluded from its own plot like the other sources). Does not change `flag_null_space`, which still uses the percentile-based `FLAG_SPREAD_PERCENTILE`. |
| 2026-09-23 | Claude Sonnet 5 (Anthropic) | Fixed `MOD_STATS_BLANK_SOURCES` not blanking anything regardless of threshold: `"sens_mean"` and `"err"` are now compared on a consistently max-normalised scale wherever the blank mask is built, so a plain fraction (`SENS_LOW_THRESH_FRAC`/`SPREAD_LOW_THRESH_FRAC`, e.g. `0.05` = "5% of max") is always a valid threshold regardless of `SENS_KIND`, physical units, or ensemble size — previously an absolute number like `0.01` was compared against `sens_mean`'s raw (`SENS_KIND`- and run-dependent) scale, which for `"volume_normalised"` sensitivity in particular could sit nowhere near typical `sens_mean` values, silently blanking nothing no matter what threshold was tried. Added `SENS_RENORMALISE` (default `True`): since FEMTIC normalises each member's own per-block sensitivity to that member's own max=1 before writing it, `sens_mean`/`_median`/`_min`/`_max`/`_std` are now renormalised to `sens_mean`'s own max=1 immediately after ensemble aggregation, matching FEMTIC's convention and making `MOD_STATS_CLIM["sens_mean"]` default to the fixed `[0, 1]` range (previously auto-scaled). `MOD_STATS_BLANK_SOURCES`'s default list now references `SENS_LOW_THRESH_FRAC`/`SPREAD_LOW_THRESH_FRAC` directly instead of a guessed absolute number. Blanking now applies to every `MOD_STATS` panel, including a listed source's own plot (previously excluded); `MOD_QC` is still unaffected. Added two new plottable diagnostic panels, analogous to `flag_null_space`: `"spread_low_mask"` (always available) and `"sens_low_mask"` (when `COMPUTE_SENS` succeeds) — boolean 0/1 maps of exactly which cells each criterion would blank, auto-added to `MOD_STATS_WHAT`, useful for tuning thresholds visually before combining them via `MOD_STATS_BLANK_SOURCES`. *(Superseded same-day by the entry above once the max=1 assumption behind `SENS_RENORMALISE` was checked against real data and found false.)* |
| 2026-09-23b | Claude Sonnet 5 (Anthropic) | Per user confirmation against an actual `results_iter10.h5`: per-member sensitivity is **not** normalised to that member's own max, as previously assumed. Replaced the single `SENS_RENORMALISE` switch with two side-by-side aggregation pipelines, always both computed when `COMPUTE_SENS` succeeds (suffixes `_na`/`_an` throughout config, `.npz` keys, and `MOD_STATS_WHAT`/`MOD_STATS_BLANK_SOURCES` entries): **`_na`** (normalise, then average) divides each member's raw vector by its own max right after reading, then aggregates across the (now per-member-normalised) ensemble; **`_an`** (average, then normalise) aggregates the raw ensemble first, then divides the resulting aggregate by its own max. `flag_null_space`'s low-sensitivity combination now considers `sens_low_mask_na`, `sens_low_mask_an`, and `simrc_low_mask` (was: a single `sens_low_mask` + `simrc_low_mask`). The old singular `sens_mean`/`_median`/`_min`/`_max`/`_std`/`_cv`/`_low_mask` names and `SENS_RENORMALISE` are gone; every consumer (blanking, plotting, `.npz` output) now works from the two suffixed sets. |
| 2026-09-23c | Claude Sonnet 5 (Anthropic) | Changed `MOD_STATS_BLANK_SOURCES`' default from three separately-ANDed sources (`sens_mean_na`/`_an`, `err`) to `flag_null_space` alone. Rationale: low spread and low sensitivity only need blanking when they **coincide** (regularisation parked a cell near the prior and the ensemble never got pushed away) — low spread with high sensitivity is a genuine result, and low sensitivity with high spread is already visible as spread in `VAR`/`ERR`/`MAD`, so neither alone should hide a cell. `flag_null_space` already encodes exactly that `AND`, and does so using `FLAG_SPREAD_PERCENTILE` (a percentile of the spread distribution) rather than an absolute fraction-of-max threshold, so it can't silently collapse to zero blanked cells the way a miscalibrated `SPREAD_LOW_THRESH_FRAC` ANDed directly against the sensitivity sources just did in practice. The three individual sources remain available, commented out, for per-criterion diagnostic tuning. |
| 2026-09-24 | Claude Sonnet 5 (Anthropic) | Added a third sensitivity panel, `"sens_mean_raw"`: the plain ensemble mean of `sens_matrix` with no normalisation at all, in `SENS_KIND`'s native physical units (`"raw"` = `sum\|J\|`, or `"volume_normalised"` = `sum\|J\|`/block volume) — alongside the existing dimensionless, max-normalised `sens_mean_na`/`_an`. Plotted on the same `MOD_STATS` slice geometry (same template, mesh, ROI, `MOD_XLIM`/`YLIM`/`ZLIM`) as every other panel, including the model itself. Auto-scaled `MOD_STATS_CLIM` by default (its scale is run- and `SENS_KIND`-dependent). New `.npz` key: `<P>_sens_mean_raw`. Not wired into `MOD_STATS_BLANK_SOURCES` (its un-normalised scale makes a fixed threshold meaningless, same reasoning as `sens_mean_na`/`_an` before normalisation). |
| 2026-09-25 | Claude Opus 5.5 (Anthropic) | Simplification + blanking fix. **Root cause of "no blanked areas":** `fem.insert_model()` writes `10**v`, but `plot_model_slices` reads alpha files as *raw* values; the 0/1 mask therefore arrived as 1/10 and never fell below the 0.5 threshold. The alpha block is now written so its raw values equal alpha (`_write_alpha_block`) and plotted with the new `alpha_mode="direct"`. Replaced `MOD_ALPHA_FILE`/`_BLANK_THRESH`, `MOD_STATS_BLANK_SOURCES`/`_COMBINE`/`_MODE` with a single `MOD_ALPHA_SOURCE` expression (`"<name> <op> <value>"`) plus `MOD_ALPHA_MODE` (`blank`/`fade`), `MOD_ALPHA_FADE_WIDTH`, `MOD_ALPHA_QC`, all in the shared slice block. Sensitivity aggregates and SimRC sums are now log10 (memory, `.npz`, plots). Removed `COMPUTE_VAR_REDUX`/`REDUX_EPS`/`var_prior`/`var_redux` and the iter0 reads; removed `SENS_LOW_THRESH_FRAC`, `SENS_CV_HIGH_THRESH`, `SIMRC_LOW_THRESH_FRAC`, `SPREAD_LOW_THRESH_FRAC`, `COMPUTE_NULL_SPACE_FLAG`, `FLAG_SPREAD_PERCENTILE`, `NULL_SPACE_COMBINE` and the `*_low_mask`/`flag_null_space` arrays and panels. `MOD_STATS_CLIM` replaced by `MOD_STATS_STYLE` (per-panel `cmap`/`clim`/`label`) in the shared slice block. Fixed `clim=None` silently falling back to `MOD_CLIM` (auto-scaling never happened). MOD_STATS block files use sentinel air (1e30)/ocean (1e-30) resistivities so statistic values cannot be mistaken for air/ocean. Requires the 2026-09-25 `femtic_viz.py`. |
| 2026-09-25b | Claude Opus 5.5 (Anthropic) | Diagnostics: per-member `COMPUTE_SENS`/`COMPUTE_SIMRC` skip reasons (exception type and message, size or composition mismatch) are collected and summarised once after the scan loop (first 5 listed). The `MOD_ALPHA_SOURCE` "not available" message now says why: flag off, or no usable member plus the first failure reason. |
| 2026-09-25c | Claude Opus 5.5 (Anthropic) | **Fix:** sensitivity vectors from `results_iterX.h5` have one entry per resistivity block *including fixed ones* (e.g. 54588 vs 54587 free parameters), so every member was skipped and no `sens_*` statistics existed -- which also means the old `flag_null_space` blanking can never have worked on such runs. New `_sens_to_free()` maps the vector onto the free parameters using the first member's region table (`len == n_free` as is; `== nreg` -> `sens[free_idx]`; `== nreg-1` -> `sens[free_idx-1]`) and prints the chosen mapping once. Block order is verified once against `/model/blocks["blockID"]` (identity confirmed in the log; a permutation is undone; unreadable -> warning, identity assumed). |
| 2026-09-25d | Claude Opus 5.5 (Anthropic) | `COMPUTE_SIMRC` now reads the calculated responses and errors from `/data/data` of the same `results_iter<numit>.h5` (`fem.read_results_data`) instead of per-member `result_MT.txt`/`result_VTF.txt`, which current FEMTIC runs no longer write ("no per-member forward-response files found"). Removed `SIMRC_RESULT_FILES`, `SIMRC_SITE_FILE`, `SIMRC_DATA_KIND`; new `SIMRC_ERR_WEIGHT` (default `True`). Imaginary parts of real-valued datatypes (APP_RES_AND_PHS, PT, NMT2_APP_RES_AND_PHS) and columns with error <= 0 are dropped; data composition (datatype, site, frequency, component) is checked against the first member. |
| 2026-09-25e | Claude Opus 5.5 (Anthropic) | New `MOD_TITLE_FONTSIZE` (default `None` = `MOD_LABEL_FONTSIZE + 6`) for the file name shown as figure title, passed as `figure_title_fontsize` to `plot_model_slices`. |
| 2026-09-26 | Claude Sonnet 5 (Anthropic) | Model-centre marker: picked up `femtic_viz.py`'s 2026-09-26 default-style change (thin black `"+"` → yellow star with a black edge, higher `zorder`) — no functional change here, `MOD_SHOW_MODEL_CENTRE`/`MOD_MAP_MARKERS` wiring is unchanged. |
| 2026-09-26b | Claude Sonnet 5 (Anthropic) | Added a region-of-interest diagnostic for the log10 sensitivity panels: every `sens_*`/`simrc_*` entry in `MOD_STATS_WHAT` that gets plotted now prints its original (whole-mesh-normalised, as stored) min/max restricted to the free parameters inside the ROI (`MOD_XLIM`/`MOD_YLIM`/`MOD_ZLIM`, including `MOD_ROI_AUTO`) — meant to make picking a `MOD_ALPHA_SOURCE` threshold easier. New `SENS_ROI_NORMALIZE` (default `False`): optionally re-centres each `sens_*` panel (not `sens_cv_*`) to the ROI's own max instead of the whole-mesh max, display-only (the `.npz` and `MOD_ALPHA_SOURCE` are unaffected); `simrc_coef`/`simrc_corr` are diagnosed but never renormalised by this switch, per explicit request. New helper `_roi_free_mask()`, built on `fem.build_region_geometry()` and the same `free_idx` mapping as `_sens_to_free()`; degrades gracefully if mesh/region geometry can't be read. See the "Sensitivity statistics" section above for the full parameter description. |
| 2026-09-26c | Claude Sonnet 5 (Anthropic) | Simplified the panel-selection interface per user request ("set panels to plot by a list of sources and one blanking option; determine the other settings from these"): `MOD_ALPHA_SOURCE` was already the one blanking option (2026-09-25). `MOD_QC` was a second switch that had to be kept in sync with `MOD_STATS_WHAT` by hand; it is now the special `"best"` entry in `MOD_STATS_WHAT` itself (default `MOD_STATS_WHAT` gained `"best"` as its first entry, preserving the previous `MOD_QC=True` default). `MOD_QC`/`MOD_STATS` are still set, but derived (`MOD_QC = "best" in MOD_STATS_WHAT`; `MOD_STATS = bool(set(MOD_STATS_WHAT) - {"best"})`) so every downstream use of those two names is unchanged; turning either off is now just editing the one list. `MOD_NROWS`/`MOD_NCOLS` (sized to the unrelated `MOD_SLICES` list) and the `COMPUTE_*`/`BOOTSTRAP_VAR` `.npz`-computation switches were deliberately left untouched — see "Panels to plot" above for the scope reasoning. |
| 2026-10-07 | Claude Sonnet 5.5 (Anthropic) | Vertical sections are configured in `MOD_SLICES` as `dict(kind="plane", point=[x, y] km, strike=azimuth deg, dip=90)`; the default list ends with a SW-NE (strike 45) section through the model origin. New helper `_plane_spec_km_to_m()` converts such entries (km to m) in `_plot_slice()`; other kinds still go through `fem.resolve_slice_positions`, original order kept. Same limits as the other slices: along-strike range = `MOD_XLIM` x `MOD_YLIM` projected onto the strike (optional per-entry `xlim`), depth range = `MOD_ZLIM`; horizontal axis in model km. Requires updated `femtic_viz.py`. Also fixed a missing comma in the default `MOD_STATS_WHAT` that merged `"sens_median_an"` and `"sens_cv_an"` into the non-existent key `"sens_median_ansens_cv_an"`, so neither panel was plotted. |
| 2026-10-08 | Claude Sonnet 5.5 (Anthropic) | New config `CNV_FILE` (default `"femtic.cnv"`, single name or candidate list) replaces the hard-coded `femtic.cnv` in step (1)'s scan loop; uses `fem.resolve_cnv_path()`. AI-generated; review before production use. |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | New optional `MOD_BH` block (step 9): 1-D resistivity-depth borehole profiles from the ensemble. List of dicts like `MOD_SLICES` (`name`, `x`/`y` as model-local km or `(v,"utm")`/`(v,"latlon")`, `z_top` (km or `"surface"`), `z_bot`, `dz`, `what` = list of `"avg"`, `"med"`, `"percentiles"` / single percentile keys, `"ensemble"`, `"best"`, `alpha` = ensemble opacity, optional `xlim`, `style`). New globals `MOD_BH_FILE`, `MOD_BH_NPZ`, `MOD_BH_ALPHA`, `MOD_BH_XLIM`, `MOD_BH_PANEL_SIZE`, `MOD_BH_NCOLS`, `MOD_BH_SHARE_DEPTH`, `MOD_BH_LEGEND_LOC`, `MOD_BH_STYLE`; shares `MOD_PLOT_FORMAT`, `MOD_DPI`, `MOD_CLIM`, fonts, `MOD_DEPTH_KM`, `MOD_DISPLAY_COORDS`. Step (5) (origin / site resolution) now also runs when only `MOD_BH` is set. Element search once per borehole, reused for all statistics and members; verified against `fem.extract_borehole_log` on a synthetic mesh. New helpers `_bh_*` and `_plot_boreholes()`. Provenance: AI-generated, review before production use. |
| 2026-10-11b | Claude Sonnet 5.5 (Anthropic) | `MOD_BH`: new `sites` key (`"all"` or list of names; template expanded to one borehole per site of `MOD_SITE_DAT`), `MOD_BH_PER_FIG` (paging), `MOD_BH_NCOLS = None` now up to 4 columns, unique borehole names. Depth documented as z positive downward. Mesh reading: `fviz.read_femtic_mesh` was removed; `fem.read_femtic_mesh` is the only reader, the former x/y swap is off by default and available as `MOD_MESH_SWAP_XY` (needs the matching `femtic.py` / `femtic_viz.py` of 2026-10-11). This also makes `_roi_free_mask()` use the same axis convention as the plots. |
| 2026-10-11c | Claude Sonnet 5.5 (Anthropic) | `MOD_BH`: `n_random` / `seed` keys (random subset of the sites of a `sites` template); `"sigma1"` / `"sigma2"` in `what` (1-/2-sigma quantile pairs of the members, drawn as two lines with one legend entry); default entry now draws the ensemble at `alpha=0.05` beneath the median and the 1-sigma quantiles; new `MOD_BH_STYLE` keys `"sigma1"`, `"sigma2"`. |
| 2026-10-27 | Claude Sonnet 5.5 (Anthropic) | Optional reference model: `MOD_REF_FILE` (block file on the `MOD_MESH` mesh; `None` = off), `MOD_REF_SLICES`, `MOD_REF_BH`, `MOD_REF_LEVELS`, `MOD_REF_STYLE`, `MOD_REF_LABEL`. Slices: iso-resistivity lines of the reference on the best panel and every `MOD_STATS` panel (via `femtic_viz.plot_model_slices(reference_*)`; levels always in the reference's own log10 resistivity). Boreholes: dashed `"ref"` line (`MOD_BH_STYLE["ref"]`), added to every `MOD_BH` panel unless the entry has `ref=False`, or listed in `what`; saved as `ref_<name>` in the `.npz`, `reference_file` in its header. A missing or wrong-mesh reference is reported and switched off, the run continues. New `MOD_VERT_EXAG` (default `None` = figures unchanged; checked pixel-identical to the previous version): vertical exaggeration of the ns / ew / plane panels from real axis units, also for `MOD_DISPLAY_COORDS="latlon"`. Needs the 2026-10-27 `femtic_viz.py`. AI-generated; review before production use. |
| 2026-10-27b | Claude Sonnet 5.5 (Anthropic) | **Plot-only mode.** New `PLOT_ONLY` (default `False`), `PLOT_ONLY_NPZ`, `PLOT_ONLY_TEMPLATE`: with `PLOT_ONLY=True` steps (1)-(4b) are replaced by reading the existing results `.npz` and steps (5)-(9) (best panel, `MOD_STATS_WHAT` panels, `MOD_ALPHA_SOURCE`, boreholes, nRMS histogram from `NRMS_CSV`) run unchanged on the rebuilt variables; nothing is scanned or recomputed and the `.npz` is never rewritten. Percentile levels come from the file; missing `avg ... mad / prc` are recomputed from the stored members. Template = best member's block file from the `.npz`, or `PLOT_ONLY_TEMPLATE` (then the best panel is drawn from the stored best vector). Default `MOD_STATS_WHAT` / `MOD_STATS_STYLE` list the sens / simrc / bootstrap entries regardless of the `COMPUTE_*` flags in this mode. The scan / statistics block is indented under `else:` of `if PLOT_ONLY:`; the full-run path is otherwise unchanged (figures, `.npz` and borehole `.npz` identical to the previous version on a synthetic ensemble; plot-only figures pixel-identical to the full run that wrote the file). `femtic_ens_plot.py` gained the matching `RESULTS_NPZ` mode. AI-generated; review before production use. |
| 2026-10-27c | Claude Sonnet 5.5 (Anthropic) | New `ITER_FALLBACK` (default `True`): when the best-nRMS iteration N has no `resistivity_block_iter<N>.dat`, the member is no longer dropped as `no_model_file` but represented by the best iteration that has a block file (usually N-1), with `NRMS_MAX` checked against that iteration's nRMS. New `NRMS_CSV` status `accepted_fallback` (counted as accepted in the histogram, whose legend shows how many members use a fallback iteration). `ITER_FALLBACK=False` = previous behaviour; with nothing missing the results are identical to the previous version. AI-generated; review before production use. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The `MOD_ALPHA_SOURCE` mask is no longer applied to the sensitivity panels themselves (`sens_*`, `simrc_*`): shading a sensitivity map by sensitivity is circular. New `MOD_ALPHA_EXCLUDE` (key prefixes, default `("sens_", "simrc_")`; `()` restores masking of every panel). Other panels and the best panel (`MOD_ALPHA_QC`) are unchanged. AI-generated; review before production use. |
| 2026-10-29 | Claude Sonnet 5.5 (Anthropic) | `MOD_BH`: new `"heatmap"` item for `what` (density heat map of the ensemble along the borehole: per-depth histogram of the members' log10 rho, `pcolormesh` behind the other items, one shared colour bar per figure). New globals `MOD_BH_HEAT_BINS`, `MOD_BH_HEAT_NORM` (`"fraction"` / `"row_max"`), colour scale `MOD_BH_HEAT_CMAP` (default `Greys`), `MOD_BH_HEAT_SCALE` (`"linear"` / `"sqrt"` / `"log"`), `MOD_BH_HEAT_VMIN`, `MOD_BH_HEAT_VMAX`, `MOD_BH_HEAT_CBAR`, `MOD_BH_STYLE["heatmap"]` (pcolormesh keywords), per-entry `heat_bins`. Members outside the bin range are not drawn but stay in the denominator; auto colour maximum = 99th percentile of the non-zero fractions (linear / sqrt). `.npz`: `heat_<name>`, `heat_edges_<name>`; header: `heat_unit`, `heat_bins`. Nothing changes unless `"heatmap"` is listed in an entry: with the default `MOD_BH` the borehole figure is pixel-identical and the `.npz` arrays identical to the previous version (tested on a synthetic mesh); heat maps checked against an independent histogram. AI-generated; review before production use. |
| 2026-10-31 | Claude Sonnet 5.5 (Anthropic) | New `ENS_MODEL_SOURCE` (`"converged"` by default, or `"perturbed"`), `ENS_PERTURBED_FILE` (default `"referencemodel.dat"`), `ENS_PERTURBED_SUFFIX` (default `"_perturbed"`): the ensemble can be built from each member's perturbed reference (the RTO prior draw) instead of its converged model, so all statistics, slices, boreholes and heat maps describe the prior ensemble. Same member set as the converged run (selection unchanged); `MOD_REF_FILE` (base reference) unchanged; `ENSEMBLE_PREFIX` gets the suffix so results do not overwrite; `<P>_model_source` / `<P>_model_file_name` in the `.npz`, `ensemble_source` in the borehole header; `PLOT_ONLY` reads the stored source (older files: converged); `COMPUTE_SIMRC` off in this mode; warnings for missing files (`no_perturbed_file`), symbolic links and zero spread. Default behaviour unchanged (scan result identical to the previous version on a synthetic ensemble). AI-generated; review before production use. |
| 2026-11-02 | Claude Sonnet 5.5 (Anthropic) | Borehole heat maps of the converged **and** the perturbed models on a common colour bar, same options as `femtic_ens_plot.py`. `ENS_MODEL_SOURCE = "both"`: the run is the converged run and each member's `ENS_PERTURBED_FILE` is loaded in addition (a member lacking it is skipped, `no_perturbed_file`); `MOD_BH` draws every borehole for both ensembles (heat map, `"ensemble"`, statistics, `"best"`), side by side in one figure with one colour bar (`MOD_BH_HEAT_FIGURE = "combined"`) or as two figures (`"separate"`); the perturbed profiles go to `<MOD_BH_FILE>_perturbed.npz`, the perturbed matrix is stored as `<P>_ens_perturbed` so `PLOT_ONLY` can draw it. New `MOD_BH_HEAT_SHARE_SCALE` (default `False`: one scale per figure as before; `True`: one scale for all figures), `MOD_BH_HEAT_SCALE_FILE` / `MOD_BH_HEAT_SCALE_IO` (save / reuse the resolved scale as JSON across runs; same format as `femtic_ens_plot.py`). The borehole `.npz` header gains `colour_scale`. With the defaults, figures and `.npz` arrays are identical to the previous version. No change needed for the 2-element plane `point` (`_plane_spec_km_to_m` pads it). AI-generated; review before production use. |
| 2026-11-06 | Claude Sonnet 5.5 (Anthropic) | **Directory scan report** appended to `femtic_ens_post_summary.md` after a full run: every scanned directory that is not in the ensemble, with a reason (`no_cnv_file`, `cnv_unreadable`, `cnv_no_iterations`, `rejected_nrms`, `no_model_file`, `no_perturbed_file`) and detail, counts per reason, members accepted via `ITER_FALLBACK`, and ignored non-directory glob matches. Uses the path returned by `utl.write_param_summary()`; falls back to `femtic_ens_post_scan_report.md` if the summary cannot be appended to. New helpers `build_scan_report()` / `append_scan_report()` (same code as in `femtic_ens_repair.py`); no change to member selection, `NRMS_CSV`, the `.npz` or any figure. Tested by executing the edited scan loop and the helpers on a synthetic ensemble (all six reasons, fallback, non-directory matches); the full script was not run. AI-generated; review before production use. |
| 2026-11-06b | Claude Sonnet 5.5 (Anthropic) | Scan report: the number of glob matches is always shown next to the directories scanned (they differ for a file or broken symbolic link), and a new **"Directory numbering"** part reads the number after `ENSEMBLE_NAME` in each name and lists numbers with no entry at all, numbers matched only by a non-directory, numbers matched by several names and unnumbered names (prompted by a report of 255 directories scanned for an ensemble numbered 0..255). New optional `ENSEMBLE_INDEX_RANGE = (first, last)`, default `None` = inferred from the names. No change to member selection or any output other than the summary. Tested by executing the edited scan loop and helpers on a synthetic ensemble; the full script was not run. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | The member directories are searched for the convergence file with `fem.find_cnv_file()` (names of `CNV_FILE` tried in order, then ignoring case); the scan report is unchanged. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-15 | Claude Sonnet 5.5 (Anthropic) | **Storage of both sensitivities, and of the cell volumes.** `SENS_KIND` is now `"both"` \| `"raw"` \| `"volume_normalised"` (`"volume_normalized"` accepted). `"raw"` and `"volume_normalised"` give exactly the previous output (same `.npz` key names; checked bit-for-bit against the previous script on a synthetic ensemble). `"both"` reads both `/model/sensitivity` datasets of every member, runs the same `_na`/`_an` aggregation on each, and stores 26 keys: every `<P>_sens_*` key with the suffix `_cum` (raw) or `_vn` (volume-normalised). A member is used only if both datasets can be read, so the two sets rest on the same members. New keys `<P>_cell_volume` (volume of each free block, m^3, order of `<P>_ens`), `<P>_sensitivity_kinds`, `<P>_sensitivity_key_suffixes`; new switch `SENS_STORE_VOLUMES` (default `True`). Volumes come from the mesh in the first usable `results_iter<N>.h5` via the new `fem.read_h5_block_volumes()` (needs the `femtic.py` of the same date) and are checked against `raw / volume_normalised`. In the script `sens_matrix` became the dict `sens_matrices` (kind -> matrix). The panels of `femtic_ens_plot_slices.py` are the key names without `<P>_`, so with `"both"` they are e.g. `"sens_mean_an_vn"` (its default list uses the plain names and needs editing for `"both"`). Tested by running the whole script on a synthetic ensemble (4 members, 162 tetrahedra) with an in-memory stand-in for `h5py`: single kind vs previous script, `"both"`, the spelling alias, an invalid value, a missing mesh, a member without one dataset, subsampling, `SENS_STORE_VOLUMES=False`. **Not run against real `results_iterX.h5` files** (`h5py` was not installed where this was written): the first member's log line from `read_h5_block_volumes` (`raw/volume_normalised == mesh volume ...`) is the check on real data. AI-generated; review before production use. |
| 2026-11-15 (b) | Claude Sonnet 5.5 (Anthropic) | Every stored sensitivity is normalised to its max, and the ranges are stored. `<P>_sens_mean_raw` (plain ensemble mean) was the one key in native units and, for the raw kind, ranged far above 1; it is now divided by the max of the mean (the divisor of the `*_an` keys), so it equals `mean_an`. New keys `<P>_sensitivity_scale`, `<P>_sensitivity_native_range`, `<P>_sensitivity_range_stats`, `<P>_sensitivity_member_max`, `<P>_sensitivity_member_rows` hold what was divided out (native values are recoverable); printed per kind. The run lists the keys still above 1: `max_an` (and for skewed ensembles `std_an` / `median_an`), because the `*_an` keys share one divisor; the earlier comment under `SENS_KIND` ("log10 <= 0" for all) was not right and is corrected. All other keys unchanged. Needs the `femtic.py` and `femtic_ens_plot_slices.py` of the same date. Tested on synthetic results only. AI-generated; review before production use. |
| 2026-11-15 (c) | Claude Sonnet 5.5 (Anthropic) | **One normalisation, done right before storing; `_na` / `_an` removed.** Per kind, `mean` / `median` / `min` / `max` / `std` are taken of the native sensitivity and each is divided by **its own max** over the free blocks just before it is stored (log10, so each peaks at exactly 0); `cv = std / mean` stays a ratio. New key names `<P>_sens_mean`, `_median`, `_min`, `_max`, `_std`, `_cv` (+ `_cum` / `_vn` with `SENS_KIND = "both"`); gone: all `<P>_sens_*_na`, `<P>_sens_*_an`, `<P>_sens_mean_raw`, and the keys `<P>_sensitivity_scale`, `_member_max`, `_member_rows` of (b). Stored ranges: `<P>_sensitivity_native_range` (n_kinds, 5, 2) with `<P>_sensitivity_range_stats`; printed per kind. Every stored statistic is now <= 1; the old `max_an` / `std_an` were not (one common divisor). The statistics no longer share a divisor, so comparing them needs the stored ranges. Needs the `femtic.py` and `femtic_ens_plot_slices.py` of the same date; the plot script still reads files with the old keys. Tested on synthetic results only. AI-generated; review before production use. |
| 2026-11-15 (d) | Claude Sonnet 5.5 (Anthropic) | **Difference to the prior model.** New switches `COMPUTE_PRIOR_DIFF` (default `True`), `PRIOR_DIFF_STAT` (`"mean"` \| `"median"`), `PRIOR_DIFF_SOURCE` (`"auto"` \| `"reference"` \| `"perturbed"`), `PRIOR_DIFF_FILE`; new keys `<P>_diff_prior` (signed `model(ens) - model(prior)`, log10), `<P>_prior`, `<P>_diff_prior_info`; section "Difference to the prior model". No absolute value in the script, as asked: `femtic.ensemble_stat_map()` offers `abs_diff_prior` for plotting. An unusable prior is reported and skipped. With the feature off, or without a prior, the output is the previous one (checked: every other array bit-identical, also against the original script). Needs the `femtic.py` of the same date to be plotted. Tested by running the whole script on a synthetic ensemble (reference, median, perturbed, auto fallback, missing / mismatching / unreadable prior, subsample, `ENS_MODEL_SOURCE = "perturbed"`); **not run on real ensembles**. AI-generated; review before production use. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | **Spread at iter0 and the ratio iterX / iter0.** New switches `COMPUTE_QDIFF_ITER0` (default `True`) and `QRATIO_MIN_ITER0` (default `1e-6`); new keys, per `QDIFF_PAIRS` entry, `<P>_qdiff0_<lo>_<hi>` (`\|P_hi - P_lo\|` of the iter0 models = `ENS_PERTURBED_FILE` of the members) and `<P>_qratio_<lo>_<hi>` (= `<P>_qdiff_<lo>_<hi> / <P>_qdiff0_<lo>_<hi>`, X = the best-nRMS iteration of each member; `NaN` where the iter0 spread `<= QRATIO_MIN_ITER0`) and `<P>_qratio_info`; helper `_iter0_spread_ratio()`; block (2a2). Needs `ENS_MODEL_SOURCE = "both"` (message, no keys otherwise). Nothing else changes. The plot side reads the keys with the `femtic.py` and `femtic_ens_plot_slices.py` of the same date. Tested on synthetic ensembles (48 tests in `test_femtic_ens_post_qratio.py`: the helper, the blocks cut out of this script, the reader, the plot styles; 46 hand-made code changes, 44 caught, the 2 others have no effect on the result); not on member directories. AI-generated; review before production use. |
| 2026-11-22 (b) | Claude Sonnet 5.5 (Anthropic) | **Contents of the results `.npz`.** The list of the arrays in the `.npz` just written (key, shape, type, meaning) is printed after "Results saved" (if `OUT`) and appended to `femtic_ens_post_summary.md` (`fem.print_results_contents()`, `fem.append_results_contents()`; the `femtic.py` of the same date). Read back from the file. Nothing else changes. Tested on synthetic results files (`test_femtic_results_contents.py`, 87 tests, which also check that every key this script writes has a description); not on a run with member directories. AI-generated; review before production use. |
| 2026-12-04 | Claude Sonnet 5.5 (Anthropic) | **`ENS_MODEL_SOURCE` as a list; initial and reference models in the `.npz`.** `ENS_MODEL_SOURCE` takes a string or a list of `"converged"`, `"perturbed"`, `"initial"`, `"reference"`, `"both"` (= converged + perturbed) and `"all"`; the old strings behave as before. New `"initial"` (each member's `ENS_INITIAL_FILE`, default `resistivity_block_iter0.dat`) -> `<P>_ens_initial`, `<P>_initial_file_name`; a member lacking it is skipped (`no_initial_file`); a link to the shared template gives a note. New `"reference"` (`ENS_REFERENCE_FILE`, `None` = `PRIOR_DIFF_FILE`) -> `<P>_reference`, `<P>_reference_file_name`; an unusable file is reported and left out. New `<P>_stored_models`. The run's ensemble is the first of converged, perturbed, initial in the list; without `"converged"` the prefix gets `ENS_PERTURBED_SUFFIX` / `ENS_INITIAL_SUFFIX` (new, `"_initial"`) and `COMPUTE_SIMRC` is off. Default stays `"both"` (the settings table said `"converged"`, the script had `"both"`; corrected). `femtic.py` of the same date reads the new keys (`res["initial"]`, `res["reference"]`, ...). Tested on synthetic members only. AI-generated -- review before production use. |

## From the module docstring (`femtic_ens_post.py`)

```text
Provenance
----------
2025-04-30  vrath
            Created as femtic_rto_post.py.
2026-03-03  Claude (Anthropic)
            Renamed user-set parameters to UPPERCASE; generated README.
2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
            Added femtic_viz import; MESH_FILE / MOD_QC / MOD_QC_FILE /
            MOD_QC_SLICES / MOD_QC_* config vars; QC slice plot of
            best-nRMS member at end of main block (calls
            fviz.plot_model_slices).
2026-06-11  vrath / Claude Sonnet 4.6 (Anthropic)
            Renamed femtic_rto_post.py → femtic_ens_post.py for
            algorithm-agnostic use.  Fixed axis bug: mean/var/median/MAD
            were computed over axis=1 (free parameters) instead of axis=0
            (members) — statistics are now correct.  MOD_QC block
            replaced by full MOD_SLICES framework matching
            femtic_mod_edit.py / femtic_mod_math.py: UTM origin
            resolution, CRS-aware fem.resolve_slice_positions, site
            overlay via _resolve_origin_and_sites(); new MOD_STATS block
            plots mean/variance/median/MAD as individual slice figures.
            ENSEMBLE_PREFIX added for generic naming of output keys.
2026-07-07  vrath / Claude Sonnet 5 (Anthropic)
            Aligned the entire plotting config surface with
            femtic_gst_prep.py / femtic_rto_prep.py: MESH_FILE →
            MOD_MESH; UTM_ORIGIN_* → MOD_UTM_ORIGIN_*; UTM_ZONE_OVERRIDE →
            MOD_UTM_ZONE_OVERRIDE; ORIGIN_METHOD → MOD_ORIGIN_METHOD;
            DISPLAY_COORDS → MOD_DISPLAY_COORDS; SITE_DAT/SITE_NAMES →
            MOD_SITE_DAT/MOD_SITE_NAMES; MOD_SITES_MAPS/SLICES →
            MOD_PLOT_SITES_MAPS/SLICES; PROJECTION_DIST →
            MOD_PROJECTION_DIST; SITE_MARKER(_SLICES) →
            MOD_SITE_MARKER(_SLICES); MAP_MARKERS → MOD_MAP_MARKERS;
            DEPTH_KM/HORIZ_KM → MOD_DEPTH_KM/MOD_HORIZ_KM.  Added
            MOD_OCEAN/MOD_AIR_RHO, MOD_SITE_NUMBER (observe.dat fallback,
            same as femtic_gst_prep.py), MOD_AIR_COLOR, MOD_ALPHA_FILE/
            MODE/BLANK_THRESH, MOD_PANEL_WIDTH, MOD_FIGSIZE.  Removed a
            latent duplicate MOD_XLIM/YLIM/ZLIM assignment that silently
            discarded the first (non-None) values.  _resolve_origin_and_
            sites() and _plot_slice() now match femtic_gst_prep.py's
            origin-resolution and plot_model_slices() call byte-for-byte
            in option coverage, so QC and statistics figures render
            identically to the ensemble-generation scripts given the
            same MOD_* settings.
2026-07-09  vrath / Claude Sonnet 5 (Anthropic)
            Merged MOD_QC_DPI / MOD_STATS_DPI into a single MOD_DPI knob
            (matching femtic_gst_prep.py / femtic_nss.py — one figure-DPI
            setting per script, not one per plot type).  _plot_slice() no
            longer takes a dpi argument; it reads MOD_DPI directly.
2026-07-17  Claude Sonnet 5 (Anthropic)
            scipy.sparse: migrated from legacy matrix to array-equivalent
            API — scs.csr_matrix(tmp) → scs.csr_array(tmp) when building
            the sparsified empirical covariance (ens_covs). No functional
            change; ens_covs is only used for its .nnz count.
2026-08-24  Claude Sonnet 5 (Anthropic)
            Best-iteration selection (step (1), main block) fixed: (a)
            dir_list is now filtered to os.path.isdir() entries immediately
            after get_filelist(), since that function matches on name only
            and can return non-directory hits; (b) the "best" iteration for
            each ensemble member is now the one with the smallest nRMS
            across the *entire* femtic.cnv convergence history, not simply
            the last row — FEMTIC does not guarantee monotonic nRMS
            reduction, so the last iteration is not necessarily the best.
            iter0 (prior/starting model) is excluded from eligibility; a
            WARNING is printed if iter0's nRMS is <= the best eligible
            iter>0 nRMS, since that indicates the inversion did not
            improve on the starting model. Ties (identical minimum nRMS at
            two-plus iterations) resolve to the first (lowest-iteration)
            occurrence.
2026-07-25  Claude Sonnet 5 (Anthropic)
            Covariance estimation made optional (COMPUTE_COV; skips step
            (3) entirely, omitting the *_cov* keys from the .npz output).
            Added COV_METHOD="low_rank": thin SVD of the centred ensemble
            matrix (n_members, n_free) instead of the dense empirical
            covariance. Since the sample covariance of n_members draws
            has rank <= n_members-1, this is an *exact* factorisation
            (not an approximation) whenever n_members << n_free — the
            usual case — cutting cost from O(n_free^2 * n_members) time /
            O(n_free^2) memory to O(n_members^2 * n_free) time /
            O(n_members * n_free) memory. Stores f"{P}_cov_eigval" /
            f"{P}_cov_eigvec" in place of the dense f"{P}_cov"; full
            covariance reconstructs exactly as
            eigvec @ diag(eigval) @ eigvec.T. Also saved f"{P}_prc_levels"
            (the PERCENTILES list itself) alongside f"{P}_prc" for
            self-describing output. MOD_STATS now writes a block file and
            slice figure for each PERCENTILES level in addition to
            avg/var/med/mad, keyed as "p2_3", "p50", "p97_7", etc.
            (default MOD_STATS_WHAT includes all of them).
2026-09-24  Claude Sonnet 5 (Anthropic)
            Added a third sensitivity panel, "sens_mean_raw": the plain
            ensemble mean of sens_matrix with no normalisation at all, in
            SENS_KIND's native physical units ("raw" = sum|J|, or
            "volume_normalised" = sum|J|/block volume) -- alongside the
            existing dimensionless, max-normalised sens_mean_na/_an.
            Plotted on the same MOD_STATS slice geometry (same template,
            mesh, ROI, MOD_XLIM/YLIM/ZLIM) as every other panel, including
            the model itself. Auto-scaled MOD_STATS_CLIM by default (its
            scale is run- and SENS_KIND-dependent). New .npz key:
            <P>_sens_mean_raw. Not wired into MOD_STATS_BLANK_SOURCES
            (its un-normalised scale makes a fixed threshold meaningless,
            same reasoning as sens_mean_na/_an before normalisation).
2026-09-23c Claude Sonnet 5 (Anthropic)
            Changed MOD_STATS_BLANK_SOURCES' default from three separately-
            ANDed sources (sens_mean_na/_an, err) to flag_null_space alone.
            Rationale: low spread and low sensitivity only need blanking
            when they COINCIDE (regularisation parked a cell near the
            prior and the ensemble never got pushed away) -- low spread
            with high sensitivity is a genuine result, and low sensitivity
            with high spread is already visible as spread in VAR/ERR/MAD,
            so neither alone should hide a cell. flag_null_space already
            encodes exactly that AND, and does so using
            FLAG_SPREAD_PERCENTILE (a percentile of the spread
            distribution) rather than an absolute fraction-of-max
            threshold, so it can't silently collapse to zero blanked
            cells the way a miscalibrated SPREAD_LOW_THRESH_FRAC ANDed
            directly against the sensitivity sources just did in
            practice. The three individual sources remain available,
            commented out, for per-criterion diagnostic tuning.
2026-09-23b Claude Sonnet 5 (Anthropic)
            Per user confirmation against an actual results_iter10.h5:
            per-member sensitivity is NOT normalised to that member's own
            max as previously assumed. Replaced the single SENS_RENORMALISE
            switch with two side-by-side aggregation pipelines, always both
            computed when COMPUTE_SENS succeeds (suffixes _na/_an
            throughout -- sens_mean_na/_median_na/_min_na/_max_na/_std_na/
            _cv_na/_low_mask_na and the _an equivalents, plus matching
            MOD_STATS_WHAT/MOD_STATS_CLIM entries, .npz keys, and
            MOD_STATS_BLANK_SOURCES source names):
              "_na" (normalise, then average) -- each member's raw vector
              is divided by its OWN max right after reading, so every
              member contributes equally regardless of its absolute
              sensitivity scale, THEN mean/median/min/max/std/cv are taken
              across the (now per-member-normalised) ensemble.
              "_an" (average, then normalise) -- mean/median/min/max/std/cv
              are taken across the RAW ensemble first (a larger-magnitude
              member dominates the average, as a plain ensemble mean
              would), THEN the resulting aggregate is divided by ITS OWN
              max so the final numbers sit on a [0, ~1] scale.
            flag_null_space's low-sensitivity combination now considers
            sens_low_mask_na, sens_low_mask_an, and simrc_low_mask (was:
            a single sens_low_mask + simrc_low_mask). Old singular
            sens_mean/_median/_min/_max/_std/_cv/_low_mask names and
            SENS_RENORMALISE are gone; every consumer (blanking, plotting,
            .npz output) now works from the two suffixed sets.
2026-09-23  Claude Sonnet 5 (Anthropic)
            Fixed MOD_STATS_BLANK_SOURCES not blanking anything regardless
            of threshold: "sens_mean" and "err" are now compared on a
            consistently max-normalised scale wherever the blank mask is
            built, so a plain fraction (SENS_LOW_THRESH_FRAC/
            SPREAD_LOW_THRESH_FRAC, e.g. 0.05 = "5% of max") is always a
            valid threshold, regardless of SENS_KIND, physical units, or
            ensemble size -- previously an absolute number like 0.01 was
            compared against sens_mean's raw (SENS_KIND- and run-
            dependent) scale, which for "volume_normalised" sensitivity
            in particular could sit nowhere near typical sens_mean values,
            silently blanking nothing no matter what threshold was tried.
            Added SENS_RENORMALISE (default True): since FEMTIC normalises
            each member's own per-block sensitivity to that member's own
            max=1 before writing it, sens_mean/_median/_min/_max/_std are
            now renormalised to sens_mean's own max=1 immediately after
            ensemble aggregation, matching FEMTIC's convention and making
            MOD_STATS_CLIM["sens_mean"] default to the fixed [0, 1] range
            (previously auto-scaled). MOD_STATS_BLANK_SOURCES' default
            list now references SENS_LOW_THRESH_FRAC/SPREAD_LOW_THRESH_FRAC
            directly instead of a guessed absolute number. Blanking now
            applies to every MOD_STATS panel, including a listed source's
            own plot (previously excluded); MOD_QC is still unaffected.
            Added two new plottable diagnostic panels, analogous to
            flag_null_space: "spread_low_mask" (always available) and
            "sens_low_mask" (when COMPUTE_SENS succeeds) -- boolean 0/1
            maps of exactly which cells each criterion would blank, auto-
            added to MOD_STATS_WHAT, useful for tuning thresholds visually
            before combining them via MOD_STATS_BLANK_SOURCES.
2026-09-22  Claude Sonnet 5 (Anthropic)
            Added a simple, max-normalised "small spread" blanking option
            alongside the existing sensitivity one: SPREAD_LOW_THRESH_FRAC
            (default 0.05, mirroring SENS_LOW_THRESH_FRAC) + spread_low_mask
            (ens_err < SPREAD_LOW_THRESH_FRAC * ens_err.max(), always
            computed, saved as f"{P}_spread_low_mask"). Registered as
            source_name "err" in MOD_STATS_BLANK_SOURCES (keyed to match
            _stat_map's "err" entry so it is correctly excluded from its
            own plot, same as the other sources). Does not change
            flag_null_space, which still uses the percentile-based
            FLAG_SPREAD_PERCENTILE.
2026-08-11  Claude Sonnet 5 (Anthropic)
            Configuration block now explicitly labelled as the USER
            SECTION. Added MOD_PLOT_FORMAT, documenting the Matplotlib
            savefig extensions supported by fviz.plot_model_slices
            (pdf/svg/eps vector; png/jpg/tif/webp raster). MOD_QC_FILE
            and the MOD_STATS per-key figure path are now built without
            an extension; _plot_slice() saves once per MOD_PLOT_FORMAT
            entry (e.g. ["pdf", "jpg"] -> both "..._qc.pdf" and
            "..._qc.jpg" from the same slice geometry). A bare string
            ("pdf") still works, normalised internally to a single-entry
            list.
2026-07-25  Claude Sonnet 5 (Anthropic)
            Added MOD_STATS_CLIM: per-statistic colour-scale override for
            MOD_STATS plots. AVG/MED/percentile panels default to the
            shared MOD_CLIM (same log10(Ω·m) space as the model); VAR/MAD/
            QDIFF panels — a different scale entirely — default to a fixed
            [-2, 2] range instead of silently reusing MOD_CLIM (which
            previously made them blank or meaningless); set any of those
            keys to None in MOD_STATS_CLIM to fall back to auto per-panel
            scaling instead. _plot_slice() gained a clim= parameter to
            carry this through.
            Added QDIFF_PAIRS (default [(15.9, 84.1)]): computes
            |P_hi - P_lo| per free parameter as an outlier-robust spread
            statistic, saved to the .npz as f"{P}_qdiff_<lo>_<hi>" and
            available in MOD_STATS under the same key. Added
            MOD_ROI_AUTO/MOD_ROI_PAD_XY/MOD_ROI_ZLIM: MOD_XLIM/MOD_YLIM
            are now derived automatically from the site bounding box (+
            padding) and MOD_ZLIM from MOD_ROI_ZLIM, applied once after
            _resolve_origin_and_sites() and picked up by every subsequent
            _plot_slice() call. This also feeds femtic_viz.py's existing
            aspect-ratio panel-width logic (MOD_PANEL_WIDTH=None +
            MOD_EQUAL_ASPECT=True), so map vs. ns vs. ew panels now size
            themselves differently instead of coming out uniformly square
            whenever xlim/ylim/zlim were previously left at their
            full-mesh-auto None default. Changed MOD_NROWS/MOD_NCOLS
            defaults from None/None (1 row) to 2/2, matching the 4 default
            MOD_SLICES panels. Also fixed a matching sign bug in
            femtic_viz.py's plot_model_slices (ns/ew curtain panels came
            out blank/upside down whenever MOD_ZLIM was actually set,
            which is why the bug was invisible until this ROI change made
            MOD_ZLIM non-None by default) — see femtic_viz.py provenance.
2026-07-25  Claude Sonnet 5 (Anthropic)
            Added MOD_TICK_FONTSIZE / MOD_LABEL_FONTSIZE (defaults 7 / 8,
            matching fviz.plot_model_slices' own defaults), passed through
            to every _plot_slice() call (MOD_QC and MOD_STATS). Axis tick
            labels, axis labels, panel titles, and colourbar text were
            previously fixed at plot_model_slices' internal defaults with
            no way to override them from this script.
2026-07-25  Claude Sonnet 5 (Anthropic)
            Added the (2.3, 97.7) pair to QDIFF_PAIRS (default now
            [(15.9, 84.1), (2.3, 97.7)]), giving both a 1-sigma- and
            2-sigma-equivalent interquantile spread statistic.
            Added ens_err = sqrt(ens_var) ("err"): VAR is in
            (log10 Ω·m)² and was never on the same scale as MAD/QDIFF
            (log10 Ω·m), so MOD_STATS_WHAT's default now plots "err"
            instead of "var" (var is still computed, saved, and available
            as a MOD_STATS_WHAT entry on request). Added BOOTSTRAP_VAR /
            BOOTSTRAP_N / BOOTSTRAP_SEED: an alternative bootstrap
            estimate of the ensemble variance (_bootstrap_variance() new
            helper), resampling the N_members members with replacement
            BOOTSTRAP_N times and averaging the plug-in variance of each
            replicate -- generally more stable than the single plug-in
            estimate when N_members is small. Reports both var_boot and
            its own bootstrap standard error var_boot_se (diagnostic of
            how noisy the variance estimate itself is). err_boot =
            sqrt(var_boot) is added to MOD_STATS_WHAT automatically when
            BOOTSTRAP_VAR=True. All new arrays (err, and when enabled
            var_boot/err_boot/var_boot_se) are saved to the .npz.
2026-07-25  Claude Sonnet 5 (Anthropic)
            Added MOD_SHOW_IN_SPYDER (default True): when this script is
            running inside Spyder (detected once via utl.runtime_env() ==
            "spyder"), every saved figure is also displayed inline via
            plt.show() (fviz.plot_model_slices' new show= parameter),
            without changing what gets saved to disk. No effect outside
            Spyder. Set MOD_SHOW_IN_SPYDER=False to disable even under
            Spyder.
2026-07-26  Claude Sonnet 5 (Anthropic)
            Fixed MOD_ROI_ZLIM default: was [0.0, 20000.0], which — now
            that the z-increases-downward sign convention is correct —
            clipped the ns/ew/plane panels exactly at the z=0 datum and
            hid any topography (mesh cells with z < 0) sitting above it.
            Changed to [-1000.0, 20000.0], giving 1 km of headroom above
            the datum so topography is included in the plotted range.
2026-07-27  Claude Sonnet 5 (Anthropic)
            Homogenized spatial config parameters to km: MOD_XLIM /
            MOD_YLIM / MOD_ZLIM, MOD_PROJECTION_DIST, MOD_ROI_PAD_XY,
            and MOD_ROI_ZLIM are now specified in km instead of metres
            (values and comments updated, e.g. MOD_ROI_ZLIM =
            [-1.0, 20.0] instead of [-1000.0, 20000.0]). The
            ROI-from-site-bbox block now divides the (still-metres)
            site coordinates by 1000 before combining them with the
            km-valued MOD_ROI_PAD_XY. femtic_viz.py itself is
            unchanged and still expects metres (matching mesh.dat);
            new module-level helpers _km_to_m() / _lim_km_to_m()
            convert these config values to metres at the
            fviz.plot_model_slices call site in _plot_slice().
            MOD_UTM_ORIGIN_E/N left in metres (absolute UTM geodetic
            convention, not a model-local span).
2026-07-27  Claude Sonnet 5 (Anthropic)
            MOD_PLOT_SITES_SLICES: default changed False -> True, so
            site markers (projected onto the plane, within
            MOD_PROJECTION_DIST) now also appear on the ns/ew/plane
            curtain panels by default, matching femtic_rto_prep.py /
            femtic_gst_prep.py. No femtic_viz.py change needed -- the
            sites_in_slices / site_marker_slices plumbing already
            existed; only this script's default was off.
2026-07-27  Claude Sonnet 5 (Anthropic)
            Extended the km homogenization to the MOD_SLICES slice-spec
            dicts, which were missed in the earlier pass: numeric
            x0/y0/z0 values (e.g. dict(kind="map", z0=5.0)) are now km
            instead of metres. New helper _slices_km_to_m() walks the
            list of dicts, scaling any plain-numeric x0/y0/z0 by 1000
            and leaving (value, "latlon") tuples / other keys
            untouched; applied right before
            fem.resolve_slice_positions(MOD_SLICES, ...) in
            _plot_slice().
2026-08-10  Claude Sonnet 5 (Anthropic)
            femtic_viz.py fix: N-S curtain panels ("ns" kind, e.g. the
            "N-S easting = ... km" panel in MOD_SLICES) were plotting
            mirrored left-right relative to true geography -- verified
            against a real ensemble QC figure where a resistive body at
            positive y/north appeared on the "S" side of the panel. Root
            cause and fix are in fviz.plot_model_slices' internal
            _axis_slice_params() helper; no changes needed here beyond
            picking up the updated femtic_viz.py. Also added
            MOD_TICK_DECIMALS (default None = unchanged formatting):
            controls the number of decimal digits shown on depth,
            easting/northing, and lat/lon axis tick labels, threaded
            through to fviz.plot_model_slices' new tick_decimals
            parameter in _plot_slice().
2026-08-12  Claude Sonnet 5 (Anthropic)
            Step (1)'s scan loop now checks os.path.isdir(d) before
            looking for femtic.cnv/the model file inside it. dir_list
            comes from utl.get_filelist(searchstr=[ENSEMBLE_NAME+"*"]),
            a glob-style match against ENSEMBLE_DIR that can in
            principle return non-directory matches (e.g. a stray file
            sharing the ENSEMBLE_NAME prefix); previously such an entry
            would fall through to os.path.join(d, "femtic.cnv") and get
            printed/counted as a skipped ensemble member as if it were
            a failed inversion run. Non-directory matches are now
            skipped immediately with their own message. No change for
            genuine run directories.
2026-08-12  Claude Sonnet 5 (Anthropic)
            A convergence diagnostic (nRMS bar chart / histogram over
            all scanned directories, not just accepted members) and a
            REPAIR procedure (rebuild non-converged directories with a
            log10-mean-of-2-random-converged-members starting model,
            for a restart) were prototyped in this script across several
            iterations today, then moved out into a new standalone
            script, femtic_ens_repair.py, once the design settled --
            keeping this script focused on its original scope (summary
            statistics, covariance, QC/statistics slice plots) rather
            than growing an unrelated directory-repair responsibility.
            No MOD_CONV*/MOD_REPAIR* config, conv_list, or step (1b)/(1c)
            remain here; see femtic_ens_repair.py and
            femtic_ens_repair_readme.md. fviz.plot_convergence_bar() and
            fviz.plot_convergence_histogram() (added to femtic_viz.py
            during the same work) are unaffected and still exported from
            femtic_viz.py for that script to use.
2026-08-13  Claude Sonnet 5 (Anthropic)
            Added femtic_ens_post_summary.md output at end of run: writes
            user-set (UPPERCASE) parameters, script path, and run
            date/time via utl.write_param_summary().
2026-08-21  Claude Sonnet 5 (Anthropic)
            Added COMPUTE_VAR_REDUX (default True): alongside each
            member's converged (posterior) model, the scan loop now also
            reads that member's iter0 (prior) model
            (resistivity_block_iter0.dat) into a second matrix,
            ens_matrix_prior. From it, ens_var_prior = np.var(
            ens_matrix_prior, axis=0) is computed (same log10(Ω·m)²
            space as ens_var) and var_redux = 1 - ens_var / ens_var_prior
            -- the fractional variance reduction achieved by the
            inversion, per free parameter. var_redux is only computed if
            every accepted member's iter0 file was found; otherwise it is
            skipped with a warning and the run proceeds unaffected (no
            change to the existing posterior-only statistics). Division
            by a zero prior variance is guarded (result set to nan for
            that parameter). f"{P}_var_prior" and f"{P}_var_redux" are
            saved to the .npz whenever computed. "var_redux" is appended
            to MOD_STATS_WHAT automatically when COMPUTE_VAR_REDUX=True
            (same pattern as "err_boot" for BOOTSTRAP_VAR), with
            MOD_STATS_CLIM entries for "var_prior" ([-.0, .5], matching
            "var") and "var_redux" ([0.0, 1.0], since it is a bounded
            fraction in typical use -- override either to None for
            auto-scaling, or to a custom range, as usual.
2026-08-21  Claude Sonnet 5 (Anthropic)
            Added MOD_STATS_BLANK_BY_REDUX (default False) + REDUX_EPS
            (default 0.1): when enabled (and var_redux was computed),
            free parameters with var_redux < REDUX_EPS -- i.e. cells the
            inversion barely moved away from the prior -- are blanked
            (MOD_STATS_BLANK_MODE, default "blank") in every MOD_STATS
            plot except var_redux's own. Implemented by writing the
            var_redux block file once up front (same path the "var_redux"
            MOD_STATS_WHAT entry would write anyway) and passing it as a
            per-call alpha_file/alpha_mode/alpha_blank_thresh override to
            _plot_slice(), which now accepts these as optional
            parameters (None = fall back to the existing module-level
            MOD_ALPHA_FILE/MODE/BLANK_THRESH, so MOD_QC and any run with
            MOD_STATS_BLANK_BY_REDUX=False are completely unaffected).
2026-09-06  Claude Sonnet 5 (Anthropic)
            Added MOD_SHOW_MODEL_CENTRE (default True): marks the model
            origin on "map" panels whenever MOD_DISPLAY_COORDS is
            "utm"/"latlon" via fviz.plot_model_slices'
            show_model_centre parameter; override style with a
            MOD_MAP_MARKERS entry carrying "is_model_centre": True.
2026-09-08  Claude Sonnet 5 (Anthropic)
            Added a "Sensitivity statistics" section mitigating the
            ambiguity that low ensemble spread (VAR/ERR/MAD) can mean
            either "well-resolved by the data" or "collapsed by the
            regularisation regardless of the data" (null space). Two
            independent, ensemble-level diagnostics, either individually
            switchable:
            (1) COMPUTE_SENS: per-member linearised cumulative
            sensitivity (Christiansen & Auken, 2012, Geophysics 77,
            WB171, doi:10.1190/geo2011-0393.1), read from each accepted
            member's Jacobian via the new fem.read_h5_sensitivity()
            (SENS_H5_PATTERN="model_iter{numit}.h5", schema-provisional
            -- see femtic_readme.md), then aggregated across the
            ensemble (mean/median/min/max/std/CV) instead of trusting a
            single member's linearisation; large CV flags cells where
            the sensitivity structure is strongly model-dependent
            (nonlinear regime), where SimRC below should be trusted
            instead.
            (2) COMPUTE_SIMRC: ensemble-native "SimRC" sensitivity (Bobe,
            Keller & Van De Vijver, 2021, Geophysical Prospecting,
            doi:10.1111/1365-2478.13068): per-member forward ("cal")
            responses are collected via the new
            fem.collect_forward_response() (SIMRC_RESULT_FILES,
            SIMRC_SITE_FILE) into a data ensemble matrix, and the
            cumulative |regression coefficient| and |correlation|
            between that data ensemble and the already-collected model
            ensemble (ens_matrix) are computed in data-column chunks
            (SIMRC_CHUNK) to bound memory -- no Jacobian needed. The
            model-side rows used are exactly the members that also
            produced a forward-response row (simrc_keep_idx), since
            COMPUTE_SENS/COMPUTE_VAR_REDUX can drop different members
            than COMPUTE_SIMRC does.
            Both (1) and (2) degrade gracefully -- printed warning,
            corresponding MOD_STATS_WHAT entries and .npz keys omitted --
            when their required per-member files are missing for some or
            all members, following the existing COMPUTE_VAR_REDUX
            pattern.
            Added COMPUTE_NULL_SPACE_FLAG (default True): flags free
            parameters with ERR below its own FLAG_SPREAD_PERCENTILE
            *and* low sensitivity by every available measure above
            (AND, not OR -- conservative, minimises false positives) as
            likely null-space rather than genuinely data-constrained;
            saved as boolean f"{P}_flag_null_space" and plottable/
            usable as an alpha-blank source the same way var_redux is.
            New .npz keys: f"{P}_sens_mean/_median/_min/_max/_std/_cv/
            _low_mask", f"{P}_simrc_coef/_corr/_low_mask",
            f"{P}_flag_null_space". New MOD_STATS_WHAT entries
            "sens_mean", "sens_cv", "simrc_corr", "flag_null_space"
            (auto-added when the corresponding COMPUTE_* flag is True,
            auto-removed if that diagnostic could not actually be
            computed for this ensemble).
2026-09-16  Claude Sonnet 5 (Anthropic)
            Adapted COMPUTE_SENS to the settled (2026-09-13) FEMTIC HDF5
            schema: model_iterX.h5/data_iterX.h5 were merged into one
            results_iterX.h5 per iteration (sibling /model, /data,
            /distortion groups), with the per-block cumulative
            sensitivity now precomputed by FEMTIC itself at
            /model/sensitivity/{raw,volume_normalised} -- no Jacobian
            assembly needed. SENS_H5_PATTERN changed from
            "model_iter{numit}.h5" to "results_iter{numit}.h5" (older,
            pre-2026-09-13 ensembles are no longer supported by this
            script). Replaced the hardcoded SENS_CUMSENS_KEY with
            SENS_KIND ("raw" | "volume_normalised"), matching
            fem.read_h5_sensitivity()'s updated cumsens_key default and
            automatic model/sensitivity group fallback (fem.py, same
            date). No fallback to jacobian.h5 if a member's
            results_iter{numit}.h5 lacks sensitivity for that iteration
            (by design -- jacobian.h5 is a separate, fixed-name file
            that may hold a different iteration entirely): that member
            is skipped for sensitivity with a printed warning, same as
            before. Updated stale "model_iterX.h5" wording in the
            COMPUTE_SENS section's comments, warnings, and variable
            comments to match.
2026-09-17  Claude Sonnet 5 (Anthropic)
            Generalised the MOD_STATS blanking/fading scheme from a single
            hardcoded var_redux switch to MOD_STATS_BLANK_SOURCES: a list
            of (source_name, direction, thresh) triples, source_name one
            of "var_redux"/"sens_mean"/"sens_cv"/"simrc_corr"/
            "flag_null_space" and direction one of "below" (blank where
            value < thresh -- var_redux/sens_mean/simrc_corr: low means
            poorly resolved), "above" (blank where value > thresh --
            sens_cv: high means the linearised sensitivity itself is
            untrustworthy there, a different question from resolution),
            or "flag" (blank where value != 0 -- flag_null_space is
            already boolean). Multiple entries combine via the new
            MOD_STATS_BLANK_COMBINE ("and"/"or", default "and"), with a
            printed warning whenever more than one entry is listed (e.g.
            flag_null_space alongside its own sens_mean/simrc_corr inputs
            is redundant, though harmless). Replaces the old
            MOD_STATS_BLANK_BY_REDUX boolean; default is an empty list
            (blanking off), matching the previous default. Internally,
            every source is turned into a plain boolean "blank this cell"
            mask in Python (per its own direction) before being combined
            and written out as a single 0/1 alpha-block file, so
            femtic_viz.py's existing alpha_file/alpha_mode/
            alpha_blank_thresh mechanism (unchanged) only ever sees the
            "value < 0.5" case it already handled for var_redux. Also
            added SENS_CV_HIGH_THRESH (default 1.0, i.e. std >= mean) for
            the "sens_cv"/"above" case, and NULL_SPACE_COMBINE ("and"/"or",
            default "and", matching prior hardcoded behaviour) generalising
            flag_null_space's own sens_low_mask/simrc_low_mask combination
            the same way.
2026-09-19  Claude Sonnet 5 (Anthropic)
            Plot-extent consistency with femtic_rto_prep.py /
            femtic_gst_prep.py: no functional change here -- this
            script's MOD_ROI_AUTO/MOD_ROI_PAD_XY/MOD_ROI_ZLIM block is
            the reference, and the two prep scripts now carry the same
            three variables with the same defaults and semantics.
            Comment/whitespace tidy only.

2026-09-25  Claude Opus 5.5 (Anthropic)
            Simplification and blanking fix.
            Root cause of "no blanked areas": fem.insert_model() writes
            10**v, while plot_model_slices() reads an alpha file's RAW
            region values -- the 0/1 blank mask arrived as 1/10 and never
            fell below alpha_blank_thresh=0.5, so nothing was ever blanked.
            The alpha block is now written with raw values == alpha
            (_write_alpha_block) and plotted with femtic_viz's new
            alpha_mode="direct".
            Blanking/fading reduced to ONE expression in the shared slice
            block: MOD_ALPHA_SOURCE = "<name> <op> <value>" (op in > >= <
            <=, name any computed statistic, regex-parsed, never eval'ed),
            with MOD_ALPHA_MODE ("blank"|"fade"), MOD_ALPHA_FADE_WIDTH and
            MOD_ALPHA_QC (apply to the best-member figure too). Removed
            MOD_ALPHA_FILE/_BLANK_THRESH and MOD_STATS_BLANK_SOURCES/
            _COMBINE/_MODE.
            Sensitivity aggregates (mean/median/min/max/std, raw/na/an) and
            SimRC sums (simrc_coef/_corr) are now log10 in memory, .npz and
            plots (values <= 0 -> NaN); sens_cv_* stay linear.
            Removed var_redux entirely (COMPUTE_VAR_REDUX, REDUX_EPS, iter0
            reads, var_prior). Removed the threshold/mask/flag machinery
            that only fed the old blanking: SENS_LOW_THRESH_FRAC,
            SENS_CV_HIGH_THRESH, SIMRC_LOW_THRESH_FRAC,
            SPREAD_LOW_THRESH_FRAC, COMPUTE_NULL_SPACE_FLAG,
            FLAG_SPREAD_PERCENTILE, NULL_SPACE_COMBINE and the
            *_low_mask / flag_null_space arrays, panels and .npz keys.
            MOD_STATS_CLIM replaced by MOD_STATS_STYLE (per-panel cmap/
            clim/label), moved to the shared slice block. Fixed clim=None
            silently falling back to MOD_CLIM in _plot_slice (auto-scaling
            never happened). MOD_STATS block files now use sentinel air
            (1e30) / ocean (1e-30) resistivities, plotted with matching
            air_log10_thresh/ocean_value, so a statistic value can no
            longer be painted as air or ocean. Requires the 2026-09-25
            femtic_viz.py (alpha_mode="direct", cbar_label,
            air_log10_thresh).
            Same day: per-member COMPUTE_SENS/COMPUTE_SIMRC skip reasons
            are collected and summarised after the scan loop, and the
            MOD_ALPHA_SOURCE "not available" message now states why (flag
            off, or first per-member failure reason).
            Same day: FIX sensitivity length mismatch (e.g. 54588 vs 54587
            -> every member skipped, no sens_* keys). FEMTIC writes one
            sensitivity value per resistivity block including fixed ones;
            new _sens_to_free() maps it onto the free parameters using the
            region table of the first member (len == n_free / nreg /
            nreg-1). Block order is verified once against
            /model/blocks["blockID"] (permutation undone if needed).
            Same day: COMPUTE_SIMRC now reads the calculated responses
            (cal_re/cal_im) and errors from /data/data of the same
            results_iter{numit}.h5 (fem.read_results_data) instead of
            per-member result_MT.txt / result_VTF.txt, which the current
            FEMTIC runs no longer write. Removed SIMRC_RESULT_FILES,
            SIMRC_SITE_FILE, SIMRC_DATA_KIND; new SIMRC_ERR_WEIGHT (default
            True: columns divided by the first member's errors, so |coef|
            sums over mixed datatypes are dimensionless). Imaginary parts
            of real-valued datatypes and columns with error <= 0 are
            dropped; members with NaN calculated values or a different
            data composition are skipped.
            Same day: MOD_TITLE_FONTSIZE (default None = MOD_LABEL_FONTSIZE
            + 6) for the file name shown as figure title
            (plot_model_slices figure_title_fontsize).
2026-09-26  Claude Sonnet 5 (Anthropic)
            Model-centre marker: see femtic_viz.py provenance (2026-09-26)
            -- default style changed from a thin black "+" (effectively
            invisible against the axes frame and other black markers) to
            a large yellow star with a black edge. No change here beyond
            picking up the updated femtic_viz.py; MOD_SHOW_MODEL_CENTRE /
            MOD_MAP_MARKERS wiring is unchanged.
            Added a region-of-interest diagnostic for the log10 sensitivity
            panels: every sens_*/simrc_* entry in MOD_STATS_WHAT that gets
            plotted now has its original (whole-mesh-normalised, as
            already stored/plotted) min/max printed to the console,
            restricted to the free parameters whose volume-weighted
            centroid (fem.build_region_geometry(), same free_idx mapping
            as _sens_to_free()) falls inside the resolved ROI
            (MOD_XLIM/MOD_YLIM/MOD_ZLIM, i.e. the same box already driving
            the MOD_STATS slice plots, including any MOD_ROI_AUTO
            override) -- meant to make picking a MOD_ALPHA_SOURCE
            threshold easier without guessing at the value range in view.
            New SENS_ROI_NORMALIZE (default False): when True, additionally
            re-centres each sens_* panel (not sens_cv_*, a linear ratio) so
            the ROI's own max becomes log10 = 0 instead of the whole-mesh
            max, right before that panel's block file is written --
            display-only, the .npz output and MOD_ALPHA_SOURCE evaluation
            are unaffected. simrc_coef/simrc_corr are diagnosed (min/max
            printed) but never renormalised by this switch, per explicit
            request -- no experience yet with tuning SimRC thresholds.
            New helper _roi_free_mask() (module scope, cached): resolves
            the ROI membership mask once per run and is reused across all
            sens_*/simrc_* panels; degrades gracefully (printed warning,
            ROI diagnostic skipped) if mesh/region geometry can't be read.
            Simplified the panel-selection interface per user request ("set
            panels to plot by a list of sources and one blanking option;
            determine the other settings from these"): MOD_ALPHA_SOURCE was
            already the one blanking option (2026-09-25). MOD_QC was a
            second, separate on/off switch that had to be kept in sync with
            MOD_STATS_WHAT by hand; it is now the special "best" entry in
            MOD_STATS_WHAT itself (default MOD_STATS_WHAT gained "best" as
            its first entry, preserving the previous MOD_QC=True default),
            handled by the existing QC code path (section 7) and skipped in
            the per-statistic loop (section 8). MOD_QC and MOD_STATS are
            still set (derived: MOD_QC = "best" in MOD_STATS_WHAT;
            MOD_STATS = bool(set(MOD_STATS_WHAT) - {"best"})) purely so
            every downstream use of those two names is unchanged. Turning
            either off is now just editing the one list (drop "best", or
            set MOD_STATS_WHAT = [] for neither). Scope note: MOD_NROWS/
            MOD_NCOLS (governs the MOD_SLICES grid per panel, an unrelated
            axis to "which panels") and the COMPUTE_SENS/COMPUTE_SIMRC/
            COMPUTE_COV/BOOTSTRAP_VAR .npz-computation switches were left
            untouched by design -- both control things beyond what a single
            "what to plot" list can safely imply (grid size has no relation
            to len(MOD_STATS_WHAT); the COMPUTE_* flags also gate what is
            saved to the .npz regardless of whether it is ever plotted).
2026-10-07  Claude Sonnet 5.5 (Anthropic)
            Vertical sections are now configured in MOD_SLICES itself, as
            dict(kind="plane", point=[x, y] km, strike=azimuth deg,
            dip=90); the default list ends with a SW-NE (strike 45) section
            through the model origin. New helper _plane_spec_km_to_m()
            converts such entries (km -> m) in _plot_slice(); other kinds
            still go through fem.resolve_slice_positions and the original
            order is kept. The section uses the same limits as the other
            slices: along-strike range = MOD_XLIM x MOD_YLIM projected onto
            the strike (whole mesh if either is None; optional per-entry
            xlim in km), depth range = MOD_ZLIM; horizontal axis in model
            km. Requires the updated femtic_viz.py (vertical "plane"
            panels, 2026-10-07). Also fixed a missing comma in the default
            MOD_STATS_WHAT that silently merged "sens_median_an" and
            "sens_cv_an" into the non-existent key
            "sens_median_ansens_cv_an" (neither panel was plotted).
2026-10-11  Claude Sonnet 5.5 (Anthropic)
            New optional block MOD_BH (step (9)): 1-D resistivity-depth
            profiles at borehole positions, plotted from the ensemble
            statistics (avg, med, percentiles), the individual members
            ("ensemble", drawn with opacity alpha) and the best member
            ("best"). MOD_BH is a list of dicts, analogous to MOD_SLICES
            (horizontal position as model-local km or CRS-tagged
            (value, "latlon"/"utm"), depths in km, plus a "what" list);
            an empty list switches the block off. The borehole element
            search is done once per borehole and reused for every
            statistic and every member, so sampling the whole ensemble
            costs one array lookup per member. Shares MOD_PLOT_FORMAT,
            MOD_DPI, MOD_CLIM (x-range), the font sizes, MOD_DEPTH_KM,
            MOD_OCEAN/MOD_OCEAN_RHO and the UTM-origin resolution of the
            slice figures; step (5) now also runs when only MOD_BH is
            set. Sampled profiles are exported to an .npz. AI-generated
            code -- review before production use.
2026-10-11c Claude Sonnet 5.5 (Anthropic)
            MOD_BH: "n_random" / "seed" keys draw N sites at random from a
            "sites" template; "sigma1" / "sigma2" in "what" draw the
            1-/2-sigma quantile pairs (P15.87/P84.13, P2.28/P97.72 of the
            members, computed directly, independent of PERCENTILES). The
            default MOD_BH entry now draws the ensemble at alpha=0.05
            underneath the median and the 1-sigma quantiles. AI-generated
            code -- review before production use.
2026-10-11b Claude Sonnet 5.5 (Anthropic)
            MOD_BH: (1) new "sites" key -- a template entry expanded to one
            borehole per site of MOD_SITE_DAT ("all" or a list of names);
            MOD_BH_PER_FIG pages many panels over several figures and
            MOD_BH_NCOLS = None now means up to 4 columns. (2) Depth is
            z positive downward (axis increases downward, values above the
            datum are negative), same as the curtain panels. (3) The mesh
            is read by fem.read_femtic_mesh only (the femtic_viz copy was
            removed); the old x/y swap is no longer applied by default and
            is an option, MOD_MESH_SWAP_XY (None = femtic default). This
            also makes _roi_free_mask() read the mesh in the same axis
            convention as the plots. AI-generated code -- review before
            production use.
2026-10-20  Claude Sonnet 5.5 (Anthropic)
            "best" figure title now has a second line naming the member
            (directory, iteration, nRMS), via a new figure_title argument of
            _plot_slice() passed on to fviz.plot_model_slices. AI-generated
            code -- review before production use.
2026-10-20d Claude Sonnet 5.5 (Anthropic)
            Per-member best nRMS written to NRMS_CSV (sorted, with status)
            and plotted as a histogram (MOD_NRMS_HIST, MOD_NRMS_HIST_FILE,
            MOD_NRMS_BINS). AI-generated code -- review before use.
2026-10-20c Claude Sonnet 5.5 (Anthropic)
            New user setting RESULTS_DIR (default <ENSEMBLE_DIR>/results/);
            results .npz, "best" figure, stats_plots/ and borehole outputs
            now default to it. AI-generated code -- review before use.
2026-10-20b Claude Sonnet 5.5 (Anthropic)
            Best-nRMS member also saved in the results .npz: <P>_best (vector),
            <P>_best_member, <P>_best_file, <P>_best_iter, <P>_best_nrms.
            AI-generated code -- review before production use.
2026-10-27  Claude Sonnet 5.5 (Anthropic)
            Optional reference model. New settings MOD_REF_FILE (block file
            on the MOD_MESH mesh; None = off), MOD_REF_SLICES, MOD_REF_BH,
            MOD_REF_LEVELS, MOD_REF_STYLE, MOD_REF_LABEL. Slices: the
            reference is drawn as iso-resistivity lines on the best panel and
            on every MOD_STATS panel (femtic_viz.plot_model_slices,
            reference_*). Boreholes: dashed "ref" line (MOD_BH_STYLE["ref"]),
            added to every MOD_BH panel unless the entry has ref=False, or
            listed in "what"; also saved as ref_<name> in the borehole .npz
            (header: reference_file). A missing or wrong-mesh reference is
            reported and switched off, the run continues. New MOD_VERT_EXAG
            (default None = unchanged behaviour): vertical exaggeration of the
            ns / ew / plane panels from real axis units, also for
            MOD_DISPLAY_COORDS="latlon", where MOD_EQUAL_ASPECT alone does not
            act. Needs the 2026-10-27 femtic_viz.py. AI-generated code --
            review before production use.
2026-10-27b Claude Sonnet 5.5 (Anthropic)
            Plot-only mode. New settings PLOT_ONLY (default False),
            PLOT_ONLY_NPZ (None = ENSEMBLE_RESULTS) and PLOT_ONLY_TEMPLATE.
            With PLOT_ONLY=True, sections (1)-(4b) (member scan, statistics,
            sensitivity / SimRC, covariance, writing the .npz and the nRMS
            table) are replaced by reading the existing results .npz; the
            variables the plotting sections use are rebuilt from it (members
            with their nRMS, ensemble matrix, avg / var / err / med / mad /
            percentiles, qdiff_*, *_boot, sens_*, simrc_*; the percentile
            levels come from the file; missing avg ... mad / prc are
            recomputed from the members) and sections (5)-(9) run unchanged:
            "best" panel, MOD_STATS_WHAT panels, MOD_ALPHA_SOURCE blanking,
            boreholes (with the reference model, MOD_VERT_EXAG etc.), and the
            nRMS histogram from NRMS_CSV (also searched next to the .npz).
            The template block file is the best member's own file as stored
            in the .npz, or PLOT_ONLY_TEMPLATE when that is gone (results
            moved to another machine); the "best" panel is then drawn from the
            stored best vector. The .npz is never rewritten. In this mode the
            default MOD_STATS_WHAT lists the sens / simrc / bootstrap panels
            regardless of the COMPUTE_* / BOOTSTRAP_VAR flags (keys not in the
            file are skipped with a message) and their MOD_STATS_STYLE entries
            are always defined. The full-run code path is unchanged (figures
            and .npz identical to the previous version, tested). The block
            "(1) ... (4b)" is indented under "else:" of "if PLOT_ONLY:".
            AI-generated code -- review before production use.
2026-10-27c Claude Sonnet 5.5 (Anthropic)
            Fallback for a missing block file. New setting ITER_FALLBACK
            (default True). If resistivity_block_iter<N>.dat of a member's
            best-nRMS iteration N does not exist, the member's model is taken
            from the best iteration that has a block file (iteration > 0,
            lowest nRMS among those with a file, ties -> lower iteration;
            usually N-1) instead of dropping the member; NRMS_MAX is applied
            to that iteration's nRMS, and the member enters the ensemble (and
            its sensitivity file, SENS_H5_PATTERN) with that iteration. Logged
            per member; status "accepted_fallback" in NRMS_CSV, counted in
            the nRMS histogram legend (the histogram treats every status
            starting with "accepted" as accepted). Without a usable
            alternative the member is still "no_model_file". ITER_FALLBACK=
            False restores the previous behaviour. With nothing missing the
            results are identical to the previous version (tested).
            AI-generated code -- review before production use.
2026-10-28  Claude Sonnet 5.5 (Anthropic)
            The MOD_ALPHA_SOURCE mask (blank / fade) is no longer applied to
            the sensitivity panels themselves (sens_*, simrc_*): shading a
            sensitivity map by sensitivity is circular, and the unmasked map
            shows where the threshold cuts. New MOD_ALPHA_EXCLUDE (tuple of
            key prefixes, default ("sens_", "simrc_"); () restores the old
            behaviour of masking every statistic panel). All other panels and
            the best panel (MOD_ALPHA_QC) are masked as before.
            AI-generated code -- review before production use.
2026-10-29  Claude Sonnet 5.5 (Anthropic)
            MOD_BH: new "heatmap" item for the "what" list -- a density
            heat map of the ensemble behind the other borehole items. At
            every depth level the members' log10(rho) are histogrammed
            (_bh_heatmap) and drawn with pcolormesh (resistivity on the
            log x axis, depth down); one shared colour bar per figure.
            New settings MOD_BH_HEAT_BINS (int, or list of log10(rho)
            edges; per-entry "heat_bins"), MOD_BH_HEAT_NORM ("fraction":
            fraction of the members per bin, "row_max": each depth scaled
            to its maximum), MOD_BH_HEAT_CMAP, MOD_BH_HEAT_SCALE ("linear" |
            "sqrt" | "log" colour scale), MOD_BH_HEAT_VMIN, MOD_BH_HEAT_VMAX
            (explicit limits show as arrows on the colour bar; a log scale
            leaves empty bins blank), MOD_BH_HEAT_CBAR, and
            MOD_BH_STYLE["heatmap"] (cmap and pcolormesh keywords,
            overriding MOD_BH_HEAT_CMAP, default Greys). The bins span the panel's xlim (entry "xlim",
            MOD_BH_XLIM, 10**MOD_CLIM) or, when none is set, the range of
            the members; members outside it are not shown (fractions
            still refer to all valid members). Auto colour maximum
            (MOD_BH_HEAT_VMAX = None) = 99th percentile of the non-zero
            fractions of the figure, so that levels with a single value in
            every member (ocean, fixed regions) do not wash out the rest.
            "heatmap" can be combined with "ensemble", "med", "sigma1", ...
            (drawn on top of it) or used alone. The borehole .npz gets
            heat_<name> (n_levels x n_bins fractions) and
            heat_edges_<name> (log10 edges), and the header the number of
            bins ("heat_bins") and the keys' unit text ("heat_unit").
            Nothing changes unless "heatmap" is listed in a MOD_BH entry
            (default entries unchanged). AI-generated code -- review
            before production use.
2026-10-31  Claude Sonnet 5.5 (Anthropic)
            New ENS_MODEL_SOURCE ("converged" default | "perturbed"): the
            ensemble can be built from each member's PERTURBED REFERENCE
            (ENS_PERTURBED_FILE, default "referencemodel.dat" -- the RTO
            prior draw femtic_rto_prep.py writes per member) instead of its
            converged model resistivity_block_iter<N>.dat. Everything
            downstream (statistics, covariance, slices, "best" panel,
            boreholes, heat maps) then describes the prior ensemble. The
            member set is unchanged (still chosen from the converged
            inversion: NRMS_MAX, ITER_FALLBACK), so prior and converged
            ensembles compare like for like. The base, unperturbed reference
            (MOD_REF_FILE) is drawn as before. ENSEMBLE_PREFIX gets
            ENS_PERTURBED_SUFFIX ("_perturbed") so the results .npz, nRMS
            table, figures and .npz keys do not overwrite those of the
            converged run; the .npz stores <P>_model_source and
            <P>_model_file_name, PLOT_ONLY reads them (older files: converged),
            and the borehole .npz header gets "ensemble_source". COMPUTE_SIMRC
            is switched off in this mode (models vs converged responses);
            COMPUTE_SENS (sensitivities of the converged inversion) is not.
            A missing file skips the member ("no_perturbed_file" in
            NRMS_CSV); a symbolic link (shared, unperturbed -- e.g.
            resistivity_block_iter0.dat without MOD_START_FROM_PERTURBED) or
            zero spread is reported as a warning. With the default the
            script behaves as before. AI-generated code -- review before
            production use.
2026-11-02  Claude Sonnet 5.5 (Anthropic)
            Heat maps of the converged AND the perturbed models with a
            common colour bar (same options as femtic_ens_plot.py).
            (1) ENS_MODEL_SOURCE = "both": the run (prefix, statistics,
            slices, results .npz) is the converged run, and each member's
            perturbed reference (ENS_PERTURBED_FILE) is loaded in addition
            (a member lacking it is skipped, "no_perturbed_file"); MOD_BH
            then draws every borehole for both ensembles (heat map, "ensemble"
            lines, avg / med / percentiles / sigma, "best"), converged and
            perturbed side by side in one figure with ONE colour bar
            (MOD_BH_HEAT_FIGURE = "combined"), or as two figures
            ("separate"); the perturbed profiles go to
            <MOD_BH_FILE>_perturbed.npz. The perturbed matrix is stored in
            the results .npz as <P>_ens_perturbed, so PLOT_ONLY can draw
            "both" too. (2) New MOD_BH_HEAT_SHARE_SCALE (default False = one
            colour scale per figure, as before; True = ONE scale -- bin edges,
            colour limits, colormap -- for all figures of the run).
            (3) New MOD_BH_HEAT_SCALE_FILE / MOD_BH_HEAT_SCALE_IO ("auto" |
            "read" | "write"): the resolved colour scale is saved as JSON and
            read back by other runs (a converged and a perturbed run, other
            ensembles, femtic_ens_plot.py -- same file format), so their heat
            maps share the colour bar; every key of the file is optional.
            With the defaults the output is unchanged (the borehole .npz
            header gains "colour_scale"). AI-generated code -- review before
            production use.
2026-11-06  Claude Sonnet 5.5 (Anthropic)
            "Directory scan report" appended to femtic_ens_post_summary.md
            (the file utl.write_param_summary writes; its return value gives
            the path): every scanned directory that is not in the ensemble,
            with a reason key (no_cnv_file, cnv_unreadable,
            cnv_no_iterations, rejected_nrms, no_model_file,
            no_perturbed_file) and a detail text, counts per reason, the
            members accepted via ITER_FALLBACK, and glob matches that are not
            directories. Unlike NRMS_CSV (which has no row for directories
            without a usable convergence file) it accounts for every
            scanned directory. Not written in PLOT_ONLY mode (nothing is
            scanned). If the summary cannot be appended to, the report goes to
            femtic_ens_post_scan_report.md instead. The selection of members
            itself is unchanged. Follow-up the same day: the report said
            "255 directories scanned" for an ensemble numbered 0..255
            without saying which one was missing. It now always shows the
            number of glob matches (directories scanned + matches that are
            not directories, e.g. a broken symbolic link) and has a
            "Directory numbering" part: it reads the number after
            ENSEMBLE_NAME in every matching name and lists numbers in the
            expected range with no entry at all, numbers matched only by a
            non-directory, numbers matched by several names (e.g. X and
            X_restart) and names without a number. New optional
            ENSEMBLE_INDEX_RANGE = (first, last), default None = the range
            found in the names (which cannot show a missing first or last
            member). AI-generated code -- review before production use.

2026-11-08  Claude Sonnet 5.5 (Anthropic)
            Split into a computing script and plotting scripts. This
            script keeps the member scan, the statistics, the sensitivity /
            SimRC / covariance / bootstrap calculations, the results .npz,
            the nRMS CSV and the parameter summary with the directory scan
            report. Moved out: the "best" and statistics slice panels (and
            MOD_ALPHA_SOURCE blanking, the reference-model lines, ROI and
            origin/site handling) -> femtic_ens_plot_slices.py; the borehole
            profiles and heat maps (MOD_BH*) -> femtic_ens_plot_bh.py; the
            nRMS histogram -> method "nrms" of femtic_data_misfit.py; the
            PLOT_ONLY mode -> the results-file reader
            femtic.read_ensemble_results() that these scripts use. Reusable code went to femtic.py (Section 6c) and
            femtic_viz.py (build_scan_report / append_scan_report are now
            femtic.py functions, shared with femtic_ens_repair.py). All MOD_*
            plotting settings, MOD_STATS_WHAT, PLOT_ONLY* and MOD_NRMS_* are
            removed from this script; MOD_OCEAN stays (block-file reader).
            The .npz additionally holds <P>_nrms_table (member, best iter,
            nRMS, status of EVERY scanned member that has an nRMS, i.e. also
            the rejected ones) and <P>_nrms_max, so that the misfit
            histogram needs no CSV. The statistics and keys written are
            otherwise unchanged.
            New option ENS_SUBSAMPLE_N (+ ENS_SUBSAMPLE_SEED,
            ENS_SUBSAMPLE_SUFFIX): draw N members at random, without
            replacement, from the accepted members (after NRMS_MAX /
            ITER_FALLBACK) and compute everything from them; the drawn rows
            are stored in the .npz (<P>_subsample_idx, _subsample_seed,
            _subsample_n_accepted), the nRMS table keeps every scanned member
            (accepted members that were not drawn get the status
            "accepted_not_drawn"). The parameter summary is now written to
            ENSEMBLE_DIR (out_dir=ENSEMBLE_DIR, as in femtic_ens_repair.py)
            instead of next to the script. AI-generated code -- review
            before production use.

2026-11-11  Claude Sonnet 5.5 (Anthropic)
            The member directories are searched for the convergence file
            with fem.find_cnv_file() (names of CNV_FILE tried in order,
            then ignoring case); the scan report is unchanged. Needs the
            femtic.py of the same date. AI-generated code -- review before
            production use.

2026-11-15  Claude Sonnet 5.5 (Anthropic)
            Sensitivity storage options and cell volumes.
            SENS_KIND is now "both" | "raw" | "volume_normalised"
            ("volume_normalized" is accepted as a spelling of the last).
            "raw" and "volume_normalised" behave as before (one kind read,
            same .npz key names). "both" reads both /model/sensitivity
            datasets of every member, aggregates each of them with the
            same _na/_an pipelines and stores both sets; to keep them apart
            every key then carries a suffix: "_cum" (raw = sum|J|) or "_vn"
            (volume_normalised), e.g. <P>_sens_mean_an_cum,
            <P>_sens_mean_an_vn, <P>_sens_cv_na_vn. A member is used for
            "both" only if both datasets could be read and mapped, so the
            two sets always rest on the same members. New .npz keys:
            <P>_cell_volume (n_free, volume of every free block in m^3,
            same order as <P>_ens), <P>_sensitivity_kinds and
            <P>_sensitivity_key_suffixes (which kinds are stored and with
            which key suffix; deliberately NOT named <P>_sens_*, because
            femtic.read_ensemble_results() reads every <P>_sens_* key as a
            float array). The volumes are summed from the mesh in the first
            usable results_iter<N>.h5 (new fem.read_h5_block_volumes(), which
            also checks raw / volume_normalised against them) and mapped to
            the free parameters like a sensitivity vector. New switch
            SENS_STORE_VOLUMES (default True; only used with COMPUTE_SENS).
            The module variable sens_matrix is replaced by the dict
            sens_matrices (kind -> (n_members, n_free)). Needs the
            femtic.py of the same date. AI-generated code -- review before
            production use.

2026-11-15 (b)  Claude Sonnet 5.5 (Anthropic)
            Every stored sensitivity is normalised to its max, and the
            ranges are stored. The key "mean_raw" (plain ensemble mean) was
            the one key in the kind's native units and, for the raw kind,
            ranged far above 1 (log10 > 0); it is now divided by the max of
            the ensemble mean, the divisor of the *_an keys, so it equals
            mean_an (key kept for older plot settings). The scale and the
            native ranges that were divided out are stored: new .npz keys
            <P>_sensitivity_scale (n_kinds,), <P>_sensitivity_native_range
            (n_kinds, 5, 2: [min, max] of the native mean / median / min /
            max / std over the free blocks), <P>_sensitivity_range_stats,
            <P>_sensitivity_member_max (n_kinds, n_used: each member's own
            max, the divisor of *_na) and <P>_sensitivity_member_rows; all
            printed per kind. The run also lists the keys that are still
            above 1: max_an (and, for skewed ensembles, std_an / median_an),
            because all _an statistics share one divisor (max of the mean)
            so that they stay comparable -- the comment under SENS_KIND said
            "log10 <= 0" for all of them, which was not right. All other
            keys unchanged. A results file from before this date has
            mean_raw in native units and none of the new keys; the plot
            script handles both. Needs the femtic.py and
            femtic_ens_plot_slices.py of the same date. Tested on synthetic
            results only. AI-generated code -- review before production
            use.

2026-11-15 (c)  Claude Sonnet 5.5 (Anthropic)
            One normalisation, done right before storing; the "_na" and
            "_an" versions are gone. Per sensitivity kind the ensemble
            statistics mean / median / min / max / std are taken of the
            sensitivity in its native units (no per-member normalisation),
            and each one is divided by ITS OWN max over the free blocks just
            before it is stored (as log10, so each peaks at exactly 0); cv
            = std / mean stays a ratio. New key names: <P>_sens_mean,
            _median, _min, _max, _std, _cv (plus _cum / _vn with
            SENS_KIND = "both"); removed: all <P>_sens_*_na, <P>_sens_*_an
            and <P>_sens_mean_raw (it equalled mean_an since (b)). Stored
            ranges: <P>_sensitivity_native_range (n_kinds, 5, 2: native
            [min, max] of the five statistics over the free blocks; the max
            is the divisor, native value = 10**key * max) and
            <P>_sensitivity_range_stats; the keys <P>_sensitivity_scale,
            _member_max and _member_rows of (b) are dropped (they served
            only the _an / _na divisors). Every stored statistic is now <= 1
            (log10 <= 0) by construction, which the "_an" set was not
            (max_an, std_an used the max of the mean as common divisor).
            Consequence: the statistics no longer share a divisor, so
            comparing them (e.g. max against mean) needs the stored ranges.
            Needs the femtic.py and femtic_ens_plot_slices.py of the same
            date (the plot side still reads files with the old keys).
            Tested on synthetic results only. AI-generated code -- review
            before production use.
2026-11-15 (d)  Claude Sonnet 5.5 (Anthropic)
            New statistic: the difference to the prior model,
            <P>_diff_prior = model(ens) - model(prior) per free parameter in
            log10(Ohm.m), SIGNED (positive = the ensemble is more resistive;
            the absolute value is left to the plotting script). Settings:
            COMPUTE_PRIOR_DIFF (default True), PRIOR_DIFF_STAT ("mean" or
            "median" of the ensemble), PRIOR_DIFF_SOURCE ("reference": the
            unperturbed block file PRIOR_DIFF_FILE, default
            <ENSEMBLE_DIR>/templates/referencemodel.dat; "perturbed": the
            same statistic of the members' perturbed references, needs
            ENS_MODEL_SOURCE = "both"; "auto" (default): reference if usable,
            else perturbed). Also stored: <P>_prior (the prior model, log10)
            and <P>_diff_prior_info (stat, source kind, text). A prior that is
            missing or has another free-parameter count gives a message and no
            keys; nothing else changes (the other keys and the figures are as
            before). The plotting side reads the keys with the femtic.py of
            the same date ("diff_prior", "abs_diff_prior" in MOD_STATS_WHAT).
            Tested on synthetic results only. AI-generated code -- review
            before production use.
2026-11-22  Claude Sonnet 5.5 (Anthropic)
            New statistics: the percentile-pair spreads of the iter0 models
            and their ratio to the converged ones. For every QDIFF_PAIRS
            entry: <P>_qdiff0_<lo>_<hi> = |P_hi - P_lo| of the perturbed
            references (ENS_PERTURBED_FILE, the iter0 / prior draw) of the
            accepted members, and <P>_qratio_<lo>_<hi> = <P>_qdiff_<lo>_<hi>
            / <P>_qdiff0_<lo>_<hi>, i.e. the spread at iterX over the spread
            at iter0, X = the best-nRMS iteration of each member (the model
            that enters <P>_ens). A ratio below 1 = the data narrowed the
            ensemble, near 1 = the prior is what is left. Settings:
            COMPUTE_QDIFF_ITER0 (default True), QRATIO_MIN_ITER0 (ratio is
            NaN where the iter0 spread is not larger than this). Needs
            ENS_MODEL_SOURCE = "both" (with "converged" or "perturbed" there
            is only one of the two ensembles: a message, no keys). Also
            stored: <P>_qratio_info (text). Helper _iter0_spread_ratio().
            Nothing else changes (the other keys and the figures are as
            before). The plotting side reads the keys with the femtic.py and
            femtic_ens_plot_slices.py of the same date. Tested on synthetic
            results only. AI-generated code -- review before production use.
2026-11-22 (b)  Claude Sonnet 5.5 (Anthropic)
            The contents of the results .npz just written (every key with
            shape, type and meaning) are printed after "Results saved"
            (if OUT) and appended to femtic_ens_post_summary.md
            (fem.print_results_contents(), fem.append_results_contents(),
            femtic.py of the same date). The list is read back from the
            file, so it shows what was really stored (e.g. which optional
            keys are present). Nothing else changes. AI-generated code -- review before production use.
2026-12-04  Claude Sonnet 5.5 (Anthropic)
            ENS_MODEL_SOURCE can be a LIST (or a string) of "converged",
            "perturbed", "initial", "reference", "both" (= converged +
            perturbed) and "all"; the old strings behave as before.
            New: "initial" = each member's starting model (ENS_INITIAL_FILE,
            default resistivity_block_iter0.dat) -> <P>_ens_initial
            (+ <P>_initial_file_name); a member lacking it is skipped
            ("no_initial_file"); a symbolic link (the shared template)
            gives a note. "reference" = the unperturbed reference model
            (ENS_REFERENCE_FILE, None = PRIOR_DIFF_FILE) -> <P>_reference
            (+ <P>_reference_file_name); an unusable file is reported and
            left out, the run goes on. <P>_stored_models lists what the file
            holds. The run's ensemble (<P>_ens) is the first of converged,
            perturbed, initial in the list; without "converged" the prefix
            gets ENS_PERTURBED_SUFFIX / ENS_INITIAL_SUFFIX ("_initial", new)
            and COMPUTE_SIMRC is switched off. The prior difference and the
            iter0 spread/ratio need "converged" and "perturbed" in the list
            (as with "both"). New helper _parse_model_sources(). The default
            stays "both", so a run without a change writes the same keys as
            before (+ <P>_stored_models). The plotting side reads the keys
            with the femtic.py of the same date. Tested on synthetic
            members only. AI-generated code -- review before production use.

    This script targets FEMTIC's current HDF5 output layout only.
    AI-generated code -- review before production use.
```
