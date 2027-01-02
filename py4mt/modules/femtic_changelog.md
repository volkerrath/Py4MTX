# femtic -- changelog

Change history of `femtic.py` and its readme `femtic_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2027-01-02  Claude Sonnet 5.6 (Anthropic)

New column_surface_m() (exact ground surface of a vertical line).
sample_boreholes() profiles carry surface_m, the .npz header z_surface_m.
AI-generated; review before use.

## 2026-12-29  Claude Sonnet 5.6 (Anthropic)

`locate_control_weights` follows FEMTIC-DABIC: beta is the value of `WEIGHT_OF_DISTORTION`;
the original FEMTIC layout (beta after alpha) is kept as a comment. The earlier version of this day would
have overwritten the second value of `TRADE_OFF_PARAMETER` (target RMS in DABIC).
`femtic.py`: new `locate_control_weights` and `set_control_weights` (alpha and distortion weight in control.dat).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_readme.md`)

### Changelog (2026-12-04, b) --- `MOD_ALPHA_SOURCE` with several conditions
- New `parse_alpha_expression()`, `alpha_expression_names()`,
  `alpha_from_expression()` and `format_alpha_expression()`: the blanking /
  fading condition of the slice plot scripts may combine comparisons with
  `and` / `or` (`and` binds tighter, parentheses, `&` / `|` accepted). Per
  comparison the alpha is that of `alpha_from_condition()`; `and` takes the
  smaller, `or` the larger alpha (for `"blank"` plain logic). The fade width
  may be a number or a dict `{name: width, "default": width}`.
- `parse_alpha_source()` and `alpha_from_condition()` are unchanged (single
  comparison); one comparison gives the same alpha through the new functions
  (compared bit for bit). Used by `femtic_ens_plot_slices.py`, `_profile.py`
  and `_map.py` of the same date.
- Tested on synthetic arrays (435 checks: logic against boolean evaluation of
  random expressions, fade combination, NaN, syntax errors) and by running the
  script block with the drawing stubbed. AI-generated; review before use.

### Changelog (2026-12-04) --- initial and reference models of the results `.npz`
- `read_ensemble_results()` returns `initial` (initial models of the members,
  row for row as `ens`, or `None`), `reference` (the unperturbed reference
  model, or `None`), `initial_file`, `reference_file` and `stored_models` (the
  kinds of model the file holds); `model_source` may now be `"initial"`. They are
  written by `femtic_ens_post.py` with `ENS_MODEL_SOURCE` as a list
  (`["all"]`, `["converged", "initial", "reference"]`, ...).
- `RESULTS_KEY_DOC` / `results_key_doc()` describe `<P>_ens_initial`,
  `<P>_initial_file_name`, `<P>_reference`, `<P>_reference_file_name`,
  `<P>_stored_models`; the directory scan report knows `no_initial_file`.
- `select_ensemble_source()` keeps `initial` / `reference` when the perturbed
  models are drawn alone, updates `stored_models`, and names the held models in
  its error message. Needs `femtic_ens_post.py` of the same date for the new keys;
  files without them read as before. Tested on synthetic results only.
  AI-generated; review before use.

### Changelog (2026-12-02, c) --- colour-scale norm "count"
- `heat_scale_check()` / `heat_scale_defaults()` accept the colour-scale norm
  `"count"` (members per bin). The profile dicts of `sample_boreholes()` and the
  `"pert"` dict of `borehole_second_source()` carry `n_ens` (number of members
  of the histogram; `None` without one), from which `femtic_viz.heat_display()`
  makes the counts (fraction x `n_ens`). The `.npz` still holds the fractions.
  Other norms and the profile arrays are unchanged. Needs `femtic_viz.py` of the
  same date. Tested on synthetic data only. AI-generated; review before use.

### Changelog (2026-12-02, b) --- log(pdf) density plot of the boreholes
- `heat_scale_check()` / `heat_scale_defaults()` accept the colour-scale norm
  `"pdf"` (fraction per unit log10 rho; a display option, the `.npz` keeps the
  fractions). `sample_boreholes()`: optional log-spaced levels below `z_top` with
  the entry keys `per_decade` (int levels per decade) and `z_first` (km, default
  0.0001) instead of the fixed `dz`; the profile dicts carry `depth_top` (m) for
  the logarithmic depth axis (`femtic_viz` `depth_scale = "log"`). Entries
  without `per_decade` sample as before. Needs `femtic_viz.py` of the same date.
  Tested on synthetic data only. AI-generated; review before production use.

### Changelog (2026-12-02) --- density isolines in the borehole figures
- New borehole draw key `"isolines"` (`MOD_BH` `what` list of
  `femtic_ens_plot_bh.py`): the ensemble density drawn as contour lines, an
  alternative to the heat map (`"heatmap"`) and the member curves
  (`"ensemble"`). Either density key makes `sample_boreholes()` compute the
  per-depth histogram; the `.npz` arrays (`heat_<name>`, `heat_edges_<name>`) are
  the same, and the header `keys` of the borehole list the density items drawn.
- New `BOREHOLE_DENSITY_KEYS`. Changed: `borehole_expand_what()`,
  `borehole_second_source()`, `borehole_npz_entry()` (new keyword
  `density_keys`, default `("heatmap",)`), `sample_boreholes()` (a failed
  histogram drops both density keys), docstring of `heat_scale_init()`.
  Entries without `"isolines"` behave as before. Needs `femtic_viz.py` of the
  same date. Tested on synthetic data only. AI-generated; review before
  production use.

### Changelog (2026-11-26, b) --- script settings in km
- All user settings of the scripts are km, UTM coordinates too; the library API
  stays in metres. New `check_km()`, `utm_km_to_m()`, `pos_km_to_m()`,
  `KM_LIMIT`, `KM_LIMIT_RANGE`, `UTM_KM_LIMITS`, `KmUnitError`.
- Changed: `km_to_m()` / `lim_km_to_m()` refuse values that look like metres;
  `slices_km_to_m()` also converts UTM positions, `point` / `p1` / `p2`,
  `z_top` / `z_bot` and per-panel limits; `plane_point_km_to_m()` /
  `plane_spec_km_to_m()`, `polylines_km_to_m()` and `borehole_resolve_xy()`
  take UTM in km; `expand_site_templates()` returns UTM km;
  `sample_boreholes()` raises for a borehole given in metres instead of
  skipping it.
- **Own code that calls these functions with UTM metres must pass km.** Needs
  the scripts of the same date.
- Tested on synthetic files only. AI-generated (Claude Sonnet 5.5, Anthropic);
  review before production use.

### Changelog (2026-11-26) --- several runs in the single-model plot scripts
- For the rewritten `femtic_mod_plot_slice.py`, `femtic_mod_plot_bh.py` and
  `femtic_mod_plot_3d.py`.
- `resolve_model_files()`: new `base_dir`; `results_iterN.h5` entries; the run label is
  taken from the absolute directory (a run given as `"."` was labelled `"."`); a block
  file reached twice is listed once; a label is no longer given to two runs.
- New `anchor_path()`, `find_run_file()`, `model_output_stem()`,
  `sample_model_boreholes()`, `model_style_keys()` (section "Models of a single-model
  script"). No other function changed.
- Tested on synthetic files only. AI-generated (Claude Sonnet 5.5, Anthropic); review
  before production use.

### Changelog (2026-11-22, b) --- contents of a results file
- New `RESULTS_KEY_DOC`, `results_key_doc()`, `npz_inventory()`, `results_contents_md()`,
  `results_contents_text()`, `print_results_contents()` and `append_results_contents()`
  (see "Contents of a results file"). The scripts that write or read a results `.npz`
  append the list to their `<script>_summary.md`; `femtic_ens_post.py`,
  `femtic_ens_plot_slices.py` and `femtic_ens_plot_bh.py` also print it. No existing
  function changed.
- Tested on synthetic `.npz` files (87 tests in `test_femtic_results_contents.py`; the
  key names are taken from the source of `femtic_ens_post.py`, so a key without a
  description fails a test). Not on results of a real run. AI-generated (Claude Sonnet
  5.5, Anthropic); review before production use.

### Changelog (2026-11-22) --- spread at iter0 and the ratio iterX / iter0
- `femtic_ens_post.py` of the same date (its changelog 2026-11-22) stores, per
  `QDIFF_PAIRS` entry, `<P>_qdiff0_<lo>_<hi>` (the percentile-pair spread of the
  iter0 / perturbed models), `<P>_qratio_<lo>_<hi>` (= `qdiff / qdiff0`, iterX
  over iter0, X = the best-nRMS iteration of each member) and `<P>_qratio_info`.
  `read_ensemble_results()` returns the arrays as `res["qiter0"]` (keys
  `"qdiff0_15_9_84_1"`, `"qratio_15_9_84_1"`, ...; `{}` for older files; a key of
  the wrong length is ignored with a message) and the text as
  `res["qiter0_info"]`; `res["qdiff"]` still holds the converged `qdiff_*` only.
  `ensemble_stat_map()` offers them under those names (not as resistivity-scale
  keys); `select_ensemble_source()` drops them when the perturbed models alone
  are drawn. Nothing else changed; files without the keys read as before.
- Needs `femtic_ens_post.py` and `femtic_ens_plot_slices.py` of the same date.
  Tested on synthetic results (reader, a file without the keys, a wrong-length
  key, stat map, source swap); not on your data. AI-generated (Claude Sonnet
  5.5, Anthropic); review before production use.

### Changelog (2026-11-20, b) --- invalid data in `observe.dat`: `drop` or `mark`
- `edi_list_to_observe_dat(..., invalid="drop"|"mark", invalid_se=-1.0,
  invalid_sentinel=1e30)`.  FEMTIC uses a datum only if its error is `> 0` (negative
  error = "not used", manual), so a component can be switched off without leaving out
  the frequency: `"mark"` writes it with `invalid_se` (value 0.0 if it was not
  finite); `"drop"` (default, as before) leaves the frequency out.  Non-finite
  *errors* now also drop the frequency (before, `nan` could be written, which FEMTIC
  cannot read).  Z / Z_err above `invalid_sentinel` (1e32 markers) are invalid; before,
  they were written as huge valid numbers.  The returned dicts have `n_dropped` and
  `n_marked`.
- `_bootstrap_mt_derived` and `_mt_rhoa_phase_from_Z` (used by `read_observe_dat` and
  `observe_to_site_viz_list`) passed the error as `scale` to numpy, which raises for a
  negative value: they now do not perturb a component with an error `<= 0` or
  non-finite.
- `summarise_observe_dat` reports `n_data_used` (errors `> 0`) next to `n_data_total`.
- `mt_data_processor.py`: `OBS_INVALID`, `OBS_INVALID_SE`.
- Tests: `test_data_proc_freq_ft.py`, class `TestObserveInvalid` (drop, mark, zero and
  negative errors, 1e32 markers, custom marker, validation, readers, `modify_data`);
  also run end to end through the script with injected invalid data.  AI-generated
  (Claude Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-20) --- two errors in `edi_list_to_observe_dat()` fixed
- **Error scale**: for site dicts with `err_kind="var"` (the default of
  `data_proc.load_edi`) the impedance variances were converted to SI with the unit
  factor `c = mu0 * 1e3 = 1.2566e-3` instead of `c**2`, so the standard deviations
  written to `observe.dat` were too large by `1/sqrt(c)` = 28.2.  The `"std"` case
  was correct.  Now variances are scaled with `c**2`, standard deviations with `c`.
- **Imaginary errors**: real-valued `Z_err` was cast to complex, so the errors of
  Im(Z) were written as 0.  Real errors stay real; the same value is used for the
  real and the imaginary part.
- Checked against the processed data: maximal relative deviation of the data and the
  errors in `observe.dat` about 5e-9 (tests in `test_data_proc_freq_ft.py`, class
  `TestObserve`: var and std, Im error not 0, dummy-VTF layout).
- **`observe.dat` files made earlier with this function have wrong errors (28.2 times
  too large for var-kind dicts, Im errors 0 for real-valued errors); write them again.**
- `mt_data_processor.py` now writes `observe.dat` directly (token `observe` in
  `OUT_FILES`, optionally with the dummy VTF stations).  AI-generated (Claude
  Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-15) --- block volumes from `results_iterX.h5`
- New `read_h5_block_volumes(h5_path, *, check_sensitivity=True, rtol=1e-4,
  out=True)` (Section 6a, after `read_results_model`). FEMTIC does not write
  the volume of a resistivity block, but `results_iterX.h5` holds the mesh
  (`/model/mesh/node_coords`, `/model/mesh/elem_nodes`) and the
  `/model/element_block_map`, so the function sums `tet_volumes()` per block.
  Returns a dict: `volume` (`(nBlocks,)`, m^3, in the index space of the
  `/model/sensitivity/*` datasets, fixed blocks included, 0 for a block without
  elements), `n_elem`, `n_blocks`, `n_empty`, `n_unassigned` (elements with a
  block index outside `0..nBlocks-1`, not counted) and `check`.
- `check`: when both `/model/sensitivity/raw` and `.../volume_normalised` are
  present, `raw / volume_normalised` is compared with the mesh volumes for all
  blocks where both are positive; the dict holds `n_compared`, `max_rel_dev`
  (`max |raw/vn/vol - 1|`), `ratio_median` and `ok` (`max_rel_dev <= rtol`).
  A failed check only prints a WARNING. A constant `ratio_median != 1` points to
  a unit difference between the two; a varying ratio to an element-block map that
  is not in the index space of the sensitivity datasets (e.g. a permuted
  `blockID`).
- Only tetrahedral meshes (first four columns of `elem_nodes` are the
  vertices, 0-based). `ValueError` for inconsistent mesh arrays (wrong shape,
  node indices out of range, element counts that differ), `KeyError` if the mesh
  or the block map is missing, `FileNotFoundError` for a missing file.
- Used by `femtic_ens_post.py` (`SENS_STORE_VOLUMES`, `.npz` key
  `<P>_cell_volume`), which maps the result to the free parameters with the same
  function as the sensitivities. No existing function changed.
- Tested against an in-memory `h5py` stand-in only (`h5py` was not installed
  where this was written): consistent file, unit mismatch, missing sensitivity,
  datasets of different length, bad node indices, bad element count, 3-column
  connectivity, missing file, and inside a full run of `femtic_ens_post.py` on a
  synthetic ensemble. Not yet run against a real `results_iterX.h5`: the
  `check` line it prints is the test on real data. AI-generated (Claude
  Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-15, b) --- raw or volume-normalised sensitivity in the plot scripts
- `femtic_ens_post.py` (`SENS_KIND = "both"`) stores the sensitivity statistics
  of both kinds, with the key suffix `_cum` (raw) / `_vn` (volume_normalised);
  a single kind keeps the plain keys. The plot side needs to know which keys a
  file holds and to turn a name like `sens_mean` into the right key:
- `read_ensemble_results()` also returns `sens_kinds` (list of
  `"raw"` / `"volume_normalised"`) and `sens_suffixes` (`["_cum", "_vn"]`, or
  `[""]` for one kind), read from `<P>_sensitivity_kinds` /
  `<P>_sensitivity_key_suffixes`; both are `None` for results files from before
  this date. `ensemble_stat_map()` names the kind in the description of a
  suffixed `sens_*` key. Everything else it returns is as before.
- New: `resolve_sens_stat(name, available, *, stored_kinds, stored_suffixes,
  kind="auto")` -> `(key, note)`. An available name is used as it is (a plain
  name of a single-kind file is checked against `kind`; a file that does not
  record its kind is used as it is, with a note if a kind other than `"auto"`
  was asked for); a plain name that exists only with suffixes takes the suffix
  of `kind` (`"auto"` = `SENS_KIND_DEFAULT_BOTH` = volume_normalised); anything
  else gives `key=None`, with a note when the reason is a kind the file does
  not hold. Helpers: `normalise_sens_kind()` (`None` -> `"auto"`,
  `"volume_normalized"` accepted, `ValueError` otherwise),
  `strip_sens_suffix()`, constants `SENS_KIND_SUFFIX`, `SENS_KIND_SPELLING`,
  `SENS_KIND_DEFAULT_BOTH`.
- Used by `femtic_ens_plot_slices.py` (`MOD_SENS_KIND`). Tested on synthetic
  results only (single-kind raw / volume_normalised, both, file without the
  kind keys, subsample file): resolution rules, mismatch refusals, and the plot
  script's panel list / blanking / names with the drawing stubbed out. AI-generated
  (Claude Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-15, c) --- one normalisation, ranges of the sensitivity statistics
- `femtic_ens_post.py` now takes the ensemble statistics of the native
  sensitivity and divides each (`mean`, `median`, `min`, `max`, `std`) by **its
  own max** over the free blocks just before storing it (log10, each peaks at
  0); `cv = std / mean` stays linear. The keys are `sens_{mean,median,min,max,
  std,cv}` (+ `_cum` / `_vn` for a file with both kinds). The two versions
  `sens_*_na` / `sens_*_an` and `sens_mean_raw` are gone.
- `read_ensemble_results()` returns `sens_ranges = {kind: {stat: (min, max)}}`,
  the native [min, max] over the free blocks of each statistic (read from
  `<P>_sensitivity_native_range` / `<P>_sensitivity_range_stats`; `NaN` where
  there is none); native value of a stored key = `10**key * max`. `None` for
  results files from before this date. (The structure with `scale`,
  `member_max` and `member_rows` of the intermediate delivery earlier the
  same day, `py4mt_femtic_sens_norm_ranges_20261115.zip`, is replaced; files
  written by that version are read with `sens_ranges = None` semantics only
  where the new keys are missing.)
- `resolve_sens_stat()` maps the dropped names: `sens_<stat>_an[_cum|_vn]`
  asked of a new file is read as the plain statistic (note: same statistic,
  divided by its own max), `_na` gives `None` with a note; a new plain name
  asked of an OLD file is read from its `_an` key (note: there all statistics
  were divided by the max of the mean). `ensemble_stat_map()` descriptions name
  the kind of a suffixed key. `parse_alpha_source()`'s error example is now
  `'sens_median > -3.'`.
- Needs `femtic_ens_post.py` and `femtic_ens_plot_slices.py` of the same date.
  Tested on synthetic results only (old-format files written by the previous
  post script included). AI-generated (Claude Sonnet 5.5, Anthropic); review
  before production use.

### Changelog (2026-11-15, g) --- difference to the prior model
- `femtic_ens_post.py` of the same date (its changelog (d)) stores
  `<P>_diff_prior` = model(ens) - model(prior) in log10(Ohm.m), **signed**,
  with `<P>_prior` and `<P>_diff_prior_info`.
  `read_ensemble_results()` returns them as `res["diff_prior"]`,
  `res["prior"]`, `res["diff_prior_info"]` (`None` for older files, and for a
  `diff_prior` whose length is not the number of free parameters, which is
  ignored). `ensemble_stat_map()` offers two plot names: `"diff_prior"` (the
  stored array) and `"abs_diff_prior"` (`abs()` of it: the post script stores
  no absolute value). Neither is a resistivity-scale key. The description
  names the statistic and the prior, e.g. "log10 mean(ens) - prior
  (reference), signed". `select_ensemble_source()` drops all three when the
  perturbed models alone are drawn (the difference belongs to the converged
  ensemble). Nothing else changed; files without the keys read as before.
- Needs `femtic_ens_post.py` and `femtic_ens_plot_slices.py` of the same date
  for the keys and the styles. Tested on synthetic results (reader, stat map,
  source swap, a file with a wrong-length key, a real drawing run);
  not on your data. AI-generated (Claude Sonnet 5.5, Anthropic); review before
  production use.

### Changelog (2026-11-15, f) --- point markers in km
- New `markers_km_to_m(markers)` (Section 6c, after `polylines_km_to_m`): the
  km scripts keep the `depth`, `depth_err` and `max_dist` of a `MOD_MAP_MARKERS`
  entry in km; `femtic_viz.plot_model_slices(map_markers=...)` wants metres
  (it now draws markers with a depth on the vertical sections too, see its
  readme, "Point markers"). The function multiplies those three keys by 1000
  and passes everything else through; the input is not modified.

### Changelog (2026-11-15, e) --- `alpha_outside` fades
- Documentation only. The `kind="profile"` entry takes one more key that passes
  through `resolve_slice_positions()`: `fade_km` (km, default 2.0). Outside the
  stretch between its two defining points the fault's opacity now falls
  linearly to `alpha_outside` over `fade_km` instead of stepping to it (like
  `alpha_mode="fade"`); `0` = the abrupt step of (d). Handled by `femtic_viz.py`
  of the same date, see its readme, "Limit to the defining points". No code
  change in `femtic.py`.

### Changelog (2026-11-15, d) --- fault limited to its defining points
- Documentation only. The two keys `limit_km` and `alpha_outside` of a
  `kind="profile"` slice entry (fault from two surface points) pass through
  `resolve_slice_positions()` like `overlay` and `panel`; the resolved plane
  spec already carries the end points as `p1_model` / `p2_model`, which
  `femtic_viz.py` (same date) uses to draw the part of the fault between the
  points as given and the rest fainter. See the `femtic_viz.py` readme, "Fault
  planes". No code change in `femtic.py`.

### Changelog (2026-11-12) --- fault plane from two surface points
- `resolve_pos_two_point_profile(..., dip=90.0)`: new keyword `dip`. The
  default (90) gives the vertical fence section exactly as before. With
  `0 < dip < 180`, `dip != 90`, the two end points define a **dipping plane**
  (a fault from two surface points and a dip): `strike` = azimuth p1 -> p2,
  `point` = midpoint of p1-p2 at depth `z_top`, the plane dips towards
  `strike + 90` (to the right of p1 -> p2; `dip = 180 - d` dips `d` degrees
  to the left), and the returned spec carries the down-dip range `ylim =
  [0, (z_bot - z_top) / sin(dip)]` (m, relative to `point`) instead of
  `zlim`. `dip` outside `(0, 180)` raises `ValueError`.
- `resolve_slice_positions()`: a `kind="profile"` spec may carry `dip` (it
  was ignored before; default 90 = as before); other keys such as `overlay`
  (see the `femtic_viz.py` readme, "Fault planes") pass through. The verbose
  output names the dip direction of a dipping profile.
- Slice specs may also carry `panel=False` (passes through unchanged): with
  `overlay` the fault trace is then drawn in all the other slices without a
  fault panel of its own (`femtic_viz.py`, "Fault planes"; works in
  `plot_model_slices` and `plot_ensemble_slices`).
- Nothing else changed. Needs the `femtic_viz.py` of the same date for the
  overlay. Tests: `test_femtic_fault_plane.py`. AI-generated (Claude Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-11) --- polylines for the slice plots
- New `polylines_km_to_m()` (Section 6c, next to `plane_spec_km_to_m()`):
  converts the km `MOD_POLYLINES` dict of `femtic_ens_plot_slices.py` to the
  metre dict of `femtic_viz.plot_model_slices(polylines=...)`. Model-local
  points: x, y, z km -> m; `(pts, "utm")`: only z km -> m (E, N are UTM
  metres); `(pts, "latlon")`: only z km -> m (degrees stay); `max_dist` and
  `z_range` km -> m. The UTM / latlon -> model-local conversion itself is done
  by `plot_model_slices`, which knows the zone and the origin.
- No existing function was changed. Needs the `femtic_viz.py` of the same
  date (see its readme, "Polylines" and "Intersection of two slices").
  AI-generated (Claude Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-09) --- plane `point` in latlon / utm / model
- `plane_spec_km_to_m()` accepts a CRS-tagged `point`: `([lon, lat, z],
  "latlon")`, `([E, N, z], "utm")` (UTM metres) or `([x, y, z], "model")`
  (km), z in km and depth positive down; the new helper
  `plane_point_km_to_m()` does the conversion. The tagged UTM / latlon forms
  need the new keyword arguments `zone`, `northern`, `origin_E`, `origin_N`
  (a ValueError says so when they are missing). Plain `[x, y(, z)]` lists
  and all other behaviour are unchanged.
- `plane_spec_km_to_m()` also converts an optional spec `ylim` (down-dip
  range of a dipping plane, km relative to `point`); the default along-strike
  range of a vertical plane now uses the resolved point.
- Needs the `femtic_viz.py` of the same date for dipping planes (see its
  readme). AI-generated (Claude Sonnet 5.5, Anthropic); review before
  production use.

### Changelog (2026-11-08) --- ensemble results, reference model, borehole sampling
- New Section 6c (code moved out of `femtic_ens_post.py` and generalised so
  the plot scripts can share it): `read_ensemble_results`,
  `ensemble_stat_map`, `resolve_results_template`, `write_nrms_table`,
  `read_nrms_table`, the km/m helpers, the alpha helpers
  (`parse_alpha_source`, `alpha_from_condition`, `write_alpha_block`),
  `resolve_origin_and_sites`, `ReferenceModel`, `roi_free_mask`,
  `BoreholeMesh`, `expand_site_templates`, `sample_boreholes` with the
  `borehole_*` and `heat_scale_*` helpers, and `build_scan_report` /
  `append_scan_report`. Constants `STATS_AIR_RHO`, `STATS_AIR_LOG10_THRESH`,
  `STATS_OCEAN_RHO`, `DEFAULT_PERCENTILES`.
- `read_ensemble_results` also returns `nrms_table`, `nrms_max`,
  `perturbed_file` and `subsample` (the random-draw bookkeeping written by
  `femtic_ens_post.py` with `ENS_SUBSAMPLE_N`).
- No existing function was changed.
- Later the same day: new `resolve_model_files()` (section "Models of a
  single-model script" above), for the batch option of
  `femtic_mod_plot_slice.py` / `femtic_mod_plot_bh.py`. The plot scripts that
  read the results file are now `femtic_ens_plot_slices.py`,
  `femtic_ens_plot_bh.py` and, for the nRMS histogram, `femtic_data_misfit.py`
  (a separate `femtic_ens_plot_misfit.py` was merged into it).

### Changelog (2026-10-28)
- Documentation only, no change to `femtic.py`: in "Related modules and
  scripts", the CLI summary script is now listed as
  `femtic_summarize_model.py` (renamed from
  `femtic_summarize_model_cells.py` by Claude Sonnet 5.5 (Anthropic),
  2026-10-28, via the interim name `summarize_model.py`). The old row text (delegates to
  `summarise_model_file()`, self-contained fallback) no longer described the
  script, which parses the files itself and does not import `femtic.py`.
  The older changelog entries below keep the former name, as it was then.

### Changelog (2026-06-22)
- **v5 (anisotropic) resistivity-block format support** added throughout.
  The v4 format (isotropic-only, 6 columns per region line) is fully
  backward-compatible; format is auto-detected at file-open time with no
  change to any call sites.

  New helpers:
  - `_detect_block_format(line)` — sniffs a region line and returns `"v4"` or
    `"v5"` based on whether the second token is a small integer anisotropy
    type (0/1/2) followed by a float.
  - `_parse_region_line_v4(line)` — renamed core of the original
    `_parse_region_line`; returns the 6-tuple `(ireg, rho, lo, hi, n, flag)`.
  - `_parse_region_line_v5(line)` — returns a full dict for v5 region lines,
    covering all three anisotropy sub-types mirroring the C++ reader logic:
    - type 0 (ISO, 6 cols): `ireg, 0, rho, rho_lo, rho_hi, flag`
    - type 1 (TI, 12 cols): adds `rhoXX, rhoYY, strike, dip, rho_lo, rho_hi,
      fix_rhoXX, fix_rhoYY, fix_strike, fix_dip`
    - type 2 (GA, 16 cols): additionally `rhoZZ, slant, fix_rhoZZ, fix_slant`
  - `_format_region_line_v5(d)` — inverse formatter for all three sub-types.
  - Module-level constants `_ANISO_ISO = 0`, `_ANISO_TI = 1`, `_ANISO_GA = 2`.

  Updated functions (all backward-compatible):
  - `_parse_region_line(line, fmt="v4")` — now dispatches on `fmt`; v5 returns
    the same 6-tuple with `rho = rhoXX` and `n = 1.0`.
  - `_infer_ocean_present(line, fmt="v4")` — passes `fmt` through.
  - `read_model()` — auto-detects format; prints `fmt=` in info line;
    otherwise identical interface and return type.
  - `summarise_model_file()` — auto-detects format.
  - `insert_model()` — for v5 files, preserves all per-block anisotropic
    fields verbatim for fixed blocks; for free anisotropic (TI/GA) blocks,
    scales rhoYY and rhoZZ by the same ratio as rhoXX so relative anisotropy
    is maintained.
  - `_read_resistivity_block_struct()` — auto-detects; stores `fmt` and
    `region_lines_raw` in the returned struct to enable lossless v5 round-trips.
  - `_write_resistivity_block_struct()` — uses `region_lines_raw` to
    reconstruct v5 lines; falls back to v4 writer when `fmt == "v4"`.
  - `read_resistivity_block()` — auto-detects; for v5 files returns extra keys
    `fmt`, `region_aniso_type`, `region_rhoYY`, `region_rhoZZ`,
    `region_strike`, `region_dip`, `region_slant` (all shape `(nreg,)`).
  - `write_resistivity_block()` — parameter `fmt` renamed `float_fmt`; new
    keyword-only parameter `block_fmt="v4"|"v5"` selects the output format,
    plus optional `region_rhoYY`, `region_rhoZZ`, `region_aniso_type`,
    `region_strike`, `region_dip`, `region_slant`, `region_fix_flags`.

### Changelog (2026-06-10)
- Added `summarise_model_file(path, *, ocean=None, out=True)` — counts air,
  ocean, other-fixed, and free-parameter elements in a
  `resistivity_block_iterXX.dat`.  Reuses the existing `_parse_region_line`
  and `_infer_ocean_present` infrastructure; prints a formatted table when
  `out=True`; companion `_print_model_summary()` formats the table from a
  cached dict.  Inserted between `read_model` and `insert_model`.
- Added `summarise_observe_dat(path_or_parsed, *, out=True)` — reports sites,
  frequencies, data values per obs-type block (MT, VTF, PT) and global totals
  from an `observe.dat`.  Accepts a filesystem path or an already-parsed dict
  (avoids re-parsing when `read_observe_dat` has already been called); calls
  `read_observe_dat` with `compute_mt_derived=False, bootstrap_n=0` for speed.
  Companion `_print_observe_summary()` formats the table.  Inserted before
  `write_observe_dat`.
- Both functions are also exposed as standalone CLI scripts:
  `femtic_summarize_model_cells.py` and `femtic_summarize_observe_dat.py`.
- Updated: Overview, Key data-handling functions table, Related modules table.

### Changelog (2026-06-08)
- Promoted three geometry helpers from `femtic_mod_edit.py` into the
  mesh/geometry section (placed between `build_element_arrays` and
  `_rotation_matrix_zyx`):
  - `tet_volumes(nodes, conn)` — vectorised tetrahedral volume via scalar
    triple product; replaces the private `_tet_volumes` in mod_edit.
  - `build_region_geometry(nodes, conn, elem_region, free_idx)` — computes
    volume-weighted centroid and total volume for each free region; replaces
    the private `_build_region_geometry` in mod_edit.
  - `brick_mask(centroids, *, center, axes, angles_deg, convention)` —
    rotated rectangular prism containment test; parallel to `ellipsoid_mask()`
    with the same keyword-only signature and `convention` parameter.
- `femtic_mod_edit.py` now delegates to these functions; its private
  `_tet_volumes`, `_build_region_geometry`, `_rotation_matrix_zyx`,
  `_local_coords`, `_ellipsoid_mask`, and `_brick_mask` have been removed.
- Updated: Overview, Key data-handling functions table.

### Changelog (2026-05-24)
- Added Section 6b: site-list, observe.dat, and mesh-centre helpers moved
  from `femtic_mod_plot.py`: `read_site_position()`, `read_site_dat()`,
  `estimate_utm_origin()`, `_point_in_tet()`, `extract_borehole_log()`.
- `read_site_dat()` parses the `mt_make_sitelist.py` CSV format
  (name, lat, lon, elev, sitenum, easting, northing); replaces the old
  whitespace-format `site.dat` reader.
- `estimate_utm_origin()` kwarg renamed `sitelist_file` → `site_dat`;
  bounding-box path now calls `read_site_dat()` directly.
- Updated: Overview, Key data-handling functions table, Related modules table.

### Changelog (2026-04-13)
- z-convention documented and enforced consistently across all observe.dat
  interfaces: `_site_header_to_meta` now returns `elev_m = -xyz[2]`;
  `observe_to_site_viz_list` exposes `elev_m` in every site dict;
  `write_observe_dat` emits a `UserWarning` for positive site-header z values.
- Added `edi_list_to_observe_dat()`: converts a list of `data_proc.load_edi`
  dicts to a FEMTIC `observe.dat`, handling unit conversion (mV/km/nT → SI Ω),
  z-sign negation, missing coordinates, and all-NaN site skipping.
- Added `_edi_Z_to_observe_row()` private helper for per-frequency flat-row
  packing with correct var/std error handling.
- Added `_Z_MT_TO_SI` module constant (μ₀ × 10³).
- Added `edi-to-observe` CLI subcommand with `--xy-csv`, `--manufacturer`,
  `--err-kind`, `--freq-order`, and `--preamble` options.

### Changelog (2026-04-11)
- Section 2 (matrix/roughness tools) replaced by `from ensembles import ...`.
  All implementations now live in `ensembles.py`; `femtic.py` re-exports them
  for backward compatibility. `check_sparse_matrix` moved to `ensembles.py`.
- Module docstring updated to reflect FEMTIC-specific I/O focus.

### Changelog (2026-07-17) — scipy.sparse: matrix → array API
- Migrated from legacy `scipy.sparse` matrix classes to the array-equivalent
  API: removed unused `isspmatrix` import (`issparse` covers both matrix and
  array sparse types); updated the `scipy.sparse.spmatrix` type hint to
  `scipy.sparse.sparray` in `sample_precision_gaussian_gmrf`. No functional
  change.

### Changelog (2026-09-02) --- header-driven femtic.cnv parsing
- Added `read_cnv(source)`: reads a FEMTIC convergence file (`femtic.cnv`)
  by parsing its own header row (e.g. `Iter#  Retrial#  Alpha  Beta  Damp
  Roughness  Distortion  Misfit  RMS  ObjFunc`) into a name -> column-index
  map, instead of assuming fixed column positions. The `Beta`/`Distortion`
  columns only appear when distortion parameters are being inverted, which
  shifts every column after them (`RMS` at index 6 without distortion,
  index 8 with it) independently of the FEMTIC version number -- a
  4.3-with-distortion run has the same column layout as a typical 5.x run,
  not the same layout as plain 4.3.
- `get_nrms()` rewritten to use `read_cnv()` internally. It previously
  hardcoded `misft=nline[7]`, `nrmse=nline[8]` unconditionally (correct
  only for the with-distortion layout, silently wrong for
  without-distortion runs). Return values and the empty-file fallback
  (`(-1, 1e32)` with a printed message) are unchanged; a missing
  `femtic.cnv` still raises `FileNotFoundError` as before.
- Also removed a stray leftover `print(nline)` debug statement inside the
  old parsing loop, dropped along with the loop it lived in.
- `femtic_ens_post.py`'s inline best-iteration scan (previously its own
  `"4.3"`/`"5."` version-string switch on `nrms_col`, with the same
  distortion-blind bug) now calls `fem.read_cnv()` too -- see
  `femtic_ens_post_readme.md`'s matching changelog entry.

### Changelog (2026-09-02b) --- read_cnv columnar option
- Added `columnar` parameter to `read_cnv()` (default `False`, backward
  compatible -- return dict keys are unchanged unless requested). When
  `columnar=True`, an additional `"data"` entry is returned: a dict mapping
  each header column name to a 1-D `np.ndarray` of that column's values
  over the whole convergence history (row order preserved), e.g.
  `cnv["data"]["RMS"]` for the full nRMS trace, without having to loop
  over `"rows"` and pull one field out of each dict by hand -- convenient
  for convergence-curve plotting and similar whole-column access.

### Changelog (2026-09-07) --- read_cnv: case-insensitive, substring column matching

- `read_cnv()`'s header-row detection and column-name mapping previously
  required an exact, case-sensitive token match (header-row detection:
  literal `"RMS"` in the split tokens; column naming: the raw header
  token verbatim, e.g. `"Roughness"`). Both now use a case-insensitive
  **substring** test against a canonical pattern list
  (`_CNV_CANONICAL_PATTERNS`, e.g. `"rough"` -> `"Roughness"`, `"rms"` ->
  `"RMS"`, `"iter"` -> `"Iter"`, ...; also covers the ABIC/cross-gradient
  columns `LmdCG`/`CrossGra`/`MupdateMean`/`ABIC`). Header-row detection
  now requires both an "iter"-like and an "rms"-like token (either case),
  rather than the literal token `"RMS"`. A header token that matches no
  known pattern is kept verbatim (trailing `#` stripped), so a genuinely
  new future column is still captured rather than silently dropped. This
  guards against a header spelled or capitalised differently in a future
  FEMTIC version (e.g. `"roughness"` lower-case, or `"Rough"`
  abbreviated) silently breaking column identification the same way the
  original hardcoded-index bugs did.
- Prompted by three still-unmigrated callers (`femtic_ens_plot.py`,
  `femtic_ens_repair.py`, `femtic_lcurve_plot.py`) each retaining their
  own pre-`read_cnv()` hardcoded/version-switch or column-count column
  lookup, which is exactly the kind of column mismatch `read_cnv()` was
  built to eliminate. All three now call `fem.read_cnv()` directly and
  had their `FEMTIC`/`DISTORTION` config variables removed; see their
  own READMEs' 2026-09-07 changelog entries.

### Changelog (2026-09-08) --- sensitivity-ensemble support functions

Two new functions added to support `femtic_ens_post.py`'s new
`COMPUTE_SENS`/`COMPUTE_SIMRC` sensitivity diagnostics, which mitigate the
ambiguity that low RTO/GST ensemble spread can reflect either genuine
data control or a regularisation-collapsed null-space cell.

- Added `read_h5_sensitivity(h5_path, group=None, cumsens_key=..., 
  jacobian_key=..., error_key=..., normalize=False, out=True)`: reads or
  derives a per-free-parameter cumulative sensitivity vector from a
  `model_iterX.h5` file. Tries a precomputed 1-D `cumsens_key` dataset
  first; falls back to summing `|Jacobian|` columns from a 2-D
  `jacobian_key` dataset, optionally weighted by a 1-D `error_key`
  per-datum error vector (cf. Christiansen & Auken, 2012, *Geophysics*
  77, WB171, doi:10.1190/geo2011-0393.1; Oldenburg & Li, 1999,
  *Geophysics* 64, 403-416, doi:10.1190/1.1444545). **Schema is
  provisional** -- no `model_iterX.h5` writer exists elsewhere in the
  codebase yet, so every dataset name is a configurable argument rather
  than hardcoded; adjust once the actual FEMTIC HDF5 export settles (see
  "HDF5 archive schema compatibility with FEMTIC v5" -- open item).
- Added `collect_forward_response(result_files, site_file,
  data_kind="rhophas", out=True)`: flattens one ensemble member's
  calculated ("cal") forward response across whichever `result_XXX.txt`
  files exist for it (MT/VTF/PT) into a single 1-D vector plus a
  `(data_type, n_values)` manifest, via `get_femtic_data()`. Used to
  build a per-member forward-response ensemble for the "SimRC"
  ensemble-native sensitivity measure (Bobe, Keller & Van De Vijver,
  2021, *Geophysical Prospecting*, doi:10.1111/1365-2478.13068), which
  needs no Jacobian at all -- it correlates the model ensemble directly
  against the forward-response ensemble.

Both are consumed by `femtic_ens_post.py`'s main scan loop; see
`femtic_ens_post_readme.md`'s matching 2026-09-08 entry for the full
pipeline (aggregation across members, the combined
`flag_null_space` diagnostic, `.npz` output keys, and `MOD_STATS`
plotting).

### Changelog (2026-09-11) --- iso-to-anisotropic resistivity-block conversion

Added by Claude Sonnet 5 (Anthropic), 2026-09-11. AI-generated code --
please review before production use.

- Added `convert_resistivity_block_to_anisotropic(model_file_in,
  model_file_out, *, aniso_regions=None, aniso_type=_ANISO_TI,
  rhoYY_ratio=1.0, rhoZZ_ratio=1.0, strike=0.0, dip=0.0, slant=0.0,
  fix_strike=True, fix_dip=True, fix_slant=True,
  fix_rho_from_flag=True, out=True)`: converts a v4 (isotropic-only)
  `resistivity_block_iterX.dat` into v5 (anisotropic) format, for use
  with anisotropy-capable FEMTIC builds. Reuses the existing
  `_parse_region_line_v4()` / `_format_region_line_v5()` / `_ANISO_*`
  infrastructure from the 2026-06-22 v5-format-support entry above
  rather than duplicating parsing/formatting logic.
  - Default (`aniso_regions=None`): pure format conversion -- every
    region is written as `aniso_type=0` (v5-isotropic) with the same
    resistivity, bounds, and fix flag as the input; the model is
    physically unchanged.
  - `aniso_regions=[...]`: additionally marks the given 0-based region
    indices as transverse-isotropic (`aniso_type=1`, default) or
    general anisotropy (`aniso_type=2`), using `rhoYY = rhoXX *
    rhoYY_ratio` (and, for general anisotropy, `rhoZZ = rhoXX *
    rhoZZ_ratio`) and the given rotation angles. With the defaults
    (`*_ratio=1.0`, angles `0.0`), marked regions stay numerically
    isotropic but are flagged as anisotropic cell types -- matching how
    the boundary regions in the shipped `FemticAniso.zip` anisotropic
    example are marked.
  - Raises `ValueError` on an already-v5 input file, an unsupported
    `aniso_type`, or an out-of-range region index in `aniso_regions`.
  - Also exposed as CLI subcommand `iso-to-aniso-block` (`--in`,
    `--out`, `--aniso-regions`, `--aniso-type`, `--rhoyy-ratio`,
    `--rhozz-ratio`, `--strike`, `--dip`, `--slant`, `--free-strike`,
    `--free-dip`, `--free-slant`).
  - Inserted immediately after `insert_model()`.
- **Verification**: run against the `Isotropic/resistivity_block_iter0.dat`
  / `Anisotropic/resistivity_block_iter0.dat` example pair shipped in
  `FemticAniso.zip` (32 boundary regions marked TI, matching the
  example). A field-by-field comparison of the parsed v5 structures
  showed the converted file is identical to the shipped anisotropic
  example, except for the air region's resistivity (1e9 in the
  isotropic source vs. 1e10 in the shipped anisotropic example) --
  an incidental difference specific to that demo file, not a format
  rule, so it is not reproduced automatically.
  - **Caveat**: the v5 region-line layout was reverse-engineered from
    the `FemticAniso.zip` example files and
    `Manual_Of_FEMTIC_Anisotropic.pdf` slides (not from FEMTIC's C++
    source), per the 2026-06-22 entry above. Please double-check
    against a fresh FEMTIC-anisotropic run before relying on it in
    production.
- Updated: `Key data-handling functions` table, `Overview`,
  `Command-line interface` section.

### Changelog (2026-09-13) --- results_iterX.h5 readers

Added by Claude Sonnet 5 (Anthropic), 2026-09-13, as the Python side of
merging FEMTIC's C++ `model_iterX.h5` + `data_iterX.h5` HDF5 output into one
`results_iterX.h5` per iteration (as sibling `/model`, `/data`, `/distortion`
groups; `/data` rows also gained `cal_re`/`cal_im` calculated-response
fields alongside the existing observed `re_val`/`im_val`/`re_err`/`im_err`).
This resolves the "HDF5 archive schema compatibility with FEMTIC v5" open
item that `read_h5_sensitivity()`'s 2026-09-08 entry (above) flagged: that
function's schema was provisional because no writer existed yet at the time.

- Added `read_results_model(source, *, out=True)`: reads the `/model` group
  -- metadata, `element_block_map`, `blocks`, mesh node/element arrays, and
  the two sensitivity datasets (`raw`, `volume_normalised`) when present.
- Added `read_results_data(source, *, out=True, decode_labels=True)`: reads
  the `/data` group's compound row array, plus (when `decode_labels=True`,
  the default) human-readable `datatype_name`/`component_name` string
  arrays derived from the new `RESULTS_H5_DATATYPE_NAMES`/
  `RESULTS_H5_COMPONENT_NAMES` lookup tables.
- Added `read_results_distortion(source, *, out=True)`: reads the
  `/distortion` group (site IDs, `param1..param4`, `isFixed`, and a decoded
  `type_name`); returns `None` when the run had no distortion estimation
  (there is no pre-2026-09-13 equivalent for this group).
- Added `read_results_hdf5(h5_path, *, out=True)`: the umbrella reader --
  opens the file once and returns `{"model":..., "data":..., "distortion":...}`,
  each `None` if that group is absent.
- All four transparently accept either a path or an already-open
  `h5py.File`/`h5py.Group` (the umbrella reader opens once and passes the
  handle to each sub-reader), and all four fall back to the older,
  standalone `model_iterX.h5`/`data_iterX.h5` layout (root-level content, no
  `/distortion`) when pointed at a pre-2026-09-13 file -- **except** that
  `read_results_data(decode_labels=True)` (the default) raises `KeyError` on
  such a file, since `cal_re`/`cal_im` cannot be reconstructed after the
  fact; pass `decode_labels=False` for observed-data-only access to old
  files.
- Updated `read_h5_sensitivity()` (2026-09-08 entry, above) now that the
  schema it called provisional is settled: `cumsens_key` now defaults to
  `"raw"` and is looked up automatically under `model/sensitivity` (in
  addition to the explicit `group` and the file root) even with
  `group=None`, so `read_h5_sensitivity("results_iter7.h5")` with no other
  arguments works against FEMTIC's own output; `error_key` now defaults to
  `"data_errors"` (plural, matching `jacobian.h5`'s real dataset name --
  the previous default, `"data_error"` singular, never matched any real
  file).
- **Verification**: h5py was not installable in the authoring environment
  (no network access), so this was tested against a minimal in-memory
  mock of h5py's `File`/`Group`/`Dataset`/`attrs` API surface rather than a
  real HDF5 file. Covered: the new combined-file schema end-to-end (model +
  data + distortion, including label decoding); both legacy fallback
  shapes; the `decode_labels=True` `KeyError` on old data files; and
  `read_h5_sensitivity()`'s new automatic `model/sensitivity` fallback plus
  the `jacobian.h5`-with-error-weighting path. One real bug was caught this
  way and fixed before it shipped: a legacy `data_iterX.h5` has a top-level
  DATASET literally named `data` (not a group), which the naive "does
  `h5["data"]` exist" check would have silently mis-detected as the new
  `/data` GROUP, only to fail confusingly several lines later when the
  reader tried to index into it like one -- `_h5_find_group()`'s group
  lookup now explicitly checks `isinstance(..., h5py.Group)` to rule this
  out. **Not yet re-verified against a real FEMTIC-written file on disk** --
  run `read_results_hdf5()` against an actual run's output as a final
  check; it prints a one-line summary of everything it found.
- Updated: module docstring changelog, `Overview` bullet list.

Author: Volker Rath (DIAS)

### Changelog (2026-10-08) --- configurable convergence file name
- `read_cnv(source, *, columnar=False, filename="femtic.cnv")` and
  `get_nrms(directory, filename="femtic.cnv")` accept a different file name
  (or a list/tuple of candidates; first existing wins). New helper
  `resolve_cnv_path(directory, filename)`. Defaults unchanged. AI-generated
  (Claude Sonnet 5.5, Anthropic); review before production use.

### Changelog (2026-11-11c) --- model source of the stand-alone borehole scripts
- New `ENS_MODEL_SOURCES = ("auto", "converged", "perturbed", "both")` and
  `select_ensemble_source(res, source="auto", *, out=True)`: applies the setting
  `ENS_MODEL_SOURCE` of `femtic_ens_plot_bh.py` / `femtic_ens_plot_bh_SV.py` to
  the dict of `read_ensemble_results()`. `"auto"` (or `None`) returns it
  unchanged; `"converged"` drops the perturbed models of a `"both"` file;
  `"perturbed"` makes them the ensemble (`avg`, `var`, `err`, `med`, `mad`,
  `prc` recomputed; `qdiff`, bootstrap, `sens` and SimRC dropped;
  `res["source_swapped"] = True`); `"both"` needs a `"both"` file. A choice the
  file cannot give raises a `ValueError` that says how the file was made. The
  input dict is not changed.
- Tests: `test_femtic_ens_source.py`, 17 cases. AI-generated (Claude Sonnet
  5.5, Anthropic); review before production use.

### Changelog (2026-11-11b) --- one way to find and read the convergence file
- New `CNV_DEFAULT_NAMES = ("femtic.cnv", "FEMTIC-DABIC.cnv")` and
  `cnv_names(names=None)`: a setting that is one name, a list of names or
  `None` (= the defaults) becomes a list (empty and repeated entries dropped).
- New `find_cnv_file(directory, names=None)` returns the first existing file
  of the list as a `Path`, or `None`; if no name exists exactly, the names are
  tried again ignoring upper / lower case. An absolute name is used as it is.
  `resolve_cnv_path()` returns that file, or the path of the first name.
- `read_cnv`, `get_nrms` and `resolve_model_files` (`cnv_name`) use the same
  finder; with no name given they now also find `FEMTIC-DABIC.cnv` (before:
  `femtic.cnv` only). A directory without any of the files gives a
  `FileNotFoundError` that names the candidates.
- New `read_cnv_last(source, filename=None)`: last row of the file as a dict
  (`row["Iter"]`, `row["RMS"]`, `row["Alpha"]`, ...), or `None` if there is no
  such file, no usable header or no data row.
- Scripts: all `femtic_*` scripts that read the file now have the setting
  `CNV_FILE = ["femtic.cnv", "FEMTIC-DABIC.cnv"]`. `femtic_ens_decomp.py`,
  `femtic_mod_math.py` and `femtic_mod_plot_slice.py` read the last row by
  column name instead of the fixed positions 0 / 8 (which fitted only the
  layout with distortion columns); `femtic_mod_plot_slice.py` no longer has
  `DISTORTION`. Readers catch `(ValueError, OSError)`.
- `CNV_DEFAULT_NAME` is kept (= first of the list).
- Tests: `test_femtic_cnv.py`, 19 cases. AI-generated (Claude Sonnet 5.5,
  Anthropic); review before production use.

### Changelog (2026-10-11) --- single mesh reader, optional x/y swap

`read_femtic_mesh()` is now the only mesh reader in the package: the copy
in `femtic_viz.py` was removed (that module wraps this one). New optional
`swap_xy` argument and module-level default `MESH_SWAP_XY = False`; the
swap that `femtic_viz` applied unconditionally since 2026-05-31 is now off
unless requested. Element lines require >= 5 columns (was 9). AI-generated
code -- review before production use.

### Changelog (2026-10-22) --- observe.dat station lines with owner / E-type columns, dummy VTF

Problem: `read_observe_dat` stopped with `expected 4 tokens, got 5` on an
observe.dat written for `OWNER_ELEMENT -1` (station line
`ID H-ID owner X Y`, dummy VTF stations with 0 frequencies, as written by
`femtic_add_dummy_vtf.py`).

- `read_observe_dat` parses station lines of 4, 5 or 6 tokens with the new
  helper `_parse_site_header_tokens` (columns per manual v4.3 slides 36-45).
  New keywords `site_header_layout`, `owner_column`, `elec_column`
  (automatic by default); parsed fields in `site["header"]`; the verbatim
  line is still in `site["site_header_line"]`.
- Zero-frequency (dummy) stations are accepted by the reader, writer,
  `modify_data`, `convert_observe_dat` and `summarise_observe_dat`
  (new `n_sites_empty`); `observe_to_site_viz_list` skips them by default.
- Fixed (existing behaviour, not only for the new layout):
  `_site_header_to_meta` read the tokens of a FEMTIC `ID H-ID X Y` line as
  `name x y z`, so `xyz` held `[H-ID, X_km, Y_km]`. For FEMTIC lines it now
  gives `xyz = [X*1000, Y*1000, nan]` and `elev_m = None`; the legacy
  `name x y z` layout is unchanged. Nothing in `ensembles.py`,
  `femtic_viz.py` or `femtic_rto_prep.py` uses `xyz` / `elev_m`.
- Fixed: `write_observe_dat` warned "positive z" for every FEMTIC station
  line with Y > 0 (4th token = Y). The check now applies to the legacy layout
  only.
- Fixed: `read_site_position` took tokens 3 and 4 as X and Y, so with an
  owner column it returned the owner type as x. It now reads the layout.
  (`femtic_rto_prep.py` uses it for the site position in the QC plots.)
- Clear error for the block keywords `APP_RES_AND_PHS` and `HTF` (still not
  supported by the reader).
- `modify_data_fcn` (legacy): station-line detection widened to 4-6 tokens.
- `femtic_viz._observe_to_site_list`: skips VTF/PT stations with 0
  frequencies.
- Unchanged: `ensembles.py`, `femtic_rto_prep.py`. `generate_data_ensemble`
  goes through `modify_data`, which keeps the station lines.
- Open point: `edi_list_to_observe_dat` writes the legacy `name x y z`
  station line, which does not match the manual's `ID H-ID X Y`. The reader
  accepts both; check whether FEMTIC itself accepts files written by that
  function.
- The E-type column is placed after the owner column, following manual
  slide 36. The manual examples for the dummy-VTF case (slides 56, 58) show
  only the owner column.

Tests: `femtic_observe_io_test.py`, 22 cases, all pass (they use the new
features, so none passes on the previous `femtic.py`). AI-generated (Claude Sonnet 5.5, Anthropic); review
before production use.

### Changelog (2026-11-29) --- "latlon" and "lonlat"
- A geographic CRS tag now states the order of the two numbers:
  `"latlon"` = `[lat, lon]`, `"lonlat"` = `[lon, lat]`. One shared definition:
  `util.geo_to_latlon()`.
- **Breaking:** `([lon, lat], "latlon")` in `p1` / `p2`, the plane `point`,
  polyline points and calibration-site `coords` was the old form; write
  `"lonlat"` (or reorder the numbers). This replaces the longitude-first
  statements in older entries below / above.
- `x0`, `y0` and borehole `x` / `y` are single numbers: both tags are
  accepted, `x` is the longitude and `y` the latitude, as before.
- A tagged position more than 30 deg of longitude from the central meridian of
  the survey's UTM zone raises `ValueError`. This catches exchanged latitude /
  longitude in most places, not everywhere (not where the two numbers are
  similar); for `y0` and borehole latitudes only the range of the latitude can
  be tested.
- `latlon_to_model(lat, lon, ...)` is unchanged. Needs `util.py` and
  `femtic_viz.py` of the same date.
- Tested on synthetic files only. AI-generated (Claude Sonnet 5.5, Anthropic);
  review before production use.

## From the module docstring (`femtic.py`)

```text
Modified: 2026-04-11 by Claude Sonnet 4.6 (Anthropic) — Section 2
    (matrix/roughness tools) now imported from ensembles.py rather than
    duplicated; femtic.py restricted to FEMTIC-specific I/O and conversion.
Modified: 2026-04-13 by Claude Sonnet 4.6 (Anthropic) — z-convention
    documentation and consistency fixes across observe.dat interfaces;
    added edi_list_to_observe_dat() and edi-to-observe CLI subcommand.
Modified: 2026-05-23 by Claude Sonnet 4.6 (Anthropic) — added model-local
    coordinate helpers: utm_to_model(), latlon_to_model(), parse_pos_crs(),
    resolve_pos_x(), resolve_pos_y(), resolve_pos_point(),
    resolve_slice_positions(); delegates geographic conversions to util.py.
Modified: 2026-05-24 by Claude Sonnet 4.6 (Anthropic) — added Section 6b:
    read_site_position(), read_site_dat(), estimate_utm_origin(),
    _point_in_tet(), extract_borehole_log(); moved from femtic_mod_plot.py.
Modified: 2026-05-28 by Claude Sonnet 4.6 (Anthropic) — fixed insert_model:
    template is now read fully into memory before the output file is opened,
    so in-place rewrites (template == model_file, e.g. referencemodel.dat)
    no longer truncate the template before it can be parsed.
Modified: 2026-06-08 by Claude Sonnet 4.6 (Anthropic) — promoted three
    geometry helpers from femtic_mod_edit.py into the mesh/geometry section:
    tet_volumes() (vectorised tetrahedral volume via scalar triple product),
    build_region_geometry() (volume-weighted centroids + volumes per free
    region), and brick_mask() (rotated rectangular prism containment test,
    parallel to ellipsoid_mask() with the same convention/keyword-only
    signature).
Modified: 2026-06-19 by Claude Sonnet 4.6 (Anthropic) — added
    resolve_pos_two_point_profile() helper and kind="profile" branch in
    resolve_slice_positions(): a vertical fence section is defined by two
    geographic/UTM/model-local endpoint positions; strike is derived
    automatically and the spec is converted to kind="plane" with dip=90.
Modified: 2026-06-10 by Claude Sonnet 4.6 (Anthropic) — added two summary
    helpers: summarise_model_file() counts air / ocean / other-fixed /
    parameter elements in a resistivity_block_iterXX.dat, reusing the
    existing _parse_region_line / _infer_ocean_present infrastructure;
    _print_model_summary() formats the table.  summarise_observe_dat()
    reports sites / frequencies / data-vector size per obs-type block from
    an observe.dat (accepts path or pre-parsed dict); _print_observe_summary()
    formats the table.  Both functions are also exposed as standalone CLI
    scripts: femtic_summarize_model_cells.py and
    femtic_summarize_observe_dat.py.
Modified: 2026-07-17 by Claude Sonnet 5 (Anthropic) — migrated from legacy
    scipy.sparse matrix classes to the array-equivalent API: removed unused
    isspmatrix import (issparse covers both matrix and array sparse types),
    and updated the scipy.sparse.spmatrix type hint to scipy.sparse.sparray
    in sample_precision_gaussian_gmrf(). No functional change; module
    already used csr_array/csc_array/coo_array internally.
Modified: 2026-09-08 by Claude Sonnet 5 (Anthropic) — added two functions
    supporting ensemble-level sensitivity diagnostics (mitigating the
    "low ensemble spread means well-resolved OR null-space" ambiguity in
    RTO/GST ensembles): read_h5_sensitivity() reads or derives a
    per-free-parameter cumulative sensitivity vector from a (schema-
    provisional) model_iterX.h5 file, either from a precomputed dataset
    or by summing |Jacobian| columns (optionally error-weighted), cf.
    Christiansen & Auken (2012), Geophysics 77, WB171,
    doi:10.1190/geo2011-0393.1; collect_forward_response() flattens one
    ensemble member's calculated ("cal") forward response across MT/VTF/
    PT result_XXX.txt files into a single vector, for building a
    per-member forward-response ensemble used by the "SimRC" ensemble-
    native sensitivity measure of Bobe, Keller & Van De Vijver (2021),
    Geophysical Prospecting, doi:10.1111/1365-2478.13068. Both consumed
    by femtic_ens_post.py's new COMPUTE_SENS/COMPUTE_SIMRC pipeline; see
    femtic_ens_post_readme.md.
Modified: 2026-09-11 by Claude Sonnet 5 (Anthropic) — added
    convert_resistivity_block_to_anisotropic(), a helper that converts a
    v4 (isotropic-only) resistivity_block_iterX.dat into v5 (anisotropic)
    format for use with anisotropy-capable FEMTIC builds. By default every
    region is re-written as v5 aniso_type 0 (isotropic) with the same
    resistivity, so the file is a pure format upgrade; optionally, selected
    region indices can be marked transverse-isotropic (type 1) or generally
    anisotropic (type 2) with caller-supplied rhoYY/rhoZZ ratios, rotation
    angles, and fix flags. Reuses the existing _parse_region_line_v4 /
    _format_region_line_v5 / _ANISO_* infrastructure (see the 2026-06-22
    changelog entry). Also exposed as CLI subcommand
    "iso-to-aniso-block". This code is AI-generated (Claude, Anthropic) and
    should be reviewed before production use.

    IMPORTANT CAVEAT: the anisotropic region-line layout below was
    reverse-engineered from the two example files and the manual slides
    shipped in FemticAniso.zip (Manual_Of_FEMTIC_Anisotropic.pdf), not from
    FEMTIC's own source code. Please double-check the written file against
    a fresh FEMTIC-anisotropic run (or against the Anisotropic/ example)
    before trusting it in production.
Modified: 2026-09-13 by Claude Sonnet 5 (Anthropic) — added Section 6a:
    read_results_model(), read_results_data(), read_results_distortion(),
    and the umbrella read_results_hdf5(), reading FEMTIC's new
    results_iterX.h5 (the C++ HDF5 output extension now merges the former
    model_iterX.h5 + data_iterX.h5 pair into one file, as sibling /model,
    /data, /distortion groups; /data rows also gained cal_re/cal_im
    calculated-response fields alongside the existing observed re_val/
    im_val/re_err/im_err). All four readers transparently fall back to the
    older, standalone model_iterX.h5/data_iterX.h5 layout (root-level
    content, no /distortion) when pointed at a pre-2026-09-13 file, EXCEPT
    that read_results_data(decode_labels=True) (the default) raises
    KeyError on such a file, since cal_re/cal_im cannot be reconstructed
    after the fact -- pass decode_labels=False for observed-data-only
    access to old files. This closes the "HDF5 archive schema
    compatibility with FEMTIC v5" open item read_h5_sensitivity()'s
    2026-09-08 entry pointed at: that function's schema was provisional
    because no writer existed yet; it now defaults to the settled
    /model/sensitivity/raw (or .../volume_normalised) location in
    results_iterX.h5 for the precomputed path, tried automatically even
    with group=None, and to jacobian.h5's real dataset name /data_errors
    (previously the placeholder "data_error", singular, which never
    matched any real file) for the derived-from-Jacobian fallback path.
    Tested against a minimal in-memory h5py-API mock (h5py itself was not
    installable in the environment this was authored in), covering: the
    new combined-file schema end-to-end; both legacy fallback shapes,
    including the case that actually needed the isinstance(..., h5py.Group)
    guard in _h5_find_group -- a legacy data_iterX.h5 has a top-level
    DATASET literally named "data" (not a group), which would otherwise be
    silently mis-detected as the new schema and fail confusingly several
    lines later; the decode_labels=True KeyError on old files; and
    read_h5_sensitivity()'s new automatic model/sensitivity fallback plus
    the jacobian.h5 path with error weighting. Not yet re-verified against
    a real FEMTIC-written file on disk -- run
    inspect_file()-style spot checks (or just read_results_hdf5() itself,
    since it prints a one-line summary of everything it found) against an
    actual run's output as a final check.
Modified: 2026-10-11 by Claude Sonnet 5.5 (Anthropic) -- read_femtic_mesh()
    is now the package's only mesh reader (femtic_viz.py's own copy was
    removed; it wraps this one). New optional x/y column swap: parameter
    ``swap_xy`` (None = module default ``MESH_SWAP_XY``, False), for meshes
    stored as x = northing, y = easting. Element lines now need only >= 5
    columns (id + 4 node ids), as the removed viz reader allowed.
    AI-generated code -- review before production use.
Modified: 2026-10-22 by Claude Sonnet 5.5 (Anthropic) -- observe.dat I/O
    now accepts the station-line layouts that FEMTIC uses with
    ``OWNER_ELEMENT -1`` / ``ELEC_FIELD -1`` in control.dat, including the
    dummy-VTF layout written by femtic_add_dummy_vtf.py
    (``ID  H-ID  owner  X  Y``, dummy stations with 0 frequencies).
    edi_list_to_observe_dat() (and the edi-to-observe CLI subcommand) now
    writes that FEMTIC station line (``ID H-ID [owner] [E-type] X_km
    Y_km``, IDs 1..N, positions converted m -> km) by default, instead of
    ``name x y z``; new keywords ``header_layout`` ("legacy" restores the old
    line), ``dummy_vtf``, ``site_type``, ``dummy_id_offset``, ``owner_type``,
    ``elec_type``, ``id_map_file``; returns the list of sites written; the
    block header counts the sites actually written (it counted all input
    sites before).
    Station lines of 4, 5 or 6 tokens are parsed by the new
    _parse_site_header_tokens(); read_observe_dat() gained the keyword
    arguments ``site_header_layout``, ``owner_column``, ``elec_column``
    (all default to automatic detection) and stores the parsed fields in
    ``site["header"]``. Header lines are still written back verbatim, so
    modify_data() / write_observe_dat() keep the extra columns.
    _site_header_to_meta() no longer mistakes H-ID / X / Y of a FEMTIC
    station line for x / y / z. write_observe_dat() only checks the sign of
    z for the legacy ``name x y z`` layout. read_site_position() no longer
    returns the owner type as x. Zero-frequency stations are accepted
    everywhere; observe_to_site_viz_list() skips them by default
    (``skip_empty``). Block keywords APP_RES_AND_PHS and HTF are still not
    supported but now give a clear error message.
    AI-generated code -- review before production use.
Modified: 2026-11-08 by Claude Sonnet 5.5 (Anthropic) -- new Section 6c,
    "Ensemble results, reference model and borehole sampling", moved here
    from femtic_ens_post.py when that script was split into a computing
    script (femtic_ens_post.py) and plotting scripts
    (femtic_ens_plot_slices.py / _bh.py, and the nRMS histogram, now method
    "nrms" of femtic_data_misfit.py). None of it reads
    module-level user settings; the former MOD_* globals are arguments.
    Results file: read_ensemble_results(), ensemble_stat_map(),
    resolve_results_template(), read_nrms_table(), write_nrms_table().
    Slice helpers: km_to_m(), lim_km_to_m(), slices_km_to_m(),
    plane_spec_km_to_m(), parse_alpha_source(), alpha_from_condition(),
    write_alpha_block(), resolve_origin_and_sites(), class ReferenceModel,
    roi_free_mask(), constants STATS_AIR_RHO / STATS_OCEAN_RHO /
    STATS_AIR_LOG10_THRESH. Boreholes: class BoreholeMesh,
    expand_site_templates(), sample_boreholes() and the borehole_*()
    helpers, heat_scale_defaults() / _check() / _read() / _write() /
    _init() (JSON colour-scale files, same format as before). Directory
    scan report: build_scan_report() / append_scan_report() (identical copies
    used to live in femtic_ens_post.py and femtic_ens_repair.py). Behaviour is
    unchanged apart from: the scale-file readers raise ValueError /
    FileNotFoundError instead of calling sys.exit().
    AI-generated code -- review before production use.
Modified: 2026-11-08 by Claude Sonnet 5.5 (Anthropic) -- Section 6c gained
    resolve_model_files(): turns "a block file, a list, a glob, or run
    directories + an iteration selector" into a list of models (file,
    label, iteration, nRMS from femtic.cnv). Used by femtic_mod_plot_slice.py
    and femtic_mod_plot_bh.py for batches of single-model figures. Nothing
    else changed. AI-generated code -- review before production use.
Modified: 2026-11-09 by Claude Sonnet 5.5 (Anthropic) -- plane_spec_km_to_m():
    the plane `point` may now be CRS-tagged, ([lon, lat, z], "latlon"),
    ([E, N, z], "utm") or ([x, y, z], "model") (new helper
    plane_point_km_to_m(); new keyword arguments zone / northern /
    origin_E / origin_N); an optional spec `ylim` (down-dip range of a
    dipping plane, km) is converted too, and the default along-strike
    range is still only derived for dip = 90 (the dipping-plane extent is
    computed in femtic_viz.plot_model_slices). Untagged points and all
    other behaviour unchanged. AI-generated code -- review before
    production use.
Modified: 2026-11-11 by Claude Sonnet 5.5 (Anthropic) -- new
    polylines_km_to_m() (next to slices_km_to_m / plane_spec_km_to_m):
    converts the MOD_POLYLINES dict of the km scripts (femtic_ens_plot_
    slices.py) to the metre dict that femtic_viz.plot_model_slices(
    polylines=...) takes. Nothing else changed. AI-generated code --
    review before production use.
Modified: 2026-11-11b by Claude Sonnet 5.5 (Anthropic) -- one way to find
    and read the convergence file: CNV_DEFAULT_NAMES (the candidate names,
    default ["femtic.cnv", "FEMTIC-DABIC.cnv"]), cnv_names(),
    find_cnv_file() (first existing candidate, then the same names
    case-insensitively; None if there is none) and read_cnv_last() (last
    row by column name). resolve_cnv_path(), read_cnv(), get_nrms() and
    resolve_model_files() now take the whole list when no name is given
    (before: "femtic.cnv" only) and a directory without any of the files
    gives a FileNotFoundError that names the candidates. A single name
    still works as before. AI-generated code -- review before production
    use.
Modified: 2026-11-11c by Claude Sonnet 5.5 (Anthropic) -- new
    select_ensemble_source(res, source): applies the setting
    ENS_MODEL_SOURCE ("auto" | "converged" | "perturbed" | "both") of the
    stand-alone borehole scripts to the dict of read_ensemble_results()
    (new constant ENS_MODEL_SOURCES). "auto" returns the dict unchanged.
    AI-generated code -- review before production use.
Modified: 2026-11-12 by Claude Sonnet 5.5 (Anthropic) -- dipping plane
    from two surface points (a fault). resolve_pos_two_point_profile()
    takes a new keyword `dip` (default 90 = vertical fence, output
    unchanged). With 0 < dip < 180 (dip != 90) the two end points define
    a DIPPING plane: strike = azimuth p1 -> p2, point = midpoint at depth
    z_top, dips towards strike + 90 (to the right of p1 -> p2; a dip of
    180 - d dips d degrees to the left), and the spec carries the
    down-dip range `ylim` = [0, (z_bot - z_top) / sin(dip)] instead of
    `zlim`. resolve_slice_positions() passes the `dip` key of a
    kind="profile" spec on (it was ignored before; default 90 = as
    before) and prints the dip direction in verbose mode. Nothing else
    changed. AI-generated code -- review before production use.
Modified: 2026-11-15 by Claude Sonnet 5.5 (Anthropic) -- new
    read_h5_block_volumes(h5_path): volume of every resistivity block,
    computed from the mesh stored in results_iterX.h5 (/model/mesh/
    node_coords, /model/mesh/elem_nodes, /model/element_block_map) with
    tet_volumes(); returned in the entry order of the /model/sensitivity/*
    datasets, so it can be mapped to the free parameters exactly like a
    sensitivity vector (femtic_ens_post.py _sens_to_free()). When both
    sensitivity datasets are present, raw / volume_normalised is compared
    with the mesh volumes as a consistency check (max. relative deviation
    and median ratio are returned and printed; a constant factor would
    point to a unit difference). Used by femtic_ens_post.py to store the
    cell volumes (<P>_cell_volume). No existing function changed.
    Tested only against an in-memory h5py stand-in (h5py is not installed
    where this was written). AI-generated code -- review before
    production use.
Modified: 2026-11-15 (b) by Claude Sonnet 5.5 (Anthropic) -- choice
    between the raw and the volume-normalised sensitivity on the plotting
    side. New: SENS_KIND_SUFFIX / SENS_KIND_SPELLING / SENS_KIND_DEFAULT_BOTH,
    normalise_sens_kind(), strip_sens_suffix(), resolve_sens_stat() (turns
    a sens_* name into the stored key for the wanted kind; a kind the file
    does not hold gives no key and a message). read_ensemble_results()
    additionally returns sens_kinds and sens_suffixes (the
    <P>_sensitivity_kinds / <P>_sensitivity_key_suffixes keys written by
    femtic_ens_post.py since 2026-11-15; None for older files);
    ensemble_stat_map() names the kind in the description of a suffixed
    sens_* key. Nothing else changed; for a results file with one kind or
    without the new keys all return values are as before. Tested on
    synthetic results only. AI-generated code -- review before production
    use.
Modified: 2026-11-15 (c) by Claude Sonnet 5.5 (Anthropic) -- the
    sensitivity statistics of femtic_ens_post.py are now stored as
    sens_mean / _median / _min / _max / _std (log10 of the statistic divided
    by its own max) and sens_cv (linear), no longer in the "_na" / "_an"
    versions. read_ensemble_results() returns sens_ranges (kind -> {stat:
    (min, max)}: the native ranges that femtic_ens_post.py stores as
    <P>_sensitivity_native_range / _range_stats; None for older files).
    resolve_sens_stat() reads a name of the dropped "_an" set as the plain
    statistic of a new file, and a new name of an OLD file from its "_an"
    key, each with a note; "_na" names give None and a note; choosing the
    kind no longer returns a note. New constant SENS_STAT_NAMES. Nothing
    else changed. Tested on synthetic results only. AI-generated code --
    review before production use.
Modified: 2026-11-15 (d), (e) by Claude Sonnet 5.5 (Anthropic) -- documentation
    only: the keys ``limit_km`` / ``alpha_outside`` / ``fade_km`` of a
    ``kind="profile"`` entry (fault limited to the stretch between its
    defining points, with a linear fade of the opacity outside it; handled by
    femtic_viz.py of the same date) pass through resolve_slice_positions()
    like every other key; docstrings say so. No code change.
Modified: 2026-11-15 (f) by Claude Sonnet 5.5 (Anthropic) -- new
    markers_km_to_m() (next to polylines_km_to_m): converts the MOD_MAP_
    MARKERS list of the km scripts (femtic_ens_plot_slices.py) to the metre
    list femtic_viz.plot_model_slices(map_markers=...) takes: the entry keys
    `depth`, `depth_err` and `max_dist` are km there (the entry keys
    `latlon`, `marker`, ... pass through). Nothing else changed. AI-generated
    code -- review before production use.
Modified: 2026-11-15 (g) by Claude Sonnet 5.5 (Anthropic) -- the difference
    to the prior model written by femtic_ens_post.py (<P>_diff_prior,
    <P>_prior, <P>_diff_prior_info): read_ensemble_results() returns it as
    res["diff_prior"], res["prior"], res["diff_prior_info"] (None for older
    files), ensemble_stat_map() offers the plot names "diff_prior" (signed)
    and "abs_diff_prior" (its absolute value), select_ensemble_source() drops
    it when the perturbed models alone are drawn. Nothing else changed.
    AI-generated code -- review before production use.
Modified: 2026-11-20 by Claude Sonnet 5.5 (Anthropic) -- two BUG FIXES in
    edi_list_to_observe_dat() (errors in observe.dat): (1) for site dicts with
    err_kind="var" (the default of data_proc.load_edi) the impedance
    variances were scaled to SI with the unit factor c = mu0*1e3 instead of
    c**2, so the standard deviations were too large by 1/sqrt(c) = 28.2 (the
    "std" case was correct); (2) real-valued Z_err was cast to complex, so the
    errors of Im(Z) were written as 0 (now the same std is used for Re and Im,
    as _edi_Z_to_observe_row documents). Files written by earlier versions
    from real-valued errors have zero Im errors, and var-kind ones errors 28.2
    times too large: rewrite them. Nothing else changed. AI-generated code --
    review before production use.
Modified: 2026-11-20 (b) by Claude Sonnet 5.5 (Anthropic) -- edi_list_to_observe_dat():
    new keywords invalid ("drop" = as before, a frequency with a non-finite
    value or error is left out; "mark" = the bad component stays with a
    negative error, invalid_se = -1.0, which FEMTIC treats as "not used", so
    the valid components of that frequency are kept) and invalid_se; non-finite
    errors now also drop the frequency (nan cannot be read by FEMTIC); the
    returned dicts have n_dropped and n_marked; invalid_sentinel (default 1e30): values of Z / Z_err above it (the 1e32 marker of data_proc.save_edi, kept by load_edi with drop_invalid_periods=False) count as invalid - before they were written as huge valid data; summarise_observe_dat() reports n_data_used (errors > 0). _bootstrap_mt_derived() and
    _mt_rhoa_phase_from_Z() no longer pass a negative or non-finite error as
    scale to numpy (read_observe_dat / observe_to_site_viz_list raised on files
    with negative errors). AI-generated code -- review before production use.
Modified: 2026-11-22 (b) by Claude Sonnet 5.5 (Anthropic) -- new
    npz_inventory(path) (key, shape, dtype of every array of an .npz, read from
    the headers, no data loaded), results_key_doc(name) (what a key of the
    results file of femtic_ens_post.py holds), results_contents_md(path)
    (that list as a Markdown section) and append_results_contents(path,
    summary_path, script_file) (appends it to the parameter summary, like
    append_scan_report). Used by the scripts that write or read a results .npz
    to list its contents in their <script>_summary.md. No existing function
    changed. Tested on synthetic files. AI-generated code -- review before
    production use.
Modified: 2026-11-22 by Claude Sonnet 5.5 (Anthropic) -- the spread of the
    iter0 models and its ratio to the converged spread written by
    femtic_ens_post.py (<P>_qdiff0_<lo>_<hi>, <P>_qratio_<lo>_<hi>,
    <P>_qratio_info): read_ensemble_results() returns them as
    res["qiter0"] (key -> (n_free,), e.g. "qdiff0_15_9_84_1",
    "qratio_15_9_84_1"; {} for older files) and res["qiter0_info"] (str or
    None), ensemble_stat_map() offers them under those names (also as the
    name in MOD_ALPHA_SOURCE), select_ensemble_source() drops them when the
    perturbed models alone are drawn. res["qdiff"] is unchanged (only the
    converged "qdiff_*" keys). Nothing else changed. Tested on synthetic
    results only. AI-generated code -- review before production use.
Modified: 2026-11-26 by Claude Sonnet 5.5 (Anthropic) -- for the several-runs
    form of the femtic_mod_plot_*.py scripts: resolve_model_files() takes
    base_dir (start of relative entries) and results_iterN.h5 files (they
    stand for resistivity_block_iterN.dat of the same directory), takes the
    run label from the absolute directory (a run given as "." was labelled
    "."), lists a block file reached twice only once and no longer repeats a
    label that another run already has. New anchor_path(), find_run_file()
    and model_output_stem(). For femtic_mod_plot_bh.py: new
    sample_model_boreholes() (one model through sample_boreholes()) and
    model_style_keys(). No other function changed. Tested on synthetic
    files only. AI-generated code -- review before production use.
Modified: 2026-11-26 (b) by Claude Sonnet 5.5 (Anthropic) -- Script settings
    in km, the library API stays in metres: new KM_LIMIT, KM_LIMIT_RANGE,
    UTM_KM_LIMITS, class KmUnitError, check_km(), utm_km_to_m(),
    pos_km_to_m(). km_to_m() / lim_km_to_m() refuse values that look like
    metres; slices_km_to_m() now converts UTM positions, point / p1 / p2,
    z_top / z_bot and per-panel xlim / ylim / zlim; plane_point_km_to_m() /
    plane_spec_km_to_m(), polylines_km_to_m() and borehole_resolve_xy() take
    UTM in km; expand_site_templates() returns UTM km; sample_boreholes()
    does not skip a borehole given in metres but raises. Needs the scripts
    of the same date. Tested on synthetic files only. AI-generated; review
    before production use.
Modified: 2026-11-29 by Claude Sonnet 5.5 (Anthropic) -- The geographic CRS
    tags now mean what they say: "latlon" = [lat, lon], new tag "lonlat" =
    [lon, lat]. BREAKING: p1 / p2, plane point, polyline points and
    calibration-site coords tagged "latlon" were read as [lon, lat] before;
    such settings must now be tagged "lonlat" (or be reordered). Single
    values (x0, y0, borehole x / y) accept both tags, meaning unchanged.
    Tagged positions further than 30 deg of longitude from the central
    meridian of the survey's UTM zone raise ValueError (usually lat / lon
    exchanged). Changed: resolve_pos_x(), resolve_pos_y(),
    resolve_pos_point(), estimate_utm_origin(), pos_km_to_m(),
    plane_point_km_to_m(), polylines_km_to_m(), borehole_resolve_xy() and
    docstrings. latlon_to_model(lat, lon, ...) is unchanged. Needs util.py
    and femtic_viz.py of the same date. Tested on synthetic files only.
    AI-generated; review before production use.
Modified: 2026-12-02 by Claude Sonnet 5.5 (Anthropic) -- new borehole draw
    key "isolines" in the MOD_BH "what" list: the density of the ensemble
    (the histogram of the "heatmap") drawn as isolines instead of, or on top
    of, the colour image. It uses the same histogram, so "heat_bins" and the
    bin edges of the heat-map colour scale file apply to it as well, and
    the .npz holds the same heat_<name> / heat_edges_<name> arrays.
    Changed: BOREHOLE_DENSITY_KEYS (new), borehole_expand_what(),
    borehole_second_source(), borehole_npz_entry() (new keyword
    density_keys; the header "keys" list names the density items that were
    drawn), sample_boreholes() (the histogram is computed for either key,
    a failed histogram drops both), heat_scale_init() docstring. Without
    "isolines" in "what" nothing changes. Needs femtic_viz.py of the same
    date. Tested on synthetic data only. AI-generated; review before
    production use.
Modified: 2026-12-02 (b) by Claude Sonnet 5.5 (Anthropic) -- the log(pdf)
    density plot. heat_scale_check() / heat_scale_defaults() accept the
    colour-scale norm "pdf" (fraction per unit log10 rho; a display option,
    the .npz still holds the fractions). sample_boreholes(): optional
    log-spaced levels below z_top with the entry keys "per_decade" (int
    levels per decade) and "z_first" (km, default 0.0001) instead of the
    fixed dz; the profile dicts carry depth_top (m) for the logarithmic
    depth axis of femtic_viz (depth_scale = "log"). Entries without
    "per_decade" sample as before. Needs femtic_viz.py of the same date.
    Tested on synthetic data only. AI-generated; review before production
    use.
Modified: 2026-12-02 (c) by Claude Sonnet 5.5 (Anthropic) -- colour-scale
    norm "count" (members per bin) for the borehole heat map.
    heat_scale_check() / heat_scale_defaults() accept it; the profile dicts
    of sample_boreholes() and the "pert" dict of borehole_second_source()
    carry the new key n_ens (number of members of the histogram; None
    without one), from which femtic_viz.heat_display() makes the counts
    (fraction x n_ens). The .npz still holds the fractions. Other norms and
    the profile arrays are unchanged. Needs femtic_viz.py of the same date.
    Tested on synthetic data only. AI-generated; review before production
    use.
Modified: 2026-12-04 by Claude Sonnet 5.5 (Anthropic) -- the initial models
    and the reference model written by femtic_ens_post.py (ENS_MODEL_SOURCE
    as a list, e.g. ["all"]): read_ensemble_results() returns them as
    res["initial"] (members x free parameters, row for row as res["ens"]),
    res["reference"] (free parameters), res["initial_file"],
    res["reference_file"] and res["stored_models"] (None / [model_source]
    for older files); res["model_source"] may now also be "initial".
    results_key_doc() / RESULTS_KEY_DOC describe the new keys
    (<P>_ens_initial, <P>_initial_file_name, <P>_reference,
    <P>_reference_file_name, <P>_stored_models); the directory scan report
    knows the status "no_initial_file". select_ensemble_source() keeps
    "initial" and "reference" when the perturbed models are drawn alone and
    names the held models in its error message. Nothing else changed.
    Tested on synthetic results only. AI-generated; review before
    production use.
Modified: 2026-12-04 (b) by Claude Sonnet 5.5 (Anthropic) -- blanking /
    fading (MOD_ALPHA_SOURCE) by several conditions: parse_alpha_expression()
    reads comparisons "<name> <op> <value>" combined with and / or (and
    binds tighter, parentheses, "&" "|" accepted); alpha_expression_names(),
    alpha_from_expression() (and = smaller alpha, or = larger, per condition
    via alpha_from_condition; MOD_ALPHA_FADE_WIDTH may be a dict
    {name: width, "default": width}) and format_alpha_expression() are new.
    parse_alpha_source() and alpha_from_condition() are unchanged; a single
    comparison gives the same alpha as before (checked bit for bit).
    Tested on synthetic arrays only. AI-generated; review before production
    use.
Modified: 2026-12-12 by Claude Sonnet 5.5 (Anthropic) -- radius average /
    median around a borehole. New BoreholeMesh.locate_many(),
    borehole_disc_points(), borehole_disc_stats(), BOREHOLE_RADIUS_KEYS
    ("rad_avg", "rad_med"). sample_boreholes() and sample_model_boreholes():
    new keywords radius_km (default None = off), radius_stat, radius_points,
    radius_min_frac; per-entry keys "radius" and "radius_stat". The disc is
    horizontal (same model-datum depth), sampled area-uniformly; air and
    outside-mesh points are left out; for an ensemble the statistic over the
    disc is taken member by member first. Without a radius the results are
    unchanged. Needs femtic_viz.py of the same date. Tested on synthetic data
    only. AI-generated; review before production use.
Modified: 2026-12-15 by Claude Sonnet 5.5 (Anthropic) -- modify_data(): new
    keywords err_floor, err_ceil and err_limit_ref: lower and upper limit of
    the errors written to observe.dat (after the reset from `errors`, before
    the perturbation; same [MT, VTF, PT] layout as `errors`). MT limits are
    fractions of sqrt(|Zxy|*|Zyx|) of the same site and frequency
    (err_limit_ref="offdiag", default) or ohm ("abs"); VTF and PT limits are
    absolute. Errors <= 0 or not finite (data FEMTIC does not use) are never
    changed. New helpers _spec_slot, _err_limit_array, _pair_limits. Without
    the keywords the results are unchanged. Tested on synthetic observe.dat
    files only. AI-generated; review before production use.
```
