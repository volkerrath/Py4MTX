# ensembles -- changelog

Change history of `ensembles.py` and its readme `ensembles_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`ensembles_readme.md`)

### Changelog (2026-12-01) -- shift and scale of the starting model
Claude Sonnet 5.5 (Anthropic). AI-generated; review before production use.
- `generate_rto_model_ensemble`, `generate_gst_model_ensemble`: new keyword-only
  `iter0_shift` (default 0) and `iter0_scale` (default 1), see the section above.
- Bug fix `generate_gst_model_ensemble`: symlinked member files are no longer
  written through to the shared template (new helper `_materialize_link`).
- Tested on a small synthetic mesh with a stand-in for gstools; not run on a real
  FEMTIC mesh.

### Changelog (2026-11-16, second change) -- homogeneous random starting model
Claude Sonnet 5.5 (Anthropic). AI-generated; review before production use.
- `generate_rto_model_ensemble`: new `iter0_const_range=(lo, hi)` (default `None`):
  the iter0 file of every member is filled with one constant per member, uniform in
  log10(rho) in `[lo, hi]`, fixed regions kept. Exclusive with `perturb_iter0` and
  `start_from_perturbed`; `lo <= hi` and finite, else `ValueError`. Constants are drawn
  after the prior draws (reference draws unchanged for a given seed). Same file
  handling as `perturb_iter0`.
- Tests: `rto_iter0_test.py` now 94 checks (adds: constants inside the range, KS test
  against uniform, distinct per member, same / different seed, `lo == hi`, fixed
  region kept, `method="replace"` / `remove_mean`, subset + re-run, validation, range
  check in the prep-script block); `rto_prep_smoke.py` runs the whole script with
  `MOD_PERTURB_ITER0`, `MOD_ITER0_HOMOGENEOUS` and neither. Mock lattice only.

### Changelog (2026-11-16) -- independent perturbation of the starting model
Claude Sonnet 5.5 (Anthropic). AI-generated; review before production use.
- `generate_rto_model_ensemble`: new `perturb_iter0` (default `False`): second,
  independent prior draw added to the iter0 model and written to a real
  `iter0_file` per member (symlink replaced, template untouched, backup
  `<iter0_file>_orig.dat`). Exclusive with `start_from_perturbed`; `iter0_file` must
  differ from `refmod`; iter0 is validated before anything is written for a member.
  Second diagnostics line for the iter0 draws; `remove_mean` applies to both sets.
- `sample_rto_prior`: new `n_sets` (default 1). `n_sets=1` unchanged (bit-identical to
  the 2026-10-21 version); `n_sets>1` returns `(n_sets, n_samples, n)`, one
  factorisation, random numbers consumed set by set (set 0 = the single-set draw).
- `put_files`: a link target that exists as a real file (iter0 after
  `start_from_perturbed` / `perturb_iter0` in an earlier run) is replaced by the link;
  before, re-running `generate_directories` on such a tree raised `FileExistsError`.
- Tests: `rto_iter0_test.py` (59 checks for this change: sampler independence and
  statistics, end-to-end on mock block files, re-run, validation, prep-script block)
  and `rto_prep_smoke.py` (whole `femtic_rto_prep.py` on a mock ensemble, option
  on/off). Not run on a real FEMTIC mesh.

### Changelog (2026-10-23) -- pilot-point reset interval across single-member calls
Claude Sonnet 5.5 (Anthropic). AI-generated; review before production use.

- `generate_gst_model_ensemble` gained two optional parameters, `pp_cache`
  (caller-owned dict) and `pp_pos_offset` (int, default 0). Reason:
  `pp_regen_every` (2026-09-09) keys its block cache by position within one
  call, so a caller drawing one model per call (`femtic_nss.py`) could not use
  it -- every call opened a new block. With the same dict and the global
  model index as offset, the block structure now survives across calls.
- Defaults are unchanged. Checked against the previous `ensembles.py` with
  the same seed: identical locations, values and fields for `pp_regen_every`
  `None` and 3.
- The cache keeps only the current block (older blocks are dropped when a new
  one opens), so memory is O(1) in the number of models.
- `pp_cache` without `pp_regen_every` raises `ValueError` rather than being
  ignored silently.
- Used by `femtic_nss.py` (new `GST_PP_N_RESET`, see its README).
- `femtic_gst_prep.py` is unchanged (it already had `MOD_PP_REGEN_EVERY`).
- Tested with a stand-in for gstools (inverse-distance weighting instead of
  Kriging; gstools could not be installed in the test environment), so the
  block logic, rng stream and cache handling are covered, the Kriging itself
  is untouched and was not re-run.

### Changelog (2026-10-21) -- RTO prior perturbation corrected
Claude Sonnet 5.5 (Anthropic). AI-generated; review before production use.
Cause: ensemble spreads from `femtic_rto_prep.py` were far too small compared
with GST.
- NEW `sample_rto_prior()` and `prior_energy_ratio()`: exact draws from
  `N(0, (alpha (R^T R + lam I))^-1)`, sparse LU or Jacobi-CG with tight tolerance.
- `generate_rto_model_ensemble`: uses it; new REQUIRED `alpha`; `algo` is
  `"auto"|"splu"|"cg"` (`"low rank"`/`"full rank"` mapped with a
  `DeprecationWarning`; removed low-rank arguments ignored with a warning);
  draws exactly `len(members)` samples; checks that R matches the free-region
  vector; prints RMS std and the energy ratio; new `start_from_perturbed` and
  `remove_mean`.
- `sample_rtr_low_rank` DEPRECATED (roughest instead of smoothest modes).
- `sample_rtr_full_rank` fixed: the draw `(R^T R + lam I)^-1 R^T xi` has covariance
  `Q^-1 R^T R Q^-1`; the missing `sqrt(lam) * xi2` term was added (shared helper
  `_resolve_lam`). Also affects `femtic.modify_model_npz(method="precision_sample")`.
  A solver built inside the sampler now defaults to `rtol=1e-8, atol=0` (was
  `1e-3 / 1e-4`; override with `solver_kwargs`).
- `make_precision_solver` docstring: tight `rtol` for sampling; ILU caveat.
- Tests: `rto_integration_test.py` (lattices, mock block files, prep-script alpha block).

### Changelog (2026-04-27)
- Added `generate_gst_model_ensemble` — geostatistical initial-model ensemble
  via pilot-point Ordinary Kriging (gstools).  No roughness matrix required.
  Supports `pp_mode = "random" | "fixed" | "mixed"`, fully configurable
  variogram, and `output_target = "resistivity_block" | "referencemodel" | "both"`.
  (`pp_mode = "extrema"` added 2026-06-06; see below.)
- Renamed `generate_model_ensemble` → `generate_rto_model_ensemble` for
  consistency with `generate_gst_model_ensemble`.
- Added `gstools` to the dependency table.
- Added `femtic_gst_prep.py` to the related-scripts table.
- Module docstring updated.

### Changelog (2026-04-11)
- `check_sparse_matrix` moved here from `femtic.py` — all matrix/roughness
  diagnostics are now in a single place.
- `femtic.py` Section 2 now imports these functions from `ensembles` rather
  than maintaining duplicate definitions.

### Changelog (2026-04-02)
- Fixed `FileNotFoundError` in `generate_model_ensemble`: `fem.insert_model`
  was called with `template=refmod` (bare basename), which failed when the
  current working directory was not the ensemble member directory. The template
  is now the full per-member path `<dir_base><iens>/<refmod>_orig.dat` (the
  backup just created by `shutil.copy`), matching the intent of the original
  code.

### Changelog (2026-03-31 cleanup)
- Removed debug `print("Sample #", ix, "solver is", solver)` from
  `sample_rtr_full_rank` (printed a callable object on every sample).
- Removed dead commented-out `fem.insert_model` block in
  `generate_model_ensemble`.
- Removed redundant per-sample `print('sample:', file)` inside the
  model-writing loop (list is already printed at the end).
- `_diag_rtr` removed; its sole call-site in `make_rtr_preconditioner`
  now uses the canonical `_rtr_diag` (better docstring, ndim guard).
- `estimate_low_rank_eigpairs` removed — used the deprecated `eigsh`-based
  approach and was no longer called anywhere.
- Docstrings for `generate_model_ensemble`, `sample_rtr_low_rank`,
  `sample_rtr_full_rank`, and `make_precision_solver` enriched with
  **Recommended** parameter values for FEMTIC workflows (see below).

Author: Volker Rath (DIAS)

### Changelog (2026-05-28)
- `put_files` and `generate_directories`: new `relative_links` parameter
  (default `True`).  When `True`, symlink targets are stored as
  `os.path.relpath` paths relative to each member directory, so the ensemble
  tree is portable after tgz/copy to another machine.  Set to `False` to
  restore the previous absolute-path behaviour.  The prep scripts expose this
  as the `RELATIVE_LINKS` config variable.

### Changelog (2026-05-28) — bug fix

- `generate_gst_model_ensemble`: fixed template-clobbering bug when
  `output_target="both"`.  The `resistivity_block` write used
  `member_dir + reference_file` as both template and (indirectly) output;
  if `resistivity_file == reference_file` or `insert_model` writes in-place,
  the template was corrupted before the `referencemodel` write could read it,
  raising `ValueError: Invalid resistivity block header: []`.  The template
  path is now resolved once into `template_path` before either write, so both
  branches always read the original un-modified file.

### Changelog (2026-06-06) — extrema pilot-point mode

- Added `_find_extrema_pilot_points()` private helper: KD-tree-based local
  extremum detection on free-region barycentres with optional ROI mask.
  Requires `scipy.spatial` (already a transitive dependency of gstools/numpy).
- `generate_gst_model_ensemble`: new `pp_mode = "extrema"` option.
  New parameters: `pp_roi`, `pp_extrema_k`, `pp_extrema_which` (all with
  safe defaults so existing call sites are unchanged).
  The extremum skeleton is computed once before the member loop (same geometry
  every member); `n_pp` random fill points are drawn fresh per member.
  Graceful fallback to `"random"` with `RuntimeWarning` if no extrema are found.
- `scipy.spatial` added explicitly to the dependency table.

### Changelog (2026-05-28) — GST parameter estimation

Added four functions for choosing variogram parameters before committing to a
full GST ensemble run.  All require `gstools`; all are purely diagnostic (no
FEMTIC runs needed unless noted).

| Function | Strategy | What it does |
|---|---|---|
| `gst_variogram_from_rto_samples` | 1 | Fits a gstools variogram to existing RTO (or GST) samples via `vario_estimate` + `fit_variogram`. Makes GST statistically consistent with RTO. |
| `gst_pilot_point_cv` | 2 | Leave-one-out Ordinary Kriging CV at the pilot points using the reference model as truth. Returns RMSE, MAE, and skill score without running FEMTIC. |
| `gst_sill_from_jacobian` | 3 | Linearised propagation of model covariance to data space via the Jacobian J. Calibrates the sill so that ensemble forward-response spread matches data noise at a target coverage level. Falls back to a diagonal C_m approximation for large meshes (n_cells > 5000). |
| `gst_parameter_diagnostics` | 4 | Integrating diagnostic: ensemble std maps, empirical variogram vs. target, optional LOO-CV (calls Strategy 2), optional data-space spread ratio (via J). Prints structured summary; optionally saves a multi-panel figure. |

### Changelog (2026-06-10) — explicit member-index list for `fromto`

- Added `_resolve_fromto(fromto, n_samples)` private helper that centralises
  the index-resolution logic previously duplicated in four functions.
- All four public ensemble functions now accept an **explicit list of member
  indices**; `None` means all members.  Range semantics (`[start, stop]`)
  are not supported — a list always means exact indices:

  | `fromto` value | Behaviour |
  |---|---|
  | `None` | all members `0 … n_samples-1` |
  | `[i, j, k, …]` | exactly those member indices |

  Affected functions: `generate_directories`, `generate_rto_model_ensemble`,
  `generate_gst_model_ensemble`, `generate_data_ensemble`.
- Type hints updated from `Optional[Tuple[int, int]]` to
  `Optional[List[int]]`; `Union`/`Tuple` removed from `fromto` signatures.
- Companion change in `femtic_rto_prep.py`: config variable `FROM_TO`
  renamed to `ENS_LIST`; `VIZ_SAMPLES` and all file lists scoped to the
  resolved active member set (`ENS_MEMBERS`) to prevent `FileNotFoundError`
  when `ENS_LIST` restricts the run to a subset of members.

### Changelog (2026-07-05) — reference-anchored pilot-point values

- `generate_gst_model_ensemble` gained `pp_value_mode` (`"uniform"` |
  `"reference"`) and `pp_value_delta` parameters controlling how pilot-point
  log₁₀(ρ) values are drawn:
  - `"uniform"` (default) preserves the original
    Uniform(log_rho_min, log_rho_max) draw.
  - `"reference"` draws reference_model(nearest free region) ±
    `pp_value_delta`, using a `scipy.spatial.KDTree` nearest-neighbour
    lookup against the free-region barycentres; result is still clamped to
    `[log_rho_min, log_rho_max]`.
- Reference log₁₀(ρ) at free regions is now computed unconditionally
  (previously only inside the `pp_mode="extrema"` branch), so it is
  available to both `"extrema"` pilot-point placement and `"reference"`
  pilot-point value mode.
- Companion change in `femtic_gst_prep.py`: added `MOD_PP_VALUE_MODE` /
  `MOD_PP_VALUE_DELTA` config variables, passed through as `pp_value_mode` /
  `pp_value_delta`.

### Changelog (2026-07-05) — larger default neighbourhood for extremum detection

- Raised the default neighbourhood size for extremum detection from `k=9`
  to `k=30` in both `_find_extrema_pilot_points` and
  `generate_gst_model_ensemble`'s `pp_extrema_k` — the strictly-less/
  greater-than-all-neighbours test was flagging too many spurious local
  minima/maxima at small `k` on typical FEMTIC meshes.
- Recommended range updated from 7–15 to 20–40; increase further (e.g. 30+)
  if the test still finds too many extrema on dense or noisy meshes.
- Companion change in `femtic_gst_prep.py`: default `MOD_PP_EXTREMA_K`
  raised from 9 to 30.

### Changelog (2026-07-17) — scipy.sparse: matrix → array API

- Migrated from legacy `scipy.sparse` matrix classes to the array-equivalent
  API throughout: removed unused `isspmatrix` import; `scipy.sparse.spmatrix`
  type hints replaced with `scipy.sparse.sparray` (`get_roughness`,
  `make_prior_cov`, `prune_inplace`, `prune_rebuild`, `dense_to_csr`,
  `matrix_reduce`, `check_sparse_matrix`, `build_rtr_operator`,
  `make_rtr_preconditioner`, `make_sparse_cholesky_precision_solver`,
  `_rtr_diag`, `pick_lam_from_rtr_diag`).
- Replaced `scipy.sparse.identity()` (returns a legacy matrix) with
  `scipy.sparse.eye_array()` in `make_rtr_preconditioner` and
  `make_sparse_cholesky_precision_solver`.
- Fixed a latent bug in `get_roughness` and `make_prior_cov` where `eye` was
  imported aliased as `eye_array`, silently returning a legacy sparse matrix
  instead of an array; now imports the genuine `eye_array` constructor.
- No functional/numerical change; the module already built matrices via
  `csr_array`/`csc_array`/`coo_array` internally, so this is purely a type
  and import cleanup plus the `eye_array` fix.

### Changelog (2026-07-25) — reproducible ensembles & pilot-point export

- `generate_gst_model_ensemble` gained `save_pilot_points` / `pilot_points_file`
  / `seed`. With `save_pilot_points=True`, every member's pilot-point
  coordinates (`pp_x`/`pp_y`/`pp_z`) and drawn log₁₀(ρ) values (`pp_vals`)
  are accumulated during the member loop and written to a single compressed
  `.npz` (default `f"{dir_base}pilot_points.npz"`) after it completes,
  alongside `pp_mode`/`pp_value_mode`/variogram/`log_rho_min`/`log_rho_max`/
  `seed` metadata — see the "Reproducibility & the `pilot_points.npz`
  archive" section above for the full key list and an example.
- `seed` is informational only: it's recorded in the archive but does not
  seed anything itself — pass a seeded `rng` for that. Reproducibility is
  therefore entirely the caller's responsibility; `femtic_gst_prep.py` now
  does this via a `RANDOM_SEED` config variable (see its README).
- `generate_data_ensemble` gained an `rng` parameter, forwarded to
  `femtic.modify_data` (which already accepted one) for each member. Before
  this change every `modify_data` call fell back to its own fresh, unseeded
  generator regardless of any `rng` the model-perturbation path was using —
  so `PERTURB_DAT` runs were never reproducible even when
  `generate_gst_model_ensemble`/`generate_rto_model_ensemble` were seeded.
  Passing the same shared `rng` to both now makes the full ensemble
  (model *and* data perturbation) reproducible together.

### Changelog (2026-09-09) — covariance-based ensemble sampling for repair

Three functions added after `sample_physical_ensemble()` (EOF/PCA
section), giving `femtic_ens_repair.py`'s new
`MOD_REPAIR_METHOD="eof_sample"` option a way to draw new candidate
starting models from an existing ensemble's own empirical covariance,
rather than only averaging two random members:

- `eof_model_from_covariance(mean, n_samples_fit, eigval=, eigvec=,
  cov=, ...)`: builds an `EOFModel` directly from a *precomputed*
  covariance instead of fitting one from a raw ensemble matrix —
  accepts either femtic_ens_post.py's `"low_rank"` factorisation
  (`eigval`/`eigvec`, exact eigenpairs, no decomposition needed) or its
  `"full"` dense `cov` (eigendecomposed and truncated here the same way
  `fit_eof_model` truncates its SVD). Returns the same `EOFModel`
  container `fit_eof_model()` does, so `sample_physical_ensemble()`
  works identically regardless of which path built the model.
- `sample_new_models_from_ensemble(ens_matrix, n_new, ...)` /
  `sample_new_models_from_covariance(mean, n_samples_fit, n_new, ...)`:
  thin femtic-shaped convenience wrappers (`fit_eof_model`/
  `eof_model_from_covariance` + `sample_physical_ensemble`) that handle
  the transpose between `femtic_ens_*.py`'s `ens_matrix` convention
  — samples as rows, `(n_members, n_free)` — and
  `fit_eof_model`/`sample_physical_ensemble`'s samples-as-columns
  `(ncells, nsamples)` convention, so callers never touch `EOFModel`
  directly. `femtic_ens_repair.py` itself calls the lower-level
  `fit_eof_model`/`eof_model_from_covariance`/`sample_physical_ensemble`
  directly instead (fitting once, then sampling once per non-converged
  member), but these wrappers are the simpler one-shot entry point for
  other callers.

**Note (pre-existing, unrelated):** `eof_generate_ensemble()`, defined
earlier in this section, has an empty body (only a docstring) and always
returns `None` — flagged here rather than fixed, pending confirmation of
whether it should be implemented or removed.

### Changelog (2026-09-09) — periodic pilot-point regeneration

- `generate_gst_model_ensemble` gained `pp_regen_every` (default `None` =
  unchanged behaviour). When set to an integer `K`, the *random*
  pilot-point component (`pp_mode="random"`'s whole point set, or the
  random-fill portion of `"mixed"`/`"extrema"`) is redrawn once per block
  of `K` consecutive processed members instead of every member, via a
  new position-keyed cache; pilot-point values are still redrawn every
  member regardless, so members sharing a block still differ. No effect
  for `pp_mode="fixed"` (a warning is printed if set anyway, since there
  is no random component to regenerate). See "Regenerating pilot points
  every *n*th member" above for the full explanation and an example.
- Recorded in `pilot_points.npz` as `"pp_regen_every"` (`-1` if not set).
- The member loop now iterates `enumerate(fromto_arr)` (tracking each
  member's position, needed for the block-caching above) instead of
  `fromto_arr` alone; no change to iteration order or per-member output.
- `femtic_gst_prep.py` gained a matching `MOD_PP_REGEN_EVERY` config
  variable — see its own README's matching changelog entry, which also
  notes an unrelated pre-existing bug fixed in the same pass
  (`output_target=MOD_OUTPUFalseT_TARGET`, an undefined-variable typo
  that raised `NameError` on every `PERTURB_MOD=True` run, corrected to
  `MOD_OUTPUT_TARGET`).

### Changelog (2026-10-16) -- streaming mean / variance

Added by Claude Sonnet 5.5 (Anthropic). AI-generated code -- please review
before production use.

- Added `welford_update()`, `batch_moments()`, `chan_merge()` and
  `moments_variance()` (after `generate_data_ensemble`, before the EOF/PCA
  section). Vectorised over cells; no change to existing functions.
  `chan_merge` is the pairwise update of Chan, Golub and LeVeque (1983) and
  is safe when either side is empty.
- Verification: against `numpy.var(ddof=1)` on data with mean 1e6 and sd 2
  (hard for naive formulas), chunked merge, row-by-row Welford and a binary
  tree of merges all agree to a relative error of about 1e-11.
- References: Welford, B. P. (1962), Technometrics 4(3), 419-420,
  doi:10.1080/00401706.1962.10490022 (DOI supplied by the user, not
  independently confirmed); Chan, T. F., Golub, G. H., LeVeque, R. J. (1983),
  The American Statistician 37(3), 242-247,
  doi:10.1080/00031305.1983.10483115.

### Changelog (2026-10-16) -- streaming quantiles

Added by Claude Sonnet 5.5 (Anthropic). AI-generated code -- please review
before production use.

- Added `hist_update()` and `hist_quantiles()` to the streaming section:
  per-cell fixed-bin histograms (mergeable by addition) and quantiles with
  linear interpolation inside the bin. No change to existing functions.
- Verification (synthetic Gaussian cells, 6000 samples, chunks of 700,
  400 bins over [-2, 6], bin width 0.02): chunked mean and variance agree
  with numpy to 1e-14; the quantiles at the +/-1 and +/-2 sigma
  probabilities differ from `numpy.quantile` by at most 0.007, i.e. less
  than one bin; histograms of two halves add up to the histogram of the
  whole; an empty cell gives NaN; clipping is counted.
- Used by `femtic_nss.py` (chunked nullspace-shuttle statistics).

### Changelog (2026-10-17) -- streaming higher moments

Added by Claude Sonnet 5.5 (Anthropic). AI-generated code -- please review
before production use.

- Added `batch_moments4()`, `merge_moments4()`, `skew_kurtosis()` and
  `quantile_skewness()` to the streaming section. No change to existing
  functions.
- Verification (31 chunks, 20000 samples, 40 lognormal cells with an offset
  of order 1e4): merged mean and variance agree with numpy to relative 1e-13;
  `g1`, `g2` and the bias-corrected `G1`, `G2` agree with `scipy.stats.skew` /
  `kurtosis` to 5e-10 and 2e-9 absolute (scipy itself loses digits with this
  offset); `n`, `mean`, `M2` are identical to `chan_merge`; the merge is
  independent of the order of the two accumulators; empty accumulators, `M2 = 0`
  and too small `n` give NaN.
- References: Terriberry, T. B. (2007, updated 2008), Computing Higher-Order
  Moments Online, https://people.xiph.org/~tterribe/notes/homs.html; Pebay, P.
  (2008), Sandia report SAND2008-6212, doi:10.2172/1028931; Pebay, P.,
  Terriberry, T. B., Kolla, H., Bennett, J. (2016), Computational Statistics
  31(4), 1305-1325, doi:10.1007/s00180-015-0637-z.

### Changelog (2026-12-13) -- data perturbation through symlinks

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
`generate_data_ensemble`: a linked member `observe.dat` (GST `LINK_LIST`) is
replaced by a real copy before it is perturbed. Before, the perturbation was
written into `templates/observe.dat` and accumulated from member to member.

### Changelog (2026-12-15) -- error floor and ceiling

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
`generate_data_ensemble(..., err_floor=(), err_ceil=(), err_limit_ref="offdiag")`: forwarded to `femtic.modify_data`, which
describes them (`femtic_readme.md`, 2026-12-15). Defaults: no limits, results unchanged. Needs `femtic.py` of the same date.

### Provenance, long "Updated" line (readme)

Updated: 2026-12-01 (`iter0_shift` / `iter0_scale`; GST symlink write-through fix); 2026-11-16 (`perturb_iter0`, `sample_rto_prior(n_sets)`, `put_files` re-link fix); 2026-10-23 (`pp_cache` / `pp_pos_offset` for `generate_gst_model_ensemble`); 2026-10-21 (RTO prior perturbation corrected: `sample_rto_prior`, required `alpha`); 2026-10-17 (streaming skewness/kurtosis); 2026-10-16 (streaming mean/variance, histogram quantiles); 2026-04-27 (GST); 2026-04-11 (consolidation); 2026-04-02 (cleanup)

## From the module docstring (`ensembles.py`)

```text
2026-03-31  Claude (Anthropic)
            removed debug print in sample_rtr_full_rank; removed dead
            commented-out code in generate_rto_model_ensemble; removed
            redundant per-sample print.
2026-03-31  Claude (Anthropic)
            consolidated _diag_rtr into _rtr_diag (single helper);
            removed dead estimate_low_rank_eigpairs; enriched docstrings
            with tuning recommendations.
2026-04-02  Claude (Anthropic)
            fixed FileNotFoundError in generate_rto_model_ensemble —
            template argument to fem.insert_model now uses the full
            per-member path (_orig.dat backup) instead of the bare
            basename.
2026-04-02  Claude (Anthropic)
            fixed generate_rto_model_ensemble write-back loop — now
            reads reference log10-resistivity from the backup template
            and adds the perturbation before calling insert_model
            (method='add'), so perturbed models are reference +
            delta_log10 rather than bare perturbations.
2026-04-11  Claude Sonnet 4.6 (Anthropic)
            moved check_sparse_matrix here from femtic.py (consolidation
            of all matrix/roughness tools into ensembles); femtic.py
            Section 2 now imports these functions from ensembles rather
            than duplicating them.
2026-04-27  Claude Sonnet 4.6 (Anthropic)
            added generate_gst_model_ensemble — geostatistical
            initial-model ensemble via pilot-point Ordinary Kriging
            (gstools).  No roughness matrix required.
2026-04-27  Claude Sonnet 4.6 (Anthropic)
            renamed generate_model_ensemble to
            generate_rto_model_ensemble for consistency with
            generate_gst_model_ensemble.
2026-05-28  Claude Sonnet 4.6 (Anthropic)
            put_files and generate_directories gained a relative_links
            parameter (default True): relative symlinks survive tgz/copy
            to another machine; False restores the previous
            absolute-path behaviour.
2026-05-28  Claude Sonnet 4.6 (Anthropic)
            fixed template-clobbering bug in generate_gst_model_ensemble
            — when output_target='both', the first insert_model call
            (resistivity_block) could overwrite reference_file before
            the second call read it as template; template_path is now
            resolved once before either write.
2026-05-28  Claude Sonnet 4.6 (Anthropic)
            added GST parameter estimation section — four functions for
            choosing variogram parameters before committing to a full
            ensemble run: gst_variogram_from_rto_samples (Strategy 1:
            fit variogram to RTO samples), gst_pilot_point_cv (Strategy
            2: LOO-CV on reference model), gst_sill_from_jacobian
            (Strategy 3: linearised Jacobian sill calibration),
            gst_parameter_diagnostics (Strategy 4: integrating
            diagnostic with optional plot).
2026-06-06  Claude Sonnet 4.6 (Anthropic)
            added "extrema" pilot-point mode to
            generate_gst_model_ensemble.  New helper
            _find_extrema_pilot_points (KDTree-based local extremum
            detection on free-region barycentres, optional ROI mask).
            New parameters pp_roi, pp_extrema_k, pp_extrema_which;
            graceful fallback to "random" if no extrema are found.
            Requires scipy.spatial (already a transitive dependency).
2026-06-10  Claude Sonnet 4.6 (Anthropic)
            added _resolve_fromto helper; all four ensemble functions
            (generate_directories, generate_rto_model_ensemble,
            generate_gst_model_ensemble, generate_data_ensemble) now
            accept an explicit list of member indices in addition to
            None (all).  Range semantics ([start, stop]) removed — a
            list always means explicit indices.  Type hints updated to
            Optional[List[int]]; Union/Tuple removed from fromto
            signatures.  Matching change in femtic_rto_prep.py: FROM_TO
            renamed to ENS_LIST.
2026-07-05  Claude Sonnet 5 (Anthropic)
            added pp_value_mode / pp_value_delta to
            generate_gst_model_ensemble.  pp_value_mode="uniform"
            (default) preserves the original Uniform(log_rho_min,
            log_rho_max) draw; pp_value_mode="reference" instead draws
            pilot-point values as reference_model(nearest free region) ±
            pp_value_delta (log10 Ohm.m), using a scipy.spatial.KDTree
            nearest-neighbour lookup against the free-region
            barycentres.  Reference log10(rho) at free regions is now
            computed unconditionally (previously only inside the
            "extrema" pp_mode branch) so it is available to both
            "extrema" placement and "reference" value mode.
2026-07-05  Claude Sonnet 5 (Anthropic)
            raised the default neighbourhood size for extremum detection
            from k=9 to k=30 in both _find_extrema_pilot_points and
            generate_gst_model_ensemble's pp_extrema_k — the
            strictly-less/greater-than-all-neighbours test was flagging
            too many spurious local minima/maxima at small k on typical
            FEMTIC meshes; recommended range updated from 7-15 to 20-40.
2026-07-17  Claude Sonnet 5 (Anthropic)
            migrated from legacy scipy.sparse matrix classes to the
            array-equivalent API throughout: removed unused isspmatrix
            import; updated scipy.sparse.spmatrix type hints to
            scipy.sparse.sparray (get_roughness, make_prior_cov,
            prune_inplace, prune_rebuild, dense_to_csr, matrix_reduce,
            check_sparse_matrix, build_rtr_operator,
            make_rtr_preconditioner,
            make_sparse_cholesky_precision_solver, _rtr_diag,
            pick_lam_from_rtr_diag); replaced scipy.sparse.identity()
            (returns a legacy matrix) with scipy.sparse.eye_array() in
            make_rtr_preconditioner and
            make_sparse_cholesky_precision_solver. Also fixed a latent
            bug in get_roughness/make_prior_cov where `eye` was imported
            aliased as `eye_array` (silently returning a legacy sparse
            matrix instead of an array); now imports the genuine
            eye_array constructor.
2026-07-19  Claude Sonnet 5 (Anthropic)
            added a mesh-agnostic GST perturbation machine:
            krige_pilot_points_to_targets(), _draw_pilot_points(),
            generate_gst_perturbation() factor the pilot-point placement
            + Ordinary-Kriging core out of generate_gst_model_ensemble()
            so a single realisation can be generated in memory (no
            directory tree, no file I/O) given nothing but a target
            point cloud. Also added the ModEM rectilinear-grid wrappers
            modem_gst_cell_centers() and
            generate_gst_perturbation_modem().
            generate_gst_model_ensemble() itself is unchanged. Written
            to support modem_nss.py (ModEM null-space shuttle, analogous
            to femtic_nss.py).
2026-07-25  Claude Sonnet 5 (Anthropic)
            generate_gst_model_ensemble gained save_pilot_points /
            pilot_points_file / seed: when save_pilot_points=True, every
            member's pilot-point coordinates (pp_x/y/z) and drawn
            log10(rho) values (pp_vals) are accumulated during the
            member loop and written to a single compressed .npz (default
            f"{dir_base}pilot_points.npz") after it completes, alongside
            pp_mode/pp_value_mode/variogram/log_rho_min/log_rho_max/seed
            metadata for a self-describing archive. seed is
            informational only (recorded, not used to seed anything --
            pass a seeded rng for that); reproducible runs are the
            caller's responsibility (femtic_gst_prep.py now does this
            via a RANDOM_SEED config variable). generate_data_ensemble
            gained an rng parameter, forwarded to femtic.modify_data
            (which already accepted one) for each member, so the
            data-perturbation path can share the same seeded generator
            as the model-perturbation path instead of each modify_data
            call silently falling back to its own unseeded generator.
2026-08-25  Claude Sonnet 5 (Anthropic)
            generate_gst_model_ensemble: pp_bbox default changed from a
            fixed generic tuple to None; pp_bbox / pp_roi are now
            resolved against the model's actual free-region extent
            (axis-wise min/max of the free-region barycentres computed
            from mesh_file/ref_mod_file) right after that extent becomes
            available. None resolves to the full extent on every axis; a
            supplied box has each of its six bounds independently
            clamped to that extent, so a bbox/ROI wider than the true
            model on some axis (e.g. reused from a different survey) is
            truncated to the model's actual size on that axis rather
            than placing pilot points outside the free-region domain or
            (for pp_roi) silently accepting an over-wide box. A one-line
            log message is printed (out=True) whenever clamping actually
            changes a supplied box. generate_gst_perturbation /
            _draw_pilot_points (the mesh-agnostic perturbation machine
            used by femtic_nss.py / modem_nss.py) are unchanged by this
            update -- they take a bare target point cloud with no mesh
            to derive an extent from.
2026-09-09  Claude Sonnet 5 (Anthropic)
            added eof_model_from_covariance(),
            sample_new_models_from_ensemble(), and
            sample_new_models_from_covariance() (EOF/PCA section, after
            sample_physical_ensemble()), for femtic_ens_repair.py's new
            MOD_REPAIR_METHOD="eof_sample" option.
            eof_model_from_covariance() builds an EOFModel directly from
            a precomputed covariance (either the "low_rank"
            eigval/eigvec factorisation or a dense "full" cov, as saved
            by femtic_ens_post.py's COMPUTE_COV) instead of fitting one
            from a raw ensemble matrix, so sample_physical_ensemble()
            can be reused unchanged regardless of whether the covariance
            is fit on the fly or loaded from disk. The two
            sample_new_models_from_* wrappers handle the samples-as-rows
            <-> samples-as-columns transpose between femtic_ens_*.py's
            ens_matrix convention (n_members, n_free) and
            fit_eof_model()/sample_physical_ensemble()'s (ncells,
            nsamples) convention, so callers never touch
            EOFModel/fit_eof_model directly. Note:
            eof_generate_ensemble() (defined earlier in this section) is
            dead code -- its body is only a docstring, so it always
            returns None -- pre-existing and unrelated to this change;
            flagged here rather than fixed, pending confirmation of
            whether it should be implemented or removed.
2026-09-09  Claude Sonnet 5 (Anthropic)
            added pp_regen_every to generate_gst_model_ensemble():
            optional int controlling how often the *random* pilot-point
            component is redrawn (every member, as before, when None;
            once per block of pp_regen_every consecutive processed
            members otherwise, via a new position-keyed cache --
            pp_mode="random"'s whole point set, or the random-fill
            portion of "mixed"/"extrema"; pp_coords / the extrema
            skeleton are never affected either way). Pilot-point values
            are still redrawn every member regardless, so blocked
            members still differ from each other; only the locations are
            shared within a block. No effect for pp_mode="fixed"
            (nothing random to regenerate; a warning is printed if set
            anyway). Recorded in the pilot_points.npz archive
            (save_pilot_points=True) as "pp_regen_every" (-1 if not
            set), alongside the existing "seed" metadata.
            femtic_gst_prep.py's new MOD_PP_REGEN_EVERY threads through
            to this parameter -- see its README's matching entry.
2026-09-17  Claude Sonnet 5 (Anthropic)
            generate_data_ensemble gained a derive_pt_from_z parameter
            (default False), forwarded verbatim to femtic.modify_data.
            When True and a member's observe.dat has both an MT and a PT
            block, that member's PT data is overridden, after its normal
            reset/perturb pass, by the phase tensor of that same
            member's own already-perturbed Z (matched by site name and
            frequency), instead of PT being perturbed independently of
            Z; sites/frequencies without an MT match keep their
            independently-perturbed PT value.
2026-10-07  Claude Sonnet 5.5 (Anthropic)
            Reformatted this module docstring: the changelog was a mix of
            flush-left "Updated ..." paragraphs and indented "Modified: ..."
            blocks with inconsistent separators; now one "Provenance" list
            (date, author, indented text) as in the other py4mt modules.
            Wording of all earlier entries is unchanged; no code change.
2026-10-16  Claude Sonnet 5.5 (Anthropic)
            added a streaming mean/variance section (after
            generate_data_ensemble, before the EOF/PCA section):
            welford_update() (one-sample Welford update), batch_moments()
            ((n, mean, M2) of a chunk), chan_merge() (pairwise merge of
            two accumulators, Chan, Golub and LeVeque 1983, for combining
            chunks or MPI ranks) and moments_variance() (M2 / (n - ddof)).
            For ensembles too large to hold in memory, e.g. many
            nullspace-shuttle models.  Vectorised over cells; no change to
            existing functions.
2026-10-16  Claude Sonnet 5.5 (Anthropic)
            added streaming per-cell quantiles to the same section:
            hist_update() (accumulate chunks into per-cell fixed-bin
            histograms; histograms of equal range and bin count merge by
            plain addition, also across MPI ranks) and hist_quantiles()
            (quantiles with linear interpolation inside the bin, e.g. the
            1-sigma and 2-sigma probabilities of a normal distribution).
            Within one bin width of the empirical inverse-CDF quantile.  No
            change to existing functions.
2026-10-17  Claude Sonnet 5.5 (Anthropic)
            added streaming higher moments to the same section:
            batch_moments4() ((n, mean, M2, M3, M4) of a chunk),
            merge_moments4() (pairwise merge of two such accumulators,
            Pebay 2008 / Terriberry 2007 / Pebay et al. 2016; reduces to
            chan_merge() for n, mean, M2), skew_kurtosis() (skewness and
            excess kurtosis, optionally bias-corrected) and
            quantile_skewness() (Bowley coefficient from three quantiles,
            e.g. the 1-sigma or 2-sigma quantiles of hist_quantiles()).
            No change to existing functions.
2026-10-21  Claude Sonnet 5.5 (Anthropic)
            RTO prior perturbation corrected (audit of the femtic_rto
            workflow: ensemble spreads far too small compared with GST).
            (1) NEW sample_rto_prior() (+ prior_energy_ratio()): exact draws
            from N(0, (alpha (R^T R + lam I))^-1) via
            x = alpha^-1/2 Q^-1 (R^T xi1 + sqrt(lam) xi2), sparse LU or
            Jacobi-CG with tight tolerance.  (2) generate_rto_model_ensemble
            now uses it; new REQUIRED argument alpha (regularisation weight
            of the member inversions; the old code sampled with an implicit
            alpha = 1 and MOD_MU/MOD_PDF in femtic_rto_prep.py were never
            passed on); algo is now "auto"/"splu"/"cg" (legacy "low rank" /
            "full rank" are mapped with a DeprecationWarning, the old
            low-rank arguments are ignored with a warning); exactly
            len(members) draws are made; prints RMS std and the energy ratio
            of the draws; optional start_from_perturbed copies the perturbed
            model to resistivity_block_iter0.dat (symlink replaced, template
            untouched).  (3) sample_rtr_low_rank() DEPRECATED: randomized_svd
            returns the LARGEST singular values of R, i.e. the roughest modes
            with the SMALLEST prior variance 1/s^2 (0.1-0.5 % of the prior
            variance for 128 modes in a 3-D test; ensemble spread 0.2-0.3 of
            the correct value in a linear RTO test); it now warns when
            called.  (4) sample_rtr_full_rank() fixed: it drew
            (R^T R + lam I)^-1 R^T xi, whose covariance is
            Q^-1 R^T R Q^-1, not Q^-1 (smoothest modes damped by e/(e+lam),
            null space of R without variance); the missing sqrt(lam) * xi2
            term was added (lam is resolved by the new helper _resolve_lam,
            shared with make_precision_solver).  Also affects
            femtic.modify_model_npz(method="precision_sample").  When the
            solver is built inside the sampler, CG now defaults to
            rtol 1e-8 / atol 0 (was 1e-3 / 1e-4: 0.73 of the exact RMS std).
            (5) make_precision_solver docstring: rtol = 1e-2 was recommended
            for sampling, but a loose CG tolerance leaves the smoothest
            (highest-variance) modes under-resolved (9 % of their variance at
            rtol 1e-2, 72 % at 1e-3 in a Laplacian-type test); CG with
            ILU did not converge there (spilu is not an SPD preconditioner).
            (6) generate_rto_model_ensemble: optional remove_mean (default
            False) subtracts each draw's global mean; the constant mode of
            R^T R has a variance set by the arbitrary shift lam
            (std ~ 1/sqrt(n * alpha * lam) per cell) and dominates the
            printed RMS std although |R x|^2 does not see it; the printout
            now also gives the RMS std without the global mean.
2026-10-23  Claude Sonnet 5.5 (Anthropic)
            generate_gst_model_ensemble: two new optional parameters,
            pp_cache and pp_pos_offset, that let a caller who invokes the
            function repeatedly with n_samples=1 (e.g. femtic_nss.py, one
            Kriging call per null-space shuttle) keep the block structure
            of pp_regen_every across calls.  pp_cache is a caller-owned
            dict that holds the random pilot-point layout of the current
            block; pp_pos_offset is added to the position before the
            block id is computed (block_id = (pos + offset) // K), i.e.
            the global index of the first model of the call.  With both
            left at their defaults the behaviour is unchanged (the cache
            is local to the call).  Blocks older than the current one are
            dropped from the cache when a new block is opened, so the
            cache stays O(1) however many models are drawn.  Passing
            pp_cache without pp_regen_every raises ValueError (it would
            be silently ignored otherwise).
2026-11-16  Claude Sonnet 5.5 (Anthropic)
            Optional independent perturbation of the starting model
            (resistivity_block_iter0.dat) in the RTO ensemble.
            (1) generate_rto_model_ensemble: new argument perturb_iter0
            (default False).  If True, every member gets a SECOND, independent
            draw x0 ~ N(0, (alpha R^T R)^-1) -- same prior, same alpha, same
            solver -- which is added to the shared iter0 model (method="add")
            and written to a real iter0_file in the member directory (the
            symlink is replaced; the template is never written through it);
            the reference-model draw is unchanged.  Mutually exclusive with
            start_from_perturbed (which copies the SAME draw to iter0); the
            untouched iter0 model is kept as <iter0_file>_orig.dat.  The
            printout gets a second line for the iter0 draws.
            (2) sample_rto_prior: new argument n_sets (default 1).  n_sets > 1
            returns an array (n_sets, n_samples, n) of statistically
            independent sets from ONE factorisation of Q (instead of one LU per
            call).  The random numbers are consumed set by set, so set 0 uses
            exactly the random numbers of the single-set call with the same
            generator state (results identical up to round-off of the solver;
            bitwise in the tests): switching perturb_iter0 on or off does not
            change the reference draws for a given seed.  n_sets = 1 behaves
            exactly as before (bit-identical).
            (3) put_files: a link target that already exists as a REAL file
            (e.g. resistivity_block_iter0.dat after start_from_perturbed or
            perturb_iter0 in an earlier run) is now replaced by the link; before,
            os.symlink raised FileExistsError when generate_directories was
            re-run on such a tree.
            Not run on a real FEMTIC mesh (see tests/rto_iter0_test.py).
2026-11-16  Claude Sonnet 5.5 (Anthropic)
            generate_rto_model_ensemble: new argument iter0_const_range =
            (lo, hi) [log10 Ohm.m] (default None = off).  Every member's iter0
            file is filled with ONE homogeneous constant (all free regions),
            drawn independently per member, uniformly in log10(rho) in
            [lo, hi]; fixed regions (air, ocean, flag == 1) are kept by
            fem.insert_model.  Same file handling as perturb_iter0 (symlink
            replaced by a real file, template untouched, backup
            <iter0_file>_orig.dat).  The constants are drawn from rng AFTER the
            prior draws, so the reference-model draws do not depend on the
            option for a given seed.  Exclusive with perturb_iter0 and
            start_from_perturbed; lo <= hi (lo == hi gives the same constant
            for all members); method does not apply (the constant is an
            absolute log10 value).
2026-12-01  Claude Sonnet 5.5 (Anthropic)
            Shift and scale of the perturbed starting model: new keyword-only
            arguments iter0_shift (log10 Ohm.m, default 0) and iter0_scale
            (>= 0, default 1) of generate_rto_model_ensemble and
            generate_gst_model_ensemble.  Only the starting-model file is
            changed, never the reference model.  RTO:
            log10(rho0) = base + shift + scale * x (method="add"; base =
            template model, x = prior draw) or shift + scale * x ("replace");
            used with perturb_iter0 (its own draw) or start_from_perturbed
            (the reference draw).  GST: log10(rho0) = ref + shift +
            scale * (m_krig - ref), ref = template reference model, clipped
            again to [log_rho_min, log_rho_max].  Defaults leave the output
            unchanged.  New helpers _check_shift_scale, _free_region_bounds,
            _shift_scale_stats, _report_shift_scale (warns if starting values
            leave the region bounds of the block file).
            Bug fix, generate_gst_model_ensemble: a member file that is a
            symlink (referencemodel.dat in LINK_LIST with output_target
            "both" / "referencemodel") was written THROUGH the link, i.e. the
            shared template was overwritten and all members ended up with the
            last member's model.  The link is now replaced by a real copy
            before writing (new helper _materialize_link).
            Tested on a small synthetic mesh with a stand-in for gstools; not
            run on a real FEMTIC mesh.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
            Bug fix, generate_data_ensemble: a member observe.dat that is a
            symlink (GST: observe.dat in LINK_LIST) was perturbed THROUGH the
            link, i.e. TEMPLATES/observe.dat was overwritten and the noise
            accumulated from member to member.  The link is now replaced by a
            real copy first (_materialize_link).  AI-generated; review before
            production use.

2026-12-15  Claude Sonnet 5.5 (Anthropic)
            generate_data_ensemble: new keywords err_floor, err_ceil and
            err_limit_ref, forwarded to femtic.modify_data (lower / upper
            limit of the errors written to the members' observe.dat; MT
            limits as fractions of sqrt(|Zxy|*|Zyx|) or in ohm, VTF and PT
            absolute). Defaults: no limits, results unchanged. Needs the
            femtic.py of the same date. Tested on synthetic observe.dat
            files only. AI-generated; review before production use.
```
