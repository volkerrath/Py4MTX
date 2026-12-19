# femtic_ens_post.py

Algorithm-agnostic postprocessing of a FEMTIC ensemble: **calculations only**.

Collects all converged inversion members, computes summary statistics in
log10(rho) space, the optional sensitivity measures, the empirical covariance
and a bootstrap variance, and writes

- the results `.npz` (`ENSEMBLE_RESULTS`) with **everything the plot scripts
  need**: ensemble matrix, statistics, member list, best member, the perturbed
  models, initial models and reference model (`ENS_MODEL_SOURCE`, a string or a
  list, e.g. `"both"`, `["all"]`), and the nRMS table of all scanned members;
- the nRMS table as CSV (`NRMS_CSV`);
- the parameter summary `femtic_ens_post_summary.md`, including the directory
  scan report.

It draws nothing. Since 2026-11-08 the figures come from separate scripts that
read the results `.npz` (see "Relationship to other scripts"); together with
the data-level checks they are the "ens" family (quality control and ensemble
summary plots; plots of single models are the "mod" scripts):

| Script | Makes |
|---|---|
| `femtic_ens_plot_slices.py` | best-member and statistics slice panels |
| `femtic_ens_plot_bh.py` | borehole profiles and heat maps |
| `femtic_data_misfit.py` | method `"nrms"`: nRMS histogram of all scanned members (the same script does the data-level checks of `results_iter*.h5`) |

so that colours, slices, vertical exaggeration, the reference model or the
borehole list can be changed and re-plotted in seconds, without rescanning
the member directories. The former `PLOT_ONLY` mode of this script is what
these scripts do; the settings `PLOT_ONLY*`, `MOD_QC`, `MOD_STATS*`,
`MOD_SLICES`, `MOD_BH*`, `MOD_REF_*` and the other `MOD_*` plot parameters
moved with them (their documentation is in the readmes of the plot scripts).

Optionally only **N members drawn at random** from the accepted ones are used
(`ENS_SUBSAMPLE_N`, see "Random subsample").

Supersedes `femtic_rto_post.py`.

For a convergence-rate diagnostic over **every** scanned directory and a
REPAIR procedure for non-converged directories, see the companion script
`femtic_ens_repair.py` (and `femtic_ens_repair_readme.md`).

---

## Workflow

```
Ensemble sub-directories  (rto_*, gst_*, member_*, ...)
          |
          v
  nRMS filter  (NRMS_MAX, ITER_FALLBACK)          -> accepted members
          |
          v
  optional random draw of N members  (ENS_SUBSAMPLE_N)
          |
          v
  Load log10(rho)  ->  N_members x N_free matrix
          |
          +--> mean, variance, median, MAD, percentiles, Q-differences
          +--> bootstrap variance                (BOOTSTRAP_VAR)
          +--> sensitivity, SimRC                (COMPUTE_SENS, COMPUTE_SIMRC)
          +--> empirical covariance              (COMPUTE_COV, COV_METHOD)
          |
          v
  <PREFIX>_results.npz     <PREFIX>_nrms.csv     femtic_ens_post_summary.md
          |
          +--> femtic_ens_plot_slices.py   best + statistics slice figures
          +--> femtic_ens_plot_bh.py       borehole profiles, heat maps
          +--> femtic_data_misfit.py       nRMS histogram (method "nrms")
```

---

## Configuration parameters

All parameters are in the UPPERCASE user section at the top of the script.

### Ensemble input

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ENSEMBLE_DIR` | str | — | Root directory containing ensemble sub-directories. |
| `ENSEMBLE_NAME` | str | `"rto_*"` | Glob matched against sub-directory names. Only actual directories among the matches are scanned as ensemble runs (`os.path.isdir()` checked in step (1)); a stray file that happens to match the glob is skipped rather than being mistaken for a failed inversion run. |
| `ENSEMBLE_PREFIX` | str | `"rto"` | Prefix for `.npz` output keys and default filenames. Set to `"gst"`, `"ens"`, etc. as appropriate. |
| `ENSEMBLE_INDEX_RANGE` | tuple or None | `None` | Expected member numbers `(first, last)`, inclusive, e.g. `(0, 255)` for 256 members named `<ENSEMBLE_NAME>0` ... `<ENSEMBLE_NAME>255`. Used only by the "Directory numbering" part of the scan report in the parameter summary. `None` = the range found in the names (cannot show a missing first or last member). |
| `CNV_FILE` | str or list | `["femtic.cnv", "FEMTIC-DABIC.cnv"]` | Name of the convergence file in each member directory; a list gives candidates (first existing wins). |
| `NRMS_MAX` | float | `1.4` | Members whose final nRMS exceeds this value are skipped. |
| `ITER_FALLBACK` | bool | `True` | A member's model is taken from its best-nRMS iteration N. If `resistivity_block_iter<N>.dat` does not exist, `True` uses the best iteration that has a block file (iteration > 0, lowest nRMS among those with a file, ties: lower iteration -- usually N-1) and applies `NRMS_MAX` to *that* iteration's nRMS; the member enters with that iteration's model, sensitivity file and nRMS. It is logged and has status `accepted_fallback` in `NRMS_CSV`. With no usable alternative the member is skipped as `no_model_file`. `False` = skip without looking for another iteration. |
| `ENS_MODEL_SOURCE` | str or list | `"both"` | Which models are read and written to the results `.npz`: one string or a list of `"converged"`, `"perturbed"`, `"initial"`, `"reference"`, `"both"` (= converged + perturbed) and `"all"` (all four), in any order. `"converged"`: the best-fit model `resistivity_block_iter<N>.dat` of each member. `"perturbed"`: the member's **perturbed reference** (the RTO prior draw), file `ENS_PERTURBED_FILE`; see "Plotting the perturbed references" below. `"initial"`: the member's **starting model**, file `ENS_INITIAL_FILE`. `"reference"`: the **unperturbed reference model**, one model for the whole ensemble, file `ENS_REFERENCE_FILE`. The run's ensemble (`<P>_ens`, statistics, slices, covariance) is the first of converged, perturbed, initial in the list; the others are stored next to it. `["perturbed", "converged"]` is `"both"`, `["all"]` writes everything; see "Converged and perturbed together" and "Initial and reference models" below. |
| `ENS_PERTURBED_FILE` | str | `"referencemodel.dat"` | File name, inside each member directory, of the perturbed reference. `femtic_rto_prep.py` writes the draw to `referencemodel.dat` (a real file per member). `resistivity_block_iter0.dat` holds it only if the ensemble was prepared with `MOD_START_FROM_PERTURBED = True`; otherwise it is a link to the shared, unperturbed template. |
| `ENS_PERTURBED_SUFFIX` | str | `"_perturbed"` | Appended to `ENSEMBLE_PREFIX` when the run's ensemble is the perturbed models (`ENS_MODEL_SOURCE` has `"perturbed"` but not `"converged"`), so the results `.npz`, nRMS table, figures and `.npz` keys never overwrite those of the converged run. |
| `ENS_INITIAL_FILE` | str | `"resistivity_block_iter0.dat"` | File name, inside each member directory, of the initial (starting) model (`MOD_ITER0_FILE` of `femtic_rto_prep.py`). Used with `"initial"` in `ENS_MODEL_SOURCE`. |
| `ENS_INITIAL_SUFFIX` | str | `"_initial"` | Appended to `ENSEMBLE_PREFIX` when the run's ensemble is the initial models (`"initial"` without `"converged"` and `"perturbed"`). |
| `ENS_REFERENCE_FILE` | str or None | `None` | Block file of the unperturbed reference model for `"reference"`; `None` = `PRIOR_DIFF_FILE` (`<ENSEMBLE_DIR>/templates/referencemodel.dat`). It must have the mesh and free regions of the members. |


#### Using the perturbed references

```python
ENS_MODEL_SOURCE = "perturbed"      # default "converged"
# ENS_PERTURBED_FILE = "referencemodel.dat"
```

With `"perturbed"` the whole run (mean, median, percentiles, covariance, the
best member) describes the **prior** ensemble instead of the posterior one.
Rules:

- **Same members.** Which members take part is still decided by the converged inversion (`NRMS_MAX`, `ITER_FALLBACK`, a block file must exist for the best iteration), so the prior and the converged ensemble contain the same members and compare like for like. Raise `NRMS_MAX` to include every member. `"best"` is the member with the best converged nRMS; its perturbed reference is drawn.
- **Separate outputs.** `ENSEMBLE_PREFIX` gets `ENS_PERTURBED_SUFFIX` (`annecy_rto` -> `annecy_rto_perturbed`): results `.npz` (`ANNECY_RTO_PERTURBED_results.npz`), `*_nrms.csv` and `.npz` keys are separate files / keys. The `.npz` stores `<P>_model_source` and `<P>_model_file_name`. In the plot scripts set the same `ENSEMBLE_PREFIX` (or `ENSEMBLE_RESULTS`) to plot this run; the stored source is reported and used for the figure titles.
- **Switched off.** `COMPUTE_SIMRC` (it correlates the models with the converged responses; a message is printed). `COMPUTE_SENS` stays on: the sensitivities are those of the converged inversion.
- **Checks.** A member without `ENS_PERTURBED_FILE` is skipped (status `no_perturbed_file` in `NRMS_CSV`). A warning is printed if the file is a symbolic link in some members (shared template = unperturbed) or if all members are identical (zero spread).
- **Reference model.** The base, *unperturbed* reference (`MOD_REF_FILE` in the slice and borehole plot scripts) is never replaced by a member's file.

#### Converged and perturbed together (`"both"`)

```python
ENS_MODEL_SOURCE = "both"
```

The run is the **converged** run: `ENSEMBLE_PREFIX` is unchanged, and the statistics, covariance and results `.npz` are those of the converged ensemble. In addition every member's `ENS_PERTURBED_FILE` is read (row for row, same member order) and stored.

- **Stored.** The results `.npz` keeps `<P>_model_source = "converged"` and gains `<P>_ens_perturbed` (log10 rho, same shape as `<P>_ens`) and `<P>_perturbed_file_name`. `femtic_ens_plot_bh.py` uses them to draw every borehole for **both** ensembles (heat map, lines, converged and perturbed side by side or in separate figures; `MOD_BH_HEAT_FIGURE`).
- **Skipped members.** A member without `ENS_PERTURBED_FILE` is skipped *entirely* (`no_perturbed_file` in `NRMS_CSV`), so both matrices always hold the same members. A perturbed model with a different number of free parameters stops the run.
- **Warnings.** As for `"perturbed"`: symbolic-link or zero-spread perturbed files are reported. `COMPUTE_SIMRC` stays on (the ensemble is the converged one).

#### Initial and reference models, and lists

```python
ENS_MODEL_SOURCE = ["all"]                      # converged + perturbed + initial + reference
# ENS_MODEL_SOURCE = ["perturbed", "converged"]  # = "both"
# ENS_MODEL_SOURCE = ["converged", "initial", "reference"]
```

The ensemble of the run is the first of `converged`, `perturbed`, `initial` that is in the list (so `["all"]` and `"both"` are converged runs, as before); the other kinds are stored next to it and change nothing else.

| Kind | Stored as | What |
|---|---|---|
| `converged` | `<P>_ens` | best-nRMS model of each member |
| `perturbed` | `<P>_ens_perturbed` (+ `<P>_perturbed_file_name`) | `ENS_PERTURBED_FILE` of each member, row for row as `<P>_ens` |
| `initial` | `<P>_ens_initial` (+ `<P>_initial_file_name`) | `ENS_INITIAL_FILE` of each member, row for row |
| `reference` | `<P>_reference` (+ `<P>_reference_file_name`) | one vector, log10 rho, in the block order of `<P>_ens` |

`<P>_stored_models` lists the kinds the file holds. Rules:

- **Skipped members.** A member without `ENS_PERTURBED_FILE` / `ENS_INITIAL_FILE` is skipped entirely (status `no_perturbed_file` / `no_initial_file`), so all matrices hold the same members in the same order (also after a subsample). A model with another number of free parameters stops the run.
- **Initial = template?** `resistivity_block_iter0.dat` is a link to the shared, unperturbed template unless the ensemble was prepared with `MOD_PERTURB_ITER0`, `MOD_START_FROM_PERTURBED` or `MOD_ITER0_HOMOGENEOUS`. A link, or identical members, gives a *note* (not a warning): the matrix is then n identical rows.
- **Reference.** One model, not an ensemble: it needs at least one of the other kinds. A file that is missing, unreadable or of another structure is reported and left out; the run goes on.
- **Not the converged ensemble.** With `"initial"` (and no `"converged"`) `ENSEMBLE_PREFIX` gets `ENS_INITIAL_SUFFIX`, `COMPUTE_SIMRC` is switched off, and `<P>_model_source = "initial"`; the other kinds are stored next to it. `"perturbed"` behaves as before.
- **Prior difference and iter0 spread.** `PRIOR_DIFF_SOURCE = "perturbed"` and `COMPUTE_QDIFF_ITER0` need `"converged"` and `"perturbed"` in the list; the reference prior (`PRIOR_DIFF_FILE`) does not.
- **Reading.** `femtic.read_ensemble_results()` returns `res["initial"]`, `res["reference"]`, `res["initial_file"]`, `res["reference_file"]`, `res["stored_models"]`. The plot scripts ignore the new keys.

### Random subsample

```python
ENS_SUBSAMPLE_N      = 32        # None = all accepted members
ENS_SUBSAMPLE_SEED   = 42        # None = a different draw each run
ENS_SUBSAMPLE_SUFFIX = "_sub{n}" # may contain {n} and {seed}
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ENS_SUBSAMPLE_N` | int or None | `None` | `None` = use all accepted members. An integer N draws N members at random, **without replacement**, from the **accepted** members (those that passed `NRMS_MAX` / `ITER_FALLBACK` and have a model file; with `"perturbed"` / `"both"` also a perturbed file). Everything is then computed from these N only: statistics, sensitivity, SimRC, covariance, bootstrap, the `"best"` member (= best nRMS **within the draw**), the member list and the results `.npz`. `N >=` number of accepted members: all are used (a message is printed). |
| `ENS_SUBSAMPLE_SEED` | int or None | `None` | Seed of the draw. `None` = fresh OS entropy; an integer gives a reproducible draw. |
| `ENS_SUBSAMPLE_SUFFIX` | str | `"_sub{n}"` | Appended to `ENSEMBLE_PREFIX` when a draw is made, so the `.npz`, the nRMS table and the keys of the subsample never overwrite those of the full ensemble (`annecy_rto` -> `annecy_rto_sub32`; results file `ANNECY_RTO_SUB32_results.npz`). `{n}` = `ENS_SUBSAMPLE_N`, `{seed}` = `ENS_SUBSAMPLE_SEED`, e.g. `"_sub{n}_s{seed}"` to keep several draws side by side. The suffix is added after `ENS_PERTURBED_SUFFIX` if both apply. |

Notes:

- **What is drawn from.** The draw is made from the *accepted* members of the directory scan that is run now (the scan still reads every accepted member's model once). Drawing from an existing results `.npz` without rescanning is not implemented. For a fast run switch `COMPUTE_SENS` / `COMPUTE_SIMRC` off.
- **Sensitivity / SimRC** are computed for the drawn members only (their rows are remapped; members whose HDF5 file is missing are skipped there as in a full run).
- **Reproducibility.** The rows drawn are stored in the `.npz` as `<P>_subsample_idx` (indices into the accepted members in scan order), `<P>_subsample_n_accepted` and `<P>_subsample_seed` (`-1` = no seed), so a draw made with `ENS_SUBSAMPLE_SEED = None` can be reproduced afterwards.
- **nRMS table.** `NRMS_CSV` and `<P>_nrms_table` still list **all** scanned members (the histogram of the convergence rate is not about the draw); the accepted members that were not drawn get the status `accepted_not_drawn` (counted as accepted by the histogram). The drawn members are those in `<P>_model_list`.
- **Plotting.** Point the plot scripts at the subsample by using the same `ENSEMBLE_PREFIX` (with the suffix) or by setting `ENSEMBLE_RESULTS` to the subsample file.
- **Use.** Typical uses: how the spread and the percentiles depend on the ensemble size (draw N = 16, 32, 64 ... with different seeds), a quick preview of a large ensemble, or checking that a result does not hinge on a few members.

### Statistics

| Parameter | Type | Default | Description |
|---|---|---|---|
| `PERCENTILES` | list of float | `[2.3, 15.9, 50.0, 84.1, 97.7]` | Percentile levels (2-σ / 1-σ normal-equivalent). |
| `QDIFF_PAIRS` | list of `(lo, hi)` | `[(15.9, 84.1), (2.3, 97.7)]` | Percentile-pair differences `\|P_hi - P_lo\|` computed as extra, outlier-robust spread statistics (both values must also appear in `PERCENTILES`). The default gives both a 1-sigma-equivalent (`15.9`/`84.1`) and 2-sigma-equivalent (`2.3`/`97.7`) spread. Saved as `<P>_qdiff_<lo>_<hi>` and plottable under the same key in `MOD_STATS_WHAT`. |
| `COMPUTE_QDIFF_ITER0` | bool | `True` | Also store the spread of the iter0 models and its ratio to the converged one, for every `QDIFF_PAIRS` entry: `<P>_qdiff0_<lo>_<hi>` and `<P>_qratio_<lo>_<hi>` (see "Spread at iter0 and the ratio iterX / iter0" below). Needs `"converged"` and `"perturbed"` in `ENS_MODEL_SOURCE` (e.g. `"both"`, `["all"]`); otherwise a message is printed and no keys are written (never an error). |
| `QRATIO_MIN_ITER0` | float | `1e-6` | The ratio is `NaN` where the iter0 spread (log10 Ohm.m) is not larger than this, so there is no division by zero or by rounding noise (identical iter0 models, e.g. `referencemodel.dat` a symbolic link). |
| `COMPUTE_PRIOR_DIFF` | bool | `True` | Store the difference to the prior model, `<P>_diff_prior = model(ens) - model(prior)`, per free parameter in log10(Ohm.m) (see "Difference to the prior model" below). **Signed**: positive = the ensemble is more resistive than the prior; no absolute value is taken here (the plot script offers `abs_diff_prior`). A prior that cannot be used gives a message and no keys, never an error. |
| `PRIOR_DIFF_STAT` | str | `"mean"` | `model(ens)`: the `"mean"` or the `"median"` of this run's models (the converged ones, or the perturbed ones with `ENS_MODEL_SOURCE = "perturbed"`). Anything else is rejected. |
| `PRIOR_DIFF_SOURCE` | str | `"auto"` | `model(prior)`: `"reference"` = the unperturbed prior model, the block file `PRIOR_DIFF_FILE` (must have the members' mesh and free regions); `"perturbed"` = the same statistic of the members' perturbed references `ENS_PERTURBED_FILE` (needs `ENS_MODEL_SOURCE = "both"`; it differs from the reference by the sampling noise of the draws); `"auto"` = the reference if it can be used, else the perturbed ones if the run has them, else no difference. What was used is printed and stored in `<P>_diff_prior_info`. |
| `PRIOR_DIFF_FILE` | str | `ENSEMBLE_DIR/templates/referencemodel.dat` | Block file of the unperturbed prior model, used by `"reference"` / `"auto"`. It is the base of the RTO draws; the members' own `referencemodel.dat` are the perturbed ones. |


### Sensitivity statistics

Low ensemble spread (`VAR`/`ERR`/`MAD` above) is ambiguous on its own: it
can mean the data genuinely constrain a cell, or that regularisation
collapsed a null-space cell regardless of the data. This section adds
two independent sensitivity diagnostics to tell the two apart. Either diagnostic can be switched off independently and
degrades gracefully (printed warning, corresponding `.npz` keys and
panels in the plot script skipped) if its required per-member files are
missing for some or all members.

> **One normalisation, done right before storing.** FEMTIC's per-block
> sensitivity in `results_iterX.h5` (whichever `SENS_KIND` dataset is
> used) is confirmed **not** normalised: the raw kind is in the units of
> `sum|J|` and ranges far above 1, the volume-normalised kind is a density
> per m^3. Per kind, the statistics across the ensemble are taken of the
> sensitivity as it is (a member with a larger absolute sensitivity counts
> more, as in a plain ensemble mean); then
> - `mean`, `median`, `min`, `max`, `std` are each **divided by their own
>   max over the free blocks** and stored as **log10**, so every one of them
>   peaks at exactly `0` (value 1) and none exceeds it;
> - `cv = std / mean` is a ratio and stored as it is (linear).
>
> The native `[min, max]` of the five statistics is stored next to them
> (`<P>_sensitivity_native_range`), so the native value of a stored key is
> `10**key * max`. Because each statistic has its own divisor, comparing two
> of them (e.g. `max` against `mean`) needs the stored ranges. (Until
> 2026-11-15 (c) two versions were stored, `_na` -- each member divided by
> its own max, then aggregated -- and `_an` -- aggregated, then divided by
> the max of the mean, one divisor for all statistics, which let `max_an`
> and `std_an` exceed 1 -- plus `mean_raw` in native units; all dropped.)
>
> **log10.** The sensitivity statistics and the SimRC sums
> (`simrc_coef`/`simrc_corr`) are strictly positive and are stored,
> plotted and used in `MOD_ALPHA_SOURCE` (`femtic_ens_plot_slices.py`) as
> **log10** (values <= 0 -> NaN). E.g. `"sens_median > -3."` keeps cells
> whose median sensitivity is within three decades of its own maximum.
> `sens_cv` is a ratio and stays linear.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `COMPUTE_SENS` | bool | `True` | (1) Per-member linearised cumulative sensitivity, aggregated across the ensemble. Requires a `results_iter{numit}.h5` alongside each accepted member's `resistivity_block_iterX.dat` (FEMTIC's current, settled 2026-09-13 merged HDF5 output — see note below). |
| `SENS_H5_PATTERN` | str | `"results_iter{numit}.h5"` | Per-member HDF5 filename, relative to the member's run directory, with `{numit}` substituted by that member's best (accepted) iteration — the same iteration used for `ens_matrix`. Older ensembles predating the 2026-09-13 merged schema (separate `model_iterX.h5`) are not supported here. |
| `SENS_H5_GROUP` | str or `None` | `None` | HDF5 group containing the sensitivity dataset(s); `None` tries the file root, then falls back to `"model/sensitivity"` automatically (FEMTIC's real location in `results_iterX.h5`). |
| `SENS_KIND` | str | `"volume_normalised"` | Which precomputed per-block sensitivity dataset(s) to read, aggregate and store: `"raw"` (`sum\|J[:,block]\|`), `"volume_normalised"` (the same, divided by block volume, i.e. sensitivity density; `"volume_normalized"` is accepted as a spelling), or `"both"`. Each dataset is passed as `fem.read_h5_sensitivity()`'s `cumsens_key`. With one kind the `.npz` keys are the plain `<P>_sens_*` names. With `"both"` every key carries a kind suffix, `_cum` (raw) or `_vn` (volume-normalised), see "Output files". A member counts for `"both"` only if both datasets could be read and mapped, so the two sets always rest on the same members. Confirmed against an actual `results_iterX.h5` that neither dataset is normalised to a member's own max (the raw kind ranges far above 1); the ensemble statistics are therefore taken of the native values and each statistic is divided by its own max just before it is stored, see "One normalisation" above. Plotting: `MOD_SENS_KIND` in `femtic_ens_plot_slices.py` chooses the kind (raw or volume-normalised) of the `sens_*` panels and of the blanking. |
| `SENS_STORE_VOLUMES` | bool | `True` | Also store the volume of every free block (m^3) as `<P>_cell_volume`, in the order of `<P>_ens`. FEMTIC does not write block volumes; they are summed from the mesh inside the first usable member's `results_iter{numit}.h5` (`fem.read_h5_block_volumes()`; the mesh is taken to be the same for all members, as the region table already is). Only used with `COMPUTE_SENS`. A file without mesh is reported and the key is left out; the run goes on. Whenever the file also has both sensitivity datasets, the mesh volumes are compared with `raw / volume_normalised` and the result is printed (a wrong block order or a unit difference shows up there). |
| `SENS_JACOBIAN_KEY` | str | `"jacobian"` | Dataset name for a raw 2-D Jacobian, used only if `SENS_KIND`'s dataset is absent. In practice this never resolves against `results_iterX.h5` (the raw Jacobian only lives in the separate, fixed-name `jacobian.h5`, deliberately not consulted here — see below), so a missing `SENS_KIND` dataset just means that member is skipped for sensitivity. |
| `SENS_ERROR_KEY` | str or `None` | `"data_errors"` | Dataset name for a 1-D per-datum error vector used to weight the Jacobian sum if the fallback above ever fires; `None` disables weighting. |

> **No `jacobian.h5` fallback, by design.** If a member's `results_iter{numit}.h5` doesn't have sensitivity for that iteration (e.g. sensitivity calculation was disabled in `control.dat` for that step), this script does **not** fall back to reading `jacobian.h5` — that file is separate, has a fixed name, and may hold an entirely different (arbitrary "last computed") iteration than `numit`. That member is simply skipped for `COMPUTE_SENS`, with a printed warning, same as any other missing-file case.
| `COMPUTE_SIMRC` | bool | `True` | (2) Ensemble-native "SimRC" sensitivity from the model ensemble and the calculated responses (`cal_re`/`cal_im`, errors `re_err`/`im_err`) in `/data/data` of each member's `results_iter<numit>.h5` (same file as the sensitivity). Real parts of all rows plus imaginary parts of complex datatypes; columns with error <= 0 dropped. Members with NaN calculated values or a different data composition are skipped. |
| `SIMRC_ERR_WEIGHT` | bool | `True` | Divide each data column by its error (first usable member), so `simrc_coef` sums over mixed datatypes are dimensionless. `simrc_corr` is unaffected. |
| `SIMRC_CHUNK` | int | `200` | Data columns processed per chunk when accumulating the model/data cross-covariance — bounds peak memory to `O(SIMRC_CHUNK * n_free)` instead of forming the full `(n_data, n_free)` matrix. |

**Display options moved.** `SENS_ROI_NORMALIZE` (re-centre every plotted `sens_*`
panel on the ROI's own maximum) and the ROI value-range diagnostic belong to the
plotting and are now in `femtic_ens_plot_slices.py`.

**Why two measures instead of one.** (1) is a classical linearised
diagnostic (Christiansen & Auken, 2012, *Geophysics* 77, WB171,
doi:10.1190/geo2011-0393.1) computed once per member and then
aggregated — the aggregation (mean/median/min/max/std/CV across members)
guards against trusting a single, possibly locally atypical,
linearisation point; a large coefficient of variation (`<P>_sens_cv`)
flags cells where the linearised sensitivity itself is strongly
model-dependent (i.e. the problem is locally nonlinear there), which is
exactly where (2) should be trusted instead. (2) (Bobe, Keller & Van De
Vijver, 2021, *Geophysical Prospecting*, doi:10.1111/1365-2478.13068) is
built directly from the finite ensemble spread rather than an
infinitesimal derivative, so it remains valid in that nonlinear regime,
at the cost of needing a converged forward run (not just a Jacobian) per
member. SimRC in short: for each datum, the ensemble covariance between the
forward responses and each model parameter, divided by that parameter's
ensemble variance, is a regression coefficient that equals the
differential sensitivity for a linear forward problem; dividing by both
standard deviations gives a correlation. Summing `|coef|` / `|corr|` over
all data gives the cumulative measures stored here.

**Model iterX.h5 schema is provisional.** No writer for this file exists
elsewhere in the codebase yet; `fem.read_h5_sensitivity()`'s dataset
names are all configurable arguments (see `femtic_readme.md`) precisely
so this section can be pointed at whatever layout the actual FEMTIC HDF5
export ends up using once that pipeline is finalised (see the open item
"HDF5 archive schema compatibility with FEMTIC v5").


### Covariance

| Parameter | Type | Default | Description |
|---|---|---|---|
| `COMPUTE_COV` | bool | `True` | Set `False` to skip covariance estimation entirely. Statistics, percentiles, and slice plots are unaffected; only the `*_cov*` keys are omitted from the `.npz`. |
| `COV_METHOD` | str | `"full"` | `"full"` = dense empirical covariance. `"low_rank"` = thin SVD of the centred ensemble instead — see below. |
| `SPARSIFY` | bool | `True` | (`COV_METHOD="full"` only) Threshold small entries in the covariance to create a CSR sparse version. |
| `SPARSE_THRESH` | float | `1e-8` | Relative threshold: entries with `|C_ij| / max|C| ≤ SPARSE_THRESH` are zeroed. |

**`COV_METHOD="low_rank"`.** The empirical covariance of `n_members`
samples has rank ≤ `n_members - 1`. Since `n_members` (tens to a few
hundred) is normally far smaller than `n_free` (thousands to hundreds of
thousands of mesh cells), forming the dense `n_free × n_free` covariance
is both the slowest step in the script and, past a few thousand free
parameters, not something that fits in memory at all (e.g. `n_free=1e5`
→ 80 GB just to store it).

Instead, `"low_rank"` takes the thin SVD of the centred ensemble matrix
`Xc` (shape `n_members × n_free`):

```
Xc = U S Vᵀ         (economy SVD, cost O(n_members² · n_free))
C  = Xcᵀ Xc / (m-1) = Vᵀᵀ diag(S²/(m-1)) Vᵀ     — exact, not an approximation
```

This is stored as `f"{P}_cov_eigval"` (`(r,)`, `r = min(n_members, n_free)`)
and `f"{P}_cov_eigvec"` (`(n_free, r)`) in place of the dense `f"{P}_cov"`.
The full covariance reconstructs exactly as
`eigvec @ diag(eigval) @ eigvec.T`, and downstream consumers that only
need matrix-vector products, low-rank sampling, or leading eigenpairs
(e.g. `gdm.py`, prior sampling in `ensembles.py`) can use the factors
directly without ever forming the dense matrix. Cost drops to
`O(n_members² · n_free)` time and `O(n_members · n_free)` memory.

**Other ways to speed up `COV_METHOD="full"`**, if the dense matrix is
genuinely needed downstream:
- Make sure NumPy/SciPy are linked against a multi-threaded BLAS (OpenBLAS
  or MKL) — the `Xᵀ X` product inside `empirical_covariance` is a single
  `dgemm` call and will use all cores automatically; check with
  `numpy.show_config()` and set `OMP_NUM_THREADS` / `MKL_NUM_THREADS`
  before launching Python if it's pinned to one core.
- Cast `ens_matrix` to `float32` before the covariance call if the extra
  precision isn't needed — halves memory traffic and roughly doubles
  BLAS throughput on most hardware.
- If only a fixed block/neighbourhood structure of `C` is ever queried
  (e.g. covariance restricted to a region of interest), compute that
  sub-block directly (`Xc[:, idx].T @ Xc[:, idx]`) instead of the full
  matrix and slicing afterwards.
- For truly large `n_free` where even the low-rank factors are awkward,
  a randomized SVD (`sklearn.utils.extmath.randomized_svd` on `Xc`, or
  `scipy.sparse.linalg.svds`) approximates the same factorisation with
  fewer passes over the data — usually unnecessary here since the thin
  SVD above is already exact and cheap, but relevant if `n_members`
  itself becomes large (thousands).
- `joblib.Parallel` / `multiprocessing` can shard the outer product sum
  across process pools for the dense case, but for this problem shape
  (`n_members` small, `n_free` large) the algorithmic fix (`"low_rank"`)
  outperforms parallelizing the naive computation by orders of magnitude,
  so that's the recommended first step rather than adding process-level
  parallelism to the dense path.


### Bootstrap variance estimation

| Parameter | Type | Default | Description |
|---|---|---|---|
| `BOOTSTRAP_VAR` | bool | `False` | Enable an alternative bootstrap estimate of the ensemble variance, computed and saved alongside the plug-in `VAR`. |
| `BOOTSTRAP_N` | int | `500` | Number of bootstrap resamples. |
| `BOOTSTRAP_SEED` | int / `None` | `None` | `None` = fresh OS entropy; an integer makes the bootstrap reproducible. |

The plug-in variance (`np.var(ens_matrix, axis=0)`) uses each member
exactly once — a single point estimate. When `N_members` is small (order
30–100, typical for RTO/GST ensembles), that estimate itself can be
noisy. `BOOTSTRAP_VAR=True` resamples the `N_members` members with
replacement `BOOTSTRAP_N` times, computes the plug-in variance of each
resample, and reports:

- **`var_boot`** — the mean plug-in variance across all resamples. Generally
  a smoother, more stable estimate than the single `VAR` value, though for
  well-behaved ensembles the two are usually close (see the worked example
  in the script's own smoke-test: with 40 synthetic members drawn from a
  known distribution, plug-in and bootstrap variance agreed to within a
  few percent).
- **`var_boot_se`** — the bootstrap standard error *of `var_boot` itself*
  (i.e. how much the variance estimate would be expected to jitter from
  one 32-64-member ensemble to another) — a diagnostic of estimator
  noise, not a spread statistic of the model. Not plotted by default;
  add `"var_boot_se"` to `MOD_STATS_WHAT` and an entry to `MOD_STATS_STYLE`
  in `femtic_ens_plot_slices.py` if you want a slice figure of it.
- **`err_boot`** = `sqrt(var_boot)`, on the same scale as `MAD`/`QDIFF`,
  stored in the `.npz` when `BOOTSTRAP_VAR=True`; `femtic_ens_plot_slices.py`
  plots it when `"err_boot"` is in its `MOD_STATS_WHAT`.

Cost is `O(BOOTSTRAP_N × n_members × n_free)` time and `O(n_free)` memory
(running sums, not a stored `(BOOTSTRAP_N, n_free)` array) — independent
of mesh size in memory, and linear in `BOOTSTRAP_N` in time. `BOOTSTRAP_N
= 500` is a reasonable default; reduce for a quick look, increase (e.g.
2000+) to shrink `var_boot_se` further if the plug-in-vs-bootstrap spread
matters for your analysis.


### Output

| Parameter | Type | Default | Description |
|---|---|---|---|
| `RESULTS_DIR` | str | `<ENSEMBLE_DIR>/results/` | Directory for **all** outputs of this script (results `.npz`, nRMS table). The plot scripts read the `.npz` from here and write their figures here by default. Created if missing. |
| `ENSEMBLE_RESULTS` | str | `<RESULTS_DIR>/<PREFIX.upper()>_results.npz` | Path of the output `.npz` file. |
| `NRMS_CSV` | str | `<RESULTS_DIR>/<PREFIX>_nrms.csv` | Per-member best-nRMS table (CSV): member, best iteration, nRMS, status (`accepted`, `accepted_fallback`, `accepted_not_drawn`, `rejected_nrms_max`, `no_model_file`, `no_perturbed_file`). Always written. The same table is stored in the `.npz` (`<P>_nrms_table`). |
| `OUT` | bool | `True` | Verbose console output. |

### Block-file reading

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_OCEAN` | bool / None | `None` | Ocean flag handed to the resistivity-block reader; must match the FEMTIC inversion that produced the ensemble. `None` = auto-infer; `True`/`False` forces ocean-present/absent. The air / ocean sentinel resistivities and the mesh belong to the plot scripts. |


---

## Output files

### `.npz` archive

Keys follow the pattern `<PREFIX>_<stat>` (`<P>` below; `ENSEMBLE_PREFIX` with
`ENS_PERTURBED_SUFFIX` / `ENS_SUBSAMPLE_SUFFIX` where they apply). The plot
scripts read the file with `femtic.read_ensemble_results()`.

| Key | Shape | Description |
|---|---|---|
| `<P>_model_list` | `(N, 3)` | `[block_file, n_iter, nRMS]` per accepted member. |
| `<P>_ens` | `(N_members, N_free)` | Stacked ensemble in log₁₀(Ω·m). Rows are the converged models, or the members' perturbed references with `ENS_MODEL_SOURCE = "perturbed"`. |
| `<P>_model_source` | str | `"converged"`, `"perturbed"` or `"initial"`: which model of each member the rows of `<P>_ens` are (`<P>_model_list` then lists the perturbed files). Absent in files from before 2026-10-31 (= converged). |
| `<P>_ens_perturbed` | `(N_members, N_free)` | Only with `ENS_MODEL_SOURCE = "both"`: the members' perturbed models in log10(Ohm.m), row for row as `<P>_ens` (which stays the converged ensemble, `<P>_model_source = "converged"`). Read by `femtic_ens_plot_bh.py` for the borehole figure. `<P>_perturbed_file_name` holds the file name. |
| `<P>_model_file_name` | str | `ENS_PERTURBED_FILE`, `ENS_INITIAL_FILE` or `resistivity_block_iter<N>.dat`, by `<P>_model_source`. |
| `<P>_ens_initial` | `(N_members, N_free)` | `"initial"` next to another ensemble: the members' initial models in log10(Ohm.m), row for row as `<P>_ens`. `<P>_initial_file_name` holds the file name. |
| `<P>_reference` | `(N_free,)` | `"reference"`: the unperturbed reference model in log10(Ohm.m), block order of `<P>_ens`. `<P>_reference_file_name` holds the file it was read from. |
| `<P>_stored_models` | `(k,)` str | The kinds of model in the file: the one of `<P>_ens` first, then `perturbed`, `initial`, `reference` as present. |
| `<P>_cov` | `(N_free, N_free)` | Empirical covariance matrix. Present only if `COMPUTE_COV=True` and `COV_METHOD="full"`. |
| `<P>_cov_eigval` | `(r,)` | Covariance eigenvalues, `r = min(N_members, N_free)`. Present only if `COMPUTE_COV=True` and `COV_METHOD="low_rank"`. |
| `<P>_cov_eigvec` | `(N_free, r)` | Covariance eigenvectors; `C = eigvec @ diag(eigval) @ eigvec.T`. Present only if `COMPUTE_COV=True` and `COV_METHOD="low_rank"`. |
| `<P>_avg` | `(N_free,)` | Element-wise mean over members. |
| `<P>_var` | `(N_free,)` | Element-wise variance over members (plug-in, ddof=0). |
| `<P>_err` | `(N_free,)` | `sqrt(var)` — standard deviation, on the same scale as `MAD`/`QDIFF`. |
| `<P>_med` | `(N_free,)` | Element-wise median over members. |
| `<P>_mad` | `(N_free,)` | Median absolute deviation. |
| `<P>_prc` | `(N_prc, N_free)` | Percentile values at `PERCENTILES` levels. |
| `<P>_prc_levels` | `(N_prc,)` | The `PERCENTILES` levels themselves, for self-describing output. |
| `<P>_qdiff_<lo>_<hi>` | `(N_free,)` | `\|P_hi - P_lo\|` per free parameter, one key per `QDIFF_PAIRS` entry (e.g. `<P>_qdiff_15_9_84_1`, `<P>_qdiff_2_3_97_7`). |
| `<P>_qdiff0_<lo>_<hi>` | `(N_free,)` | The same `\|P_hi - P_lo\|` of the **iter0** models (the members' `ENS_PERTURBED_FILE`, the RTO prior draw), one key per `QDIFF_PAIRS` entry (e.g. `<P>_qdiff0_15_9_84_1`). Present with `ENS_MODEL_SOURCE = "both"` and `COMPUTE_QDIFF_ITER0=True`. |
| `<P>_qratio_<lo>_<hi>` | `(N_free,)` | `<P>_qdiff_<lo>_<hi> / <P>_qdiff0_<lo>_<hi>`: the spread at iterX over the spread at iter0, X = the best-nRMS iteration of each member. `< 1` = narrowed by the data; `NaN` where the iter0 spread `<= QRATIO_MIN_ITER0`. Present with `<P>_qdiff0_*`. |
| `<P>_qratio_info` | str | Which models the ratio is made of (text). Present with `<P>_qratio_*`. |
| `<P>_diff_prior` | `(N_free,)` | **Signed** difference `model(ens) - model(prior)` in log10(Ohm.m): `PRIOR_DIFF_STAT` of this run's models minus the prior model (`PRIOR_DIFF_SOURCE`); positive = more resistive than the prior. Present only if `COMPUTE_PRIOR_DIFF=True` and a prior could be used. No absolute value is stored: plot with `"diff_prior"` or, for the size alone, `"abs_diff_prior"` (made from it by `femtic.ensemble_stat_map()`). |
| `<P>_prior` | `(N_free,)` | The prior model in log10(Ohm.m) that was subtracted (the reference file, or the statistic of the perturbed references). Present with `<P>_diff_prior`. |
| `<P>_diff_prior_info` | `(3,)` str | `[PRIOR_DIFF_STAT, "reference" or "perturbed", text]`: which statistic and which prior were used. Present with `<P>_diff_prior`. |
| `<P>_var_boot` | `(N_free,)` | Bootstrap mean variance across `BOOTSTRAP_N` resamples. Present only if `BOOTSTRAP_VAR=True`. |
| `<P>_err_boot` | `(N_free,)` | `sqrt(var_boot)`. Present only if `BOOTSTRAP_VAR=True`. |
| `<P>_var_boot_se` | `(N_free,)` | Bootstrap standard error of `var_boot` itself (estimator-noise diagnostic, not a model spread statistic). Present only if `BOOTSTRAP_VAR=True`. |
| `<P>_sens_mean`, `<P>_sens_median`, `<P>_sens_min`, `<P>_sens_max`, `<P>_sens_std` | `(N_free,)` | Ensemble mean / median / min / max / standard deviation (ddof=1) over the members of the per-block sensitivity (`SENS_KIND`'s native units), each **divided by its own max over the free blocks and stored as log10** (so each peaks at exactly `0`). Present only if `COMPUTE_SENS=True` and at least one member's `results_iterX.h5` was found. The native value is `10**key * max`, the max being in `<P>_sensitivity_native_range`. |
| `<P>_sens_cv` | `(N_free,)` | Coefficient of variation `std / mean` of the native sensitivity (a ratio: no normalisation, stored linear) -- large values flag cells where the linearised sensitivity is strongly model-dependent (nonlinear regime). Same presence condition. |
| `<P>_sens_<stat>_cum`, `<P>_sens_<stat>_vn` | `(N_free,)` | **Only with `SENS_KIND = "both"`**: the 6 keys above (`mean`, `median`, `min`, `max`, `std`, `cv`), once for the raw sensitivity (suffix `_cum`, e.g. `<P>_sens_mean_cum`) and once for the volume-normalised one (suffix `_vn`, e.g. `<P>_sens_cv_vn`). The plain, unsuffixed names are then absent. Same log10 / linear rules (`cv` linear); each statistic of each kind is divided by its own max. |
| `<P>_cell_volume` | `(N_free,)` | Volume of every free block in m^3, in the order of `<P>_ens` (so `<P>_sens_*_raw / cell_volume` relates the raw to the volume-normalised sensitivity). Summed from the mesh of the first usable member's `results_iter<numit>.h5`. Present only if `COMPUTE_SENS=True`, `SENS_STORE_VOLUMES=True` and a member with a mesh in its results file was found. The same for all subsamples. Absent in files from before 2026-11-15. |
| `<P>_sensitivity_kinds` | `(n_kinds,)` str | Which sensitivity datasets the `<P>_sens_*` keys hold: `["volume_normalised"]`, `["raw"]` or `["raw", "volume_normalised"]`. Present whenever any `<P>_sens_*` key is. Deliberately not named `<P>_sens_*`: `femtic.read_ensemble_results()` reads every `<P>_sens_*` key as a float array. |
| `<P>_sensitivity_key_suffixes` | `(n_kinds,)` str | Key suffix of each kind in `<P>_sensitivity_kinds`: `[""]` for a single kind, `["_cum", "_vn"]` for `"both"`. |
| `<P>_sensitivity_native_range` | `(n_kinds, 5, 2)` | Native `[min, max]` over the free blocks of the ensemble mean / median / min / max / std of each kind (rows follow `<P>_sensitivity_kinds`; positive finite values; `NaN` where there are none, e.g. the std of one member). The max is the divisor of the stored key of that statistic: native value = `10**key * max`. The statistics are named in `<P>_sensitivity_range_stats`. Absent in files from before 2026-11-15 (c). |
| `<P>_sensitivity_range_stats` | `(5,)` str | `["mean", "median", "min", "max", "std"]`, the middle axis of `<P>_sensitivity_native_range`. |
| `<P>_simrc_coef` | `(N_free,)` | Cumulative `\|regression coefficient\|` between the forward-response ensemble and the model ensemble (Bobe, Keller & Van De Vijver, 2021). Present only if `COMPUTE_SIMRC=True` and at least one member's result files were found. |
| `<P>_simrc_corr` | `(N_free,)` | Cumulative `\|correlation\|`, the normalised counterpart of `<P>_simrc_coef`. Same presence condition. |
| `<P>_best` | `(N_free,)` | log10(rho) of the best-nRMS member (within the draw when subsampled), free blocks. Plotted as the `"best"` panel by `femtic_ens_plot_slices.py` (the block-file structure comes from a template, see there). |
| `<P>_best_member` / `_best_file` / `_best_iter` / `_best_nrms` | str / str / int / float | Directory name, model file, iteration and nRMS of that member. |
| `<P>_nrms_table` | `(n_scanned, 4)` str | nRMS table of **all** scanned members, accepted or not: member, best iteration, nRMS, status (same content as `NRMS_CSV`). Read by `femtic_data_misfit.py` (method `"nrms"`). Absent in files from before 2026-11-08 (the CSV is then used). |
| `<P>_nrms_max` | float | `NRMS_MAX` of the run (the threshold line in the histogram). |
| `<P>_subsample_idx` | `(N,)` int | Only with `ENS_SUBSAMPLE_N`: indices of the drawn members among the accepted members (scan order). |
| `<P>_subsample_n_accepted` | int | Only with `ENS_SUBSAMPLE_N`: number of accepted members the draw was made from. |
| `<P>_subsample_seed` | int | Only with `ENS_SUBSAMPLE_N`: `ENS_SUBSAMPLE_SEED`, `-1` if it was `None`. |

If `COMPUTE_COV=False`, none of the `<P>_cov*` keys are present.
All `<P>_sens_*` keys except `<P>_sens_cv_*`, and `<P>_simrc_coef`/`<P>_simrc_corr`, are **log10** since 2026-09-25 (non-positive values -> NaN).
If `COMPUTE_SENS=False`, or no accepted member's `results_iterX.h5` was found, none of the `<P>_sens_*` keys are present.
If `COMPUTE_SIMRC=False`, or no accepted member's result files were found, neither `<P>_simrc_coef` nor `<P>_simrc_corr` is present.

### Figures

This script writes no figures and no statistics block files. The block files
of the statistics panels, the slice figures, the borehole figures and
`<MOD_BH_FILE>.npz` are written by the plot scripts; see their readmes.

### Parameter summary and directory scan report

At the end of every run `femtic_ens_post_summary.md` is written by
`utl.write_param_summary()` (the UPPERCASE settings, script path, run
date/time) in `ENSEMBLE_DIR`, the same place as for `femtic_ens_repair.py` and the
plot scripts (until 2026-11-08 it was written next to the script).
After every run a section
**"Directory scan report"** is appended to that file. It accounts for every
scanned directory and says why each one that is *not* in the ensemble was left
out:

| Reason | Meaning |
|---|---|
| `no_cnv_file` | none of the `CNV_FILE` names exists in the directory |
| `cnv_unreadable` | the convergence file has no usable header row |
| `cnv_no_iterations` | the convergence file has no data rows or no iteration > 0 |
| `rejected_nrms` | best nRMS (iterations > 0) above `NRMS_MAX` |
| `no_model_file` | no `resistivity_block_iter<N>.dat` for the best iteration and no usable fallback (the detail names the iteration and why no fallback was possible) |
| `no_perturbed_file` | `"perturbed"` in `ENS_MODEL_SOURCE`: `ENS_PERTURBED_FILE` is missing (the member itself converged) |
| `no_initial_file` | `"initial"` in `ENS_MODEL_SOURCE`: `ENS_INITIAL_FILE` is missing (the member itself converged) |

The section holds the counts (scanned = accepted + not accepted; a warning line
appears if that does not add up), a count-per-reason table, a per-directory
table (directory, reason, detail), the members accepted via `ITER_FALLBACK`
(best iteration -> iteration used), and glob matches that are not directories.
`NRMS_CSV` is unchanged: it has no row for directories without a usable
convergence file, the report does. If the summary file cannot be appended to,
the report is written to `femtic_ens_post_scan_report.md` in its place.
**Directory numbering.** The report always gives the number of glob matches next
to the number of directories scanned (they differ when a match is a file or a
broken symbolic link). It then reads the number that follows `ENSEMBLE_NAME` in
every matching name and compares it with the expected range
(`ENSEMBLE_INDEX_RANGE`, default: the range found in the names). It lists, if
present:

- numbers with **no entry at all** (nothing starts with `<ENSEMBLE_NAME><number>`: never created, deleted, renamed, or elsewhere) -- this is how a "255 scanned, 256 expected" difference is traced to a number;
- numbers matched **only by a non-directory** (file, broken symbolic link);
- numbers matched by **more than one name** (e.g. `X` and `X_restart`);
- names with a number outside the expected range, and names without a number.

Zero-padded numbers are fine (`007` = 7). With the default (inferred) range a
missing first or last member cannot be seen; set `ENSEMBLE_INDEX_RANGE = (0, 255)`
for a known ensemble size.

Plain ASCII only (other characters in directory names show as `?`).

**Contents of the results file.** After the scan report, `femtic_ens_post_summary.md`
ends with a section **"Contents of the results file"**: the file, its size, the
number of members and free parameters, and a table with the key, shape, type and
meaning of every array in the `.npz` just written, in file order (made by
`femtic.append_results_contents()`). The list is read back from the file, so it
shows what was really stored (for example which optional keys are present). The
same list is printed to the console right after "Results saved" (plain text with
aligned columns, `femtic.print_results_contents()`; only if `OUT = True`).


## Difference to the prior model

`<P>_diff_prior` is `model(ens) - model(prior)` in log10(Ohm.m), per free
parameter and **signed** (positive = the ensemble is more resistive than the
prior). It shows where the data moved the ensemble away from the prior; where
it is near zero the prior is what the model still says.

- `model(ens)` is the mean (default) or median (`PRIOR_DIFF_STAT`) of the
  run's models, i.e. the same `<P>_avg` / `<P>_med` that is stored; the
  difference is exactly `<P>_avg - <P>_prior`. With `ENS_SUBSAMPLE_N` it is
  the statistic of the drawn members.
- `model(prior)` is, by `PRIOR_DIFF_SOURCE`, the unperturbed reference model
  (`PRIOR_DIFF_FILE`, default `ENSEMBLE_DIR/templates/referencemodel.dat`) or
  the same statistic of the members' perturbed references
  (`"converged"` and `"perturbed"` in `ENS_MODEL_SOURCE`, e.g. `"both"`; with the same drawn rows after a subsample).
  The two differ by the sampling noise of the RTO draws, so with only a few
  members the reference is the cleaner choice; `"auto"` takes it when it can
  be used and says in the log when it fell back.
- A prior that is missing, unreadable or of another structure (number of free
  parameters) gives a printed reason and no keys; the rest of the run is not
  affected.
- With `ENS_MODEL_SOURCE = "perturbed"` the ensemble *is* the perturbed
  models, so only a reference prior gives a difference (it measures the
  sampling noise of the prior draws); no reference file means no keys.
- The absolute value is not stored: in `femtic_ens_plot_slices.py` add
  `"diff_prior"` (signed, diverging map) and/or `"abs_diff_prior"` to
  `MOD_STATS_WHAT`, or use either as the name in `MOD_ALPHA_SOURCE`.
  Needs the `femtic.py` and `femtic_ens_plot_slices.py` of 2026-11-15.
- Not stored for a results file made before this change; the plot scripts
  then skip the panel with a printed message.


## Spread at iter0 and the ratio iterX / iter0

`<P>_qdiff_<lo>_<hi>` is the spread of the **converged** models: `|P_hi - P_lo|`
over the members, per free parameter, in log10(Ohm.m), each member taken at its
best-nRMS iteration X (`resistivity_block_iter<X>.dat`, X from `femtic.cnv`).
Two keys put it in relation to where the ensemble started:

- `<P>_qdiff0_<lo>_<hi>`: the same spread of the **iter0** models, i.e. the
  perturbed references (`ENS_PERTURBED_FILE`, default `referencemodel.dat`, the
  RTO prior draw) of the same members. It is what the prior says.
- `<P>_qratio_<lo>_<hi>` = `qdiff / qdiff0`: iterX over iter0. Below 1 the data
  narrowed the ensemble at that block (0.5: the spread is halved); near 1 the
  prior is what is left (the data say little there, which is also what low
  sensitivity looks like); above 1 the inversion widened it.

Details:

- Both spreads are made with the same `numpy.percentile` estimate and the same
  levels, so the ratio compares like with like; `qratio * qdiff0 = qdiff`
  wherever the ratio is defined.
- One pair of keys per `QDIFF_PAIRS` entry whose levels are in `PERCENTILES`
  (the 1-sigma-equivalent `15.9` / `84.1` and the 2-sigma-equivalent
  `2.3` / `97.7` by default).
- Needs `"converged"` and `"perturbed"` in `ENS_MODEL_SOURCE` (`"both"`, the default, or a list): the iter0 and the converged
  models of the **same** members are then loaded, row for row (with
  `ENS_SUBSAMPLE_N` the same drawn rows). With `"converged"` there are no iter0
  models, with `"perturbed"` the run itself is the iter0 ensemble and its
  `<P>_qdiff_*` already is the iter0 spread: a message is printed and no keys are
  written.
- `ENS_PERTURBED_FILE` decides what iter0 is. `referencemodel.dat` holds the
  draw of every member. `resistivity_block_iter0.dat` holds it only if the
  ensemble was prepared with `MOD_START_FROM_PERTURBED = True`; otherwise it is a
  link to the shared template, all members are identical and the iter0 spread is
  zero. Then the ratio is `NaN` everywhere and the run says so.
- `NaN` also where the iter0 spread is `<= QRATIO_MIN_ITER0`: free parameters
  that the perturbation left (almost) unchanged. Fixed regions (air, ocean) are
  not free parameters and are not in the arrays at all.
- The run prints, per pair, the range of the iter0 spread, the median ratio, the
  share of the blocks with a ratio below 1 and the number of `NaN` blocks.
- Plot them with `femtic_ens_plot_slices.py`: add `"qdiff0_15_9_84_1"` and/or
  `"qratio_15_9_84_1"` (also `"..._2_3_97_7"`) to `MOD_STATS_WHAT` (commented
  lines show it); the ratio has its own style (`"coolwarm"`, `clim=[0, 2]`, so
  1 is the neutral colour) and can be the name in `MOD_ALPHA_SOURCE`
  (`"qratio_15_9_84_1 < 0.5"`). Needs the `femtic.py` and
  `femtic_ens_plot_slices.py` of 2026-11-22.
- Not stored for a results file made before this change; the plot scripts then
  skip the panel with a printed message.


## Quick start

```bash
conda activate EM
# 1. Compute (slow: scans the ensemble). Edit ENSEMBLE_DIR, ENSEMBLE_NAME,
#    ENSEMBLE_PREFIX, NRMS_MAX at the top of the script.
python femtic_ens_post.py

# 2. Plot (fast, repeat as often as needed; each script has its own settings)
python femtic_ens_plot_slices.py
python femtic_ens_plot_bh.py
python femtic_data_misfit.py          # METHODS = ("nrms",), NRMS_RESULTS = the .npz

# Variants of step 1:
#   ENS_MODEL_SOURCE = "perturbed" | "both" | ["all"] prior (perturbed), initial, reference models
#   ENS_SUBSAMPLE_N = 32, ENS_SUBSAMPLE_SEED = 1     32 random members
```

---

## Relationship to other scripts

| Script | Purpose |
|---|---|
| `femtic_rto_prep.py` | Generate RTO ensemble members. |
| `femtic_gst_prep.py` | Generate GST ensemble members. |
| **`femtic_ens_post.py`** | Postprocess any ensemble: statistics, sensitivity, covariance, bootstrap; writes the results `.npz`. No plotting. |
| `femtic_ens_plot_slices.py` | Reads the `.npz`: best-member and statistics slice panels (`MOD_QC` / `MOD_STATS` of the former `femtic_ens_post.py`). |
| `femtic_ens_plot_bh.py` | Reads the `.npz`: borehole profiles and heat maps (`MOD_BH` of the former `femtic_ens_post.py`). |
| `femtic_data_misfit.py` | Quality control. Method `"nrms"` reads the `.npz`: nRMS histogram (formerly part of `femtic_ens_post.py`, for a short time `femtic_ens_plot_misfit.py`); the other methods check the data fit of `results_iter*.h5`. |
| `femtic_ens_repair.py` | Convergence diagnostic over all scanned directories and REPAIR of non-converged ones; shares the scan-report helpers (`femtic.build_scan_report`) with this script. |
| `femtic_ens_plot.py` | **Superseded** by the "ens" scripts above and by the batch option of `femtic_mod_plot_slice.py` / `femtic_mod_plot_bh.py`; may be deleted. |
| `femtic_mod_math.py` | Write average and smoothed-median as block files from an N-subset. |
| `femtic_mod_edit.py` | Apply arithmetic operations to a single model. |
| `femtic_mod_plot_slice.py` | Slice figures of a single model, or one per model for a list / glob / run directories (`MODEL_ITER`), with an optional catalog PDF (the former per-member "iter0 / best" figures). |
| `femtic_mod_plot_bh.py` | Borehole logs of a single model, or one per model (same batch option). |

---

## Provenance

Change history: [femtic_ens_post_changelog.md](femtic_ens_post_changelog.md)
