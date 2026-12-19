# README\_femtic\_gst\_prep.md

Preparation script for the **Geostatistical (GST)** ensemble algorithm applied
to FEMTIC magnetotelluric inversion.

## Purpose

`femtic_gst_prep.py` creates a complete ensemble of perturbed data files and
geostatistically generated initial resistivity models that are ready to be
submitted as independent FEMTIC inversion runs.  After all ensemble members
have converged, the results can be collected and analysed for uncertainty
quantification (see references below).

The key difference from the RTO approach (`femtic_rto_prep.py`) is in the
**model perturbation**: instead of sampling from a roughness-matrix prior, each
member starts the inversion from a structurally distinct initial model built by
Kriging random resistivity values from a sparse pilot-point cloud to every mesh
cell.  The data perturbation is unchanged.

## Algorithm outline

For each ensemble member *i = 1 … N*:

1. **Perturbed data** — draw `d̃ ~ N(d, C_d)` by adding scaled Gaussian noise
   to the observed data (`observe.dat`).  Identical to the RTO step.
2. **Pilot-point values** — draw log₁₀(ρ) values at a set of pilot points,
   per `MOD_PP_VALUE_MODE`:
   - `"uniform"` (default) — uniformly from `[log_rho_min, log_rho_max]`,
     independent of location.
   - `"reference"` — `referencemodel(nearest free region) ± MOD_PP_VALUE_DELTA`
     (log₁₀ Ω·m), anchoring each pilot point to the local reference value.
3. **Kriging** — interpolate and extrapolate the pilot-point values to all
   FEMTIC mesh cell centres via Ordinary Kriging (gstools).
4. **Clamp** — clip the Kriged field to `[log_rho_min, log_rho_max]`.
5. **Write** — save the field as `resistivity_block_iter0.dat` and/or
   `referencemodel.dat` in the member directory.
6. **Solve** — the deterministic FEMTIC inversion is run on each
   `(d̃, m₀⁽ⁱ⁾)` pair (performed externally, not by this script).

## Workflow

```text
femtic_gst_prep.py   →   ensemble directories with
                          perturbed observe.dat  &
                          resistivity_block_iter0.dat
                          (+ referencemodel.dat if MOD_OUTPUT_TARGET = "both")
                          + diagnostic plots
                                 ↓
                          (run FEMTIC on each member)
                                 ↓
femtic_gst_post.py   →   collect results & statistics
```

No upstream roughness-matrix computation is required (contrast with
`femtic_rto_rough.py` → `femtic_rto_prep.py`).

## Reproducibility

By default `RANDOM_SEED = None`, so every run draws fresh pilot-point
locations/values (and, if `PERTURB_DAT`, fresh data perturbations) from OS
entropy — no two runs produce the same ensemble. Set `RANDOM_SEED` to an
integer for a bit-for-bit reproducible ensemble instead: the single shared
`rng = np.random.default_rng(RANDOM_SEED)` drives pilot-point placement and
values, the optional data perturbation (`ens.generate_data_ensemble` now
accepts and forwards `rng`), and the `VIZ_SAMPLES` diagnostic-plot draw.
The resolved seed is echoed to the console and recorded in
`pilot_points.npz` (see below), so a given ensemble's provenance is
self-describing even if this script's config is edited afterwards.


## Plot-only mode (`PLOT_ONLY`)

Set `PLOT_ONLY = True` to skip both ensemble-generation steps entirely —
Kriged initial models (`PERTURB_MOD`) and perturbed data (`PERTURB_DAT`) —
and jump straight to `PLOT_DATA` / `PLOT_MODEL` / `PLOT_SLICES_QC` /
`PLOT_SLICES_ENS`, which then re-plot the already-existing member files
on disk. Use this to retune plot styling (colormap, slices, site overlay,
stat rows, ...) without re-running Kriging or redrawing perturbed data.

- `PERTURB_MOD` and `PERTURB_DAT` are forced to `False` when
  `PLOT_ONLY = True`, regardless of how they are set in the config
  section (a note is printed if either was `True`).
- `generate_directories()` (directory creation, `COPY_LIST`/`LINK_LIST`
  copy/symlink step) is skipped entirely under `PLOT_ONLY`, since it
  would otherwise re-copy `COPY_LIST` — including
  `resistivity_block_iter0.dat` — fresh from `TEMPLATES` into every
  member directory, silently overwriting the already-Kriged member
  models that `PLOT_ONLY` is meant to re-plot.
- Per-member files (model, `observe.dat`) missing on disk are warned
  about and skipped, one member at a time — never a hard error.

This required two small structural changes, made when `PLOT_ONLY` was
added:
1. `MOD_MESH`, `MOD_RESISTIVITY_FILE`, and `MOD_REFERENCE_FILE` — the
   three plotting-relevant paths — are now defined unconditionally
   (previously only inside `if PERTURB_MOD:`, so plotting without
   `PERTURB_MOD = True` would have raised a `NameError`).
2. The `PLOT_DATA` plotting block was pulled out from inside
   `if PERTURB_DAT:` into its own independent `if PLOT_DATA:` block. It
   never used the `data_ensemble` return value — only file paths on
   disk — so this is behaviour-preserving when `PERTURB_DAT = True`,
   and now also works standalone. The `and PERTURB_MOD` gate on the
   per-member `PLOT_MODEL` loop was removed for the same reason.

## Configuration

All settings are at the top of the script.

### Base setup

| Variable         | Description                                                         |
|------------------|---------------------------------------------------------------------|
| `PLOT_ONLY`      | `True` → skip `PERTURB_MOD`/`PERTURB_DAT` generation, re-plot existing member files only (see above). |
| `N_SAMPLES`      | Number of ensemble members to generate.                             |
| `ENSEMBLE_DIR`   | Root directory for the ensemble.                                    |
| `TEMPLATES`      | Directory containing template FEMTIC input files.                   |
| `COPY_LIST`      | Template files copied into each member directory.                   |
| `LINK_LIST`      | Template files symlinked into each member directory.                |
| `ENSEMBLE_NAME`  | Prefix for member directories (e.g. `ubinas_gst_`).                |
| `FROM_TO`        | `None` for 0 … N−1, or `(start, stop)` to continue / patch members.|
| `RANDOM_SEED`    | `None` (default) = fresh OS entropy, a different ensemble every run. An integer makes the run fully reproducible: `rng = np.random.default_rng(RANDOM_SEED)` drives pilot-point locations/values, `PERTURB_DAT` data perturbations (via `ens.generate_data_ensemble(rng=rng, ...)`), and the `VIZ_SAMPLES` draw. Recorded in `pilot_points.npz` (see below) for self-describing provenance. |

### Model perturbation

#### Pilot points

| Variable         | Description                                                                          |
|------------------|--------------------------------------------------------------------------------------|
| `PERTURB_MOD`    | Enable / disable model perturbation.                                                 |
| `MOD_PP_MODE`    | Pilot-point placement strategy: `"random"`, `"fixed"`, `"mixed"`, or `"extrema"`.   |
| `MOD_N_PP`       | Number of randomly drawn pilot points per member (used when `MOD_PP_MODE` ≠ `"fixed"`; acts as random *fill* count in `"extrema"` mode). |
| `MOD_PP_BBOX`    | Bounding box `[x_min, x_max, y_min, y_max, z_min, z_max]` (model-local km) for random placement. |
| `MOD_PP_COORDS`  | Explicit pilot-point coordinates, shape `(N, 3)` (easting, northing, depth; model-local km). Required when `MOD_PP_MODE = "fixed"` or `"mixed"`. |
| `MOD_PP_ROI`     | Bounding box restricting the extremum search (same format as `MOD_PP_BBOX`). `None` = full free-region extent. Only used in `"extrema"` mode. |
| `MOD_PP_EXTREMA_K` | Neighbourhood size (including self) for the local extremum test. Larger k → smoother field, fewer extrema. Recommended: 20–40; increase further (e.g. 30+) if too many spurious minima/maxima are detected. Only used in `"extrema"` mode. |
| `MOD_PP_EXTREMA_WHICH` | Which extrema to use as seeds: `"both"` (default), `"minima"` (conductive anomalies), or `"maxima"` (resistive anomalies). Only used in `"extrema"` mode. |
| `MOD_PP_REGEN_EVERY` | `None` (default) — the random pilot-point component is redrawn every member, as before. An integer `K` instead redraws it once per block of `K` consecutive members, reusing it for the rest of the block; pilot-point values are still redrawn every member regardless. No effect for `MOD_PP_MODE = "fixed"`. See "Regenerating pilot points every *n*th member" below. |

#### Regenerating pilot points every *n*th member

By default, `"random"` draws a completely fresh pilot-point cloud
(locations **and** values) for every member, and `"mixed"`/`"extrema"`
redraw their random-fill points the same way (their fixed skeleton never
changes). `MOD_PP_REGEN_EVERY` adds a middle ground: hold the random
component's **locations** fixed across a block of `MOD_PP_REGEN_EVERY`
consecutive members, while still drawing fresh **values** at those
locations for every member in the block; the next block gets a fresh set
of locations.

This separates the two sources of ensemble spread that are normally
entangled together: with `MOD_PP_REGEN_EVERY = 10`, members 0–9 share
one random pilot-point layout and differ only in the Kriged values at
it, members 10–19 share a different layout, and so on. Comparing
within-block spread to across-block spread is a direct diagnostic for
which source — pilot-point value randomness or pilot-point location
randomness — dominates the ensemble's spatial resolution.

```python
MOD_PP_MODE         = "random"
MOD_N_PP            = 100
MOD_PP_REGEN_EVERY  = 10   # new random layout every 10 members
```

**`MOD_PP_MODE` options:**

| Value       | Behaviour                                                                                                                            |
|-------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `"random"`  | `MOD_N_PP` points drawn uniformly inside `MOD_PP_BBOX` — different locations each member.                                           |
| `"fixed"`   | Locations taken from `MOD_PP_COORDS` — same geometry every member, only values change.                                              |
| `"mixed"`   | `MOD_PP_COORDS` plus `MOD_N_PP` additional random points — fixed skeleton + random fill.                                            |
| `"extrema"` | Structural skeleton at local log₁₀(ρ) minima and/or maxima of the reference model within `MOD_PP_ROI`, plus `MOD_N_PP` random fill points inside `MOD_PP_BBOX`. Skeleton geometry is the same every member; values and fill locations change. Requires `scipy.spatial`. |

#### "extrema" mode — pilot points at resistivity anomaly cores

When `MOD_PP_MODE = "extrema"`, pilot-point locations are derived from the **reference model** rather than being drawn purely at random.  The free-region barycentres inside `MOD_PP_ROI` are tested against their k−1 nearest neighbours (across *all* free regions, to avoid boundary artefacts at the ROI edge); a region becomes a seed if its log₁₀(ρ) is strictly less than all neighbours' values (local minimum — conductive anomaly core) or strictly greater (local maximum — resistive anomaly core).  The structural skeleton is computed once before the member loop and is **identical across all members**; only the log₁₀(ρ) *values* drawn at those locations vary.  An additional `MOD_N_PP` random fill points inside `MOD_PP_BBOX` are drawn fresh each member to maintain broad spatial coverage.

If no extrema are found (e.g. the reference model is spatially flat, or `MOD_PP_ROI` excludes all free regions), a `RuntimeWarning` is issued and the mode falls back silently to `"random"`.

**Typical configuration for Ubinas / Misti:**

```python
MOD_PP_MODE          = "extrema"
MOD_N_PP             = 80           # random fill on top of extrema
MOD_PP_ROI           = [-40000., 40000., -40000., 40000., 0., 60000.]
MOD_PP_EXTREMA_K     = 30           # increase further if too many extrema are found
MOD_PP_EXTREMA_WHICH = "both"       # conductive + resistive anomaly cores
```

#### Resistivity range

| Variable           | Description                                                          |
|--------------------|----------------------------------------------------------------------|
| `MOD_LOG_RHO_MIN`  | Minimum pilot-point value in log₁₀(Ω·m). Also applied as a clamp after Kriging. |
| `MOD_LOG_RHO_MAX`  | Maximum pilot-point value in log₁₀(Ω·m). Also applied as a clamp after Kriging. |

#### Pilot-point value mode

| Variable             | Description                                                                          |
|----------------------|----------------------------------------------------------------------------------------|
| `MOD_PP_VALUE_MODE`  | `"uniform"` (default) — draw `Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX)` at every pilot point, independent of location. `"reference"` — draw `referencemodel(nearest free region) ± MOD_PP_VALUE_DELTA`. |
| `MOD_PP_VALUE_DELTA` | Half-width (log₁₀ Ω·m) of the symmetric perturbation around the reference value. Only used when `MOD_PP_VALUE_MODE = "reference"`. Typical: 0.3 – 1.0 (factor ~2–10 in resistivity). |

**`"reference"` mode** looks up the reference log₁₀(ρ) at the free region
whose barycentre is nearest each pilot point (`scipy.spatial.KDTree`
nearest-neighbour search), then perturbs it by
`Uniform(-MOD_PP_VALUE_DELTA, +MOD_PP_VALUE_DELTA)`.  The result is still
clamped to `[MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX]`.  Use this mode to keep
every ensemble member anchored to the reference structure — exploring
Kriging-driven spatial variability without letting pilot points drift to
arbitrary parts of the resistivity range.  This pairs naturally with
`MOD_PP_MODE = "extrema"`, where pilot-point locations already track the
reference model's structure; `"reference"` values keep the amplitude close
to that structure too.

```python
MOD_PP_VALUE_MODE  = "reference"
MOD_PP_VALUE_DELTA = 0.5   # ±0.5 log10 Ohm.m around the reference value
```

#### Variogram

Ordinary Kriging is performed with a **gstools** covariance model.  All
three spatial dimensions (easting, northing, depth) are handled natively.

| Variable            | Description                                                                                           |
|---------------------|-------------------------------------------------------------------------------------------------------|
| `MOD_VARIO_MODEL`   | gstools covariance model class name: `"Spherical"` (default), `"Gaussian"`, `"Exponential"`, `"Matern"`, `"Linear"`, `"PowerLaw"`, etc. |
| `MOD_VARIO_RANGE`   | Correlation length (km). Scalar = isotropic. Tuple `(h_range, v_range)` = geometric anisotropy with separate horizontal and vertical ranges. |
| `MOD_VARIO_SILL`    | Sill (variance) in (log₁₀ Ω·m)². Controls total variability of the Kriged field. Typical range: 0.1 – 1.0. |
| `MOD_VARIO_NUGGET`  | Nugget (short-range discontinuity) in (log₁₀ Ω·m)². Keep ≤ 10% of sill for spatial coherence.      |
| `MOD_VARIO_ANGLES`  | Rotation angles `[α, β, γ]` in degrees orienting the anisotropy axes (converted to radians internally). `None` = axis-aligned. |

**Recommended starting values:**

| Parameter          | Recommended value / rule of thumb                                     |
|--------------------|-----------------------------------------------------------------------|
| `MOD_VARIO_MODEL`  | `"Spherical"` — moderate smoothness, widely used in geophysics.       |
| `MOD_VARIO_RANGE`  | `(L_h, L_v)` where L_h ≈ half the survey aperture, L_v ≈ half the target depth. |
| `MOD_VARIO_SILL`   | 0.25 – 0.5 (log₁₀ Ω·m)² — corresponds to ±0.5 – 0.7 log₁₀ units 1-sigma spread. |
| `MOD_VARIO_NUGGET` | 0.01 – 0.05 (≤ 10% of sill).                                         |
| `MOD_VARIO_ANGLES` | `None` unless the geology has a known strike/dip that should be reflected in the prior. |

#### Output target

| Variable              | Description                                                              |
|-----------------------|--------------------------------------------------------------------------|
| `MOD_OUTPUT_TARGET`   | Which file(s) receive the Kriged model per member: `"resistivity_block"`, `"referencemodel"`, or `"both"`. |
| `MOD_RESISTIVITY_FILE`| Filename for the initial model (default: `resistivity_block_iter0.dat`).|
| `MOD_REFERENCE_FILE`  | Filename for the reference / prior model (default: `referencemodel.dat`).|
| `MOD_REF`             | Full path to the template reference model — read once to obtain mesh cell-centre coordinates. |

#### Shift and scale of the initial model

| Variable          | Default | Description |
|-------------------|---------|-------------|
| `MOD_ITER0_SHIFT` | `0.0`   | Constant offset of the initial model, log10(Ohm.m). |
| `MOD_ITER0_SCALE` | `1.0`   | Factor (`>= 0`) on the departure of the Kriged field from the template reference model. |

`log10(rho0) = ref + shift + scale * (m_krig - ref)`, clipped again to
`[MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX]` (the number of clipped values is printed).
Only `MOD_RESISTIVITY_FILE` is changed; `MOD_REFERENCE_FILE` receives the
unchanged Kriged field, so with `MOD_OUTPUT_TARGET = "both"` the two files differ
for non-default values. These need target `"resistivity_block"` or `"both"`. The
QC, per-member and ensemble slice plots read `MOD_RESISTIVITY_FILE` and so show
the shifted / scaled model.

#### Pilot-point export (`MOD_SAVE_PILOT_POINTS`)

| Variable                | Default | Description                                                              |
|-------------------------|---------|---------------------------------------------------------------------------|
| `MOD_SAVE_PILOT_POINTS` | `True`  | Write every member's pilot-point coordinates and drawn log₁₀(ρ) values to a single compressed `.npz`. |
| `MOD_PILOT_POINTS_FILE` | `None`  | Output path. `None` = `f"{ENSEMBLE_DIR}{ENSEMBLE_NAME}pilot_points.npz"` (ensemble root, alongside the member directories). |

Written after the member loop completes, via
`ens.generate_gst_model_ensemble(save_pilot_points=..., pilot_points_file=..., seed=RANDOM_SEED, ...)`.
Contents:

| Key | Shape | Description |
|---|---|---|
| `member_ids` | `(N,)` int | Processed member indices. |
| `pp_x`, `pp_y`, `pp_z` | `(N, n_pp_total)` | Pilot-point coordinates (easting, northing, depth) per member. `n_pp_total` is constant across members for a given `MOD_PP_MODE` (fixed/extrema skeleton size + `MOD_N_PP` random fill, where applicable). |
| `pp_vals` | `(N, n_pp_total)` | log₁₀(ρ) value drawn at each pilot point, per member. |
| `pp_mode`, `pp_value_mode`, `log_rho_min`, `log_rho_max`, `vario_model`, `vario_range`, `vario_sill`, `vario_nugget` | scalar/array | Snapshot of the pilot-point and variogram config used for this run. |
| `seed` | scalar int | `RANDOM_SEED` used to construct `rng` (`-1` if `RANDOM_SEED` was `None`). Informational only — recorded for provenance, not used to re-seed anything on load. |

Useful for reproducibility audits (`np.load(...)["pp_x"]` etc.), feeding
the GST parameter-diagnostic functions in `ensembles.py`
(`gst_pilot_point_cv`, `gst_parameter_diagnostics`), or re-plotting the
pilot-point cloud without re-running Kriging.


### QC slice plot (`PLOT_SLICES_QC`)

When `PLOT_SLICES_QC = True` (inside the viz block, requires `PLOT_DATA` or `PLOT_MODEL` to be `True`), a slice figure of each Kriged initial model is saved for each selected ensemble member using `fviz.plot_model_slices` (exact tetrahedron-plane intersection, model-local metres only), via the shared `_plot_member_slices()` helper.

> **Note:** as of 2026-06-07 this uses the full shared `MOD_*` plotting
> config block (`MOD_SLICES`, `MOD_CMAP`, `MOD_CLIM`, `MOD_XLIM`/`YLIM`/
> `ZLIM`, `MOD_OCEAN_COLOR`, `MOD_DPI`, site overlay, UTM origin, etc. —
> the same block documented under "Model perturbation" / shared with
> `femtic_ens_post.py` and `femtic_rto_prep.py`) rather than the earlier,
> now-removed `QC_SLICES`/`QC_CMAP`/`QC_CLIM`/`QC_XLIM`/`QC_YLIM`/
> `QC_ZLIM`/`QC_OCEAN_COLOR` variables. `MOD_TICK_FONTSIZE` (default `7`)
> and `MOD_LABEL_FONTSIZE` (default `8`) control the axis tick/label font
> sizes for this plot.

Figures are saved as `gst_qc<PLOT_STR>.pdf` in each member's subdirectory alongside the existing `gst_data` and `gst_model` figures.  The member file list uses `MOD_RESISTIVITY_FILE` so it always targets the Kriged initial model.

### Ensemble slice plot (`PLOT_SLICES_ENS`)

When `PLOT_SLICES_ENS = True` (inside the viz block, i.e. requires `PLOT_DATA` or
`PLOT_MODEL` to be `True`), a joint multi-row figure is produced using
`fviz.plot_ensemble_slices`.  Unlike `PLOT_MODEL`, this uses **exact
tetrahedron-plane intersection** (same method as `femtic_mod_plot.py`) rather
than centroid sampling, and shows all members in a single figure with optional
statistical summary rows.

| Variable | Default | Description |
|---|---|---|
| `PLOT_SLICES_ENS` | `False` | Enable / disable the ensemble slice plot |
| `ENS_SLICES` | 4 slices | Slice-spec list in km (UTM positions in UTM km), same format as `MOD_SLICES`; kinds: `"map"`, `"ns"`, `"ew"`, `"plane"`; optional `invert_x=True` per panel flips horizontal axis on curtain/plane panels |
| `ENS_CMAP` | `"turbo_r"` | Matplotlib colormap for member and mean/median rows |
| `ENS_CLIM` | `[0., 4.]` | log₁₀(Ω·m) colour limits; `None` = auto from ensemble range |
| `ENS_XLIM`, `ENS_YLIM`, `ENS_ZLIM` | `MOD_XLIM`/`YLIM`/`ZLIM` | Global axis limits in model-local **km**; `None` = auto. Follow the `MOD_ROI_AUTO` result automatically unless set to their own separate value |
| `ENS_OCEAN_COLOR` | `"lightgrey"` | Flat colour for ocean cells |
| `ENS_STAT_ROWS` | `["mean", "std"]` | Stat rows appended after member rows; any subset of `"mean"`, `"std"`, `"median"` |
| `ENS_PER_MEMBER` | `False` | Also save one single-row figure per member |
| `ENS_PLOT_DPI` | `300` | Figure DPI |
| `ENS_PLOT_FILE` | `plots/gst_ensemble_slices.pdf` | Joint figure output path |
| `ENS_TICK_FONTSIZE` | `6` | Font size for axis tick labels and colourbar ticks (`fviz.plot_ensemble_slices`' own default; independent of `MOD_TICK_FONTSIZE` above) |
| `ENS_LABEL_FONTSIZE` | `7` | Font size for axis labels, row labels, panel titles, colourbar label, suptitle (`fviz.plot_ensemble_slices`' own default) |

Note: `fviz.plot_ensemble_slices` does not currently support `depth_km`/
`horiz_km` axis-unit scaling (plain metres only) — a call passing those
kwargs would raise `TypeError`; this script no longer does so as of
2026-07-25 (see Provenance).

### Inline display in Spyder (`MOD_SHOW_IN_SPYDER`)

| Variable | Default | Description |
|---|---|---|
| `MOD_SHOW_IN_SPYDER` | `True` | When this script is running inside Spyder (detected once at startup via `utl.runtime_env() == "spyder"`), every saved figure — QC, model, and ensemble slice plots — is also displayed inline in Spyder's Plots pane via `plt.show()`, in addition to being written to disk. No effect outside Spyder (plain `python`, other IDEs still save-only). Set `False` to disable even under Spyder. |

### Model-centre marker (`MOD_SHOW_MODEL_CENTRE`)

| Variable | Default | Description |
|---|---|---|
| `MOD_MAP_MARKERS` | `[]` | Extra lat/lon point markers on QC/model map panels only. An entry with `"is_model_centre": True` (instead of `"latlon"`) overrides the model-centre marker's style rather than plotting as a regular marker. |
| `MOD_SHOW_MODEL_CENTRE` | `True` | Marks the model origin on `"map"` panels whenever `MOD_DISPLAY_COORDS` is `"utm"`/`"latlon"` (no-op for `"model"`). Default style: black `"+"`, `ms=10`; no legend entry. Override via `MOD_MAP_MARKERS` as above; set `False` to force off. |

The member file list is built automatically using `MOD_RESISTIVITY_FILE` (the filename
written by `generate_gst_model_ensemble`).  To visualise converged inversion results
rather than initial models, change the filename to the desired iterate
(e.g. `"resistivity_block_iter10.dat"`).

**`MOD_OUTPUT_TARGET` guidance:**

| Value                  | Effect                                                                 |
|------------------------|------------------------------------------------------------------------|
| `"resistivity_block"`  | Only the starting iterate varies; the regularisation prior is shared.  |
| `"referencemodel"`     | Only the prior varies; all members start from the same iterate.        |
| `"both"`               | Starting iterate **and** prior both equal the Kriged field (recommended for a fully geostatistical prior). |

### Data perturbation

| Variable       | Description                                                         |
|----------------|---------------------------------------------------------------------|
| `PERTURB_DAT`  | Enable / disable data perturbation.                                 |
| `DAT_PDF`      | Distribution parameters for noise: `['normal', 0., 1.0]`.          |
| `RESET_ERRORS` | If `True`, overwrite error floors before perturbation.              |
| `ERRORS`       | Per-component relative errors for impedance, VTF, and phase tensor. |
| `ERR_FLOOR`, `ERR_CEIL` | Lower / upper limit of the errors, `[MT, VTF, PT]` (inside the `RESET_ERRORS` block); default `([], [], [])` = none. |
| `ERR_LIMIT_REF` | Unit of the MT limits: `"offdiag"` (fraction of `sqrt(|Zxy*Zyx|)`, default) or `"abs"` (ohm). |

### Visualization

All visualization parameters live in a single **Visualization config** section.
`matplotlib.pyplot` is imported at the top level.

Ensemble members shown in the plots are drawn *randomly* without replacement
from 0 … `N_SAMPLES − 1` each run.  The drawn list is printed at runtime.

| Variable               | Description                                                                        |
|------------------------|------------------------------------------------------------------------------------|
| `PLOT_DATA`            | Enable / disable joint data plot (original vs. perturbed `observe.dat`).           |
| `PLOT_MODEL`           | Enable / disable joint model plot (reference vs. Kriged initial model).            |
| `VIZ_N_SAMPLES`        | Number of ensemble members to draw for both plots (≤ `N_SAMPLES`).                |
| `VIZ_N_SITES`          | Number of MT sites drawn per data-plot row; `None` shows all sites.                |
| `DAT_WHAT`             | List of panel types: `'rho'`, `'phase'`, `'tipper'`, `'pt'`.                      |
| `DAT_COMPS`            | Parallel list of component strings (one per entry in `DAT_WHAT`).                  |
| `DAT_SHOW_ERRORS_ORIG` | Show ±1σ error envelopes on original curves.                                       |
| `DAT_SHOW_ERRORS_PERT` | Show ±1σ error envelopes on perturbed curves.                                      |
| `DAT_ALPHA_ORIG`       | Opacity of original data curves (0–1).                                             |
| `DAT_ALPHA_PERT`       | Opacity of perturbed data curves (0–1).                                            |
| `DAT_COMP_MARKERS`     | Dict of marker symbol per component class; `None` = `femtic_viz` defaults.         |
| `DAT_MARKERSIZE`       | Marker size in points.                                                              |
| `DAT_MARKEVERY`        | Plot a marker every N-th period; `None` = every period.                            |
| `DAT_ERROR_STYLE_ORIG` | Error rendering for original curves: `'shade'`, `'bar'`, or `'both'`.              |
| `DAT_ERROR_STYLE_PERT` | Error rendering for perturbed curves: `'shade'`, `'bar'`, or `'both'`.             |
| `DAT_PERLIMS`          | Period-axis limits `(T_min, T_max)` in seconds; `None` = auto.                     |
| `DAT_RHOLIMS`          | y-axis limits for `'rho'` panels (Ω·m); `None` = auto.                             |
| `DAT_PHSLIMS`          | y-axis limits for `'phase'` panels (degrees); `None` = auto.                       |
| `DAT_VTFLIMS`          | y-axis limits for `'tipper'` panels; `None` = auto.                                |
| `DAT_PTLIMS`           | y-axis limits for `'pt'` panels; `None` = auto.                                    |
| `DAT_PHASE_WRAP_MODE`  | Phase curves that leave the +-180 deg window: `"direct"` (default; line interrupted, the two points joined by a straight line), `"short"` (the short way through the window edge), `"off"` (as before). |
| `DAT_PHASE_WRAP_STYLE` | Dict of Matplotlib line properties of that connection over the dotted default, e.g. `{"linestyle": "--"}`; `None` = dotted; `False` = gap only. |
| `MOD_MESH`             | Path to the shared `mesh.dat`.                                                     |
| `MOD_MODE`             | Slice rendering mode: `'tri'` \| `'scatter'` \| `'grid'`.                         |
| `MOD_LOG10`            | Plot log₁₀(ρ) if `True`.                                                          |
| `MOD_CMAP`             | Matplotlib colormap (default `'jet_r'`).                                           |
| `MOD_CLIM`             | `(vmin, vmax)` in log₁₀(Ω·m); `None` = auto from reference model.                |
| `MOD_XLIM`             | `[xmin, xmax]` in model-local km; `None` = auto. Overridden by `MOD_ROI_AUTO` when sites are available. |
| `MOD_YLIM`             | `[ymin, ymax]` in model-local km; `None` = auto. Overridden by `MOD_ROI_AUTO` when sites are available. |
| `MOD_ZLIM`             | `[zmin, zmax]` in model-local km, positive-down; `None` = auto. Overridden by `MOD_ROI_AUTO` / `MOD_ROI_ZLIM` when sites are available. |
| `MOD_ROI_AUTO`         | Default `True`. Derives `MOD_XLIM`/`MOD_YLIM` from the site bounding box + `MOD_ROI_PAD_XY` and sets `MOD_ZLIM` from `MOD_ROI_ZLIM`; falls back to the literals if no sites are found. Identical to `femtic_ens_post.py` / `femtic_rto_prep.py`. **Plot extent only — unrelated to `MOD_PP_ROI`** (the extrema-search region), which is never derived from or overridden by it. |
| `MOD_ROI_PAD_XY`       | Default `2.0` km. Padding around the site bounding box. |
| `MOD_ROI_ZLIM`         | Default `[-1.0, 7.0]` km, positive-down; `None` leaves `MOD_ZLIM` as set. |
| `MOD_MESH_LINES`       | Overlay triangulation edges on filled patches (default `False`).                   |
| `MOD_MESH_LW`          | Line width for mesh edge overlay (pt).                                             |
| `MOD_MESH_COLOR`       | Colour for mesh edge overlay.                                                      |
| `MOD_SLICES`           | List of 1–5 slice dicts, each with `'type'`: `'map'` or `'curtain'`.              |

Model diagnostic figures plot the **generated initial model**
(`MOD_RESISTIVITY_FILE`, i.e. `resistivity_block_iter0.dat` — the
reference model *after* pilot-point Kriging has been applied to it) for
each selected member — **not** the unperturbed reference model itself.
This shows the structural variability the geostatistical prior actually
injects into what FEMTIC will use as its starting iterate. Figures are
saved as `gst_model<PLOT_STR>.pdf` in each member's own subdirectory.

## Tuning guidance

### Pilot-point density

Too few pilot points → the Kriged field is overly smooth, ensemble spread
is low.  Too many → computational cost of Kriging rises (O(N³) with N pilot
points), and the field may over-fit random fluctuations.

A practical rule: use 50–150 points for a survey volume of order 100 km × 100 km
× 50 km.  Check that the variogram range is at least 1.5× the typical
inter-pilot-point spacing to ensure adequate correlation.

### Variogram range vs. survey geometry

The horizontal range should span a significant fraction of the survey aperture
(e.g. 20–50 km for a 100 km survey).  The vertical range controls depth
smoothing and should reflect the expected depth resolution of the MT data
(typically 3–10× shallower than the horizontal range).

### Sill vs. resistivity contrast

A sill of 0.25 (log₁₀ Ω·m)² gives a 1-sigma spread of ~0.5 log₁₀ units,
corresponding to roughly a factor of 3 in resistivity.  Increase the sill
if you expect large contrasts (e.g. conductor vs. resistor) to be sampled
in the prior.

### `MOD_OUTPUT_TARGET`

For full geostatistical prior sampling use `"both"`: the inversion then explores
the misfit surface starting from — and regularised toward — a distinct spatial
pattern for every member.  Use `"resistivity_block"` only if you want to hold
the regularisation prior fixed (shared reference model) while varying the
starting point.

## Dependencies

| Package        | Role                                                   |
|----------------|--------------------------------------------------------|
| `numpy`        | Array operations and random draws.                     |
| `scipy`        | KD-tree neighbour search for `"extrema"` pilot-point mode and `"reference"` pilot-point value mode (`scipy.spatial`). |
| `gstools`      | Variogram models and Ordinary Kriging.                 |
| `ensembles`    | Directory generation and data ensemble.                |
| `femtic`       | FEMTIC I/O (`read_model`, `write_model`).              |
| `femtic_viz`   | Ensemble visualization helpers.                        |
| `util`         | Print / version helpers.                               |

No sparse-matrix file (`.npz`) is required.

## References

- Suzuki, A.
  *Assessing inversion uncertainty from initial-model variability in 3-D
  magnetotelluric inversion: Application to a geothermal field.*
  Journal of Applied Geophysics, 2026, **251**, 106320,
  doi:[10.1016/j.jappgeo.2026.106320](https://doi.org/10.1016/j.jappgeo.2026.106320).
  Preprint: [10.31223/X5NM9X](https://doi.org/10.31223/X5NM9X).

- Isaaks, E. H. & Srivastava, R. M.
  *An Introduction to Applied Geostatistics.*
  Oxford University Press, New York, 1989.

- Müller, S.; Schüler, L.; Zech, A. & Heße, F.
  *GSTools v1.3: a toolbox for geostatistical modelling in Python.*
  Geoscientific Model Development, 2022, **15**, 3161–3182,
  doi:10.5194/gmd-15-3161-2022.

- Bardsley, J. M.; Solonen, A.; Haario, H. & Laine, M.
  *Randomize-Then-Optimize: a Method for Sampling from Posterior Distributions
  in Nonlinear Inverse Problems.*
  SIAM J. Sci. Comp., 2014, **36**, A1895–A1910.

### Titles and colour bars of the slice figures

Added 2026-11-11 (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use); the forms of the title settings (`"auto"`, `None` / `False` / `""`, text with `{placeholders}`, dict per figure) are described in `femtic_viz_readme.md`, *Titles and colour bars*. Defaults give the figures of before. The joint bars need the `femtic_viz.py` of the same date.

| Variable | Default | Meaning |
|---|---|---|
| `MOD_TITLE` | `"auto"` | Title of the QC and model slice figures. `"auto"` = the model file name (as before); `None`, `False`, `""` = none; text with `{label}` (member directory), `{index}` (member number), `{file}` (model file), `{key}` (`"qc"` or `"model"`); dict `{"qc": spec, "model": spec, 0: spec, "default": spec}` |
| `MOD_PANEL_TITLES` | `True` | `False` = no panel titles (`Map  z = 1.0 km`, ...) |
| `MOD_CBAR_LOCATION` | `None` | `None` / `"panel"` = one colour bar per panel (as before); `"right"`, `"left"`, `"top"`, `"bottom"` = ONE joint bar for the panel grid |
| `MOD_CBAR_SHRINK`, `MOD_CBAR_THICKNESS` | `0.7`, `None` | Joint bar: length as a fraction of the side of the panel grid; thickness in cm (`None` = automatic) |
| `ENS_TITLE` | `"auto"` | Title of the joint ensemble figure (and of the per-member figures with `ENS_PER_MEMBER`): `"auto"` = `Ensemble (N members)` / `Ensemble member i -- file`; text with `{n_members}` (`{index}`, `{label}`, `{file}` for the member figures); dict `{"joint": spec, 0: spec, "default": spec}` |
| `ENS_PANEL_TITLES`, `ENS_CBAR_LOCATION`, `ENS_CBAR_SHRINK`, `ENS_CBAR_THICKNESS` | `True`, `None`, `0.7`, `None` | As the `MOD_*` settings, for the ensemble figure: with a position there are joint bars, one for log10(rho) and one for the std row |

## Provenance

| Date       | Author        | Change                                                        |
|------------|---------------|---------------------------------------------------------------|
| 2026-04-27 | vrath / Claude | Created, modelled on `femtic_rto_prep.py`. GST model          |
|            |               | perturbation replaces roughness-matrix prior draw with        |
|            |               | pilot-point Ordinary Kriging (gstools). Data perturbation     |
|            |               | block unchanged from RTO. `MOD_PP_MODE` supports `"random"`,  |
|            |               | `"fixed"`, and `"mixed"` pilot-point strategies.              |
|            |               | `MOD_OUTPUT_TARGET` controls which FEMTIC files are written.  |
| 2026-05-13 | Claude | Added `PLOT_SLICES_ENS` block: `ENS_SLICES` / `ENS_CMAP` / `ENS_CLIM` / `ENS_STAT_ROWS` config; calls `fviz.plot_ensemble_slices` for exact tet-plane intersection ensemble figure. Member file list uses `MOD_RESISTIVITY_FILE`. |
| 2026-05-27 | vrath / Claude Sonnet 4.6 (Anthropic) | Added `PLOT_SLICES_QC` block: `QC_SLICES` / `QC_CMAP` / `QC_CLIM` / `QC_*` config; calls `fviz.plot_model_slices` per selected member after model ensemble generation, saves `gst_qc*.pdf` in each member's subdirectory. |
| 2026-05-28 | Claude Sonnet 4.6 (Anthropic) | Added `RELATIVE_LINKS` config variable (default `True`); passed as `relative_links` to `ens.generate_directories`. Relative symlinks survive `tgz`/copy to another machine; set `False` for legacy absolute-path behaviour. |
| 2026-05-31 | vrath / Claude Sonnet 4.6 (Anthropic) | `QC_SLICES` / `ENS_SLICES`: documented optional `invert_x` key (bool, default `False`) for `ns`, `ew`, and `plane` slice panels — flips horizontal axis left-to-right for comparison with other software. |
| 2026-06-06 | Claude Sonnet 4.6 (Anthropic) | Added `"extrema"` pilot-point mode: new config variables `MOD_PP_ROI`, `MOD_PP_EXTREMA_K`, `MOD_PP_EXTREMA_WHICH`; all three passed to `ens.generate_gst_model_ensemble`. Pilot-point skeleton is seeded at local log₁₀(ρ) minima and/or maxima of the reference model within `MOD_PP_ROI`, plus `MOD_N_PP` random fill points. `scipy.spatial` added to dependencies. |
| 2026-07-05 | vrath / Claude Sonnet 5 (Anthropic) | Added `MOD_PP_VALUE_MODE` (`"uniform"` \| `"reference"`) and `MOD_PP_VALUE_DELTA` config variables, passed to `ens.generate_gst_model_ensemble` as `pp_value_mode` / `pp_value_delta`. `"uniform"` (default) preserves the original `Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX)` pilot-point draw. `"reference"` instead draws `referencemodel(nearest free region) ± MOD_PP_VALUE_DELTA`, anchoring pilot-point values to the local reference model. |
| 2026-07-05 | vrath / Claude Sonnet 5 (Anthropic) | Raised default `MOD_PP_EXTREMA_K` from 9 to 30 (recommended range 7–15 → 20–40) — the local extremum test was flagging too many spurious minima/maxima at small k. Corrected stale "Model diagnostic figures" description: figures plot the **generated `MOD_RESISTIVITY_FILE`** (reference model after pilot-point Kriging), not a side-by-side reference-vs-Kriged comparison. |
| 2026-07-09 | vrath / Claude Sonnet 5 (Anthropic) | Moved `MOD_ORIGIN_METHOD` next to the `MOD_UTM_ORIGIN_*`/`MOD_UTM_ZONE_OVERRIDE` block; removed the duplicate later declaration next to the site-overlay settings. The shared plotting config block now has identical variable order and naming to `femtic_ens_post.py` and `femtic_nss.py` (single `MOD_DPI` knob in all three — `femtic_ens_post.py`'s earlier `MOD_QC_DPI`/`MOD_STATS_DPI` split was also removed). The `fviz.plot_model_slices()` call is byte-for-byte identical in every visual-affecting argument across all three scripts — only the models plotted differ. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `RANDOM_SEED` (default `None`) for optional reproducible ensembles — a shared, optionally seeded `rng` now also drives `ens.generate_data_ensemble` (new `rng` parameter, forwarded to `femtic.modify_data`). Added `MOD_SAVE_PILOT_POINTS` (default `True`) / `MOD_PILOT_POINTS_FILE`: writes every member's pilot-point coordinates and drawn log₁₀(ρ) values to a compressed `pilot_points.npz`, with `RANDOM_SEED` and pilot-point/variogram config recorded for a self-describing archive. See `ensembles_readme.md` for the underlying `generate_gst_model_ensemble` / `generate_data_ensemble` changes. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_TICK_FONTSIZE`/`MOD_LABEL_FONTSIZE` (QC/model slice plots) and `ENS_TICK_FONTSIZE`/`ENS_LABEL_FONTSIZE` (ensemble slice plot) — axis tick/label font sizes were previously fixed at `femtic_viz.py`'s internal defaults with no way to override them here. Also removed `depth_km=True`/`horiz_km=True` from the `plot_ensemble_slices` call — that function doesn't accept those parameters and the call would have raised `TypeError` the first time `PLOT_SLICES_ENS` was set `True` (dormant since it defaults to `False`). Corrected the "QC slice plot" table above, which still documented the old `QC_SLICES`/`QC_CMAP`/etc. variables removed by the 2026-06-07 update. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_IN_SPYDER` (default `True`): when running inside Spyder, every saved figure (QC, model, ensemble) is also displayed inline via `plt.show()`, without changing what gets saved to disk. No effect outside Spyder. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_MODEL_CENTRE` (default `True`): marks the model origin on `"map"` panels whenever `MOD_DISPLAY_COORDS` is `"utm"`/`"latlon"`, via `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override style with a `MOD_MAP_MARKERS` entry carrying `"is_model_centre": True`. |
| 2026-09-09 | Claude Sonnet 5 (Anthropic) | Added `MOD_PP_REGEN_EVERY` (default `None` = unchanged behaviour): passed to `ens.generate_gst_model_ensemble`'s new `pp_regen_every` parameter, which redraws the *random* pilot-point component (whole point set for `MOD_PP_MODE="random"`; random-fill portion of `"mixed"`/`"extrema"`) only once every `MOD_PP_REGEN_EVERY` consecutive members instead of every member — pilot-point values are still redrawn every member regardless, so members sharing a block still differ. Separates "spread from pilot-point value randomness" from "spread from pilot-point location randomness". No effect for `MOD_PP_MODE = "fixed"`. See `ensembles_readme.md` for the full explanation and an example. Also fixed a pre-existing bug found while wiring this in: the `ens.generate_gst_model_ensemble` call passed `output_target=MOD_OUTPUFalseT_TARGET`, an undefined variable (the actual config variable is `MOD_OUTPUT_TARGET`), which raised `NameError` on every `PERTURB_MOD=True` run before Kriging could start; corrected to `MOD_OUTPUT_TARGET`. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_gst_prep_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-08-24 | Claude Sonnet 5 (Anthropic) | Added `PLOT_ONLY` mode: forces `PERTURB_MOD`/`PERTURB_DAT` off and skips `generate_directories()` entirely (which would otherwise overwrite already-Kriged member models via `COPY_LIST`), then re-plots existing member files from disk via `PLOT_DATA`/`PLOT_MODEL`/`PLOT_SLICES_QC`/`PLOT_SLICES_ENS`. Required making `MOD_MESH`/`MOD_RESISTIVITY_FILE`/`MOD_REFERENCE_FILE` unconditional (previously only defined inside `if PERTURB_MOD:`, a latent `NameError` risk) and decoupling the `PLOT_DATA` block from `if PERTURB_DAT:`. Missing per-member files are warned about and skipped, never a hard error. |
| 2026-09-19 | Claude Sonnet 5 (Anthropic) | Plot extent made consistent with `femtic_ens_post.py`: added `MOD_ROI_AUTO` / `MOD_ROI_PAD_XY` / `MOD_ROI_ZLIM` (same names, defaults and semantics). `MOD_XLIM`/`MOD_YLIM` now come from the site bounding box + padding and `MOD_ZLIM` from `MOD_ROI_ZLIM` whenever sites are available, for QC/model and ensemble slice plots alike (`ENS_*LIM` are re-linked to the result unless given a separate value). The origin/site-resolution block now also runs for `PLOT_SLICES_ENS`. `MOD_PP_ROI` (extrema-search region) is deliberately left untouched and independent of the plot extent. Also corrected stale metre-based unit wording for `MOD_XLIM`/`YLIM`/`ZLIM` and `ENS_*LIM` in this README (values are km). |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_gst_prep_summary.md` is now written to `ENSEMBLE_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | Titles and colour bars of the slice figures: new `MOD_TITLE` / `ENS_TITLE`, `MOD_PANEL_TITLES` / `ENS_PANEL_TITLES`, `MOD_CBAR_LOCATION` / `ENS_CBAR_LOCATION`, `MOD_CBAR_SHRINK` / `ENS_CBAR_SHRINK`, `MOD_CBAR_THICKNESS` / `ENS_CBAR_THICKNESS` (section *Titles and colour bars of the slice figures*). `_plot_member_slices()` got the arguments `kind` and `index` for the title placeholders. Defaults: figures unchanged. Needs the `femtic_viz.py` of the same date. Not run end to end (no site / mesh data here); the changed calls were compile-checked. |
| 2026-11-12 | Claude Sonnet 5.5 (Anthropic) | Fault trace in the slice figures. `ENS_SLICES` / `MOD_SLICES` may contain a fault from two surface points (`kind="profile"` with `p1`, `p2`, `dip`; `overlay=True`, optionally `panel=False` for the trace without a fault panel). `ENS_SLICES` are resolved with `fem.resolve_slice_positions()` for `plot_ensemble_slices` only when an entry is a `"profile"` or has `overlay` / `panel=False` (otherwise unchanged). Needs `femtic.py` / `femtic_viz.py` of the same date; see `femtic_viz_readme.md`, "Fault planes". Script not run here (syntax check and a synthetic-mesh test of the plot function). AI-generated; review before production use. |
| 2026-11-20 | Claude Sonnet 5.5 (Anthropic) | Phase curves of the data plots that leave the +-180 deg window are interrupted and the two points joined by a dotted line: new `DAT_PHASE_WRAP_MODE` / `DAT_PHASE_WRAP_STYLE`, passed to `fviz.plot_data_ensemble`. Needs `femtic_viz.py` / `data_viz.py` of the same date. AI-generated; review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N`, `"utm"` positions, profiles and per-panel limits of `MOD_SLICES` / `ENS_SLICES` (before: metres). The local converter is replaced by `fem.slices_km_to_m`, which also converts a plane `point` and profile entries (before: left in km). Pilot-point box / coordinates, variogram range and plot limits were km already and are now checked too. A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-01 | Claude Sonnet 5.5 (Anthropic) | New `MOD_ITER0_SHIFT` / `MOD_ITER0_SCALE` (defaults `0.0` / `1.0`): shift and scale of the initial model, see "Shift and scale of the initial model". Needs the `ensembles.py` of the same date, which also fixes member files that are symlinks (`referencemodel.dat` in `LINK_LIST`, target `"both"`) being written through to the template. Library tested on synthetic files with a stand-in for gstools; the script was not run end to end. AI-generated; review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | Repair: a patch had been applied twice; removed the duplicated `DAT_LAYOUT` / `VIZ_SITE_*` settings block, docstring paragraph and site-selection block. No change in results. AI-generated; review before production use. |

## Author

Volker Rath (DIAS) — April 2026

## 2026-12-13 -- data-plot legend

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
The legend of the data figures lists every component as original and as
perturbed data, drawn like the curve (needs `femtic_viz.py` of the same date).

## 2026-12-13 -- compare switch, unperturbed data, template protection

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)

- `PLOT_SLICES_COMPARE` (default `False`): per selected member
  `gst_compare<PLOT_STR>.pdf` with the reference model, the Kriged prior
  (`<member>/referencemodel.dat`) and the initial model
  (`<member>/resistivity_block_iter0.dat`) side by side. Replaces `gst_qc` and
  `gst_model`. Equal models share a column, so the default configuration
  (`MOD_OUTPUT_TARGET = "both"`, shift 0, scale 1) gives two columns.
  Settings `COMPARE_*`; the IDDP1 section and marker are for Krafla.
- Data plots: if a member's `observe.dat` equals the template's (the usual
  case), no per-member figure is made; one figure with the original data only is
  written to `plots/gst_data<PLOT_STR>.pdf`. Perturbed members are plotted as
  before, original and perturbed.
- Bug fix (`ensembles.generate_data_ensemble`): with `PERTURB_DAT = True` the
  perturbed data were written through the member link into
  `templates/observe.dat`. The template was overwritten, all members showed the
  same file and the noise accumulated from member to member. If a GST member
  directory holds `observe_orig.dat`, check `templates/observe.dat` against its
  source.

### 2026-12-13 -- memory of the slice figures

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
Each slice figure is freed before the next one is drawn (`gc.collect()`).

### 2026-12-15 -- error floor and ceiling (`RESET_ERRORS`)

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

Defaults give the same member files as before. **Note:** the reset, and with it the limits, runs inside the data
perturbation. With the usual `PERTURB_DAT = False` the errors of the members are not reset at all, even with
`RESET_ERRORS = True` (as before this change); the script now prints a note in that case. Needs `femtic.py` and
`ensembles.py` of the same date. Tested on synthetic observe.dat files only.
