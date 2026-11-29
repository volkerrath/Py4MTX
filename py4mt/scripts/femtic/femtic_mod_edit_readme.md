# femtic_mod_edit.py

Edit a FEMTIC resistivity block file — set values, smooth, perturb,
clip, or null selected regions — and optionally plot the result.

---

## Purpose

`femtic_mod_edit.py` reads a `resistivity_block_iterX.dat`, applies one
of several algebraic operations to the free-parameter regions, writes the
modified block, and optionally plots slices of the result via
`fviz.plot_model_slices`.

Typical use cases:

- resetting the starting model before a re-inversion,
- clamping extreme resistivity values after convergence,
- applying a smooth Gaussian perturbation for sensitivity testing,
- nulling selected regions to isolate anomalies.

---

## Plot-only mode (`PLOT_ONLY`)

Set `PLOT_ONLY = True` to skip steps (1)–(3) entirely — read, mesh-context
build, apply `OPERATION`, write `MODEL_OUT` — and jump straight to
plotting the already-existing `MODEL_IN` / `MODEL_OUT` files on disk with
the current `PLOT_*` settings. `OPERATION` is ignored in this mode.

Use this to retune colormap, slices, site overlay, axis limits, etc.
without re-running a potentially expensive `"smooth"` / `"ellipsoid"` /
`"brick"` operation.

Guards:
- `MODEL_IN` must exist, or the script exits with an error.
- If `PLOT_OUTPUT = True`, `MODEL_OUT` must already exist on disk (i.e.
  the script must have been run once already with `PLOT_ONLY = False`
  producing that file); otherwise the script exits with a clear error
  telling you to run it without `PLOT_ONLY` first, or set
  `PLOT_OUTPUT = False` to plot `MODEL_IN` only.
- If neither `PLOT_INPUT` nor `PLOT_OUTPUT` is set, a warning is printed
  (nothing to do).

## Operations (`OPERATION`)

| Value | Effect |
|---|---|
| `"fill"` | Set all free regions to `OP_FILL_VALUE` (log₁₀ Ω·m) |
| `"smooth"` | Spatial smoothing in log₁₀ space (kernel set by `OP_SMOOTH_MODE`) |
| `"perturb"` | Add Gaussian noise with std `OP_PERTURB_STD` |
| `"clip"` | Clamp log₁₀(ρ) to `[OP_CLIP_MIN, OP_CLIP_MAX]` |
| `"null"` | No-op — reads and rewrites the block unchanged (useful for plot-only) |

---

## Workflow

```
MODEL_IN  +  MESH_FILE
        |
        v  fviz.read_femtic_mesh / fviz.read_resistivity_block
   mesh geometry  +  region arrays
        |
        v  apply OPERATION
   modified log₁₀(ρ) vector
        |
        v  fem.insert_model → write MODEL_OUT
        |                                    [PLOT = True]
        v  fem.resolve_slice_positions(PLOT_SLICES)
        v  fviz.plot_model_slices(...)
slice figure saved / shown
```

---

## Key configuration variables

### Paths
| Variable | Description |
|---|---|
| `WORK_DIR` | Base directory |
| `MESH_FILE` | `mesh.dat` |
| `MODEL_IN` | Input resistivity block |
| `MODEL_OUT` | Output resistivity block |
| `SITE_DAT` | `site.dat` CSV (`None` to disable) |

### Operation
| Variable | Description |
|---|---|
| `PLOT_ONLY` | `True` → skip read/apply/write, just re-plot existing files (see above); `OPERATION` ignored |
| `OPERATION` | One of `"fill"`, `"smooth"`, `"perturb"`, `"clip"`, `"null"` |
| `OP_FILL_VALUE` | Target log₁₀(ρ) for `"fill"` |
| `OP_SMOOTH_MODE` | Smoothing kernel: `"physical"` (global-σ Gaussian, original) \| `"knn_uniform"` (flat K-NN average) \| `"knn_gauss"` (per-region Gaussian) |
| `OP_SMOOTH_SIGMA` | Global Gaussian σ **in km** — `"physical"` mode only |
| `OP_SMOOTH_K` | Number of nearest neighbours (all modes) |
| `OP_SMOOTH_KNN_SIGMA_FRAC` | Per-region σ fraction for `"knn_gauss"`: σ_i = frac × d_{i,K} |
| `OP_PERTURB_STD` | Noise standard deviation (log₁₀ Ω·m) for `"perturb"` |
| `OP_CLIP_MIN/MAX` | log₁₀(ρ) bounds for `"clip"` |

> **Units note:** all length-valued config inputs are entered **in km**, UTM
> coordinates too: `OP_SMOOTH_SIGMA`, `OP_ELLIPSOID_BODIES` /
> `OP_BRICK_BODIES` (`center`, `axes`, `boundary_smooth.sigma`), `PLOT_SLICES`
> (`z0`, `x0`, `y0`, `point`, `p1` / `p2`, `z_top` / `z_bot`, `xlim` / `ylim` /
> `zlim`; `(value, "utm")` in UTM km), `PLOT_XLIM` / `PLOT_YLIM` / `PLOT_ZLIM`,
> `PROJECTION_DIST`, `UTM_ORIGIN_E` / `_N` and `MAP_MARKERS` (`depth`,
> `depth_err`, `max_dist`). A conversion block after the config section builds
> metre copies for the library (`femtic.py`, `femtic_viz.py` work in metres);
> the settings stay as entered. A value that looks like metres stops with an
> error (`fem.KmUnitError`); smaller values given in metres cannot be
> recognised and are read as km. `site.dat` stays in metres.

### Origin estimation
| Variable | Description |
|---|---|
| `ORIGIN_METHOD` | `None` / `"box"` / `"average"` |
| `UTM_ORIGIN_LAT/LON/E/N` | Fallback origin (used when `ORIGIN_METHOD=None`); LAT / LON in degrees, E / N in UTM **km** |
| `UTM_ZONE_OVERRIDE` | Force a UTM zone; `None` = auto |

### Plot
| Variable | Description |
|---|---|
| `PLOT_INPUT` | `True` to produce a slice figure of `MODEL_IN` (pre-operation) |
| `PLOT_OUTPUT` | `True` to produce a slice figure of `MODEL_OUT` (post-operation); forced `False` for `OPERATION="null"` since no output file is written |
| `PLOT_FILE` | Output-model figure path; `None` = interactive |
| `PLOT_FILE_INPUT` | Input-model figure path; `None` = auto-derive from `PLOT_FILE` (`_input` suffix) |
| `PLOT_CMAP` | Colormap (default `"turbo_r"`) |
| `PLOT_CLIM` | `[vmin, vmax]` in log₁₀(Ω·m) |
| `PLOT_SLICES` | Slice dicts — same format as `femtic_mod_plot.py`, lengths **in km** |
| `PLOT_XLIM/YLIM/ZLIM` | Axis limits in model-local **km** |
| `DEPTH_KM` | `True` → depth axis in km |
| `HORIZ_KM` | `True` → horizontal axes in km |
| `PLOT_EQUAL_ASPECT` | Equal aspect ratio |
| `PLOT_PANEL_HEIGHT` | Panel height in cm |
| `PLOT_SINGLE_PANELS` | `False` (default) = all slices in one figure; `True` = one figure per slice, `_01_<kind>`, ... added to the figure names; `PLOT_NROWS` / `PLOT_NCOLS` not used; same colour scale |
| `DISPLAY_COORDS` | `"model"` / `"utm"` / `"latlon"` |

### Site overlay
| Variable | Description |
|---|---|
| `SITE_DAT` | Site list CSV; `None` to disable |
| `SITE_NAMES` | Filter; `None` = all |
| `PLOT_SITES_MAPS` | Show sites on map panels |
| `PLOT_SITES_SLICES` | Show sites on curtain panels |
| `PROJECTION_DIST` | Max distance (km) for curtain projection |
| `SITE_MARKER` | Marker style dict |
| `SITE_MARKER_SLICES` | Marker style for curtains |
| `MAP_MARKERS` | Additional map markers. An entry with `"is_model_centre": True` (instead of `"latlon"`) overrides the model-centre marker's style rather than plotting as a regular marker. |
| `SHOW_MODEL_CENTRE` | Marks the model origin on `"map"` panels whenever `DISPLAY_COORDS` is `"utm"`/`"latlon"` (no-op for `"model"`); default `True`. Default style: black `"+"`, `ms=10`; no legend entry. Override via `MAP_MARKERS` as above; set `False` to force off. |

---

## Geometry helpers

The geometry primitives used by `"smooth"`, `"wmean"`, `"ellipsoid"`, and
`"brick"` all live in `femtic.py` and are called via the `fem.*` namespace:

| femtic.py function | Role in mod_edit |
|---|---|
| `fem.tet_volumes()` | Called by `fem.build_region_geometry()` |
| `fem.build_region_geometry()` | Builds `region_ctr` / `region_vol` for smooth, wmean |
| `fem.ellipsoid_mask()` | Containment test for `"ellipsoid"` bodies |
| `fem.brick_mask()` | Containment test for `"brick"` bodies |

`_smooth_body_boundary` and `_apply_bodies` remain local — they reference the
`OUT` config global and are specific to the body-editing workflow.

---

## Changes from previous version

- `plot_model_slices` call now includes `depth_km`, `horiz_km`,
  `equal_aspect`, `panel_height`, `nrows`, `ncols`, `site_xys`,
  `utm_origin_*`, `utm_zone`, `utm_northern`, `display_coords`,
  `obs_coords_only`, `sites_in_maps`, `sites_in_slices`,
  `site_marker_slices`, `map_markers`, `projection_dist` kwargs.
- `PLOT_SLICES` is now resolved via `fem.resolve_slice_positions`
  (supporting `"utm"` / `"latlon"` CRS tagging) before the call.
- Added `DEPTH_KM`, `HORIZ_KM`, `PLOT_EQUAL_ASPECT`, `PLOT_PANEL_HEIGHT`,
  `ORIGIN_METHOD`, `DISPLAY_COORDS`, `SITE_DAT`, `SITE_NAMES`,
  `PLOT_SITES_*`, `SITE_MARKER_SLICES`, `MAP_MARKERS`,
  `PROJECTION_DIST`, `UTM_ORIGIN_*`, `UTM_ZONE_OVERRIDE` config vars.

## 2026-06-08 (smoothing modes)

- Added `OP_SMOOTH_MODE` (`"physical"` | `"knn_uniform"` | `"knn_gauss"`).
  `"physical"` preserves the original global-σ Gaussian.  `"knn_uniform"`
  and `"knn_gauss"` are mesh-adaptive: the smoothing footprint tracks local
  cell size rather than a fixed physical distance.
- New config vars: `OP_SMOOTH_MODE` (default `"physical"`),
  `OP_SMOOTH_KNN_SIGMA_FRAC` (default `0.5`).

## 2026-06-08 (geometry refactor)

- Removed private helpers `_tet_volumes`, `_build_region_geometry`,
  `_rotation_matrix_zyx`, `_local_coords`, `_ellipsoid_mask`, `_brick_mask`.
  All geometry primitives now live in `femtic.py` and are called via
  `fem.build_region_geometry()`, `fem.ellipsoid_mask()`, `fem.brick_mask()`.
- `_smooth_body_boundary` and `_apply_bodies` remain local.

## 2026-08-13 (parameter summary)

- Added `femtic_mod_edit_summary.md` output at end of run: writes
  user-set (UPPERCASE) parameters, script path, and run date/time.

## 2026-08-23 (input/output plot)

- Replaced the single `PLOT` flag with independent `PLOT_INPUT` /
  `PLOT_OUTPUT` switches, so the pre-operation model (`MODEL_IN`) and the
  post-operation model (`MODEL_OUT`) can be plotted separately, together,
  or not at all — useful for before/after comparison.
- Added `PLOT_FILE_INPUT` (auto-derived from `PLOT_FILE` with an `_input`
  suffix when left `None`).
- `PLOT_OUTPUT` is forced to `False` for `OPERATION="null"`, since no
  output file is written in that case; use `PLOT_INPUT` instead.
- UTM origin / site-position setup is now computed once and reused for
  both plots.

## 2026-08-24 (PLOT_ONLY mode)

- Added `PLOT_ONLY` config flag. When `True`, steps (1)-(3) (read model,
  build mesh context, apply `OPERATION`, write `MODEL_OUT`) are skipped
  entirely; the script goes straight to plotting the already-existing
  `MODEL_IN` / `MODEL_OUT` files with the current `PLOT_*` settings.
  `OPERATION` is ignored in this mode.
- Guards: `MODEL_IN` must exist; if `PLOT_OUTPUT = True`, `MODEL_OUT`
  must already exist too, or the script exits with a message to run once
  with `PLOT_ONLY = False` first. A warning is printed if neither
  `PLOT_INPUT` nor `PLOT_OUTPUT` is set.
- Use case: iterating on plot styling (colormap, slices, site overlay,
  axis limits, ...) without re-running a potentially expensive
  `"smooth"` / `"ellipsoid"` / `"brick"` operation.

## 2026-08-23 (km-valued length inputs)

- Switched length-valued config inputs from metres to km for easier
  hand-editing: `OP_SMOOTH_SIGMA`; `OP_ELLIPSOID_BODIES`/
  `OP_BRICK_BODIES` (`center`, `axes`, `boundary_smooth.sigma`);
  `PLOT_SLICES` (`z0`, `x0`, `y0`, `point`, `xlim`/`ylim`/`zlim`);
  `PLOT_XLIM`/`PLOT_YLIM`/`PLOT_ZLIM`; `PROJECTION_DIST`.
- A single conversion block immediately after the config section
  multiplies these by 1000 once; everything downstream (geometry
  helpers in `femtic.py`, `fviz.plot_model_slices`) still operates in
  metres, unchanged.

## 2026-09-06 (model-centre marker)

- Added `SHOW_MODEL_CENTRE` (default `True`): marks the model origin on
  `"map"` panels whenever `DISPLAY_COORDS` is `"utm"`/`"latlon"`, via
  `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override
  style with a `MAP_MARKERS` entry carrying `"is_model_centre": True`.

## 2026-10-28 (summary location)

- `femtic_mod_edit_summary.md` is now written to `WORK_DIR` (the working directory set
  in the script) instead of next to the script:
  `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the
  `util.py` of the same date. AI-generated; review before
  production use.

## 2026-11-26 (single-panel output)

- New `PLOT_SINGLE_PANELS` (default `False`): one figure per slice instead of
  one figure with all slices. Needs `femtic_viz.py` of the same date. Tested on
  synthetic files only. Claude Sonnet 5.5 (Anthropic); AI-generated, review
  before production use.

## 2026-11-26 (km user settings)

- All user settings are km, UTM coordinates too: new for `UTM_ORIGIN_E` / `_N`
  and `MAP_MARKERS` (`depth`, `depth_err`, `max_dist`), before in metres.
  `PLOT_SLICES` takes `(value, "utm")` (UTM km) and `(value, "latlon")`.
- The settings are no longer overwritten by metre values; the parameter summary
  shows them in km. `PLOT_XLIM` / `YLIM` / `ZLIM = None` works (before: error).
- Lengths that look like metres stop the script (`fem.KmUnitError`).
- Needs `femtic.py` of the same date. Tested on synthetic files only: same
  model files and figures as before for the same positions. Claude Sonnet 5.5
  (Anthropic); AI-generated, review before production use.

## 2026-11-29 ("latlon" and "lonlat")

- `"latlon"` = `[lat, lon]`, new tag `"lonlat"` = `[lon, lat]`. **Breaking:** a
  plane `point` written `([lon, lat, z], "latlon")` needs `"lonlat"`.
  `(value, "latlon")` for `x0` / `y0` is unchanged.
- Needs `femtic.py`, `femtic_viz.py`, `util.py` of the same date. Claude
  Sonnet 5.5 (Anthropic); AI-generated, review before production use.
