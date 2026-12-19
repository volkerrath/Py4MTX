# femtic_mod_edit -- changelog

Change history of `femtic_mod_edit.py` and its readme `femtic_mod_edit_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_mod_edit_readme.md`)

### Changes from previous version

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

### 2026-06-08 (smoothing modes)

- Added `OP_SMOOTH_MODE` (`"physical"` | `"knn_uniform"` | `"knn_gauss"`).
  `"physical"` preserves the original global-σ Gaussian.  `"knn_uniform"`
  and `"knn_gauss"` are mesh-adaptive: the smoothing footprint tracks local
  cell size rather than a fixed physical distance.
- New config vars: `OP_SMOOTH_MODE` (default `"physical"`),
  `OP_SMOOTH_KNN_SIGMA_FRAC` (default `0.5`).

### 2026-06-08 (geometry refactor)

- Removed private helpers `_tet_volumes`, `_build_region_geometry`,
  `_rotation_matrix_zyx`, `_local_coords`, `_ellipsoid_mask`, `_brick_mask`.
  All geometry primitives now live in `femtic.py` and are called via
  `fem.build_region_geometry()`, `fem.ellipsoid_mask()`, `fem.brick_mask()`.
- `_smooth_body_boundary` and `_apply_bodies` remain local.

### 2026-08-13 (parameter summary)

- Added `femtic_mod_edit_summary.md` output at end of run: writes
  user-set (UPPERCASE) parameters, script path, and run date/time.

### 2026-08-23 (input/output plot)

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

### 2026-08-24 (PLOT_ONLY mode)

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

### 2026-08-23 (km-valued length inputs)

- Switched length-valued config inputs from metres to km for easier
  hand-editing: `OP_SMOOTH_SIGMA`; `OP_ELLIPSOID_BODIES`/
  `OP_BRICK_BODIES` (`center`, `axes`, `boundary_smooth.sigma`);
  `PLOT_SLICES` (`z0`, `x0`, `y0`, `point`, `xlim`/`ylim`/`zlim`);
  `PLOT_XLIM`/`PLOT_YLIM`/`PLOT_ZLIM`; `PROJECTION_DIST`.
- A single conversion block immediately after the config section
  multiplies these by 1000 once; everything downstream (geometry
  helpers in `femtic.py`, `fviz.plot_model_slices`) still operates in
  metres, unchanged.

### 2026-09-06 (model-centre marker)

- Added `SHOW_MODEL_CENTRE` (default `True`): marks the model origin on
  `"map"` panels whenever `DISPLAY_COORDS` is `"utm"`/`"latlon"`, via
  `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override
  style with a `MAP_MARKERS` entry carrying `"is_model_centre": True`.

### 2026-10-28 (summary location)

- `femtic_mod_edit_summary.md` is now written to `WORK_DIR` (the working directory set
  in the script) instead of next to the script:
  `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the
  `util.py` of the same date. AI-generated; review before
  production use.

### 2026-11-26 (single-panel output)

- New `PLOT_SINGLE_PANELS` (default `False`): one figure per slice instead of
  one figure with all slices. Needs `femtic_viz.py` of the same date. Tested on
  synthetic files only. Claude Sonnet 5.5 (Anthropic); AI-generated, review
  before production use.

### 2026-11-26 (km user settings)

- All user settings are km, UTM coordinates too: new for `UTM_ORIGIN_E` / `_N`
  and `MAP_MARKERS` (`depth`, `depth_err`, `max_dist`), before in metres.
  `PLOT_SLICES` takes `(value, "utm")` (UTM km) and `(value, "latlon")`.
- The settings are no longer overwritten by metre values; the parameter summary
  shows them in km. `PLOT_XLIM` / `YLIM` / `ZLIM = None` works (before: error).
- Lengths that look like metres stop the script (`fem.KmUnitError`).
- Needs `femtic.py` of the same date. Tested on synthetic files only: same
  model files and figures as before for the same positions. Claude Sonnet 5.5
  (Anthropic); AI-generated, review before production use.

### 2026-11-29 ("latlon" and "lonlat")

- `"latlon"` = `[lat, lon]`, new tag `"lonlat"` = `[lon, lat]`. **Breaking:** a
  plane `point` written `([lon, lat, z], "latlon")` needs `"lonlat"`.
  `(value, "latlon")` for `x0` / `y0` is unchanged.
- Needs `femtic.py`, `femtic_viz.py`, `util.py` of the same date. Claude
  Sonnet 5.5 (Anthropic); AI-generated, review before production use.

## From the module docstring (`femtic_mod_edit.py`)

```text
Provenance
----------
    2026-04-30  vrath / Claude Sonnet 4.6   Created, modelled on
                femtic_gst_prep.py.  Uses fem.read_model / fem.insert_model
                for I/O so that fixed regions (air, ocean, flag==1) are handled
                transparently and the template metadata (bounds, flag, n) is
                preserved unchanged.
    2026-04-30  vrath / Claude Sonnet 4.6   Added "smooth" operation:
                Gaussian-weighted region-centroid smoothing in log10 space.
    2026-04-30  vrath / Claude Sonnet 4.6   Added "fill" operation:
                constant-value initialisation for all free regions.
    2026-04-30  vrath / Claude Sonnet 4.6   Added "ellipsoid" operation:
                local replace/add inside a rotated ellipsoid defined by
                centroid, semi-axes, and ZYX rotation angles.
    2026-05-03  vrath / Claude Sonnet 4.6   Added "brick" operation:
                rotated rectangular prism (box) with ZYX rotation, same
                mode/value/center/angles convention as ellipsoid.
                Both operations now accept a list of bodies (OP_ELLIPSOID_BODIES,
                OP_BRICK_BODIES); bodies are applied sequentially, later ones
                overwrite earlier where masks overlap.
    2026-05-03  vrath / Claude Sonnet 4.6   Added plotting section:
                axis-parallel map/curtain slices via femtic_viz;
                air transparent, ocean flat colour, shared colormap/clim.
    2026-04-30  vrath / Claude Sonnet 4.6   Added "wmean" operation:
                inverse-volume-weighted mean in log10 space.
                Refactored _build_region_centroids into _build_region_geometry
                (returns centroids + volumes in one element loop).
    2026-05-04  vrath / Claude Sonnet 4.6   Added "null" operation: no-op
                pass-through; skips write step and plots MODEL_IN directly —
                use to inspect the input model without any modification.
    2026-05-13  vrath / Claude Sonnet 4.6   Harmonised plotting config block
                with femtic_mod_plot.py: unified variable names, comments,
                and PLOT_FILE rename guard.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                Removed local plot_model_slices / _plot_slice_panel /
                _slice_geometry / _intersect_tet_plane_general /
                _axis_slice_params / _plane_basis / _strike_dip_to_normal
                helpers (~430 lines); step (4) now delegates to
                fviz.plot_model_slices for consistency across all scripts.
    2026-06-08  vrath / Claude Sonnet 4.6 (Anthropic)
                Removed broken SITE_NUMBER / OBSERVE_FILE fallback branch
                (OBSERVE_FILE was never defined); SITE_DAT is the sole site
                source. obs_coords_only kwarg hardened to False.
    2026-06-08  vrath / Claude Sonnet 4.6 (Anthropic)
                Added mesh-adaptive smoothing modes to "smooth" operation via
                new OP_SMOOTH_MODE config variable: "physical" preserves the
                original global-σ Gaussian; "knn_uniform" averages the K
                nearest neighbours with flat weights; "knn_gauss" uses a
                per-region Gaussian with σ_i = OP_SMOOTH_KNN_SIGMA_FRAC ×
                d_{i,K} (distance to K-th neighbour).  Both knn variants
                require SciPy.  New config vars: OP_SMOOTH_MODE,
                OP_SMOOTH_KNN_SIGMA_FRAC.
    2026-06-08  vrath / Claude Sonnet 4.6 (Anthropic)
                Refactored geometry helpers into femtic.py: removed
                _tet_volumes, _build_region_geometry, _rotation_matrix_zyx,
                _local_coords, _ellipsoid_mask, _brick_mask.  Call sites now
                delegate to fem.build_region_geometry(), fem.ellipsoid_mask(),
                fem.brick_mask().  _smooth_body_boundary and _apply_bodies
                remain local (workflow machinery, reference OUT global).
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_mod_edit_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-08-23  Claude Sonnet 5 (Anthropic)
                Replaced single PLOT flag with independent PLOT_INPUT /
                PLOT_OUTPUT switches so the unmodified input model and the
                edited output model can be plotted separately, together, or
                not at all.  Added PLOT_FILE_INPUT (auto-derived from
                PLOT_FILE with an "_input" suffix when None).  PLOT_OUTPUT
                is forced to False for OPERATION == "null" (no output file
                is written in that case).  UTM origin / site-position setup
                is now computed once and reused for both plots.
    2026-08-23  Claude Sonnet 5 (Anthropic)
                Switched length-valued config inputs (OP_SMOOTH_SIGMA,
                OP_ELLIPSOID_BODIES/OP_BRICK_BODIES center/axes/
                boundary_smooth sigma, PLOT_SLICES z0/x0/y0/point/xlim/
                ylim/zlim, PLOT_XLIM/YLIM/ZLIM, PROJECTION_DIST) from
                metres to km for easier hand-editing.  A single conversion
                block after the config section multiplies these by 1000
                once, so all downstream code still operates in metres
                unchanged.
    2026-08-24  Claude Sonnet 5 (Anthropic)
                Added PLOT_ONLY mode: when True, steps (1)-(3) (read model,
                build mesh context, apply OPERATION, write MODEL_OUT) are
                skipped entirely and the script jumps straight to the
                plotting section, re-plotting the already-existing MODEL_IN
                / MODEL_OUT files on disk with the current PLOT_* settings.
                Use this to iterate on plot styling (colormap, slices,
                site overlay, ...) without re-running a potentially
                expensive "smooth"/"ellipsoid"/"brick" operation.  If
                PLOT_ONLY and PLOT_OUTPUT are both True but MODEL_OUT does
                not exist on disk, the script exits with a clear error
                (run once with PLOT_ONLY = False first).
    2026-09-06  Claude Sonnet 5 (Anthropic)
                Added SHOW_MODEL_CENTRE (default True): marks the model
                origin on "map" panels whenever DISPLAY_COORDS is
                "utm"/"latlon" via fviz.plot_model_slices'
                show_model_centre parameter; override style with a
                MAP_MARKERS entry carrying "is_model_centre": True.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_mod_edit_summary.md is now
                written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                Optional single-panel output: new PLOT_SINGLE_PANELS (default
                False) draws one figure per slice, the suffix
                _01_<kind>, ... added to PLOT_FILE / PLOT_FILE_INPUT
                (fviz.single_panel_jobs). Needs femtic_viz.py of the same
                date. Tested on synthetic files only. AI-generated; review
                before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns UTM_ORIGIN_E / _N
              and MAP_MARKERS depth / depth_err / max_dist. The settings are
              no longer overwritten with metre values (the parameter summary
              shows km); slices accept (value, 'utm' / 'latlon'); PLOT_XLIM
              / YLIM / ZLIM = None works. Needs femtic.py of the same date.
              Tested on synthetic files only. AI-generated; review before
              production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Geographic CRS tags: "latlon" = [lat, lon], new "lonlat" =
              [lon, lat]. BREAKING: a plane point written ([lon, lat, z],
              "latlon") needs "lonlat". Comments only here; needs femtic.py,
              femtic_viz.py, util.py of the same date. AI-generated; review
              before production use.
```
