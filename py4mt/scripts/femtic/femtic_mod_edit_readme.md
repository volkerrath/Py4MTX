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

## Provenance

Change history: [femtic_mod_edit_changelog.md](femtic_mod_edit_changelog.md)
