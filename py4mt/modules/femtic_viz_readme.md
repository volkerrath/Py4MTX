# femtic_viz.py

Visualisation utilities for FEMTIC resistivity models, with **direct procedures
that operate on FEMTIC files** (`mesh.dat` + `resistivity_block_iterX.dat`)
**without creating an intermediate NPZ**.

---

## Installation / requirements

- `numpy`
- `matplotlib` (optional; required for Matplotlib plotting helpers)
- `scipy` (optional; required for KDTree-based scatter curtain, IDW curtain
  gridding, and `z_top="surface"` borehole auto-detection)
- `pyvista` (optional; required for VTU/VTK export and PyVista sampling)

---

## Quick start

All functionality is accessed programmatically — `femtic_viz` is a module,
not a script.  Import it and call the relevant function directly.

### Export a VTK grid for ParaView

```python
import femtic_viz as fviz

grid = fviz.unstructured_grid_from_femtic("mesh.dat", "resistivity_block_iter0.dat")
grid.save("model.vtu")
```

### Matplotlib map slice (centroid-sampled)

```python
nodes, conn = fem.read_femtic_mesh("mesh.dat")      # femtic module
mesh  = fviz.FemticMesh(nodes=nodes, conn=conn)
block = fviz.read_resistivity_block("resistivity_block_iter0.dat")
rho   = fviz.map_regions_to_element_rho(block.region_of_elem, block.region_rho)

ax = fviz.map_slice_from_cells(mesh, rho, z0=-1000, dz=50,
                                mode="tri", mask_max_edge=500)
```

`mode` options: `"tri"` (patch-like, default), `"scatter"` (markers),
`"grid"` (IDW; requires `scipy`).

### 2-D slice figure

Driven by [`femtic_mod_plot_slice.py`](femtic_mod_plot_slice_readme.md).

```python
fviz.plot_model_slices(
    model_file="resistivity_block_iter10.dat",
    mesh_file="mesh.dat",
    slices=slices_resolved,          # output of fem.resolve_slice_positions
    cmap="turbo_r", clim=[0., 4.],
    display_coords="utm",
    utm_origin_e=229047., utm_origin_n=8184127.,
    utm_zone=19, utm_northern=False,
    plot_file="model_slices.pdf", dpi=300,
)
```

### 1-D borehole log

Library function; since 2026-11-26 `femtic_mod_plot_bh.py` draws with
`plan_borehole_figures()` / `draw_borehole_figures()` instead (see
[its readme](femtic_mod_plot_bh_readme.md)).

```python
fviz.plot_borehole_logs(
    model_file="resistivity_block_iter10.dat",
    mesh_file="mesh.dat",
    borehole_sites=[
        dict(name="BH-01",
             x=(-70.868, "latlon"), y=(-16.363, "latlon"),
             z_top="surface", z_bot=20000., dz=200.,
             color="steelblue", ls="-"),
    ],
    utm_zone=19, utm_northern=False,
    utm_origin_e=229047., utm_origin_n=8184127.,
    clim=[1., 1e4],
    plot_file="boreholes.pdf", dpi=300,
)
```

### 3-D PyVista render + VTK export

Driven by [`femtic_mod_plot_3d.py`](femtic_mod_plot_3d_readme.md).

```python
fviz.plot_model_3d(
    mesh_file="mesh.dat",
    block_file="resistivity_block_iter10.dat",
    slice_x=[0.], slice_y=[0.], slice_z=[5000., 15000.],
    isovalues=[1., 2., 3.],
    plot_file="model_3d.png",
    vtu_file="model.vtu",            # ParaView / Zenodo export
)
```

---

## PyVista sampling on explicit surfaces

If you prefer "true" sampling (no IDW), use:

- `build_curtain_surface(polyline_xy, zmin, zmax, nz, ns)`
- `build_map_surface(x, y, z0)`
- `sample_grid_on_surface(unstructured_grid, surface, scalar="log10_resistivity")`

Example:

```python
import numpy as np
import femtic_viz as fviz

grid = fviz.unstructured_grid_from_femtic("mesh.dat", "resistivity_block_iter0.dat")
poly = np.loadtxt("profile.csv", delimiter=",")

surf    = fviz.build_curtain_surface(poly, zmin=0, zmax=-5000, nz=201, ns=501)
sampled = fviz.sample_grid_on_surface(grid, surf, scalar="log10_resistivity")

# sampled.point_data now contains the sampled scalar and "s", "z".
```

---

## RTO ensemble diagnostic plots

Two high-level helpers produce joint plots of original vs. perturbed
data / models for a fixed list of ensemble members.  Both follow the
**`data_viz` philosophy**: an optional `ax` (or `axs`) can be passed in;
if `None`, the function creates its own figure.  `(fig, axs)` is always
returned so the caller can further annotate or save.

These functions are called from `femtic_rto_prep.py` but can also be used
independently in notebooks or post-processing scripts.

---

### `plot_data_ensemble`

```python
fig, axs = plot_data_ensemble(
    orig_file,                   # path to template observe.dat
    ens_files,                   # list of perturbed observe.dat paths (one per member)
    sample_indices,              # list of int — which members to plot
    what="rho",                  # str or list: 'rho', 'phase', 'tipper', 'pt'
                                 # e.g. ['rho', 'phase'] → two-column layout
    comps="xy,yx",               # str (shared) or list of same length as what
    show_errors=False,
    show_errors_orig=None,       # override for original curves (None → show_errors)
    show_errors_pert=None,       # override for perturbed curves
    error_style_orig="shade",    # 'shade' | 'bar' | 'both' for original curves
    error_style_pert="shade",    # 'shade' | 'bar' | 'both' for perturbed curves
    n_sites=None,                # MT sites drawn per row; None = all sites
    alpha_orig=1.0,
    alpha_pert=0.6,
    comp_markers=None,           # dict of marker per class; None = DEFAULT_COMP_MARKERS
    markersize=4.0,
    markevery=None,
    phase_wrap_mode="direct",    # 'phase' panels: curve leaves the +-180 deg window -> interrupted,
                                 # the two points joined by a line: 'direct' | 'short' | 'off'
    phase_wrap_style=None,       # dict of line properties over the dotted default; False = gap only
    phase_wrap_range=(-180.0, 180.0),
    figsize=None,                # auto: (5 × n_panels, 3 × n_samples)
    fig=None,
    axs=None,                    # pre-existing axes, shape (n_samples, n_panels)
    out=True,
)
# Returns: fig, axs  — axs.shape = (n_samples, n_panels)
```

**Phase wraps (2026-11-20):** in the `'phase'` panels a curve that jumps by more
than half the window (180 deg) between two periods is interrupted there and the
two points are joined by a dotted line (`phase_wrap_mode="direct"`: straight
line; `"short"`: the short way through the window edge; `"off"`: as before).
`phase_wrap_style` is a dict of Matplotlib line properties merged over
`data_viz.PHASE_WRAP_STYLE` (colour, width and opacity of the curve are
inherited; `False` = gap only). The keywords go to the phase plotter only, and
the component markers are not put on the connection lines. Needs the
`data_viz.py` of the same date.

**Layout:** rows = number of selected samples; columns = number of entries in
*what*.  Each cell shows the original (solid) and perturbed (dashed) curves for
the randomly drawn site subset, overlaid on the same axes.

Typical multi-panel usage:

```python
fig, axs = fviz.plot_data_ensemble(
    orig_file, ens_files, VIZ_SAMPLES,
    what=["rho", "phase", "tipper"],
    comps="xy,yx",          # shared for rho and phase; ignored for tipper
)
# axs.shape == (len(VIZ_SAMPLES), 3)
```

For per-column component control:

```python
fig, axs = fviz.plot_data_ensemble(
    orig_file, ens_files, VIZ_SAMPLES,
    what=["rho", "phase"],
    comps=["xy,yx", "xx,xy,yx,yy"],
)
```

`show_errors` is a shared shorthand (default `False`).  Use `show_errors_orig`
and `show_errors_pert` for independent control — the template `observe.dat`
typically carries raw measured uncertainties that can be very large at long
periods (dead-band noise), while the perturbed files contain reset relative
errors.  The recommended setting for RTO diagnostics is therefore
`show_errors_orig=False, show_errors_pert=True`.

**Error rendering style** is set independently per curve with `error_style_orig`
and `error_style_pert` (both default to `'shade'`):

| Value | Rendering |
|---|---|
| `'shade'` | Semi-transparent `fill_between` band (default) |
| `'bar'` | Discrete `errorbar` caps at each period |
| `'both'` | Shade *and* bar simultaneously |

**Component markers** assign distinct marker symbols to three component classes:

| Class | Components | Default marker |
|---|---|---|
| `'ii'` | `xx`, `yy` (diagonal) | `'o'` (circles) |
| `'ij'` | `xy`, `yx` (off-diagonal) | `'s'` (squares) |
| `'inv'` | invariants, tipper, PT | `'^'` (triangles up) |

Pass `comp_markers=None` to use defaults; `comp_markers={}` to disable markers.

Data files are read via `_observe_to_site_list()` → `femtic.observe_to_site_viz_list()`.
FEMTIC's `observe.dat` stores impedance in **SI Ω**; because `data_viz`
assumes **mV/km/nT** (MT field units), Z is scaled by `1/(μ₀ × 10³)` before
plotting.

---

### `plot_model_ensemble`

```python
fig, axs = plot_model_ensemble(
    orig_mod_file,       # path to template resistivity block
    ens_mod_files,       # list of perturbed block paths (one per member)
    mesh_file,           # path to shared mesh.dat
    sample_indices,      # list of int — which members to plot
    slices,              # list of slice dicts (see below)
    mode="tri",          # 'tri' | 'scatter' | 'grid'
    log10=True,
    cmap="jet_r",
    clim=None,           # (vmin, vmax) in log10(Ohm.m); auto if None
    xlim=None,
    ylim=None,
    zlim=None,
    mesh_lines=False,
    mesh_lw=0.3,
    mesh_color="k",
    figsize=None,
    fig=None,
    axs=None,
    out=True,
)
```

**Layout:** rows = 2 × number of selected samples (original + perturbed per
block); columns = number of slices.

Each entry in `slices` is a dict with `'type': 'map'` or `'type': 'curtain'`
and kwargs forwarded to `map_slice_from_cells` / `curtain_from_cells`:

```python
slices = [
    {"type": "map",     "z0": -500,  "dz": 50},
    {"type": "map",     "z0": -2000, "dz": 50},
    {"type": "curtain",
     "polyline": np.array([[0., 0.], [10000., 0.]]),
     "width": 500},
]
```

---

## Air / ocean conventions

Many FEMTIC workflows treat:

- region 0 as **air**
- region 1 as **ocean**

By default, `unstructured_grid_from_femtic()` and CLI plotting apply:

- air → `NaN` (transparent/blank in most plots)
- ocean → `0.3` Ohm·m (typical seawater resistivity)

In Matplotlib plots ocean cells are additionally rendered in a flat
**light-grey** colour so they remain visually distinct from the resistivity
colour scale regardless of the chosen colormap and colour limits.

| Parameter | Default | Description |
|---|---|---|
| `ocean_value` | `3.0e-1` | Resistivity (Ohm·m) used to tag ocean cells |
| `ocean_color` | `'lightgrey'` | Flat Matplotlib colour for ocean cells; `None` = use colormap |

To suppress the flat-colour treatment entirely, pass `ocean_color=None`.

---

## 2-D slice figure (`plot_model_slices`)

Produces a multi-panel Matplotlib figure of axis-parallel model slices using
**exact tetrahedron-plane intersection** — no selection slab, no `dw` parameter.
Every tetrahedron straddling the cutting plane contributes an exact triangle or
quadrilateral polygon.  Called from `femtic_mod_plot_slice.py`.

```python
fviz.plot_model_slices(
    model_file = "resistivity_block_iter10.dat",
    mesh_file  = "mesh.dat",
    slices     = slices_resolved,   # pre-resolved by fem.resolve_slice_positions

    cmap  = "turbo_r",
    clim  = [0., 4.],               # log10(Ω·m); None = auto

    xlim  = [-20000., 20000.],
    ylim  = [-20000., 20000.],
    zlim  = [     0.,  20000.],

    display_coords   = "utm",
    utm_origin_e     = 229047.0,
    utm_origin_n     = 8184127.0,
    utm_zone         = 19,
    utm_northern     = False,
    utm_to_latlon_fn = utl.utm_to_latlon_zn,
    latlon_to_model_fn = fem.latlon_to_model,

    site_xys          = site_xys,
    sites_in_maps     = True,
    sites_in_slices   = True,
    site_marker       = dict(marker="v", color="black", ms=4, zorder=10),
    site_marker_slices= dict(marker="o", color="black", ms=4, zorder=10),
    projection_dist   = 3000.,

    map_markers = [
        dict(latlon=[-16.35, -70.90], marker="*", color="red",
             ms=10, name="Summit"),
    ],
    show_model_centre = True,   # marks model origin since display_coords != "model"

    depth_km     = True,
    horiz_km     = True,
    equal_aspect = True,
    nrows        = 2,
    ncols        = 2,
    panel_height = 8.0 / 2.54,   # inches (divide cm by 2.54)

    plot_file = "model_slices.pdf",
    dpi       = 300,
)
```

### Parameters summary

| Parameter | Default | Description |
|---|---|---|
| `model_file`, `mesh_file` | — | Resistivity block and `mesh.dat` |
| `slices` | — | Pre-resolved slice-spec list (output of `fem.resolve_slice_positions`) |
| `cmap` | `"turbo_r"` | Matplotlib colormap |
| `clim` | `None` | `[vmin, vmax]` log₁₀(Ω·m); `None` = auto |
| `xlim`, `ylim`, `zlim` | `None` | Global axis limits (model-local m) |
| `ocean_color` | `"lightgrey"` | Flat colour for ocean polygons; `None` = colormap |
| `ocean_value` | `0.25` | Ω·m sentinel for ocean cells |
| `air_color` | `"white"` | Flat colour for air polygons; `None` = blank gaps |
| `air_bgcolor` | `None` | Axes facecolor for air region |
| `site_xys` | `None` | `[(label, x_m, y_m, elev_m), …]` in model-local m |
| `obs_coords_only` | `False` | Sites from `observe.dat` only (suppresses UTM/latlon display) |
| `projection_dist` | `None` | Max distance [m] from curtain for site to appear |
| `sites_in_maps` | `True` | Site markers on map panels |
| `sites_in_slices` | `False` | Site markers on curtain/plane panels |
| `site_marker` | `dict(marker="v", …)` | Matplotlib kwargs for map markers |
| `site_marker_slices` | `dict(marker="o", …)` | Matplotlib kwargs for curtain markers |
| `map_markers` | `None` | Point markers (epicentres, wells, the model centre, ...): dicts with `latlon`, `marker`, `color`, `ms`, `zorder`, `name` and any `Line2D` keyword, plus (2026-11-15c) `depth` (m, positive down), `depth_err` (+- depth bar), `kinds` (panels) and `max_dist` (m). Drawn on every map and, with a depth, on the vertical sections near the marker; see "Point markers" below. An entry with `"is_model_centre": True` (instead of `"latlon"`) sets the style, panels, depth and legend `name` of the `show_model_centre` marker rather than plotting as a regular marker. |
| `show_model_centre` | `True` | Marks the model origin (model-local x=0, y=0) on `"map"` panels whenever `display_coords` is `"utm"`/`"latlon"`; no-op for `"model"`. No legend entry unless the `is_model_centre` entry has a `name`. Default style (since 2026-09-26): yellow 5-point star (`"*"`) with a black edge, `ms=14`, `mew=1.2`, `zorder=15` (above every other map-panel artist, including site markers); override via a `map_markers` entry as above. The sections show it only if the `is_model_centre` entry asks for them (`kinds` / `depth`), e.g. a black cross on maps and sections. Set `False` to force off everywhere. |
| `polylines` | `None` | Dict `{name: entry}` of 3-D polylines (faults, boundaries, survey lines, intersection lines of slices, ...) drawn on the map and vertical panels; `None` / `{}` = none (figure unchanged, pixel-identical). Entry keys: `points` (required; model-local m, or CRS-tagged `(pts, "utm")`, `(pts, "latlon")`, `(pts, "model")`), `style`, `label`, `kinds`, `max_dist`, `z_range`. See [Polylines](#polylines). Never changes the axis limits. |
| `display_coords` | `"model"` | `"model"` / `"utm"` / `"latlon"` |
| `utm_origin_e`, `utm_origin_n` | `0.0` | Mesh-centre UTM [m] |
| `utm_zone`, `utm_northern` | `1`, `True` | UTM zone and hemisphere |
| `utm_to_latlon_fn` | `None` | Callable for lat/lon tick formatting |
| `latlon_to_model_fn` | `None` | Callable for `map_markers` placement; without it the lat/lon entries are skipped with a message |
| `plot_file` | `None` | Save path; `None` = `plt.show()` |
| `dpi` | `200` | Saved-figure DPI |
| `show` | `False` | If `True`, also call `plt.show()` after saving (when `plot_file` is given) — displays the figure inline in addition to writing it to disk. Useful in interactive environments (Spyder, Jupyter). No effect when `plot_file=None` (already shown either way). |
| `equal_aspect` | `True` | Legacy equal-aspect switch (map/ns/ew panels, model/utm display only; has no effect for `display_coords="latlon"`). With `vert_exag` set it only controls the **map** panels (1:1 when `True`) |
| `vert_exag` | `None` | Vertical exaggeration of the section panels (ns, ew, vertical plane), computed from the real axis units, so it also holds for `display_coords="latlon"`: `1.0` = equal axes, `2.0` = vertical scale twice the horizontal, `0.5` = compressed. `None` = legacy behaviour (`equal_aspect` alone, output unchanged). Must be > 0. See "Equal axes and vertical exaggeration" |
| `reference_file` | `None` | Reference model (block file on the same mesh as `model_file`) drawn as iso-resistivity lines on every slice panel. See "Reference model" |
| `reference_levels` | `None` | Contour levels, log10(Ω·m); `None` = integer decades strictly inside the colour range of the figure |
| `reference_style` | `None` | `LineCollection` keywords (default `colors="k"`, `linewidths=0.8`, `zorder=6`); a `label` key overrides `reference_label` |
| `reference_label` | `"reference model"` | Legend entry (lower right of each panel); `None` = none |
| `reference_ocean_value` | `None` | Ω·m of the reference's ocean cells (region 1) for masking; `None` = `ocean_value` |
| `reference_air_log10_thresh` | `None` | log10 value above which reference cells count as air; `None` = `air_log10_thresh` |
| `depth_km` | `False` | Depth axis in km on curtain/plane panels |
| `horiz_km` | `False` | Horizontal axis in km in `"model"` mode |
| `nrows`, `ncols` | `None` | Grid shape; surplus cells hidden |
| `panel_height` | `5.0` | Row height **in inches** |
| `panel_width` | `None` | Column width in inches; `None` = auto from aspect |
| `figsize` | `None` | `[width, height]` in inches; overrides auto sizing |
| `alpha_file` | `None` | Second block file with log10 weights for per-element fading/blanking |
| `alpha_mode` | `"fade"` | `"fade"` = proportional; `"blank"` = hard cutoff; `"direct"` = raw alpha-file value used as alpha |
| `alpha_blank_thresh` | `0.0` | log10 threshold for blanking |
| `cbar_label` | `None` | Colourbar label; `None` = `"log10(rho / Ohm*m)"` |
| `air_log10_thresh` | `8.0` | log10 value above which polygons are drawn as air |
| `figure_title_fontsize` | `None` | Figure-title (file name) font size; `None` = `label_fontsize + 6` |
| `figure_title` | `None` | Figure title (suptitle). `None` = file name of `model_file`; a string as given; `""` or `False` = **no title** (nothing is drawn; the layout is unchanged) |
| `panel_titles` | `True` | `False` = no panel titles at all (also not those given as `"title"` in the slice specs); a single panel is left untitled with `title=""` in its spec |
| `cbar_location` | `None` | `None` / `"panel"` = one colour bar per panel (default, as before). `"right"`, `"left"`, `"top"`, `"bottom"` = **one joint colour bar** for the whole panel grid (borehole columns included); all panels share one colour scale. The bar lives in a strip taken out of the `tight_layout` rectangle, so the panel spacing is not squeezed, and sits next to the measured extent of the panel content. Label = `cbar_label`. Anything else raises `ValueError` |
| `cbar_shrink` | `0.7` | Joint colour bar: its length as a fraction of the side of the panel grid (`0 < value <= 1`) |
| `cbar_thickness` | `None` | Joint colour bar: thickness in inches; `None` = `1.5 * label_fontsize / 72` (at least 0.15) |
| `panel_align` | `None` | Horizontal alignment of the panels stacked in one grid column: `None` (as before), `"center"`, `"left"`, `"right"`, `"point"` (see "Panel alignment") |
| `align_point` | `None` | Position for `panel_align="point"`: `[x, y]` model-local m or tagged `"utm"` / `"latlon"` / `"lonlat"` |
| `tick_fontsize` | `7` | Font size for axis tick labels and colourbar ticks |
| `label_fontsize` | `8` | Font size for axis labels, panel titles, colourbar label |
| `tick_decimals` | `None` | Decimal digits on depth / easting-northing (model or UTM) / lat-lon tick labels, all sharing one value. `None` = prior per-axis-type formatting unchanged (`:g` for depth, Matplotlib auto for easting/northing, `.3f` for lat/lon) |
| `borehole_sites` | `None` | List of borehole spec dicts — appended as extra columns to the right |
| `borehole_style` | `None` | Baseline line kwargs for borehole traces |
| `borehole_clim` | `None` | `[rho_min, rho_max]` in Ω·m for borehole x-axis; `None` = auto |
| `borehole_shared` | `True` | `True` = one extra column; `False` = one column per borehole |
| `borehole_resolve_xy` | `None` | `(spec) → (x_m, y_m)` CRS converter for borehole positions |

Per-panel `invert_x` key in each slice dict (applies to `ns`, `ew`, `plane`
kinds only): when `True`, calls `ax.invert_xaxis()` after rendering so the
horizontal axis reads right-to-left.  Default `False`; no effect on `map` panels.

### Panel alignment

`panel_align` acts on the panels stacked in one grid column (`nrows > 1`);
panels side by side in a row are not moved against each other.

| `panel_align` | Result |
|---|---|
| `None` | layout as before (default): panels in the middle of their cell; with one colour bar per panel, flush against the bar |
| `"center"` | centres of the panel frames in one line (same figure as `None` with a joint colour bar) |
| `"left"` | left edges of the panel frames in one line |
| `"right"` | right edges of the panel frames in one line |
| `"point"` | `align_point` at the same horizontal figure position in every panel |

For `"point"` the position of the point in a panel is its northing on `ns`,
its easting on `ew` and `map`, and its along-strike distance on `plane` /
`profile` sections (orthogonal projection; depth plays no role). Reversed
axes (`invert_x`) are taken into account. A point outside a panel's range is
aligned all the same and reported; more than one panel width outside raises
`ValueError`.

Panels keep their size, so km scales do not change. A panel's own colour bar
moves with it. The figure is made wider if necessary (also when `figsize` was
given).

```python
fviz.plot_model_slices(..., nrows=3, ncols=1, panel_align="point",
                       align_point=([45.9383, 6.0883], "latlon"),
                       latlon_to_model_fn=fem.latlon_to_model,
                       utm_zone=32, utm_origin_e=e0, utm_origin_n=n0)
```

### Plane slices (`kind="plane"`, any dip)

```python
dict(kind="plane", point=[x, y, z], strike=325., dip=70.)   # metres
```

| Key | Default | Meaning |
|---|---|---|
| `point` | `[0, 0, 0]` | A point on the plane, model-local metres; `z` = depth, positive down. |
| `strike` | `0` | Geographic azimuth of the strike line, degrees clockwise from north, **for every dip**. |
| `dip` | `90` | Degrees below the horizontal, `0` .. `180`; the plane dips towards `strike + 90` (right-hand rule), so `strike=325, dip=70` dips 70 deg towards N55E. Outside `[0, 180]` raises `ValueError`. |
| `xlim`, `ylim` | derived | Optional, metres relative to `point`: `xlim` = along-strike range (all dips), `ylim` = down-dip range (dip != 90 only). |
| `invert_x`, `title` | | As for the other kinds. |

`dip = 90` is the vertical section described under "Equal axes and vertical
exaggeration" (horizontal axis = along-strike distance in model km, vertical
axis = depth). For every other dip the panel axes are the true in-plane
distances from `point`: **horizontal = along strike, vertical = down dip**
(down-dip distance is positive downwards; the tick labels are positive), both
in km if `depth_km` else m, so a layer boundary of a horizontally layered
model is a horizontal line at `down-dip = (depth - z) / sin(dip)`. The default
extent is the plane cut with the box `xlim` x `ylim` x `zlim` (figure-level,
mesh extent where one is `None`); the figure column is sized from these
spans. The aspect is true (equal) wherever the other sections get a fixed
aspect (`equal_aspect` with `display_coords` `"model"` / `"utm"` and matching
`depth_km` / `horiz_km`, or `vert_exag` set; the value of `vert_exag` does not
apply to a dipping plane); otherwise the panel fills its cell. Corner labels
(`SE`, `NW`, ...) give the compass direction of the left / right edge; sites
within `projection_dist` of the plane are projected into it. Before
2026-11-09 dipping planes used a basis that was neither horizontal nor
aligned with the strike (strike measured from +x) and plotted metres under a
"km" label.

### Equal axes and vertical exaggeration

`equal_aspect=True` is the old switch and only acts when the display axes are
in the same unit as depth (`display_coords` `"model"`/`"utm"`); with
`display_coords="latlon"` the horizontal axis carries degree labels, so it
leaves the panels free. `vert_exag` replaces that guess by the real thing:

```python
fviz.plot_model_slices(..., display_coords="latlon", equal_aspect=True,
                       vert_exag=1.0)    # true scale, also in latlon display
fviz.plot_model_slices(..., vert_exag=2.0)   # vertical scale 2x the horizontal
```

For a section panel the aspect (length of one y data unit / length of one x
data unit) is set to `(h_sc / dz_sc) * vert_exag`, where `h_sc` and `dz_sc`
are the scales of the two axes (km/m flags; in latlon display the
horizontal axis is plotted in UTM metres under degree labels). Map panels
stay 1:1 while `equal_aspect=True`, free otherwise. The auto panel width is
computed from the same real extents (depth span times `vert_exag`), so the
boxes come out in the right proportion; give `xlim` / `ylim` / `zlim` (or the
slice's own `xlim`, `zlim`) so that extents exist. For the vertical `"plane"`
panel the along-strike extent is the spec `xlim`, else the mesh diagonal; a
dipping plane uses its true in-plane spans (see "Plane slices").
`vert_exag=None` (default) leaves all figures exactly as before (checked
pixel-identical for `display_coords` `"model"` and `"latlon"`).

### Reference model

`reference_file` overlays a second model as iso-resistivity **lines** on every
slice panel, e.g. a deterministic inversion over an ensemble member, or the
starting model over the best-fit model. The block file must be on the same
mesh as `model_file` (else `ValueError` naming both element counts); its
region structure may differ.

The lines are exact, not interpolated: every element is given a class (the
number of `reference_levels` at or below its log10 resistivity; air, ocean and
non-positive cells are ignored), and the segments drawn are the polygon edges
shared by two slice polygons of different class. They therefore follow the
mesh, work on every panel type (map, ns, ew, vertical and dipping plane) and
display coordinate system, and are invariant to scale and offset of the
display axes. Default levels are the integer decades strictly inside the
colour range; pass `reference_levels=[1.0, 2.0, 3.0]` (log10 Ω·m) for explicit
ones. A panel where no cell crosses a level gets no lines (and no legend
entry).

```python
fviz.plot_model_slices(
    ..., model_file="member_best.dat",
    reference_file    = "deterministic_iter20.dat",
    reference_levels  = [1.0, 2.0, 3.0],
    reference_style   = dict(colors="k", linewidths=0.8, linestyles="--"),
    reference_label   = "deterministic model",
)
```

For `plot_borehole_logs` the same option draws the reference as a dashed
profile per borehole (below).

### Polylines

`polylines` draws a dict of 3-D lines on the panels, on top of the model and
the reference lines (zorder 7, below the site markers). Typical uses: fault
traces, survey lines, licence boundaries, borehole traces, and the
intersection lines of other slices (next section).

```python
polylines = {
    "fault F1": dict(                       # model-local metres, z = depth
        points=[[-4000., -3000., 500.], [0., 0., 2500.], [4000., 3000., 4500.]],
        style=dict(color="white", linewidth=2.0),
        max_dist=1500.),
    "profile": dict(                        # geographic [lat, lon]
        points=([[-16.40, -70.95], [-16.30, -70.85]], "latlon"),
        kinds="map", style=dict(color="k", linestyle=":")),
    "boundary": [[0., 0.], [5000., 0.], [5000., 5000.]],   # bare points
}
fviz.plot_model_slices(..., polylines=polylines)
```

| Key | Default | Meaning |
|---|---|---|
| `points` | required | `(n, 2)` or `(n, 3)` array-like, n >= 2, rows `[x, y(, z)]`; z = depth in m, positive down, 0 where missing. Plain = model-local m. CRS tag as for the `point` of a plane: `(pts, "model")`, `(pts, "utm")` (E, N in UTM m), `(pts, "latlon")` (`[lat, lon(, z)]`) or `(pts, "lonlat")` (`[lon, lat(, z)]`), degrees; the UTM and geographic tags need `utm_origin_*` / `utm_zone` (and `latlon_to_model_fn`). A bare array or tagged tuple instead of the entry dict is shorthand for `dict(points=...)`. |
| `style` | 1.5 pt solid, colour cycled | `Line2D` keywords (`color`, `lw` / `linewidth`, `ls` / `linestyle`, `marker`, `alpha`, `zorder`, ...); short aliases are accepted. |
| `label` | the dict key | Legend text (lower right, with the other labelled artists); `None` = no entry. A `label` inside `style` wins. |
| `kinds` | all panels | Where to draw: `"map"` (= `"horizontal"`), `"ns"`, `"ew"`, `"plane"` (also resolved `"profile"` panels), `"vertical"` (= ns + ew + plane), or a list of these. |
| `max_dist` | `projection_dist` | Metres; **vertical panels only**. The part of the polyline within `max_dist` of the section plane is projected orthogonally into it and drawn (a slab, like the site markers). Cut exactly at the slab faces; a polyline that leaves and re-enters gives several pieces. `None` = `projection_dist`, and the whole polyline if that is `None` too; `0` = only where the polyline lies in the section (1 mm tolerance; pieces shorter than 1 cm, i.e. transversal crossings, are dropped). |
| `z_range` | none | `[zmin, zmax]` m depth; **maps only**. By default a polyline is drawn in plan view (all vertices) on every map; with `z_range` only on maps whose `z0` lies in the range. |
| `panels` | all | A panel index or a list of 0-based indices into `slices`; the polyline is drawn on those panels only (added 2026-11-12; `None` = all panels, as before). Used by the fault overlay below. |

Notes

- Maps show the whole polyline in plan view; the vertical position of its
  vertices is ignored there unless `z_range` is set.
- On vertical panels the horizontal coordinate is the one of the panel (ns:
  northing, ew: easting, plane: along-strike distance) and the vertical one is
  depth (dipping plane: down-dip distance), with the same scaling as the
  model, so the lines follow `display_coords`, `horiz_km`, `depth_km` and
  `vert_exag`.
- The lines are added as free artists: they never change the axis limits or
  the automatic panel sizes, so a line extending beyond the model is simply
  clipped by the axes.
- Errors: `TypeError` if `polylines` is not a dict; `ValueError` for no
  `points`, fewer than 2 or non-finite vertices, unknown CRS tag, `kinds` or
  `style`, negative `max_dist`, and `"latlon"` / `"lonlat"` without
  `latlon_to_model_fn`.
- The km scripts convert their `MOD_POLYLINES` with `fem.polylines_km_to_m`
  (see `femtic_readme.md`).

### Point markers

`map_markers` is a list of dicts; each is one marker, a Matplotlib `Line2D`
with one point:

| Key | Meaning |
|---|---|
| `latlon` | `[lat, lon]`, degrees; placed with `latlon_to_model_fn` (entries are skipped with a message if there is none) |
| `lonlat` | `[lon, lat]`, degrees; instead of `latlon` (exactly one of the two) |
| `marker`, `color`, `ms`, `zorder`, `name` | symbol (`"+"`), colour (`"black"`), size (8), drawing order (11), legend label (`None` = none); any other key (`markerfacecolor`, `markeredgecolor`, `mew`, ...) is a `Line2D` keyword |
| `depth` | m, positive down (model z; 0 if only `kinds` asks for sections). Sections draw the marker at this depth; maps ignore it |
| `depth_err` | half-length of a depth bar in m: depth - depth_err ... depth + depth_err (`2 +- 1 km` = `depth=2000.0, depth_err=1000.0`). Style: `err_color` (default the marker's edge colour, else its colour), `err_lw` (1.5), `err_cap` (cap width in points, 6; 0 = no caps) |
| `kinds` | panels that show it: `"map"`, `"ns"`, `"ew"`, `"plane"`, `"vertical"` (= ns + ew + plane), `"all"` or a list. Default `"all"` if the entry has a `depth`, else `"map"` (entries of earlier versions draw as before) |
| `max_dist` | m; a section shows the marker if the marker is at most this far from the section plane (default `projection_dist`; `None` there = on every section) |

- Maps: the marker is drawn on every map panel, whatever its depth, at its
  position in the display coordinates (model, UTM or lat/lon).
- Vertical sections (`ns`, `ew`, vertical and dipping `plane`, also the panels
  of a `kind="profile"` fault): the marker sits at (x, y, depth); the distance
  from the plane is measured to that point, so a marker 2 km deep is compared
  with a dipping plane at 2 km depth, not at the surface. In a dipping plane
  the horizontal axis is the along-strike and the vertical axis the down-dip
  distance, so the depth bar is the depth direction projected into the plane
  (a bar of +- 1 km of depth is +- 1 km * sin(dip) of down-dip distance long).
- The markers are free artists, like the polylines: they never change the
  axis limits or the panel sizes. A marker whose position is outside the
  view is clipped by the axes; one inside it is drawn whole, also on the
  frame (a cross at depth 0 on the top edge is not cut in half).
- Legend: an entry with a `name` gets a legend entry on every panel where it
  is drawn (lower right, with the other labelled items).
- Model centre: `dict(is_model_centre=True, ...)` takes the same keys
  (`latlon` / `lonlat` are not used: the position is x = y = 0) and sets the style of the
  `show_model_centre` marker. Default: yellow star, maps only. With
  `kinds="all"` (or a `depth`) it is also drawn on the sections that pass
  within `max_dist` of the model origin; `show_model_centre=False` removes it
  everywhere. On maps the rule "only for `display_coords` `"utm"` / `"latlon"`"
  is unchanged; on sections it applies in every display mode.
- Errors: `TypeError` for an entry that is not a dict; `ValueError` for no
  `latlon` / `lonlat` (and no `is_model_centre`) or both, a latitude beyond
  90 degrees, a position far outside the UTM zone (2026-11-29), an
  unknown `kinds` name, a non-finite `depth`, a negative `depth_err` or
  `max_dist`.
- Not in `plot_ensemble_slices`, which has no `map_markers`.
- The km scripts keep `depth`, `depth_err` and `max_dist` in km and convert
  the list with `fem.markers_km_to_m` (see `femtic_readme.md`).

Example: the Epagny 1996 earthquake (45.9383 N, 6.0883 E, 2 +- 1 km deep) as
a yellow star with a depth bar, and the model centre as a black cross on the
maps and the sections:

```python
map_markers = [
    dict(latlon=[45.9383, 6.0883], marker="*", color="black",
         markerfacecolor="yellow", markeredgecolor="black", ms=18, mew=1.0,
         zorder=14, depth=2000.0, depth_err=1000.0,
         name="Epagny 1996 (2 +- 1 km)"),
    dict(is_model_centre=True, marker="+", color="black", ms=16, mew=2.2,
         kinds="all", depth=0.0, name="model centre"),
],
```

### Intersection of two slices

Two slices are planes, so they meet in a straight line. The line is clipped to
the ROI box and to the finite extents the slices carry themselves; what is
left is the part lying on both panels.

```python
slices = [dict(kind="map", z0=2000.0), dict(kind="ns", x0=3500.0),
          dict(kind="plane", point=[0., 0., 0.], strike=45., dip=90.)]
box = dict(xlim=[-6000., 6000.], ylim=[-6000., 6000.], zlim=[-1000., 6000.])

p = fviz.slice_intersection_polyline(slices[0], slices[1], **box)
# -> array([[3500., -6000., 2000.], [3500., 6000., 2000.]])

entries = fviz.slice_intersection_polylines(slices, **box)
fviz.plot_model_slices(..., slices=slices, polylines=entries, **box)
```

`slice_intersection_polyline(slice_a, slice_b, *, xlim=None, ylim=None,
zlim=None, mesh_file=None, n=2)` returns an `(n, 3)` array `[x, y, z]` in
model-local metres (z = depth, positive down), evenly spaced along the line, or
`None` if the slices are parallel or the same plane, if the line misses the
clip region, or if it only touches it in a point.

- Any pair of the kinds `"map"`, `"ns"` / `"sn"`, `"ew"` / `"we"` and
  `"plane"` (any dip; a `"profile"` once resolved to its plane) works. The
  specs are the metre specs passed to `plot_model_slices` (for the km scripts
  use `fem.slices_km_to_m` / `fem.plane_spec_km_to_m` first); a CRS-tagged
  `x0` / `y0` / `point` or an unresolved `"profile"` raises `ValueError`, as
  do an unknown `kind`, `dip` outside [0, 180] and `n < 2`.
- Clip region: the ROI box `xlim` x `ylim` x `zlim` (metres, `zlim` = depth;
  a limit that is `None` is taken from the mesh bounding box if `mesh_file` is
  given, else it is unlimited), plus every finite extent of the specs: `xlim`
  / `ylim` / `zlim` keys of a spec are in the frame of that slice (map and
  ns / ew: model coordinates; vertical plane: along-strike range relative to
  `point`; dipping plane: along-strike and down-dip range). If nothing
  bounds the line in one direction (for example ns x ew, which meet in a
  vertical line, without `zlim`) a `ValueError` says so.
- The line lies in both planes to ~1e-9 m (checked on random planes); the
  clip region is closed, so a line on a face of the box is kept. The vertices
  run in the direction in which the largest component of the cross product of
  the two plane normals is positive.

`slice_intersection_polylines(slices, *, pairs=None, style=None, **kwargs)`
is the helper that makes ready entries for `plot_model_slices(polylines=...)`:
one per pair (`pairs=None` = all `i < j`; otherwise a list of 0-based index
pairs), keyed `"slice<i>_slice<j>"` (pairs without an intersection are
skipped). Each entry has `points=(pts, "model")`, a label such as
`"map z=2 km x N-S x=3.5 km"`, `max_dist=0.0` (so the line is drawn only on
the panels that contain it, e.g. the map x ns line is a line on both of those
panels and a point, which is not drawn, on the ew panel) and
`z_range=[zmin, zmax]` of the line (so a vertical intersection shows on the
maps it crosses). `style` (default `color="k"`, `linestyle="--"`,
`linewidth=1.0`) is merged with the aliases understood; other keyword
arguments go to `slice_intersection_polyline`. Edit or filter the dict before
passing it on, or merge it with your own polylines.

### Fault planes: a panel and an overlay

A fault given by two surface points and a dip is a dipping plane. Two things
can be shown, independently of each other:

1. **The trace of the fault in every slice** (what you usually want): a
   line on each map (the trace at the map depth) and on each section (the line
   in which the plane cuts it). Flag the fault with `overlay`; with
   `panel=False` it gets no panel of its own, so the figure shows only your
   slices, each with the fault line on it.
2. **A slice along the fault plane** (the model on the fault, along strike x
   down dip): the same spec without `panel=False` -- or any `kind="plane"`
   with `point`, `strike`, `dip`, which worked before.

Both at once (the default when `overlay` is set) is possible too: the fault
panel carries no line itself, all the others do.

```python
slices = fem.resolve_slice_positions(
    [dict(kind="map", z0=0.0), dict(kind="map", z0=3000.0),
     dict(kind="profile",                            # fault from two points
          p1=([45.962166, 6.030869], "latlon"),      # [lat, lon]
          p2=([45.910655, 6.115936], "latlon"),
          dip=70.0, z_top=0.0, z_bot=20000.0,        # m
          overlay=dict(color="k", linewidth=1.5), title="fault",
          panel=False),         # trace only; drop it to get the fault panel too
     dict(kind="ns", x0=0.0), dict(kind="ew", y0=0.0)],
    utm_zone, utm_north, utm_e, utm_n, utm_lat, utm_lon)
fviz.plot_model_slices(..., slices=slices)               # 4 panels, with trace
fviz.plot_ensemble_slices(..., slices=slices)            # same, every row
```

| Key of the `"profile"` spec | Default | Meaning |
|---|---|---|
| `p1`, `p2` | required | End points of the surface trace, as before: `[x, y]` model-local m, `([E, N], "utm")`, `([lat, lon], "latlon")` or `([lon, lat], "lonlat")`. |
| `dip` | `90` | `0 < dip < 180`. `strike` is the azimuth p1 -> p2 and the plane dips **to the right of p1 -> p2** (towards `strike + 90`, right-hand rule); `dip = 180 - d` dips `d` degrees to the left, the same plane as swapping p1 and p2. `90` = vertical fence section, as before. |
| `z_top` | `0` | Depth (m, positive down) at which the plane contains the trace p1-p2, and top of the panel. For a trace at elevation `h` use `z_top = -h`: an error `dz` here shifts the plane horizontally by `dz / tan(dip)`. |
| `z_bot` | `20000` | Bottom of the panel (m); sets the default down-dip range `ylim = [0, (z_bot - z_top) / sin(dip)]`. |
| `xlim`, `ylim` | derived | As for every plane: along-strike and down-dip range in m relative to `point` (the midpoint of p1-p2 at depth `z_top`). Without `xlim` the fault runs through the whole ROI box; `xlim=[-L/2, L/2]` limits it to the segment p1-p2 (`L` = its length). |
| `overlay` | none | `True` or `Line2D` keywords (optionally `label`): also draw this plane on every other panel. |
| `limit_km` | `0.0` (fault) | Limit to the defining points, see [below](#limit-to-the-defining-points): the stretch of the fault between p1 and p2 is drawn as given, the rest fades out. `limit_km` widens that stretch at both ends (`> 0`, km) or narrows it (`< 0`); `None` = no distinction. A *fault* is a profile with `dip != 90` or with `overlay`; a plain vertical fence section keeps its old look unless it carries `limit_km`. |
| `alpha_outside` | `0.25` | Opacity (`0 ... 1`) of the fault **far outside** the stretch: of its overlay lines on the other panels (relative to their own `alpha`), and of the model on the fault panel (faded towards white). `0` = fully transparent there (a fade to nothing, like `alpha_mode="fade"`), `1` = no difference. |
| `fade_km` | `2.0` | Width (km) of the **linear fade** from full opacity at the ends of the stretch to `alpha_outside`. `0` or `None` = abrupt step at the ends. |
| `panel` | `True` | `False` = the spec is **not** a panel; it only supplies its `overlay` lines (the fault trace in all the slices, no fault panel). Without `overlay` such a spec is simply dropped. At least one spec must stay a panel (else `ValueError`). |

`overlay` can be put on **any** slice spec. `plot_model_slices` then draws the
line in which that slice meets each other panel, on that panel only: on a map
the trace of the plane at the map depth (displaced from the surface trace by
`z / tan(dip)` towards the dip side), on an ns / ew / plane section the
dipping line in which the plane cuts the section. The lines are clipped to
the ROI box (`xlim` x `ylim` x `zlim` of the figure, mesh extent where `None`)
and to the extent of the flagged slice itself (its `xlim` / `ylim`; with the
default `ylim = [0, ...]` a fault is not drawn above its trace). Default
style: solid black, 1.5 pt, legend label = the slice title. Only figures with
an `overlay` slice are affected; without the key every figure is as before
(checked byte for byte).

The work is done by the public helper
`slice_overlay_polylines(slices, *, xlim=None, ylim=None, zlim=None,
mesh_file=None, n=2)`, which returns `polylines` entries (`panels=[j]`,
`max_dist=0`; keys `"overlay<i>_slice<j>"`); `plot_model_slices` merges them
by itself, but you can call it, edit the dict and pass it as `polylines`.
Panel numbers (`j`, `panels=[j]`) count the **displayed** slices, so a
`panel=False` spec does not shift them.

`plot_ensemble_slices` handles `overlay` and `panel=False` in the same way:
the line is drawn in every row of the column it belongs to (all members, the
mean / std / median rows, the joint and the per-member figures), on top of the
model and without changing the axis limits. It takes no general `polylines`
and draws no legend, so `label` has no effect there. The lines are clipped to
the ROI box (`xlim` x `ylim` x `zlim` of the call, mesh extent where `None`).
In the ensemble figure the vertical axis of a dipping-plane column is the
down-dip distance (inverted axis) and the horizontal axes are in metres, as
for all its panels.

#### Limit to the defining points

The two points p1, p2 are the only places where the fault is known; the plane
through them runs on along strike as an extrapolation. With the spec keys
`limit_km`, `alpha_outside` and `fade_km` (new 2026-11-15) the figure says so:

- The **stretch** is the part of the plane between p1 and p2 *along strike*,
  at every depth (a map at depth `z` shows it displaced by `z / tan(dip)`
  towards the dip side, like the whole line). `limit_km = 0` (default for a
  fault) is exactly p1 ... p2; `limit_km = 2.0` extends it by 2 km beyond each
  point, `limit_km = -1.0` shortens it by 1 km at each end (a negative value
  larger than half the length leaves no stretch: everything is outside, at
  `alpha_outside`).
- **Fade.** Opacity is 1 inside the stretch, then falls linearly with the
  along-strike distance `d` from its end:
  `1 - (1 - alpha_outside) * min(d / fade_km, 1)`, and stays at
  `alpha_outside` beyond `fade_km` -- the same ramp as
  `alpha_mode="fade"` for cells. `alpha_outside = 0` fades to fully
  transparent (the fault simply ends, softly); `fade_km = 0` is a step at the
  ends. The ramp is a staircase of 16 steps per side (steps of at most
  `(1 - alpha_outside) / 16` in opacity, invisible); the lines and the veil use
  the same one.
- **Overlay lines** (the fault on the maps and sections): one entry
  `overlay<i>_slice<j>` per panel, cut where the opacity changes (the along-strike
  distance is linear along a line, so the cuts are exact) and with an entry key
  `alpha_fn` -- a function of position that gives the opacity factor of every
  segment. The factor multiplies the `alpha` of the style you gave, so
  `alpha_outside` is **relative** to it (`alpha=0.9`, `alpha_outside=0.25`:
  0.225 far out). Dotted and dashed lines keep their pattern continuous across
  the steps (no gaps or jumps), and there is no seam where the opacity
  changes: the line is drawn as stacked layers, one per opacity (butt caps, so
  a solid line is half a line width shorter at each end than before). One
  entry per panel carries the legend label, which shows the line as given. A
  panel where nothing is visible (`alpha_outside = 0`, line outside the
  fade) gets no entry.
- **Fault panel** (`panel=True`, the model on the plane): white rectangles
  over the part outside the stretch -- one per step, stacked, each reaching
  to the border, so that the total follows the ramp without seams -- above
  the model and below the lines; the axis limits do not change.
  `plot_ensemble_slices` does the same (the line has no legend there).
- `limit_km=None` draws everything as before; the figures are then byte-
  identical to those of the previous version (checked, also for a profile
  without `dip` and without `overlay`, which is untouched by default).
- The verbose output of `plot_model_slices` names the stretch (along-strike
  range from the midpoint of p1-p2, km), the opacity far outside and the
  fade width. `limit_km` and `fade_km` are in **km** whatever unit the other
  keys of the entry use (they are metres in a `femtic_viz` call; degrees /
  km in the scripts, since 2026-11-26); `alpha_outside` is a plain number.
- A `limit_km` that is not a number (or `None`), a `fade_km` that is negative
  or not a number (or `None`), or an `alpha_outside` outside `[0, 1]` raises
  `ValueError` when the lines / the panel are prepared.
- The entries of `polylines` take the key `alpha_fn` also from your own
  code: `(m, 3)` model-local metres -> `(m,)` factors in `[0, 1]`, evaluated at
  the midpoint of every segment (so put vertices where the factor changes).

```python
dict(kind="profile", p1=([45.962166, 6.030869], "latlon"),
     p2=([45.910655, 6.115936], "latlon"), dip=110.0,
     overlay=dict(color="magenta", linewidth=4, alpha=0.9), title="Vuache fault",
     limit_km=2.0,          # known stretch = p1 ... p2 plus 2 km at each end
     alpha_outside=0.2,     # far outside: 20 % of the opacity ...
     fade_km=3.0,           # ... reached linearly over 3 km beyond the stretch
     panel=False)
```

Not every slice meets the fault: a map above its top, or a section parallel to
it, shows no line; the fault trace is not drawn on a vertical section that
lies along the trace itself except where the plane touches it (the line lies
on the section's top edge).

Checked on a synthetic mesh with a conductive zone along a 70 deg plane: the
lines run through the middle of the zone on the maps and on the ns / ew
sections, in `plot_model_slices` and in `plot_ensemble_slices`, and the
geometry agrees with a plane through three points, also for a dipping-plane
panel with an off-origin `point` (`test_femtic_fault_plane.py`). Not tried on a
real model.

### Embedded borehole columns

When `borehole_sites` is provided, borehole panels are appended as extra
columns inside the **same figure** using a `GridSpec` layout with narrower
column widths (0.7× the slice panel height).  The borehole depth y-axis is
linked to the leftmost curtain/plane panel for synchronised zoom/pan.

```python
fviz.plot_model_slices(
    ...,   # normal slice args
    borehole_sites = [
        dict(name="BH-01", x=0., y=0.,
             lat=-16.363, lon=-70.868,
             z_top="surface", z_bot=20000., dz=200.,
             color="steelblue"),
    ],
    borehole_clim   = [1., 1e4],   # Ω·m
    borehole_shared = True,
)
```

---

## 1-D borehole log (`plot_borehole_logs`)

Samples the resistivity model along vertical boreholes using point-in-element
search (`fem.extract_borehole_log`, exact barycentric test) and plots
ρ vs depth on a **logarithmic x-axis** (Ohm·m).  No script of the
`femtic_mod_plot_*.py` family calls it since 2026-11-26.

```python
fviz.plot_borehole_logs(
    model_file = "resistivity_block_iter10.dat",
    mesh_file  = "mesh.dat",
    borehole_sites = [
        # model-local metres — explicit lat/lon for legend
        dict(name="BH-centre", x=0.0, y=0.0,
             lat=-16.363, lon=-70.868,
             z_top="surface", z_bot=20000., dz=200.,
             color="steelblue", ls="-"),
        # geographic coordinates — lat/lon auto-shown in legend
        dict(name="BH-south",
             x=(-70.90, "latlon"), y=(-16.40, "latlon"),
             z_top="surface", z_bot=15000., dz=100.,
             color="firebrick", ls="--"),
        # UTM coordinates — lat/lon back-converted for legend
        dict(name="BH-north",
             x=(229047., "utm"), y=(8190000., "utm"),
             z_top=0., z_bot=15000., dz=100.,
             color="seagreen", ls="-."),
    ],
    utm_zone      = 19,
    utm_northern  = False,
    utm_origin_e  = 300472.5,
    utm_origin_n  = 8189946.1,
    ocean_value   = 0.25,
    clim          = [1., 1e4],   # Ohm·m (log scale)
    shared        = True,
    plot_file     = "boreholes.pdf",
    dpi           = 300,
)
```

CRS conversion is handled natively; pass `resolve_xy_fn` only for non-standard
position formats the built-in logic cannot handle.

### Spec dict keys

| Key | Type | Required | Description |
|---|---|---|---|
| `"name"` | str | yes | Label in legend / panel title |
| `"x"` | float or `(v, "crs")` | yes | Borehole easting: plain float = model-local m; `(lon, "latlon")` or `(lon, "lonlat")` = longitude [°]; `(E_m, "utm")` = UTM easting [m] |
| `"y"` | float or `(v, "crs")` | yes | Borehole northing: plain float = model-local m; `(lat, "latlon")` or `(lat, "lonlat")` = latitude [°]; `(N_m, "utm")` = UTM northing [m] |
| `"z_top"` | float or `"surface"` | no (def. 0) | Start depth [m, z-down]. `"surface"` → auto from mesh nodes (requires scipy) |
| `"z_bot"` | float | no (def. 20000) | End depth [m, z-down] |
| `"dz"` | float | no (def. 200) | Sampling interval [m] |
| `"lat"` | float | no | Override legend latitude [°] (auto-inferred for `"latlon"` / `"utm"` CRS) |
| `"lon"` | float | no | Override legend longitude [°] (auto-inferred for `"latlon"` / `"utm"` CRS) |
| `"color"`, `"ls"`, `"lw"`, `"marker"`, `"alpha"`, … | any | no | Matplotlib `Line2D` kwargs — override `borehole_style` for this trace |

**CRS tag rules:**
- `"x"` and `"y"` must carry the **same** CRS tag.
- `(lon, "latlon")` + `(lat, "latlon")` → jointly converted via `fem.latlon_to_model`; legend shows lat/lon automatically.
- `(E_m, "utm")` + `(N_m, "utm")` → jointly converted via `fem.utm_to_model`; legend shows back-converted lat/lon (requires `utm_zone` / `utm_origin_*`).
- Plain floats → model-local metres; legend shows x/y in metres unless `"lat"`/`"lon"` keys are also given.
- Explicit `"lat"`/`"lon"` spec keys always override auto-inferred legend values.

### Function parameters

| Parameter | Default | Description |
|---|---|---|
| `model_file`, `mesh_file` | — | Resistivity block and `mesh.dat` |
| `borehole_sites` | — | List of spec dicts (see above) |
| `resolve_xy_fn` | `None` | Optional `(spec) → (x_m, y_m)` override; bypasses built-in CRS logic |
| `utm_zone` | `1` | UTM zone number |
| `utm_northern` | `True` | UTM hemisphere flag |
| `utm_origin_e` | `0.0` | Mesh-centre UTM easting [m] |
| `utm_origin_n` | `0.0` | Mesh-centre UTM northing [m] |
| `ocean_value` | `0.25` | Ω·m sentinel for ocean cells |
| `clim` | `None` | x-axis limits `[rho_min, rho_max]` in Ω·m; `None` = auto |
| `borehole_style` | `None` | Baseline Matplotlib line kwargs; per-spec keys override |
| `shared` | `True` | `True` = all traces on one axes; `False` = one panel each |
| `markers` | `None` | Free annotations on the depth axis (dicts with `depth`, optional `rho`, `text`, `borehole`, ...) |
| `legend_fontsize` | `9` | Legend (shared mode) / panel-title (per-panel mode) size |
| `tick_fontsize`, `label_fontsize` | `None` | Tick / label sizes; `None` = `legend_fontsize - 2` (at least 6) / `legend_fontsize` |
| `figure_title` | `None` | Suptitle; `None` / `True` = basename of `model_file`; `False` / `""` = no title; any other string is used as given |
| `reference_file` | `None` | Reference block file (same mesh). Sampled at every borehole exactly like the model (same depths, same air / ocean handling) and drawn as a **dashed line in the colour of that borehole's own trace** (1.4 x line width, on top). `None` = none |
| `reference_style` | `None` | `Line2D` overrides of the reference traces; a `color` given here replaces the pairing with the borehole colour |
| `reference_label` | `"reference model"` | Legend text; `None` = no entry. Shared mode: one extra legend entry for the dashed style; per-panel mode: each panel gets a small legend "model" / reference |
| `npz_file` | `None` | NPZ export path; `None` = auto (same stem as `plot_file`, `.npz`); `False` = skip |
| `plot_file` | `None` | Save path for figure; `None` = `plt.show()` |
| `panel_titles` | `True` | `False` = no panel titles (the per-panel borehole names of `shared=False`) |
| `figure_title_fontsize` | `None` | Font size of the figure title; `None` = `legend_fontsize + 1`, as before |
| `dpi` | `200` | Saved-figure DPI |

### NPZ export

The NPZ file contains:

| Array key | Shape | Contents |
|---|---|---|
| `header` | scalar str | JSON metadata block |
| `depth_<name>` | `(n_levels,)` | Depth samples [m, z positive-down] |
| `rho_<name>` | `(n_levels,)` | Resistivity [Ω·m]; `NaN` where outside mesh or air |
| `reference_rho_<name>` | `(n_levels,)` | Reference-model resistivity at the same levels; only with `reference_file` (header gets `reference_file` and per-borehole `reference_rho_key`) |

`<name>` is the borehole `"name"` key with spaces replaced by underscores.

**Reading the NPZ:**

```python
import numpy as np, json

d   = np.load("borehole_logs.npz", allow_pickle=False)
hdr = json.loads(str(d["header"]))
for bh in hdr["boreholes"]:
    depth = d[bh["depth_key"]]   # m, z-down
    rho   = d[bh["rho_key"]]     # Ohm*m
    print(bh["name"], depth.shape)
```

---

## 3-D model plot (`plot_model_3d`)

High-level function for interactive or static 3-D rendering directly from
`mesh.dat` + `resistivity_block_iterX.dat`.  Requires PyVista.  Called from
`femtic_mod_plot_3d.py`.

```python
fviz.plot_model_3d(
    mesh_file   = "mesh.dat",
    block_file  = "resistivity_block_iter10.dat",

    scalar      = "log10_resistivity",
    clim        = [0., 4.],
    cmap        = "turbo_r",

    slice_x     = [0.],
    slice_y     = [0.],
    slice_z     = [5000., 15000.],

    slice_planes = [
        dict(origin=[0., 0., 8000.], normal=[1., 1., 0.]),
    ],

    isovalues   = [1., 2., 3.],
    iso_opacity = 0.35,

    plot_file   = "model_3d.html",
)
```

### Parameters summary

| Parameter | Default | Description |
|---|---|---|
| `scalar` | `"log10_resistivity"` | Cell-data scalar to display |
| `clim` | `None` | Colour limits; `None` = PyVista auto |
| `cmap` | `"turbo_r"` | Colormap for slices and iso-surfaces |
| `slice_x` | `None` | x-positions of YZ cutting planes (m) |
| `slice_y` | `None` | y-positions of XZ cutting planes (m) |
| `slice_z` | `None` | z-positions of XY cutting planes (m) |
| `slice_planes` | `None` | List of `dict(origin, normal)` for oblique planes |
| `isovalues` | `None` | Iso-surface levels in scalar units |
| `iso_opacity` | `0.4` | Iso-surface opacity (0–1) |
| `iso_cmap` | same as `cmap` | Colormap for iso-surfaces |
| `show_edges` | `False` | Overlay mesh edges on slices (slow for large grids) |
| `background` | `"white"` | Scene background colour |
| `window_size` | `[1600, 900]` | Window / screenshot resolution in pixels |
| `ocean_value` | `0.3` | Ω·m sentinel for ocean cells |
| `plot_file` | `None` | `.vtu`/`.vtk` → VTK grid (no render); `.html` → interactive WebGL; `.png`/`.jpg` → screenshot; `None` → live window |
| `vtu_file` | `None` | Separate VTK grid export written before rendering; cell-centred |
| `screenshot_scale` | `2` | Anti-aliasing scale for screenshot output |

---

## Ensemble slice plot (`plot_ensemble_slices`)

Joint figure of all ensemble members using exact tet-plane intersection.
One row per member, columns = slices.  Optional statistical summary rows
appended at the bottom.

```python
fviz.plot_ensemble_slices(
    member_files = [
        "ensemble/rto_0/resistivity_block_iter10.dat",
        "ensemble/rto_1/resistivity_block_iter10.dat",
    ],
    mesh_file  = "mesh.dat",
    slices     = [
        dict(kind="map", z0=5000.),
        dict(kind="map", z0=15000.),
        dict(kind="ns",  x0=0.),
        dict(kind="ew",  y0=0.),
    ],
    labels     = ["RTO-0", "RTO-1"],
    stat_rows  = ["mean", "std"],
    cmap       = "turbo_r",
    clim       = [0., 4.],
    xlim       = [-20000., 20000.],
    ylim       = [-20000., 20000.],
    zlim       = [-6000., 15000.],
    ocean_value     = 0.25,
    per_member_file = True,
    plot_file  = "ensemble_slices.pdf",
    dpi        = 300,
)
```

### Parameters summary

| Parameter | Default | Description |
|---|---|---|
| `member_files` | — | List of resistivity block paths, one per member |
| `mesh_file` | — | Shared `mesh.dat` |
| `slices` | — | Slice-spec list in model-local metres; per-panel `invert_x=True` flips horizontal axis. A spec may carry `overlay` (line on the other columns, e.g. a fault trace) and `panel=False` (no column of its own), see [Fault planes](#fault-planes-a-panel-and-an-overlay) |
| `labels` | `None` | Row label per member; `None` → "Member 0", … |
| `stat_rows` | `("mean", "std")` | Stat rows appended after member rows |
| `cmap` | `"turbo_r"` | Colormap for member / mean / median rows |
| `clim` | `None` | `[vmin, vmax]` log₁₀(Ω·m); `None` = auto from ensemble |
| `xlim`, `ylim`, `zlim` | `None` | Global axis limits in model-local metres. `zlim` is positive-down depth (e.g. `[0, 20000]`; negative values represent elevation above the datum, as in the example above) — internally negated to match the curtain panels' `-depth` plot coordinate. |
| `ocean_color` | `"lightgrey"` | Flat colour for ocean cells |
| `ocean_value` | `0.25` | Ω·m sentinel for ocean cells |
| `air_bgcolor` | `None` | Axes facecolor for air / background |
| `plot_file` | `None` | Joint figure path; `None` → interactive window |
| `per_member_file` | `False` | Save `_memberN` figures alongside the joint figure |
| `dpi` | `200` | Saved-figure DPI |
| `tick_fontsize` | `6` | Font size for axis tick labels and colourbar ticks |
| `label_fontsize` | `7` | Font size for axis labels, row labels, panel titles, colourbar label, suptitle |
| `tick_decimals` | `None` | Decimal digits on depth / easting-northing (metres) tick labels, sharing one value. `None` = prior formatting unchanged (`:g` for depth, Matplotlib auto for easting/northing) |
| `figure_title` | `None` | Overall title of the joint and the per-member figures. `None` / `"auto"` = `Ensemble  (N members)` / `Ensemble member i  --  <file>` as before; `False` / `""` = none; text with `{n_members}`, `{index}`, `{file}`, `{label}` (the last three for member figures); dict `{"joint": spec, 0: spec, "default": spec}` per figure. See *Titles and colour bar position* below |
| `figure_title_fontsize` | `None` | `None` = `label_fontsize + 4` (joint) / `+ 3` (member figures), as before |
| `panel_titles` | `True` | `False` = no panel titles (also none from the slice specs) |
| `cbar_location` | `None` | `None` / `"panel"` = one colour bar per panel as before; `"right"`, `"left"`, `"top"`, `"bottom"` = joint bars at that side of the panel grid (one for log10(rho), one for the std row) |
| `cbar_shrink` | `0.7` | Joint bars: length as a fraction of the side they run along |
| `cbar_thickness` | `None` | Joint bars: thickness [inch]; `None` = `1.5 * label_fontsize / 72` (at least 0.15) |
| `show` | `False` | If `True`, also call `plt.show()` after saving (applies to both the joint figure and any per-member figures from `per_member_file=True`) — displays inline in addition to writing to disk. Useful in interactive environments (Spyder, Jupyter). |

The `"std"` row is rendered on a separate `cividis` colormap anchored at zero.
NaN (air, missing) cells are excluded from all statistics.

---

## Convergence bar chart (`plot_convergence_bar`)

Bar chart of per-member nRMS (e.g. from `femtic.cnv`), one bar per member,
coloured by status. Accepts members with no usable nRMS (`None`/NaN —
missing `femtic.cnv`, missing model file) alongside numeric ones, so the
caller doesn't need to pre-filter a scan loop before plotting; used by
`femtic_ens_post.py`'s convergence diagnostic (`MOD_CONV`).

```python
fviz.plot_convergence_bar(
    labels    = ["rto_000", "rto_001", "rto_002", "rto_003"],
    nrms      = [1.10, 1.82, None, 0.95],
    status    = ["accepted", "rejected_nrms", "missing_cnv", "accepted"],
    threshold = 1.5,
    threshold_label = "NRMS_MAX",
    sort_by   = "nrms",
    horizontal = True,
    plot_file = "convergence.pdf",
    dpi       = 200,
)
```

### Parameters summary

| Parameter | Default | Description |
|---|---|---|
| `labels` | — | One label per member (e.g. ensemble sub-directory name) |
| `nrms` | — | One nRMS value per member; `None`/NaN for members with no usable value |
| `status` | `None` | Explicit per-member status string; `None` → inferred from `nrms`/`threshold` (`"missing"` / `"rejected_nrms"` / `"accepted"`) |
| `threshold` | `None` | Draws a dashed reference line (e.g. `NRMS_MAX`) and feeds status inference when `status` is omitted |
| `threshold_label` | `None` | Text next to the threshold line; defaults to `f"threshold = {threshold:g}"` |
| `sort_by` | `"nrms"` | `"nrms"` (ascending, missing sort last) or `"index"` (original scan order) |
| `horizontal` | `True` | `True` → horizontal bars (reads better for many members / long labels); `False` → vertical |
| `log_x` | `False` | Log-scale the value axis |
| `status_style` | `None` | Override/extend the default `status → dict(color, hatch, legend)` map (defaults: `accepted`=steelblue, `rejected_nrms`=crimson/hatched, `missing_cnv`/`missing_model`/`missing`=grey/hatched) |
| `value_labels` | `True` | Annotate each bar with its nRMS value (or `"n/a"`) |
| `stub_frac` | `0.02` | Placeholder bar length (fraction of value-axis range) for missing members, so they still read as a bar |
| `tick_fontsize` / `label_fontsize` | `7` / `8` | Axis tick / axis-label & title font sizes |
| `figsize` | `None` | `(w, h)` inches; default scales with member count for horizontal layout |
| `dpi` | `200` | Saved-figure DPI |
| `title` | `None` | Auto-generated summary (e.g. `"Convergence: 42 accepted / 5 rejected (nRMS > 1.50) / 2 missing"`) if omitted |
| `plot_file` | `None` | Output path; `None` → interactive window only (if `show=True`) |
| `show` | `False` | Also call `plt.show()` |
| `out` | `True` | Print a one-line confirmation when `plot_file` is saved |

---

## Convergence histogram (`plot_convergence_histogram`)

Binned companion to `plot_convergence_bar` for large ensembles, where one
bar per member becomes a wall of rows. Bins **accepted** members' nRMS
into equal-width intervals (the bin range is taken from accepted members
only, so a wildly over-threshold rejected run can't stretch the axis and
compress the accepted bulk into a sliver). Rejected members are lumped
into one aggregate `"rejected"` bar; members with no usable nRMS
(`None`/NaN) are lumped into one aggregate `"missing"` bar (split by
sub-status if more than one is present). Both aggregate bars are
appended after the last numeric bin, separated by a gap. Shares its
default status → color/hatch/legend map with `plot_convergence_bar` via
the internal `_conv_status_style_map()` helper.

```python
fviz.plot_convergence_histogram(
    nrms      = [1.10, 1.82, None, 0.95, 1.32, 2.05, ...],
    status    = ["accepted", "rejected_nrms", "missing_cnv", ...],
    threshold = 1.5,
    threshold_label = "NRMS_MAX",
    bins      = "auto",
    plot_file = "convergence_hist.pdf",
    dpi       = 200,
)
```

### Parameters summary

| Parameter | Default | Description |
|---|---|---|
| `nrms` | — | One nRMS value per member; `None`/NaN for members with no usable value |
| `status` | `None` | Explicit per-member status string; `None` → inferred from `nrms`/`threshold`, same convention as `plot_convergence_bar` |
| `threshold` | `None` | Draws a dashed reference line (e.g. `NRMS_MAX`) and feeds status inference when `status` is omitted |
| `threshold_label` | `None` | Text next to the threshold line; defaults to `f"threshold = {threshold:g}"` |
| `bins` | `"auto"` | `"auto"` → `n_bins_auto` equal-width bins spanning the nRMS range of `binned_statuses` members only; int → that many bins |
| `n_bins_auto` | `15` | Bin count used when `bins="auto"` |
| `status_style` | `None` | Override/extend the default status → `dict(color, hatch, legend)` map |
| `binned_statuses` | `("accepted",)` | Which status(es) get real nRMS-axis bins; the bin range comes from these members only. Everything else gets one aggregate bar (see below) |
| `show_rejected_bar` | `True` | Append one bar tallying **all** `"rejected_nrms"` members together, regardless of how far over threshold each one is |
| `show_missing_bar` | `True` | Append one bar tallying members with no usable nRMS (split by `missing_cnv`/`missing_model` if both present) |
| `log_y` | `False` | Log-scale the count axis |
| `value_labels` | `True` | Print the total count on top of each bar |
| `tick_fontsize` / `label_fontsize` | `7` / `8` | Axis tick / axis-label & title font sizes |
| `figsize` | `None` | `(w, h)` inches; default `(8, 4.5)` |
| `dpi` | `200` | Saved-figure DPI |
| `title` | `None` | Auto-generated summary (same convention as `plot_convergence_bar`) if omitted |
| `plot_file` | `None` | Output path; `None` → interactive window only (if `show=True`) |
| `show` | `False` | Also call `plt.show()` |
| `out` | `True` | Print a one-line confirmation when `plot_file` is saved |

Raises `ValueError` if no member has a status in `binned_statuses` (nothing to bin).

---

## Ensemble nRMS histogram (`plot_nrms_histogram`)

Added 2026-11-08 (from `femtic_ens_post.py`, now used by
the method `"nrms"` of `femtic_data_misfit.py`). Stacked histogram of the per-member best nRMS
of **all scanned members**: accepted (including `"accepted_fallback"` and
`"accepted_not_drawn"`) and rejected, the acceptance threshold as a dashed
line and the median of the accepted members. Unlike
`plot_convergence_histogram` it takes the rows of the nRMS table directly.

```python
rows = [("rto_0", 12, 1.08, "accepted"), ("rto_1", 9, 1.93, "rejected_nrms_max"), ...]
fviz.plot_nrms_histogram(rows, plot_base="annecy_nrms_hist",
                         nrms_max=1.5, bins="auto", formats=["pdf"])
```

| Parameter | Default | Description |
|---|---|---|
| `rows` | -- | List of `(member, iteration, nrms, status)`, as in `NRMS_CSV` / `<P>_nrms_table` of `femtic_ens_post.py`. A status starting with `"accepted"` counts as accepted, anything else as rejected. |
| `plot_base` | -- | Output path without extension; one file per `formats` entry. |
| `nrms_max` | `None` | Acceptance threshold (dashed line). |
| `bins` | `"auto"` | Int, or any rule `numpy.histogram_bin_edges` accepts. |
| `title` | `None` | Figure title; `None` = none. |
| `tick_fontsize` / `label_fontsize` | `7` / `8` | Axis tick / label sizes (the legend uses `tick_fontsize - 3`). |
| `title_fontsize` | `None` | `None` = Matplotlib's default title size. |
| `dpi`, `formats`, `show`, `out` | `300`, `("pdf",)`, `False`, `True` | Raster resolution, file extensions, interactive display, verbosity. |

---

## Ensemble borehole figures (`plot_boreholes` and helpers)

Added 2026-11-08 (from `femtic_ens_post.py`, now used by
`femtic_ens_plot_bh.py`). The sampling is `femtic.sample_boreholes()`
(`femtic_readme.md`, Section 6c); these functions draw the profiles it returns.
Not to be confused with `plot_borehole_logs` (single model, above).

| Function / class | Purpose |
|---|---|
| `BoreholeFigureOptions` | Layout and style of the figures: `line_style`, `alpha`, `xlim`, `ncols`, `panel_size`, `share_depth`, `legend_loc`, `heat_cbar`, `heat_cbar_location` / `heat_cbar_shrink` / `heat_cbar_thickness` (side, length and thickness [inch] of the heat-map colour bar), `iso_levels` / `iso_cmap` / `iso_smooth` / `iso_labels` / `iso_label_fmt` (isolines of the density, draw key `"isolines"`, 2026-12-02), `heat_floor`, `heat_cbar_log10`, `x_log10`, `depth_scale` (`"linear"` | `"log"`) (the log(pdf) plot, 2026-12-02b), `heat_white_bg` (empty bins and bins below the colour scale left blank = white background, on any colour scale, 2026-12-02c), `panel_titles`, `depth_km`, font sizes, `dpi`, `formats`, `show`, `ref_label`, `suptitle` (`None` / `False` = no figure title, and no source tag), `tag_sources`, `source_labels`, `out`, and (2026-11-26) `shared`, `markers`, `key_labels`, `ref_follows_color`, `catalog` (below). The fields are the `MOD_BH_*` / `MOD_*` settings of `femtic_ens_plot_bh.py` and `femtic_mod_plot_bh.py`. |
| `plan_borehole_figures(profiles, cs, io, *, per_fig=None, layout="combined", share_scale=False, scale_file=None, default_source="converged", ensemble=None, ...)` | Splits the profiles into figures of `per_fig` panels and fixes one colour scale per figure (shared by the converged and perturbed heat maps of that figure; one scale for all figures with `share_scale` or a scale file that is read). Writes the scale file when asked. Returns the plan. |
| `draw_borehole_figures(plan, cs, plot_base, opts, perturbed_suffix="_perturbed")` | Draws the planned figures. With converged and perturbed models either side by side in one figure (`layout="combined"`) or one figure per source (`"separate"`, the perturbed one at `plot_base + perturbed_suffix`). |
| `plot_boreholes(groups, plot_base, cs, norm, extend, opts)` | One figure: a resistivity-depth panel per borehole (lines, member lines, heat map, reference). `groups` is `[(source, profiles)]`. |
| `annotate_borehole_markers(panels, markers, *, depth_km=True)` | Arrows and text on the panels (`MOD_BH_MARKERS`); `panels` is `[(axes, borehole name)]`. |
| `borehole_view(p, src)` | A profile dict as seen for model source `src`. |
| `borehole_line_style(key, spec, base_style, ...)` | Line2D keywords of one draw key. |
| `heat_display`, `heat_style`, `heat_log_ticks`, `heat_norm`, `depth_edges` | Heat-map helpers: displayed values (`"fraction"` / `"row_max"`), colormap and `pcolormesh` keywords, colour-bar ticks, colour scale of a figure, depth cell edges. |
| `DENSITY_KEYS`, `has_density`, `isoline_levels`, `smooth_density`, `isoline_style`, `draw_isolines` | Isolines of the ensemble density (draw key `"isolines"`, 2026-12-02): the density keys, whether a profile view draws a density, the levels (None = 5 equally spaced on the colour scale, an int, or a list), Gaussian smoothing of the histogram, the `Axes.contour` keywords (MOD_BH_STYLE `"isolines"`), and the drawing of one panel. The same histogram, units and colour scale as the heat map; `plot_boreholes` draws them in the order of `what`, and the colour bar belongs to them when the figure has no heat map. |
| `rel_depth_view(pr)`, `depth_edges(depth, log=False)`; `heat_display(frac, cs, edges=None, n=None)` | Logarithmic depth axis (2026-12-02b): the profile view with depth below the top (levels at or above the top dropped), geometric cell edges. `heat_display` has the colour-scale norm `"pdf"` (fraction per unit log10 rho; needs `edges`) and, since 2026-12-02d, `"count"` (members per bin = fraction x `n`, rounded; `n` = the profile key `n_ens`; `ValueError` without it). |

**Single models (2026-11-26, `femtic_mod_plot_bh.py`).** The same functions
draw the profiles of one model (`femtic.sample_model_boreholes()`;
`plan_borehole_figures(profiles, None, None, per_fig=...)`, `cs=None` in
`draw_borehole_figures`). Further `BoreholeFigureOptions` fields; their
defaults leave the ensemble figures unchanged:

| Field | Default | Effect |
|---|---|---|
| `shared` | `False` | All boreholes of a figure on one axes (one per source), told apart by the legend; reference lines share one grey legend entry; depth and resistivity ranges are the union. No heat maps. |
| `markers` | `None` | List of annotations: `depth` (km, required), `rho` (arrow tip [Ohm.m]; default left edge), `rho_text` (default `3 * rho`), `depth_text` (km; default 0.3 km above), `text`, `borehole` (name or list; default all), `arrowprops`, any other `Axes.annotate` keyword. |
| `key_labels` | `{}` | Legend names of the draw keys, e.g. `{"best": "model"}`. |
| `ref_follows_color` | `False` | A reference line without a colour takes the colour of the borehole's first line. |
| `catalog` | `None` | Open `PdfPages`; every figure is added to it. |

---

## Batches of single-model figures

Added 2026-11-08 for `femtic_mod_plot_slice.py` and `femtic_mod_plot_bh.py`,
which draw one figure per model (models from `femtic.resolve_model_files()`)
and can collect them in a multi-page PDF (since 2026-11-26 the borehole script
draws with `plot_boreholes`, see above). matplotlib's pdf backend can raise an
`IndexError` for an "Indexed" colour space (data-dependent, matplotlib issue
#25806); one such figure should not end a run of hundreds.

| Function | Purpose |
|---|---|
| `plot_model_slices_robust(plot_file, *, out=True, **kwargs)` | `plot_model_slices(plot_file=..., **kwargs)`. A pdf that hits the error is retried with `pdf.compression` off, then rendered as png and converted with Pillow. Returns the (closed) figure. |
| `append_catalog_page(pdf, fig, name="")` | `pdf.savefig(fig)` on an open `PdfPages` with the same protection; returns `True` if the page was written, else skips it with a message. |

`plot_borehole_logs` returns its figure (left open when `plot_file` is given);
close it with `plt.close(fig)` in a loop.

## Single-panel figures (optional)

Added 2026-11-26. Used by the `femtic_mod_*` scripts when their
single-panel switch is on; the grid figures remain the default.

| Function / option | Purpose |
|---|---|
| `single_panel_jobs(slices, *, polylines=None, nrms_annotation=None)` | One job per displayed slice: `suffix` (`_01_map`, `_02_ew`, ...), `label` and the `kwargs` that replace those of the multi-panel `plot_model_slices` call. `overlay` specs travel along as hidden slices, so fault traces stay; polylines restricted by `panels` go to the matching figures only; `nrms_annotation["panel"]` None = every figure. |
| `draw_borehole_figures(..., name_suffix=True)` | With a plan made with `per_fig=1`: one figure per borehole, files `<base>_NN_<name>`; with `share_depth` all figures have the same depth range. |
| `BoreholeFigureOptions.depth_range` | Fixed common depth range `(min, max)` in m. |

Automatic colour limits come from the whole model, so the single figures of
one model share their colour scale. The mesh is read once per figure.

---

## Titles and colour bar position

Added 2026-11-11 for all plot scripts (`PLOT_TITLE`, `MOD_TITLE`, `*_CBAR_LOCATION`,
... in the scripts). The scripts only hold the settings; the logic is here, so
all of them behave the same way.

| Function | Purpose |
|---|---|
| `check_cbar_location(location, *, name="cbar_location")` | Normalises a colour bar setting: `None`, `""`, `"panel"` or `"default"` -> `None` (the plot's own placement, i.e. what the script did before); `"right"`, `"left"`, `"top"`, `"bottom"` (any case) -> that string; anything else raises `ValueError`. |
| `resolve_title(spec, key=None, auto="", *, name="TITLE", **fields)` | Title text from a title setting. Returns `auto` for the automatic title, `""` for no title, else the text. |
| `add_colorbar(fig, mappable, ax, *, location=None, shrink=None, thickness=None, pad=None, label=None, label_fontsize=None, tick_fontsize=None, **kw)` | `fig.colorbar` with a choice of side, length (`shrink`, fraction of the side of `ax`) and thickness [inch]. `location=None` is exactly `fig.colorbar(mappable, ax=ax, **kw)`. `ax` may be a list (one bar for several axes). |

**Title settings** (the same everywhere; `resolve_title`):

| Setting | Title |
|---|---|
| `"auto"` or `True` | the automatic title of the script (as before) |
| `None`, `False`, `""` | no title |
| a string | used as given; `{key}` and the fields the script offers (`{label}`, `{index}`, `{file}`, `{nrms}`, ...) are filled in with `str.format`, so `{nrms:.3f}` works. Text whose braces cannot be filled in (unknown name, stray brace) is used as it stands and a note is printed. `name` (also `spec`, `key`, `auto`) is not available as a placeholder. |
| a dict | `{key: spec, "default": spec}`, one entry per figure; the key is matched as given, then by its text form (`0` finds `"0"`), then `"default"` (else `"auto"`) |

Where a figure has several panels, a second setting (`*_PANEL_TITLES`,
`panel_titles`) switches the panel titles on (`True`, as before) or off.

**Colour bar settings** (`*_CBAR_LOCATION`, `*_CBAR_SHRINK`, `*_CBAR_THICKNESS`):
`None` / `"panel"` keep the bar(s) as they were; `"right"`, `"left"`, `"top"`,
`"bottom"` put it at that side, at top and bottom as a horizontal bar. Plots
with one bar per panel (`plot_model_slices`, `plot_ensemble_slices`) draw ONE
joint bar for the whole panel grid instead; space for it is reserved in the
`tight_layout` rectangle, so no panel is rescaled.

```python
import femtic_viz as fviz

fviz.resolve_title("auto", "qc", "Ensemble (12 members)")        # 'Ensemble (12 members)'
fviz.resolve_title(None, "qc", "x")                              # ''
fviz.resolve_title("{key}: nRMS {nrms:.2f}", "m3", nrms=1.0234)  # 'm3: nRMS 1.02'
fviz.resolve_title({"joint": "Ensemble", "default": "auto"}, 4, "member 4")  # 'member 4'

fviz.plot_ensemble_slices(..., figure_title="Misti {n_members} members",
                          panel_titles=False,
                          cbar_location="bottom", cbar_shrink=0.6)
```

Defaults reproduce the earlier figures (checked pixel by pixel for
`plot_ensemble_slices`, `plot_boreholes` and `plot_borehole_logs`). Tests:
`test_femtic_viz_titles_cbar.py`, `test_femtic_viz_ens_titles_cbar.py`,
`test_femtic_viz_bh_cbar.py` (synthetic mesh).

**Fix:** `plot_ensemble_slices` looked its colormap up with
`matplotlib.cm.colormaps` / `.get_cmap`, which Matplotlib 3.11 no longer has;
the function raised `AttributeError` there. It now uses
`plt.get_cmap(name).copy()`.

---

## Provenance

| Date | Author | Change |
|---|---|---|
| 2025-12-23 | vrath | Created (with ChatGPT GPT-5 Thinking). |
| 2026-03-24 | Claude | Added `plot_data_ensemble` and `plot_model_ensemble`. |
| 2026-03-29 | Claude | Added `n_sites` to `plot_data_ensemble` (random site draw). Fixed `ocean_value` default: `1e-10` → `3e-1` Ohm·m. Added `ocean_color` (`'lightgrey'`) to all Matplotlib plotting helpers. |
| 2026-03-30 | Claude | Fixed `plot_data_ensemble`: replaced `fem.read_observe()` with `fem.read_observe_dat()`; added `_observe_to_site_list()`. Fixed ρ_a unit mismatch: FEMTIC Z in SI Ω → scaled by `1/(μ₀×10³)` to mV/km/nT. Split `show_errors` into `show_errors_orig` / `show_errors_pert`. |
| 2026-04-02 | Claude | Added `xlim`, `ylim`, `zlim` to `plot_model_ensemble`. |
| 2026-04-03 | Claude | Added `alpha_orig`/`alpha_pert` to `plot_data_ensemble`. Added `mesh_lines`/`mesh_lw`/`mesh_color` to `plot_model_ensemble`, `map_slice_from_cells`, `curtain_from_cells`, `plot_points_matplotlib`. |
| 2026-04-12 | Claude | Added `comp_markers` / `markersize` / `markevery` to `plot_data_ensemble`. Added `error_style_orig` / `error_style_pert` (`'shade'` / `'bar'` / `'both'`). Multi-panel `what` list redesign; `axs` shape `(n_samples, n_panels)`. |
| 2026-05-13 | Claude | Added `plot_model_3d` (PyVista 3-D renderer). Added `plot_ensemble_slices` (exact tet-plane intersection, member × slice layout, optional mean/std/median rows). |
| 2026-05-26 | Claude Sonnet 4.6 | Moved `plot_model_slices` (all inner geometry helpers) and `plot_borehole_logs` from `femtic_mod_plot.py` into this module. Added `import math`, `import os`. Added `vtu_file` to `plot_model_3d`. |
| 2026-05-31 | vrath / Claude Sonnet 4.6 | Added per-panel `invert_x` key to `plot_model_slices` and `plot_ensemble_slices`. Fixed `_outline_curtain_top` calls (removed). Fixed `read_femtic_mesh` node-coordinate column swap and index assignment. |
| 2026-06-03 | Claude Sonnet 4.6 | `plot_borehole_logs`: log-scale Ω·m x-axis; `z_top="surface"`; lat/lon legend; per-trace Line2D style; `npz_file` NPZ export with JSON header. Added `_sample_borehole_logs()` private helper (shared by `plot_borehole_logs` and `plot_model_slices`). `plot_model_slices`: added `borehole_sites` / `borehole_style` / `borehole_clim` / `borehole_shared` / `borehole_resolve_xy` for embedded borehole columns. |
| 2026-06-04 | vrath / Claude Sonnet 4.6 | Script-level split only: `femtic_mod_plot_slice.py` drives `plot_model_slices`; new `femtic_mod_plot_bh.py` drives `plot_borehole_logs`. Both functions and `_sample_borehole_logs` remain in this module. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: fixed a depth-axis sign bug in the `"ns"`/`"ew"` curtain-panel branches. Polygon y-coordinates are plotted as `-depth`, but the `zlim` override applied `ax.set_ylim([zlim[1], zlim[0]])` with the *positive* depth values, so the axis range never overlapped the plotted data whenever `zlim` was actually set — panels came out blank or upside down. Fixed to negate `zlim` to match the data convention. No effect when `zlim=None` (the previous default), which is why this went unnoticed until callers (`femtic_ens_post.py`'s `MOD_ROI_AUTO`) started passing an explicit `MOD_ZLIM`. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_ensemble_slices`: fixed two independent bugs in the `"ns"`/`"ew"` curtain panels. (1) This function has its own local `_axis_slice_params` (separate from `plot_model_slices`'s), which set `inv=[True, True, False]` for axis 0/1. The resulting `v_ax` already works out to `[0,0,-1]` (plotted depth = `-depth`), which is already the correct top-shallow/bottom-deep orientation under matplotlib's default axis direction — so the `invert_yaxis()` triggered by `inv=True` was flipping it a second time, putting deep at the top. `inv` is now `[False, False, False]` for these two axes. (2) The per-panel `zlim` override applied `ax.set_ylim([zlim[1], zlim[0]])` using the *positive* depth values directly against that same `-depth` data convention, so a positive `zlim` never overlapped the plotted data — same root cause as the `plot_model_slices` fix above, just a separate code path; now negates `zlim` to `ax.set_ylim([-zlim[1], -zlim[0]])`. (`"map"` panels were never affected by either bug. A spot-check of the `"plane"` panel's `invert_v=True` at a representative strike/dip suggests it's correctly oriented as-is — its `v_ax` sign is strike/dip-dependent, unlike the fixed axis-aligned ns/ew case — but this was not exhaustively verified across all strike/dip combinations.) |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Documentation fix only (no code change in this module): added missing `tick_fontsize` / `label_fontsize` rows to the `plot_model_slices` and `plot_ensemble_slices` parameter tables above — both parameters already existed in the actual function signatures (since the 2026-07-09 / earlier updates) but were never documented here. Prompted by adding `MOD_TICK_FONTSIZE`/`MOD_LABEL_FONTSIZE`/`ENS_TICK_FONTSIZE`/`ENS_LABEL_FONTSIZE` config to the calling scripts (`femtic_ens_post.py`, `femtic_gst_prep.py`, `femtic_rto_prep.py`, `femtic_nss.py`), which previously had no way to override these font sizes at all. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: added a `show` parameter (default `False`). Previously a figure was either saved (`plot_file` given) or shown interactively (`plot_file=None`) — never both, so callers running in an interactive environment (Spyder, Jupyter) that also wanted to save to disk never saw the figure inline. `show=True` now calls `plt.show()` in addition to `fig.savefig()` when `plot_file` is given; `show=False` (default) preserves prior save-only behaviour. `plot_ensemble_slices` applies this to both the joint figure and per-member figures (`per_member_file=True`). |
| 2026-07-27 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: added `plt.close(fig)` after the save/show block and now returns `fig`, matching `plot_ensemble_slices`'s existing behaviour. Previously the figure was never closed, so the per-member QC/model-slice loops in `femtic_rto_prep.py` and `femtic_gst_prep.py` (`_plot_member_slices`, called once per `VIZ_SAMPLES` entry) leaked one open figure per call, eventually triggering matplotlib's "more than 20 figures have been opened" `RuntimeWarning` and growing memory use over long ensemble runs. No caller changes required — the return value is optional to use. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: fixed a site-marker elevation sign bug in the `"ns"`/`"ew"`/`"plane"` curtain/plane panels. Mesh polygons plot `v = -z_mesh` (z positive-down), and since `site.dat`'s `elev` column is standard positive-up elevation with `z_mesh = -elev`, a site's correct plotted v-coordinate is `-z_mesh = -(-elev) = +elev` — the same sign the mesh polygons already use. The site-marker code instead plotted `-elev` (the opposite sign): a station on a topographic high (`elev > 0`) appeared *below* the surface and vice versa, while the surrounding topography (drawn from the mesh) was correctly oriented — an inconsistency that reads as "still upside down" even after the two prior 2026-07-25 sign fixes above, which only affected the mesh-polygon axis range/orientation, not this separate site-marker computation. Fixed in all three branches (`ns`/`ew`: `-elev*dz_sc` → `elev*dz_sc`; `plane`: same fix, though that panel's own mesh-polygon orientation uses a separate strike/dip-dependent `v_ax` + `invert_v=True` convention that was not independently re-verified in this pass). |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: `ns`/`ew` curtain panels' depth axis showed *negative* tick labels (`0, -2.5, -5, ..., -20`) even though the vertical orientation itself (shallow top / deep bottom) was already correct after the prior sign fixes — the negative numbers came from the internal `-depth` plot coordinate leaking into the displayed ticks. Added a `matplotlib.ticker.FuncFormatter` on the y-axis of `ns`/`ew` panels in both functions that displays the tick's positive-down value instead (internal `-15` → label `"15"`), so depth reads as positive-down, while the internal plotting convention (needed for correct stacking order) is unchanged. Not applied to `"plane"` panels (down-dip axis, separate convention, not independently re-verified). |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: found and fixed the actual remaining cause of "still upside down" in the `"ns"`/`"ew"` curtain panels — a **double negation**. `_slice_geometry()` already projects each 3-D intersection point onto `v_ax = [0,0,-1]`, so the `pz` unpacked from its returned `polys` is already `-z_mesh`. The `polys_d` line then negated it *again* (`-pz`), giving effective `v = +z_mesh`: underground structure (large positive `z_mesh`, z positive-down) landed at large positive `v` — entirely outside any sane `zlim` window like `[-20,0]` km — while only the small above-datum sliver (topography) stayed visible, with its sense flipped besides. This exactly matches the reported figures: a thin, topography-shaped coloured strip near the top of the window and a uniform blank/grey field below, even though `"map"` panels at the same depths (a different code path) showed real structure throughout. Fixed by using `pz` directly instead of negating it again, in both the `"ns"` and `"ew"` branches. The `"plane"` branch was checked and does **not** have this bug — it passes `_slice_geometry`'s `polys` straight through with no second transform. No changes were needed to the prior zlim-sign fix, the site-marker elevation-sign fix, or the depth-tick-label formatter above — all three were built on the (correct, as it turns out) assumption that `v = -z_mesh`, which is what this fix now actually produces. |
| 2026-08-10 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: fixed `"ns"` curtain panels plotting **mirrored left-right** relative to true geography — a distinct bug from the depth-axis fixes above (that family of fixes covered the *vertical* axis; this one is the *horizontal* axis of the N-S panel only). In the nested `_axis_slice_params(axis, val)` helper (a separate copy in each function), `u = cross(n, ref)` with the shared `ref=[0,0,1]` gives `u=[0,-1,0]` (negative northing) for `axis=0` ("ns") but `u=[1,0,0]` (positive easting) for `axis=1` ("ew") — an asymmetry from sharing one reference vector across axes, never compensated downstream. Increasing real northing therefore plotted *left* instead of right, while the `"S"`(left)/`"N"`(right) compass-corner labels in `plot_model_slices` assumed the untouched (unmirrored) convention, so data and labels were both wrong in a way that didn't cancel out. Verified against two real ensemble QC figures (`misti_gst_suzuki_ext_err_boot`, `misti_gst_suzuki_rnd_err_boot`): a resistive body sitting north-central in the `"map"` panels appeared on the `"S"` side of the `"N-S"` curtain panel in both. Fixed by flipping `u` only for `axis == 0` (not `v`, which the already-fixed depth handling above relies on being `[0,0,-1]`) in both functions' copies of the helper — `"ew"` and `"map"` panels were unaffected by the bug and are unchanged by the fix. Also added a `tick_decimals` parameter to both functions (see updated parameter tables above; `None` = unchanged formatting) to control decimal digits on depth / easting-northing / lat-lon tick labels. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Added `plot_convergence_bar()`: standalone bar chart of per-member nRMS (e.g. from `femtic.cnv`), coloured/hatched by status (`"accepted"` / `"rejected_nrms"` / `"missing_cnv"` / `"missing_model"`, inferred from a `threshold` when not supplied explicitly). Members with no usable nRMS (`None`/NaN) render as a small hatched "n/a" stub bar rather than being silently dropped. Sortable by nRMS (ascending, missing sort last) or original order; optional dashed threshold line and per-bar value labels. Used by `femtic_ens_post.py`'s new `MOD_CONV` convergence diagnostic (see `femtic_ens_post_readme.md`). No changes to any existing function. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Added `plot_convergence_histogram()`: binned, stacked-by-status companion to `plot_convergence_bar` for large ensembles, where a one-bar-per-member chart becomes a wall of rows. Bins nRMS into `"auto"` (default 15) or a fixed number of equal-width bins, stacks accepted/rejected_nrms counts per bin, and tallies members with no usable nRMS into one extra `"missing"` bar appended after the last numeric bin (split by `missing_cnv`/`missing_model` if both present) rather than dropping them. Factored the shared status → color/hatch/legend default map out of `plot_convergence_bar` into a new `_conv_status_style_map()` module helper, used by both functions (no behaviour change to `plot_convergence_bar`). Now `femtic_ens_post.py`'s default `MOD_CONV` rendering (`MOD_CONV_PER_MEMBER=True` switches back to `plot_convergence_bar`; see `femtic_ens_post_readme.md`). |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | `plot_convergence_histogram()`: changed the bin range to cover only members whose status is in the new `binned_statuses` parameter (default `("accepted",)`) instead of the full finite nRMS range. Rejected members no longer get real bins at all — they're always lumped into one aggregate `"rejected"` bar (new `show_rejected_bar` parameter, default `True`), appended after the numeric bins next to the existing `"missing"` aggregate bar. A single far-over-threshold rejected member could previously stretch the shared bin range and compress the entire accepted population into an unreadable sliver at one edge of the plot; that's no longer possible. Removed the now-meaningless `status_order` parameter (only `binned_statuses` gets real bins now). `plot_convergence_bar` is unaffected. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: added a `show_model_centre` parameter (default `True`). On `"map"` panels, whenever `display_coords` is `"utm"`/`"latlon"` (axes not in intrinsic model-local coordinates), marks the model origin (model-local x=0, y=0) so the mesh centre stays identifiable once the axes are relabelled — no-op for `display_coords="model"`. Default style: black `"+"`, `ms=10`; never gets a legend entry. Style is overridable via a `map_markers` entry carrying `"is_model_centre": True` instead of `"latlon"` — that entry is filtered out of the regular per-panel `map_markers` loop before rendering (so it never needs a `"latlon"` key and can't collide with a real marker). `plot_ensemble_slices` is unaffected — it has no `display_coords` support and always plots in model-local metres, where a model-centre marker adds no information. |

Author: Volker Rath (DIAS)
| 2026-09-25 | Claude Opus 5.5 (Anthropic) | `plot_model_slices`: new `alpha_mode="direct"` (raw alpha-file value = polygon alpha, clipped to [0, 1]; NaN/<=0 omitted). Fixed the inverted `"fade"` formula (`clip(w/thresh)` -> `clip(1 - w/thresh)` for `thresh < 0`, now matching the docstring). **Behaviour change** for any caller using `alpha_mode="fade"` with `alpha_blank_thresh < 0`: fading now goes the documented way. Unknown `alpha_mode` raises. New `cbar_label` (default `"log10(rho / Ohm*m)"`) and `air_log10_thresh` (default `8.0`) parameters. Auto `clim` now excludes air (region 0 / log10 > `air_log10_thresh`), ocean (region 1 at `ocean_value`) and non-positive values, computed from raw element values (previously region 1 was forced to `ocean_value` even for land models). Colourbar built from a plain `ScalarMappable`, so faded panels keep an opaque colourbar. |
| 2026-09-25b | Claude Opus 5.5 (Anthropic) | Fix for the 2026-09-25 colourbar change: its `ScalarMappable` was named `_sm`, which shadowed the site-marker dict `_sm` in `plot_model_slices`, so every map panel after the first one with sites raised `TypeError: '_ScalarMappable' object is not iterable`. Renamed to `_cb_mappable`.  Legend now drawn only when a labelled artist exists (silences the `No artists with labels found` warning when `site_marker` has `label=None`). |
| 2026-09-25c | Claude Opus 5.5 (Anthropic) | `plot_model_slices`: new `figure_title_fontsize` parameter; default for the figure title (file name) raised from `label_fontsize + 2` to `label_fontsize + 6`. |
| 2026-09-26 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: the model-centre marker (`show_model_centre`) was being drawn correctly but was effectively invisible in practice — a thin black `"+"` at `ms=10`/`zorder=12` is easily lost against the axes frame, ticks, and the (also black by default) site markers. Changed the default style to a large yellow star with a black edge (`marker="*"`, `markerfacecolor="yellow"`, `markeredgecolor="black"`, `ms=14`, `mew=1.2`) at `zorder=15`, above every other map-panel artist including site markers, so it now reads unambiguously against any colormap. No change to the on/off logic (still `"map"` panels only, still requires `display_coords in ("utm", "latlon")`); still overridable via a `map_markers` entry with `"is_model_centre": True`. |
| 2026-10-07 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: `"plane"` panels with `dip = 90` (vertical sections) rewritten. The legacy basis put elevation on the horizontal axis and along-strike distance on the vertical axis for vertical planes. They now follow the `"ns"`/`"ew"` convention: horizontal = along-strike distance from `point`, always in model km (independent of `display_coords`), vertical = depth (positive-down tick labels, `zlim` honoured), optional spec-level `xlim` = along-strike range in m relative to `point`, compass corner labels (e.g. `SW`/`NE`), equal aspect, correctly projected site markers. Spec: `dict(kind="plane", point=[x, y, 0.], strike=45., dip=90., invert_x=False, xlim=None)`; for `dip = 90` `strike` is a geographic azimuth clockwise from north (45 = SW left, NE right). Dipping planes (`dip != 90`) are unchanged. Verified on a synthetic mesh with a conductor 4.2 km NE of the origin (appears on the NE side of the 45 deg section, absent from the 135 deg section). |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | `read_femtic_mesh()` removed from `femtic_viz.py`; the only mesh reader is now `femtic.read_femtic_mesh(path, swap_xy=None) -> (nodes, conn)`. Internally `femtic_viz` wraps it in a private `_load_mesh()` returning a `FemticMesh`. The x/y column swap added 2026-05-31 is no longer applied by default; it is an option (`swap_xy=True`, or set `femtic.MESH_SWAP_XY = True` once for a whole run) for meshes stored as x = northing, y = easting. Outside callers of `fviz.read_femtic_mesh(path)` must switch to `nodes, conn = fem.read_femtic_mesh(path)`. |
| 2026-10-22 | Claude Sonnet 5.5 (Anthropic) | `_observe_to_site_list`: VTF / PT stations with 0 frequencies (dummy VTF stations of the `OWNER_ELEMENT -1` layout) are skipped, since they hold no data. Reading of the 4-6 token station lines is in `femtic.read_observe_dat` (see `femtic_readme.md`, 2026-10-22). No other change. |
| 2026-10-27 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `vert_exag` (vertical exaggeration of ns / ew / vertical-plane panels from the real axis units, so it also works for `display_coords="latlon"`, where the legacy `equal_aspect` has no effect; `None` = unchanged, defaults checked pixel-identical) and optional reference model `reference_file` / `reference_levels` / `reference_style` / `reference_label` / `reference_ocean_value` / `reference_air_log10_thresh` (exact iso-resistivity lines from shared polygon edges between cells of different level class; new helper `_class_boundary_segments`; `ValueError` for a reference on another mesh). `plot_borehole_logs`: new `reference_file` / `reference_style` / `reference_label` (dashed twin profile per borehole, `reference_rho_<name>` in the NPZ). **Fix** in `plot_borehole_logs`: the depth axis was inverted once per borehole, so it pointed *upward* for an even number of boreholes -- now inverted only if not already. Doc fix: `air_color` default is `"white"`. AI-generated; review before production use. |
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | New: `plot_nrms_histogram` (per-member nRMS, accepted / rejected stacked), `BoreholeFigureOptions`, `plot_boreholes`, `plan_borehole_figures`, `draw_borehole_figures`, `borehole_view`, `borehole_line_style`, `heat_display`, `heat_style`, `heat_log_ticks`, `heat_norm`, `depth_edges`. Moved from `femtic_ens_post.py` (now `femtic_data_misfit.py`, method `"nrms"`, and `femtic_ens_plot_bh.py`); no existing function was changed. |
| 2026-11-08b | Claude Sonnet 5.5 (Anthropic) | New: `plot_model_slices_robust`, `append_catalog_page` (batches of single-model figures, `femtic_mod_plot_slice.py` / `femtic_mod_plot_bh.py`). `plot_borehole_logs` now also returns its figure (it returned `None`; the figure is left open as before). |
| 2026-11-09 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: `figure_title=""` / `False` = no figure title; new `panel_titles` (False = no panel titles); new `cbar_location` (None / "panel" = one colour bar per panel as before; "right" / "left" / "top" / "bottom" = one joint colour bar for the whole panel grid), `cbar_shrink`, `cbar_thickness`. The joint bar is placed in a strip reserved in the `tight_layout` rectangle (a plain `fig.colorbar(ax=[all axes])` rescales every panel position and makes the titles / axis labels of neighbouring rows collide). Default arguments: output pixel-identical to the previous version (checked). `BoreholeFigureOptions.suptitle`: `None` / `False` = no figure title. `plot_nrms_histogram`: docstring only (`title=None` was already "no title"). AI-generated code -- review before production use. |
| 2026-11-09b | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: dipping `"plane"` panels (dip != 90) rewritten: `strike` is the geographic azimuth for every dip (dip towards `strike + 90`), axes are along-strike and down-dip distance from `point` (km if `depth_km` else m, true aspect where the layout supports it, column width from the real spans), default extent = plane cut with the `xlim` x `ylim` x `zlim` box, per-spec `xlim` / `ylim`, compass corner labels, in-plane site markers; the old panel was sheared and labelled "km" while showing metres. `dip` outside [0, 180] raises `ValueError`. `dip = 90` and all other kinds unchanged (pixel-identical). `plot_ensemble_slices`: same plane frame and default extent; the figure-level limits are no longer applied to the plane axes (they overrode the inversion, depth pointed up). New private helpers `_strike_dip_frame`, `_plane_roi_extent`. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `polylines` argument (dict of 3-D polylines drawn on the map and vertical panels; `points` model-local m or CRS-tagged `"utm"` / `"latlon"`, `style`, `label`, `kinds`, `max_dist` (slab projection on vertical sections, default `projection_dist`), `z_range` (maps); legend entries, axis limits never changed; `None` / `{}` = figure pixel-identical to before, checked). New public functions `slice_intersection_polyline` (line in which two slices meet, any of map / ns / ew / vertical or dipping plane, clipped to the ROI box and the finite extents of the slices; `None` if parallel or outside) and `slice_intersection_polylines` (ready `polylines` entries for pairs of slices); new private helpers `_slice_frame`, `_slice_label`, `_line_style`, `_clip_polyline_to_slab`, `_prepare_polylines`. Tests: `test_femtic_viz_polylines.py` (synthetic mesh; intersection points lie in both planes to ~1e-9 m, expected line positions from independent formulas). `femtic.polylines_km_to_m` converts the km settings of `femtic_ens_plot_slices.py`. Not used by `plot_ensemble_slices`. AI-generated code -- review before production use. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | Titles and colour bar position for all plot scripts. New public helpers `check_cbar_location`, `resolve_title` (the former `_title_for()` of `femtic_ens_plot_slices.py`) and `add_colorbar`. `plot_ensemble_slices`: new `figure_title`, `figure_title_fontsize`, `panel_titles`, `cbar_location`, `cbar_shrink`, `cbar_thickness` (joint colour bars at right / left / top / bottom; new private helpers `_cbar_tracks`, `_joint_cbar_geometry`, `_place_joint_colorbars`). `BoreholeFigureOptions`: new `heat_cbar_location`, `heat_cbar_shrink`, `heat_cbar_thickness`, `panel_titles`. `plot_borehole_logs`: new `panel_titles`, `figure_title_fontsize`; `figure_title=""` = no title. Defaults: figures pixel-identical to before (checked). **Fix:** `plot_ensemble_slices` raised `AttributeError` on Matplotlib 3.11 (`matplotlib.cm.colormaps` removed), now `plt.get_cmap(name).copy()`. Tests: `test_femtic_viz_titles_cbar.py`, `test_femtic_viz_ens_titles_cbar.py`, `test_femtic_viz_bh_cbar.py`. AI-generated code -- review before production use. |
| 2026-11-11c | Claude Sonnet 5.5 (Anthropic) | **Fix:** `plot_boreholes` panel placement with a heat-map colour bar at a chosen side (`heat_cbar_location` `"top"` / `"bottom"` / `"left"` / `"right"`, or `heat_cbar_thickness`). The bar was added after `tight_layout` and took its space from the panels, which squeezed the rows of a multi-row figure (the x label of one row ran into the titles of the next) and left a wide empty strip between the panels and the bar. Now the strip for the bar is reserved in the `tight_layout` rectangle first (`_joint_cbar_geometry`) and the bar is put into it afterwards (`_place_joint_colorbars`, which now also takes an `extend` entry), as in `plot_model_slices`. Default placement (`heat_cbar_location=None`, no thickness) unchanged; an explicit `"right"` now also uses the strip, and the bar thickness defaults to that of the slice figures. Tests added to `test_femtic_viz_bh_cbar.py` (rows do not collide, bar clear of the text and 0.1 in from it on every side, row spacing independent of the bar); they fail with the former code. AI-generated code -- review before production use. |
| 2026-11-12 | Claude Sonnet 5.5 (Anthropic) | Fault planes on slice figures. New public `slice_overlay_polylines()`; `plot_model_slices`: a slice spec with `overlay` (`True` or `Line2D` keywords, optional `label`) is drawn as a line on every other panel (trace on maps, dipping line on sections; clipped to the ROI box and the extent of the flagged slice; each line on its own panel only). New polyline-entry key `panels` (panel index or list of 0-based indices; default all). With `femtic.py` of the same date, `kind="profile"` takes `dip` and so defines a fault from two surface points. No `overlay`, no `panels`: figures byte-identical to before (checked on a synthetic mesh, default slices + polylines). New slice-spec key `panel=False`: the spec is no panel, only the source of its `overlay` lines (fault trace in all slices without a fault panel); panel numbers of `panels` count displayed slices. `plot_ensemble_slices` handles `overlay` / `panel=False` too (line in every row of the column; no legend). Tests: `test_femtic_fault_plane.py` (26 cases; synthetic mesh with a conductive fault zone; plot_model_slices and plot_ensemble_slices; mutation-checked). AI-generated code -- review before production use. |
| 2026-11-15 | Claude Sonnet 5.5 (Anthropic) | **Fault plane limited to its defining points.** New slice-spec keys `limit_km` (km; default `0.0` for a fault = profile with `dip != 90` or with `overlay`; `> 0` widens, `< 0` narrows the stretch p1-p2 at both ends; `None` = off) and `alpha_outside` (default `0.25`). `slice_overlay_polylines` splits each overlay line at the ends of the stretch (inside = style as given, outside = `alpha_outside`, `0` = not drawn; entries `..._out<k>`); `plot_model_slices` and `plot_ensemble_slices` fade the fault panel itself outside the stretch (white veil). New private helpers `_fault_limit_range`, `_split_polyline_by_strike_range`, `_fault_veil`. Faults with `dip != 90` or `overlay` now show the part outside the points fainter by default (`limit_km=None` restores the old look); every other figure is byte-identical to before (checked against the previous module: plain plane, vertical fence profile, overlay and fault panel with `limit_km=None`). Tests (`test_fault_limit.py`, 84 checks): the stretch geometry, the exact cuts, the legend label, the panel positions, the veil, and real figures of a synthetic tetra mesh with a conductive fault zone (plot_model_slices and plot_ensemble_slices, Agg backend); not tried on a real model. AI-generated code -- review before production use. The step at the points of this first version was replaced by a fade the same day (next row). |
| 2026-11-15b | Claude Sonnet 5.5 (Anthropic) | **`alpha_outside` fades.** The opacity of a fault outside its defining points now falls linearly from 1 at the ends of the stretch to `alpha_outside` over the new spec key `fade_km` (default `2.0` km; `0` / `None` = the abrupt step of the first version; `alpha_outside=0` fades to fully transparent), like `alpha_mode="fade"`. `slice_overlay_polylines` returns one entry per panel (no more `..._out<k>`), cut at the ends and at the 16 steps of the fade, with the new entry key `alpha_fn` (opacity factor per segment, multiplies the style's `alpha`: `alpha_outside` is now relative to it, not absolute). New private `_FadeLine2D` (a `Line2D` with an opacity per segment, drawn as stacked layers: no seam, dash pattern continuous, butt caps) and helpers; the fault panel's veil is a stack of overlapping rectangles. `_prepare_polylines` carries `alpha_fn`; `_fault_limit_range` returns `(lo, hi, alpha_outside, fade)`. Without `limit_km` nothing changes (byte-identical figures). AI-generated code -- review before production use. Tests (`test_fault_limit.py`, 114 checks; `test_fade_draw.py`, 36 checks): the ramp and its staircase, exact cuts, dash positions of a faded dotted / dashed / dash-dot line equal to the plain line's within 1 px, no seam in a solid line, veil pixels over black, real figures of a synthetic mesh (plot_model_slices, plot_ensemble_slices; Agg, png / pdf / svg); not tried on a real model. |
| 2026-11-15c | Claude Sonnet 5.5 (Anthropic) | **Point markers on the vertical sections.** `plot_model_slices(map_markers=...)`: entries take the new keys `depth` (m, positive down), `depth_err` (+- depth bar; `err_color`, `err_lw`, `err_cap`), `kinds` (`"map"`, `"ns"`, `"ew"`, `"plane"`, `"vertical"`, `"all"`; default `"all"` with a depth, else `"map"`) and `max_dist` (m, default `projection_dist`). With a depth a marker is also drawn on the ns / ew / vertical and dipping plane sections within `max_dist` of the section (distance measured to (x, y, depth)); the bar is the depth direction projected into the plane. The `is_model_centre` entry takes the same keys (e.g. a black cross on maps and sections) and its `name` is now used as legend label (it was ignored). Section markers are artists of the panel (no change of the axis limits); markers whose position is inside the final view are un-clipped. The legend is drawn above the white veil of a limited fault panel (zorder 6.5; the text was washed out there). **Changed:** lat/lon entries without `latlon_to_model_fn` are skipped with a message (they were drawn at the model origin). New private `_prepare_point_markers`. Entries with the old keys draw as before (figures byte-identical to the previous module, checked for maps, sections and sites). Tests: `test_markers.py` (positions on ns / ew / vertical / dipping sections against independent formulas, tolerance, limits, legends, byte-identity), `test_script_markers.py`. Not in `plot_ensemble_slices`. AI-generated code -- review before production use. |
| 2026-11-20 | Claude Sonnet 5.5 (Anthropic) | **Phase wraps in `plot_data_ensemble`.** New keywords `phase_wrap_mode` (`"direct"` default, `"short"`, `"off"` = as before), `phase_wrap_style` and `phase_wrap_range`, passed to the `'phase'` panels only: a curve that jumps by more than half the window is interrupted and the two points are joined by a dotted line. The component markers skip the connection lines. Needs `data_viz.py` of the same date. AI-generated; review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | **Borehole figures for single models** (`femtic_mod_plot_bh.py`). `BoreholeFigureOptions`: new `shared`, `markers` (new `annotate_borehole_markers`), `key_labels`, `ref_follows_color`, `catalog`. Defaults draw as before. `plot_borehole_logs` is unchanged but no longer used by the mod script. AI-generated; review before use. |
| 2026-11-26b | Claude Sonnet 5.5 (Anthropic) | Optional single-panel figures: new `single_panel_jobs`; `draw_borehole_figures(name_suffix=...)`, `BoreholeFigureOptions.depth_range`. Defaults draw as before. AI-generated code -- review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | Geographic CRS tags: `"latlon"` = `[lat, lon]`, new `"lonlat"` = `[lon, lat]` (`util.geo_to_latlon`). **Breaking:** polyline points tagged `"latlon"` were read as `[lon, lat]` before; write `"lonlat"` or reorder. `map_markers` take `latlon=` or `lonlat=`; borehole `x` / `y` accept both tags. Positions far outside the survey's UTM zone (usually lat / lon exchanged; not every exchange can be noticed) raise `ValueError`; for a polyline the median point is tested. Needs `util.py` and `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-11-30 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `panel_align` (`None` default, `"center"`, `"left"`, `"right"`, `"point"`) and `align_point`: horizontal alignment of the panels stacked in one grid column (new `check_panel_align`, private `_resolve_align_point`, `_align_panels`). Default figures unchanged. Tested on a synthetic mesh only (Agg). AI-generated code -- review before production use. |
| 2026-12-02 | Claude Sonnet 5.5 (Anthropic) | **Density isolines in `plot_boreholes`.** New draw key `"isolines"` (contour lines of the same per-depth histogram as `"heatmap"`; an alternative to the heat map and the member curves, or on top of the heat map). `BoreholeFigureOptions`: new `iso_levels`, `iso_cmap`, `iso_smooth`, `iso_labels`, `iso_label_fmt`; per-entry `"iso_levels"` / `"iso_smooth"` and `MOD_BH_STYLE["isolines"]` (contour keywords). New `DENSITY_KEYS`, `has_density`, `isoline_levels`, `smooth_density`, `isoline_style`, `draw_isolines`. `plan_borehole_figures` counts panels with isolines for the colour scale; the colour bar is taken from the isolines when there is no heat map (ticks at the levels). Needs `femtic.py` of the same date. Figures without `"isolines"` are byte-identical to before (five synthetic cases, Agg). Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02b | Claude Sonnet 5.5 (Anthropic) | **log(pdf) density plot in `plot_boreholes`.** `heat_display(frac, cs, edges=None)`: new norm `"pdf"` (fraction / bin width in log10 rho). `BoreholeFigureOptions`: new `heat_floor` (empty bins in the lowest colour, log scale), `heat_cbar_log10` (colour bar ticks and label in log10; `log(pdf)` with `"pdf"`), `x_log10` (resistivity axis labelled 0, 1, 2 ...), `depth_scale` (`"linear"` default, `"log"` = depth below the top on a log axis). New `rel_depth_view`; `depth_edges(depth, log=False)`. Isolines are coloured level by level (no log norm for `contour`, which masked z <= 0). Defaults draw as before: figures without the new options are byte-identical to the previous version (five synthetic cases, Agg). Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02c | Claude Sonnet 5.5 (Anthropic) | **White background of the density heat map.** `BoreholeFigureOptions`: new `heat_white_bg`. On any colour scale (log, linear, sqrt) the empty bins and the bins below the lower end of the colour scale (`vmin`) are left blank, so the white axes background shows. Before, a linear / sqrt scale drew empty bins in the lowest colour (`heat_floor` had no effect there), and on every scale bins below `vmin` were drawn in the lowest colour. Takes precedence over `heat_floor`. Default `False`: figures are unchanged. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02d | Claude Sonnet 5.5 (Anthropic) | **Colour-scale norm `"count"` (members per bin).** `heat_display(frac, cs, edges=None, n=None)`: `"count"` = fraction x `n`, rounded (`n` = profile key `n_ens` of `femtic.sample_boreholes()`; `ValueError` without it); the colour bar reads `members per bin` (`log10(members per bin)` with `heat_cbar_log10`) and has integer ticks on a linear / sqrt scale. The profile views are passed to `heat_display` with their `n_ens`. Other norms and all defaults unchanged (18 synthetic cases byte-identical to the previous version). Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | **Radius statistics in `plot_boreholes`.** Draw keys `rad_avg` / `rad_med`, new `RADIUS_LINE_STYLE`; legend text with the radius; on shared axes the borehole colour (solid mean drawn dotted). Figures without a radius are unchanged. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-12b | Claude Sonnet 5.5 (Anthropic) | Repair: a patch had been applied twice; removed the second, identical copy of `_select_sites`, `select_data_sites` and `_plot_data_by_site`, of the `DEFAULT_COMP_COLORS` / `_PANEL_KEY` / `_PANEL_TITLE` constants and of doubled docstring text. No change in behaviour. AI-generated; review before production use. |
| 2026-12-13 | Claude Sonnet 5.5 (Anthropic) | `plot_data_ensemble`: legend names original and perturbed data (`layout="site"`: one entry per component and data set, drawn like its curve, two columns; `"sample"`: extra solid / dashed entries); new `orig_label` / `pert_label`. `plot_model_slices`: new slice-spec key `model_file` (that panel shows another model on the same mesh); slice geometry computed once per plane. New `compare_panel_slices(slices, model_files, labels) -> (panels, nrows, ncols)`. Figures without `model_file` unchanged (checked on a synthetic mesh). Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-13 | Claude Sonnet 5.5 (Anthropic) | `plot_data_ensemble`: if the files of all selected members are byte-identical to the original (data not perturbed), only the original data are drawn and named (errors shown if either `show_errors_*` asks for them). Before, the same curves were drawn twice and labelled as perturbed. Tested on synthetic data only. AI-generated; review before production use. |
