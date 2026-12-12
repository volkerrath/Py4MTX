# femtic_ens_plot_bh.py

Borehole profiles of a FEMTIC ensemble, drawn from the results `.npz` of
`femtic_ens_post.py`.

Resistivity-depth profiles at vertical "boreholes" (`MOD_BH`): ensemble
statistics (mean / median / percentiles / sigma pairs), all members
(`"ensemble"` lines), a density heat map of the members (`"heatmap"`), the best
member and an optional reference model. If `femtic_ens_post.py` ran with
`ENS_MODEL_SOURCE = "both"`, the perturbed models of the same members are
drawn next to the converged ones on one common colour scale.

Nothing is recomputed: the element search is done once per borehole on the
mesh (`MOD_MESH`), the values are looked up in the stored ensemble. Needed on
disk besides the `.npz`: the mesh and one resistivity block file for the region
structure (by default the best member's own file recorded in the `.npz`;
`TEMPLATE_BLOCK` replaces it).

Since 2026-11-08 this is a separate script; the code was step (9) of
`femtic_ens_post.py`. Sampling (`femtic.sample_boreholes`, `BoreholeMesh`,
`heat_scale_*`) and drawing (`femtic_viz.plan_borehole_figures`,
`draw_borehole_figures`, `plot_boreholes`) moved to the modules; this script
holds the settings and the glue.

**One change in behaviour:** the default bottom of a profile (`z_bot`) is now
`MOD_ZLIM[1]` (else 20 km), not the region of interest derived from the sites
as in the old combined script. Entries that need another depth set `z_bot`.

---

## Workflow

```
<PREFIX>_results.npz  (femtic_ens_post.py)
        |
        v
  fem.read_ensemble_results, template block, origin / sites
        |
        v
  fem.sample_boreholes   element search per borehole (BoreholeMesh), values
        |                for avg / med / percentiles / members / best / ref
        v
  fviz.plan_borehole_figures -> fviz.draw_borehole_figures
        |
        +--> <MOD_BH_FILE>.<fmt>          figures
        +--> <MOD_BH_FILE>.npz            profiles (MOD_BH_NPZ)
        +--> <MOD_BH_FILE>_perturbed.npz  ("both" results files)
        +--> MOD_BH_HEAT_SCALE_FILE       JSON colour scale (optional)
```

---

## Configuration parameters

Defaults in the tables are the documented defaults; the UPPERCASE user section of
the script holds the values currently set. Every setting has a `#:` comment
there with the full text.

### Input

| Parameter | Type | Description |
|---|---|---|
| `ENSEMBLE_DIR` | str | Ensemble directory; `templates/mesh.dat`, `templates/site.dat` etc. are looked up here. |
| `ENSEMBLE_PREFIX` | str | `ENSEMBLE_PREFIX` of `femtic_ens_post.py`, **including** the suffix it added for `ENS_MODEL_SOURCE = "perturbed"` or for a random subsample (`ENS_SUBSAMPLE_N`). Names the results file and the figures. |
| `RESULTS_DIR` | str | Where `femtic_ens_post.py` wrote its results; the figures go here as well. |
| `ENSEMBLE_RESULTS` | str | The results `.npz`; default `RESULTS_DIR + ENSEMBLE_PREFIX.upper() + "_results.npz"` (same rule as in `femtic_ens_post.py`). |
| `NPZ_PREFIX` | str or None | Key prefix inside the `.npz`. `None` = detect (the file's only ensemble). Set it if the file holds several ensembles. |
| `TEMPLATE_BLOCK` | str or None | Resistivity block file that supplies header / region structure / flag columns. `None` = the best member's block file recorded in the `.npz`. Only its structure is used: all values come from the stored vectors. Set it when the member directories are gone or the results were moved: any resistivity block file of this ensemble (same mesh, same free regions) will do, e.g. a copy of the starting model. |
| `ENS_PERTURBED_FILE` | str | Name of the perturbed reference file inside each member directory; only written into the header of the perturbed-profile file (the results file stores the name too, and that one wins). |
| `ENS_MODEL_SOURCE` | str | `"auto"` (default), `"converged"`, `"perturbed"` or `"both"`: which models of the results file are drawn. `"auto"` = whatever the file holds, as before. `"converged"` = the converged models only (the perturbed ones of a `"both"` file are left out). `"perturbed"` = the perturbed models only; from a `"both"` file they are drawn alone, with mean, median and percentiles computed from them, the figure title is tagged "(perturbed reference)" and all outputs get `ENS_PERTURBED_SUFFIX` appended to `MOD_BH_FILE`; the sensitivity, bootstrap and SimRC statistics of the file belong to the converged models and are not available then. `"both"` = both together; the file must have been written with `ENS_MODEL_SOURCE = "both"`. A choice the file cannot give stops the script with a message. |
| `ENS_PERTURBED_SUFFIX` | str | `"_perturbed"`. Suffix of the files of the perturbed models: `<MOD_BH_FILE><suffix>.npz`, the perturbed figure with `MOD_BH_HEAT_FIGURE = "separate"`, and every output of `ENS_MODEL_SOURCE = "perturbed"` taken from a `"both"` file. Keep it equal to the value in `femtic_ens_post.py`. |

### Mesh, ocean and plot format

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_MESH` | str | `<ENSEMBLE_DIR>/templates/mesh.dat` | Tetrahedral mesh. |
| `MOD_MESH_SWAP_XY` | bool / None | `True` | Swap of the first two node-coordinate columns when the mesh is read (`femtic.read_femtic_mesh`). `mesh.dat` holds x = northing, y = easting; the plots, sites and slice positions use x = easting, y = northing, so `True` (default) gives the right orientation. `False` draws the model transposed (NNE structures appear as ENE) and is only for meshes already written as x = easting, y = northing; `None` = leave femtic's module default (no swap). |
| `MOD_OCEAN` | bool / None | `None` | Ocean flag; must match the inversion. `None` = auto. |
| `MOD_AIR_RHO`, `MOD_OCEAN_RHO` | float | `1.0e9`, `0.25` | Sentinel resistivities (Ohm.m) of air / ocean cells; ocean cells are drawn at `MOD_OCEAN_RHO`, air is a gap. |
| `MOD_PLOT_FORMAT` | list of str | `["pdf"]` | File extensions; one figure file per entry. |

### Profile defaults and fonts

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_ZLIM` | list or None | `None` | Default bottom of a profile (`z_bot` of a `MOD_BH` entry), `[zmin, zmax]` km, only zmax is used. `None` = 20 km. |
| `MOD_CLIM` | list or None | `[0.0, 4.0]` | `[log10_min, log10_max]` Ohm.m: resistivity range of the profile panels (default `xlim`). |
| `MOD_DPI` | int | `400` | Figure DPI. |
| `MOD_DEPTH_KM` | bool | `True` | Depth axis in km (`False`: m). |
| `MOD_TICK_FONTSIZE`, `MOD_LABEL_FONTSIZE`, `MOD_TITLE_FONTSIZE` | int | `16`, `16`, label + 10 | Axis annotation, label and figure title sizes. |
| `MOD_TITLE` | str, None or False | `"auto"` | Figure title. `"auto"` = `<ensemble directory name>  <ENSEMBLE_PREFIX>` (as before); `None`, `False` or `""` = **no title**; a string = used as given (`{prefix}`, `{dir}` are filled in; text with other braces is used as it stands). The tag `(converged | perturbed reference)` of a figure that shows both model sources is still appended to a title, not to "no title". The panel titles (borehole name, position) are not affected. Needs the `femtic_viz.py` of 2026-11-09. |
| `MOD_PANEL_TITLES` | bool | `True` | Titles of the borehole panels (name and position). `False` = none. `MOD_TITLE` also accepts a dict `{"default": spec}` (one figure title). |
| `MOD_SHOW_IN_SPYDER` | bool | `True` | Also display saved figures inline when running inside Spyder. |

### Geographic / UTM origin and sites

Needed for `x`/`y` given as `"utm"` / `"latlon"` and for `sites`.

| Parameter | Description |
|---|---|
| `MOD_ORIGIN_METHOD` | `"box"` (bounding-box midpoint) / `"average"` / `None` (use literal values). |
| `MOD_UTM_ORIGIN_LAT/LON/E/N` | Manual override (LAT / LON in degrees, E / N in UTM **km**); ignored when `MOD_ORIGIN_METHOD` estimates from `MOD_SITE_DAT`. |
| `MOD_UTM_ZONE_OVERRIDE` | Force a specific UTM zone string; `None` = auto-detect. |
| `MOD_DISPLAY_COORDS` | `"model"` / `"utm"` / `"latlon"`; the coordinates shown in the panel titles. |
| `MOD_SITE_DAT` | Path to the `site.dat` CSV (`mt_make_sitelist.py`); source of `sites` in `MOD_BH` and of the origin estimate. |

### Reference model (optional)

A reference model drawn as a dashed line (`"reference model"`) in every
borehole panel: e.g. a deterministic inversion, the prior/starting model or a
published model. It is a resistivity block file on the **same mesh** as
`MOD_MESH`; its region structure may differ from the members'. With the usual
setting `MOD_REF_FILE = ENSEMBLE_DIR + "/templates/referencemodel.dat"` it is
the **base (unperturbed) reference**, not a member's perturbed
`referencemodel.dat`.

| Parameter | Default | Description |
|---|---|---|
| `MOD_REF_FILE` | `None` | Block file of the reference model; `None` = off. A missing file, or one whose element count differs from `MOD_MESH`'s, switches the reference off with a printed message; the run continues. |
| `MOD_REF_BH` | `True` | Add the reference profile to every `MOD_BH` panel. |
| `MOD_REF_LABEL` | `"reference model"` | Legend entry; `None` = none. |

In `MOD_BH`, the reference line is added last (drawn on top) unless the entry
has `ref=False`; listing `"ref"` in an entry's `what` chooses its position and
forces it on even when `MOD_REF_BH` is `False`. Its style is
`MOD_BH_STYLE["ref"]` (default black, `lw=2.2`, dashed). Reference values are
sampled in the same elements as the ensemble lines, with air as gaps and ocean
cells at `MOD_OCEAN_RHO`.

### Borehole profiles (`MOD_BH`)

1-D resistivity-depth profiles through the ensemble at one or more vertical
"boreholes": ensemble statistics, every member (drawn semi-transparent),
a density **heat map** of the ensemble (`"heatmap"`), and/or the best member,
one panel per borehole. `MOD_BH` is a list of dicts in the same spirit as
`MOD_SLICES`; an empty list (`MOD_BH = []`) draws nothing.

| Key | Meaning |
|---|---|
| `name` | Panel title and key in the `.npz` (spaces become `_`). Required. |
| `x`, `y` | Horizontal position. Plain float = model-local **km**; `(value, "utm")` = UTM **km** in the mesh zone; `(value, "latlon")` = decimal degrees (x = longitude, y = latitude). Both must carry the same tag. Required unless `sites` is given. |
| `sites` | Instead of `x`/`y`: `"all"` (every site in `MOD_SITE_DAT`) or a list of site names. The entry is a template, expanded to one borehole per site (named after the site) with all its other keys (`z_top`, `z_bot`, `dz`, `what`, `alpha`, `xlim`, `style`) applied to each. Site UTM coordinates are used, so it needs `MOD_SITE_DAT` and a resolvable UTM origin. Names are made unique (`S1`, `S1_2`, ...) because they key the `.npz`. |
| `n_random`, `seed` | With `sites`: use only `n_random` sites drawn at random (without replacement) from the selected ones. `seed` (int) makes the draw reproducible; `None` (default) draws afresh each run. The chosen names are printed. |
| `z_top` | Float km (z down, model datum) or `"surface"` (default) = top of the first non-air element at (x, y); offshore that is the sea surface, so give a float to start at the sea floor. Resolved to about dz/5. |
| `z_bot` | Float km. Default `MOD_ZLIM[1]` if set, else 20 km. (There is no region-of-interest default in this script; the old combined script derived it from the sites.) |
| `dz` | Sampling interval, km. Default 0.05. |
| `what` | List of items to draw, in drawing order: `"avg"` (ensemble mean of log10 rho), `"med"`, `"percentiles"` (one line per `PERCENTILES` level), single percentile keys (`"p50"`, `"p15_9"`, ... as in `MOD_STATS_WHAT`), `"sigma1"` / `"sigma2"` (the 1- / 2-sigma quantile pairs P15.87 / P84.13 and P2.28 / P97.72 of the members in log10 rho, two lines each, computed directly, so independent of `PERCENTILES`), `"ensemble"` (all accepted members), `"heatmap"` (density heat map of the members, always drawn at the bottom; see "Heat map" below), `"isolines"` (the same density as contour lines instead of the colour image, an alternative to `"heatmap"` and `"ensemble"`; see "Isolines" below), `"best"` (best-nRMS member), `"ref"` (the reference model, `MOD_REF_FILE`; added automatically as the last item when `MOD_REF_BH` is `True`). Default `["avg", "percentiles"]`. Unknown names are reported and skipped. |
| `ref` | `False` switches the automatic reference line off for this entry (when `MOD_REF_BH` is `True`). Default `True`. |
| `alpha` | Opacity (0..1) of the `"ensemble"` lines. Default `MOD_BH_ALPHA`. Only used when `"ensemble"` is in `what`. |
| `xlim` | `[rho_min, rho_max]` in Ohm.m for this panel (default `MOD_BH_XLIM`). With `"heatmap"`: also the range of the bins. |
| `heat_bins` | Bins of the `"heatmap"` (and `"isolines"`) of this entry: an int (equal bins in log10 rho across the panel's x range) or an increasing list of log10(rho) bin edges. Default `MOD_BH_HEAT_BINS`. |
| `iso_levels`, `iso_smooth` | Levels and smoothing of the `"isolines"` of this entry. Default `MOD_BH_ISO_LEVELS` / `MOD_BH_ISO_SMOOTH`. |
| `per_decade`, `z_first` | Log-spaced sampling for a logarithmic depth axis (`MOD_BH_DEPTH_SCALE = "log"`): `per_decade` = int levels per decade of depth below `z_top`, starting `z_first` km below it (default 0.0001 = 0.1 m) down to `z_bot`; replaces `dz` for this entry (`dz` is then only the scan step of `z_top = "surface"`). |
| `style` | Per-entry style overrides, keyed like `MOD_BH_STYLE`, e.g. `dict(avg=dict(color="navy", lw=3))`. |

Median and 1-sigma quantiles over a faint ensemble (the default entry);
items are drawn in the order of `what` and `"ensemble"` is always at the
bottom, so list it first:

```python
MOD_BH = [
    dict(sites="all", n_random=6, seed=1, z_bot=5.0,        # 6 random sites
         what=["ensemble", "med", "sigma1"], alpha=0.05),
    dict(sites="all", z_bot=5.0, what=["avg", "ensemble"], alpha=0.1),  # one panel per site
    dict(name="BH-1",
         x=(-70.868025, "latlon"), y=(-16.363436, "latlon"),
         z_top="surface", z_bot=4.0, dz=0.05,
         what=["avg", "percentiles", "ensemble"], alpha=0.15),
    dict(name="BH-2", x=2.0, y=-3.0, z_top=0.0, z_bot=6.0,
         what=["med", "p15_9", "p84_1", "best"]),
    dict(sites=["SITE01", "SITE07"], z_bot=5.0, xlim=[1.0, 1.0e4],      # heat map
         what=["heatmap", "med", "sigma1"]),                            # + lines on top
]
```

Global settings:

| Parameter | Default | Description |
|---|---|---|
| `MOD_BH_FILE` | `<dir><prefix>_boreholes` | Output path without extension; one figure per `MOD_PLOT_FORMAT` entry. |
| `MOD_BH_NPZ` | `True` | Also write `<MOD_BH_FILE>.npz`. |
| `MOD_BH_ALPHA` | `0.15` | Default opacity of the ensemble lines. |
| `MOD_BH_XLIM` | `None` | x range in Ohm.m (log axis). `None` = `10**MOD_CLIM`, shared with the slice figures; auto if `MOD_CLIM` is `None` too. |
| `MOD_BH_PANEL_SIZE` | `[10.0, 15.0]` | Panel width, height in cm. |
| `MOD_BH_NCOLS` | `None` | Panel columns; `None` = up to 4. |
| `MOD_BH_PER_FIG` | `None` | Maximum panels per figure; further figures get `_01`, `_02`, ... suffixes. Useful with `sites`. `None` = all in one. |
| `MOD_BH_SHARE_DEPTH` | `True` | One common depth range (union over all entries) for all panels. |
| `MOD_BH_LEGEND_LOC` | `"lower right"` | Legend position; `None` = no legend. |
| `MOD_BH_STYLE` | see script | Line style per item: `"avg"`, `"med"`, `"best"`, `"ensemble"`, `"percentiles"` (all percentile lines), one percentile key, or `"sigma1"` / `"sigma2"` (both lines of the pair; defaults navy dashed / steelblue dotted). Any Matplotlib `Line2D` keyword; `"percentiles"` may carry `"cmap"` (default `"viridis"`) to colour the lines by level. `"heatmap"` takes any `pcolormesh` keyword (default `dict(rasterized=True)`) and `cmap` to override `MOD_BH_HEAT_CMAP`; the colour scale itself is set by the `MOD_BH_HEAT_*` settings. |
| `MOD_BH_HEAT_BINS` | `60` | Heat map: number of equal bins in log10 rho across the panel's x range (entry `xlim`, else `MOD_BH_XLIM`, else `10**MOD_CLIM`; if none is set, the range of the member values at that borehole), or a list of log10(rho) bin edges. Per-entry `heat_bins` overrides it. |
| `MOD_BH_HEAT_NORM` | `"fraction"` | Colour scale: `"fraction"` = fraction of the members per bin (a depth level sums to 1 when all members are inside the range), `"row_max"` = every depth level scaled to its own maximum (0..1), `"pdf"` = probability density per unit log10 rho (the fraction divided by the bin width in log10 rho: independent of the bin width, integrates to 1 over a depth level whose members are all inside the range; the unit of a `log(pdf)` plot), `"count"` = number of members per bin (the fraction times the number of members; colour bar `members per bin`, integer ticks on a linear / sqrt scale; not comparable between ensembles of different size; 2026-12-02d). Anything else stops the run at start. |
| `MOD_BH_HEAT_CMAP` | `"Greys"` | Colormap of the heat map (light = few members). A single-hue light-to-dark map (`"Greys"`, `"Blues"`, `"Purples"`, ...) keeps the lines on top readable. `MOD_BH_STYLE["heatmap"]` or an entry's `style=dict(heatmap=dict(cmap=...))` overrides it; the colour bar uses the cmap of the first panel with a heat map. |
| `MOD_BH_HEAT_SCALE` | `"linear"` | Shape of the colour scale: `"linear"`, `"sqrt"` (square root: lifts low densities, keeps peaks distinguishable) or `"log"` (logarithmic between `MOD_BH_HEAT_VMIN` and `MOD_BH_HEAT_VMAX`; empty bins are left blank; 1-2-5 colour-bar ticks when the range is under 3 decades). One scale per figure. Anything else stops the run at start. |
| `MOD_BH_HEAT_VMIN` | `None` | Lower end of the colour scale. `None` = 0 (`"linear"` / `"sqrt"`) or the smallest non-zero fraction of the figure (`"log"`, which needs a value > 0). A number sets it, e.g. `0.02` for bins holding less than 2 % of the members (norm `"fraction"`). Values below it get the lowest colour, with an arrow on the colour bar; they are left blank only with `MOD_BH_HEAT_WHITE_BG = True`. |
| `MOD_BH_HEAT_VMAX` | `None` | Upper end of the colour scale (`"row_max"` is always 1). `None` = for `"linear"` / `"sqrt"` the 99th percentile of the non-zero fractions of the figure (the colour bar ends in an arrow), for `"log"` the maximum; `1.0` = full range. |
| `MOD_BH_HEAT_CBAR` | `True` | Draw the shared colour bar of the heat map (one per figure). |
| `MOD_BH_HEAT_CBAR_LOCATION` | `None` | Side of the heat-map colour bar: `None` / `"panel"` = at the right of the panels (as before); `"right"`, `"left"`, `"top"`, `"bottom"` = at that side of the panel grid (horizontal for top and bottom). |
| `MOD_BH_HEAT_CBAR_SHRINK` | `0.6` | Length of the colour bar as a fraction of the side of the panel grid. |
| `MOD_BH_HEAT_CBAR_THICKNESS` | `None` | Thickness in cm; `None` = automatic (as before). |
| `MOD_BH_HEAT_FLOOR` | `False` | Log colour scale only: empty bins (density 0) take the lowest colour of the scale instead of staying blank, so the whole panel is filled (air / outside the mesh stays blank). No effect on a `"linear"` / `"sqrt"` scale, which always colours the empty bins; ignored with `MOD_BH_HEAT_WHITE_BG = True`. |
| `MOD_BH_HEAT_WHITE_BG` | `False` | White background on **any** colour scale (linear, sqrt, log): empty bins (density 0) and bins below `MOD_BH_HEAT_VMIN` are left blank, so the white axes background shows instead of the lowest colour. Takes precedence over `MOD_BH_HEAT_FLOOR`. With `MOD_BH_HEAT_VMIN = None` only the empty bins are blank; set a `MOD_BH_HEAT_VMIN` (e.g. `0.01` with norm `"pdf"`) to blank the sparse tails as well. (2026-12-02c) |
| `MOD_BH_HEAT_CBAR_LOG10` | `False` | Log colour scale only: colour bar ticks and label in log10 of the values (-2.5, -2, ... 0; label `log(pdf)` with `MOD_BH_HEAT_NORM = "pdf"`). The colours do not change. |
| `MOD_BH_X_LOG10` | `False` | Resistivity axis labelled 0, 1, 2 ... (log10 of Ohm.m), label `log10 resistivity (Ohm.m)`. The axis itself stays logarithmic, so `MOD_BH_XLIM`, `xlim` and the markers stay in Ohm.m. |
| `MOD_BH_DEPTH_SCALE` | `"linear"` | `"log"` = depth below the top of each profile on a logarithmic axis (the level at the top cannot be shown; marker depths become depths below the top). Use it with log-spaced profiles: entry keys `per_decade` / `z_first`. |
| `MOD_BH_ISO_LEVELS` | `None` | Isolines (`"isolines"` in `what`): `None` = 5 levels equally spaced on the colour scale (rounded to two significant figures; log-spaced with `MOD_BH_HEAT_SCALE = "log"`), an int N = N such levels, a list = these levels in the units of the heat map (fraction of the members per bin; with `MOD_BH_HEAT_NORM = "row_max"` fractions of the per-depth maximum; with `"count"` numbers of members). A level above the largest density of a panel draws nothing there (a note is printed). |
| `MOD_BH_ISO_CMAP` | `"viridis"` | Colormap that colours the isolines by level on the colour scale of the figure; the colour bar (`MOD_BH_HEAT_CBAR`, `MOD_BH_HEAT_CBAR_LOCATION`, ...) then belongs to the isolines and is ticked at the levels. `None` = black lines (use `MOD_BH_ISO_LABELS`). In a panel that also draws a `"heatmap"` the lines are black unless `MOD_BH_STYLE["isolines"]` names a `cmap` or a `color`. |
| `MOD_BH_ISO_SMOOTH` | `0.0` | Gaussian smoothing of the density before contouring, in cells: a number or `(depth, resistivity)`, e.g. `(0, 1)`. `0` = none. Peaks are lowered by smoothing, so the levels refer to the smoothed density; the heat map and the `.npz` always hold the raw histogram. Needs scipy. |
| `MOD_BH_ISO_LABELS`, `MOD_BH_ISO_LABEL_FMT` | `False`, `"%.2g"` | Write the level on the isolines, and its format. |
| `MOD_BH_HEAT_SHARE_SCALE` | `False` | `False` = one colour scale per figure (the default, as before). `True` = ONE scale for ALL figures of the run (every `MOD_BH_PER_FIG` chunk, converged and perturbed): the automatic `MOD_BH_HEAT_VMAX` is taken over all of them. With `ENS_MODEL_SOURCE = "both"` the converged and the perturbed heat maps of one figure always share the scale. See "Sharing the colour scale" below. |
| `MOD_BH_HEAT_FIGURE` | `"combined"` | Results file written with `ENS_MODEL_SOURCE = "both"` only. `"combined"` = converged and perturbed panel of each borehole side by side in one figure (`2 x MOD_BH_NCOLS` columns), one colour bar. `"separate"` = one figure per source (`<MOD_BH_FILE>` and `<MOD_BH_FILE>_perturbed`), same scale. |
| `MOD_BH_HEAT_SCALE_FILE` | `None` | JSON file that saves / reuses the colour scale across runs (same format as `BOREHOLE_HEAT_SCALE_FILE` of `femtic_ens_plot.py`); `None` = off. Values read from it replace `MOD_BH_HEAT_SCALE` / `_NORM` / `_VMIN` / `_VMAX` / `_CMAP` and, if it holds `"edges"`, the bins of every heat map. |
| `MOD_BH_HEAT_SCALE_IO` | `"auto"` | `"auto"` = read `MOD_BH_HEAT_SCALE_FILE` if it exists, else write it (one setting serves the first and every later run); `"read"` = read it, stop if missing; `"write"` = always (over)write it. |

Shared with the slice figures: `MOD_PLOT_FORMAT`, `MOD_DPI`, `MOD_CLIM`
(x range), `MOD_TICK_FONTSIZE` / `MOD_LABEL_FONTSIZE` / `MOD_TITLE_FONTSIZE`,
`MOD_DEPTH_KM`, `MOD_DISPLAY_COORDS` (panel-title coordinates),
`MOD_OCEAN` / `MOD_OCEAN_RHO`, `MOD_MESH`, and the UTM-origin resolution of
step (5) (needed for `"utm"` / `"latlon"` positions).

#### Radius average / median (2026-12-12)

The mean and / or median resistivity within a radius of the borehole, drawn
level by level next to the profile. Off by default.

```python
MOD_BH_RADIUS = 1.0                  # km, every borehole; None or 0 = off
MOD_BH_RADIUS_STAT = ["avg", "med"]  # or ["med"] / ["avg"]
# or per borehole (wins over the settings above):
MOD_BH = [dict(sites="all", z_bot=4.0, radius=0.5, radius_stat="med")]
```

| Setting | Default | Meaning |
|---|---|---|
| `MOD_BH_RADIUS` | `None` | radius of a horizontal disc, km |
| `MOD_BH_RADIUS_STAT` | `["avg", "med"]` | `"avg"` = mean of log10 rho (geometric mean), `"med"` = median |
| `MOD_BH_RADIUS_POINTS` | `500` | points spread evenly by area over the disc |
| `MOD_BH_RADIUS_MIN_FRAC` | `0.25` | a level is blank if less than this fraction of the points is in the ground |

- Entry keys `radius` (km; `None` / `0` = off) and `radius_stat`; `"rad_avg"` /
  `"rad_med"` in `what` choose the statistics and their drawing order.
- The disc is **horizontal**: all points at the same model-datum depth, not at
  the same depth below the local surface.
- Area-weighted, independent of how finely the mesh is divided. For a sharp
  boundary crossing the disc the area fraction is good to about 1 % with 500
  points.
- Air and points outside the mesh are left out. Fixed regions, ocean included,
  count with their fixed value, as in the profile itself.
- The profile starts at the borehole's own `z_top`; ground higher than that
  elsewhere in the disc is not used.
- Line styles: `MOD_BH_STYLE["rad_avg"]` / `["rad_med"]` (green, solid /
  dash-dot). With all boreholes on one axes (`shared`) the lines take the
  borehole's colour and a solid mean is drawn dotted.
- Radii are km: a value above 1000 stops with `fem.KmUnitError`, smaller values
  meant as metres cannot be recognised.
- **Ensemble:** the disc statistic is taken for every member first; `"avg"` is
  then the mean of the member means, `"med"` the median of the member medians.
  It is not a statistic of all points and members pooled. Perturbed models
  (`"both"`) are treated the same way.
- `.npz`: `rad_avg_<name>`, `rad_med_<name>` (Ohm.m), `rad_n_<name>` (points
  used per level), `ensemble_rad_avg_<name>` / `ensemble_rad_med_<name>`
  (members x levels, for the spread of the areal value across the ensemble);
  header keys `radius_km`, `radius_n_points`, `radius_min_frac`.

#### Heat map

`"heatmap"` in `what` shows the whole ensemble as a density image: at every
depth level the log10 resistivities of the members are histogrammed
(`MOD_BH_HEAT_BINS` bins) and drawn with `pcolormesh` behind all other items
(depth axis down, log resistivity axis). It sits on a single colour scale per
figure, with one colour bar; the colormap is taken from the first panel that
draws a heat map. It can be used alone or combined with any other item, e.g.
`what=["heatmap", "med", "sigma1"]` (lines on top of the image) or
`["heatmap", "ensemble"]`.

Colour scale examples (settings at the top of the script):

```python
MOD_BH_HEAT_SCALE = "log"       # logarithmic colours, empty bins blank
MOD_BH_HEAT_VMIN = 0.05         # bins with < 5 % of the members: lowest colour
MOD_BH_HEAT_CMAP = "Blues"      # single-hue colormap
MOD_BH_HEAT_NORM = "row_max"    # or scale every depth to its own maximum
```

- **What a cell means.** With `MOD_BH_HEAT_NORM = "fraction"` the colour is
  the fraction of the valid members whose resistivity at that depth falls into
  the bin. This is comparable between depths and boreholes. `"row_max"`
  rescales each depth to its most populated bin and shows the shape of broad
  distributions better. `"count"` shows the number of members per bin (whole
  numbers; with a log scale the colours start at 1 member; `MOD_BH_HEAT_VMIN`
  / `MOD_BH_HEAT_VMAX` and the isoline levels are then numbers of members, e.g.
  `MOD_BH_HEAT_VMIN = 2` leaves bins with fewer than 2 members blank with
  `MOD_BH_HEAT_WHITE_BG = True`). Counts depend on the ensemble size; use
  `"fraction"` or `"pdf"` to compare ensembles of different size.
- **Range.** The bins span the panel's x range, so what you see is exactly
  what is binned. Members outside that range are not drawn (e.g. ocean cells
  at 0.25 Ohm.m with an x range of 1 ... 1e4 Ohm.m), but still count in the
  denominator, so such a level sums to less than 1 and ocean levels stay empty
  instead of piling up in the first bin. Widen `xlim` to see them.
- **Air / outside the mesh** are blank (NaN rows), as for the lines.
- **Colour scale.** `MOD_BH_HEAT_SCALE` (`"linear"` / `"sqrt"` / `"log"`),
  `MOD_BH_HEAT_VMIN` and `MOD_BH_HEAT_VMAX` set the scale of the whole figure;
  `MOD_BH_HEAT_CMAP` the colormap. Values outside an explicit range get the end
  colours and an arrow on the colour bar. On a log scale the empty bins (and
  the air) are blank, so the colours only show where members are.
- **Auto colour maximum.** Levels in which every member has the same value
  (the ocean, other fixed regions) have fraction 1 and would flatten the rest of
  the image on a linear scale, so `MOD_BH_HEAT_VMAX = None` uses the 99th
  percentile of the non-zero fractions (`"linear"` / `"sqrt"`) and marks the
  clipped end with an arrow on the colour bar; a log scale shows the whole range.
- **Cost.** The members are sampled once per borehole (one array lookup each),
  as for `"ensemble"`; the histogram is one `bincount` per borehole.
- **Export.** The `.npz` gets `heat_<name>` (`n_levels x n_bins` fractions,
  independent of `MOD_BH_HEAT_NORM`) and `heat_edges_<name>` (log10 Ohm.m bin
  edges). `"ensemble"` lines are only drawn / exported when `"ensemble"` is in
  `what`.
- An invalid `heat_bins` is reported and only that entry's heat map is skipped.

#### log(pdf) density plot

The heat map can be drawn as a probability-density image like the published
ensemble figures: colour = log10 of the pdf, viridis, red quantile lines, a
black median line, resistivity labelled in log10 units, depth on a log axis.
With `ENS_MODEL_SOURCE = "both"` the converged and the perturbed models of the
ensemble stand side by side on one colour bar (`"combined"`, as for every
heat-map figure).

```python
MOD_BH = [dict(sites="all", z_top="surface", z_bot=100.0,
               what=["heatmap", "med", "sigma1"], xlim=[0.1, 1.0e6],
               per_decade=10)]            # log-spaced levels below the top
MOD_BH_HEAT_NORM = "pdf"                  # per unit log10 rho, not per bin
MOD_BH_HEAT_SCALE = "log"
MOD_BH_HEAT_CMAP = "viridis"
MOD_BH_HEAT_FLOOR = True                  # empty bins in the lowest colour
MOD_BH_HEAT_CBAR_LOG10 = True             # ticks -2.5 ... 0, label log(pdf)
MOD_BH_HEAT_VMIN = 0.0025                 # lower end of the colour scale (log10: -2.6)
MOD_BH_HEAT_BINS = 60
MOD_BH_X_LOG10 = True                     # resistivity axis 0, 1, 2 ...
MOD_BH_DEPTH_SCALE = "log"                # depth below the top, log axis (optional)
MOD_DEPTH_KM = False                      # depth in m
MOD_BH_NCOLS = 1
MOD_BH_LEGEND_LOC = None
```

The lower end of the colour scale (`MOD_BH_HEAT_VMIN`) is in pdf units; by
default it is the smallest non-zero density of the figure (one member in a bin).
The colours are those of `MOD_BH_HEAT_SCALE = "log"`; `MOD_BH_HEAT_CBAR_LOG10`
and `MOD_BH_X_LOG10` only change the labels. The `.npz` still holds the
fractions. Without `MOD_BH_DEPTH_SCALE = "log"` the depth axis is linear in the
model datum as before; a log axis shows depth below the top of the profile and
drops the level at the top itself.

A white background with a linear colour scale, colour bar and depth axis
(regular depth sampling with the entry key `dz`, in km):

```python
MOD_BH = [dict(sites="all", z_top="surface", z_bot=3.0, dz=0.05,
               what=["heatmap", "med", "sigma1"])]
MOD_BH_HEAT_NORM = "pdf"
MOD_BH_HEAT_SCALE = "linear"              # colours and colour bar linear
MOD_BH_HEAT_CBAR_LOG10 = False            # (needs the log scale anyway)
MOD_BH_HEAT_WHITE_BG = True               # empty bins blank, any colour scale
MOD_BH_HEAT_VMIN = None                   # or e.g. 0.1: sparse bins blank too
MOD_BH_DEPTH_SCALE = "linear"
```

Without `MOD_BH_HEAT_WHITE_BG` a linear scale draws the empty bins in the
lowest colour of the colormap (dark purple for viridis), whatever
`MOD_BH_HEAT_FLOOR` says. Bins that hold a single member are not empty: with
`MOD_BH_HEAT_VMIN = None` they stay in the (dark) lowest colours; a
`MOD_BH_HEAT_VMIN` above their density blanks them.

#### Isolines

`"isolines"` in `what` draws the same density as contour lines instead of
the colour image. At every depth level the log10 resistivities of the members
are histogrammed exactly as for the heat map (`MOD_BH_HEAT_BINS` / `heat_bins`,
the bin edges of a colour-scale file, `MOD_BH_HEAT_NORM`), so the levels are
read in the same units as the colour bar of the heat map and the two can be
compared directly; the `.npz` holds the same `heat_<name>` arrays. The three
ways to show an ensemble -- `"heatmap"`, `"isolines"` and the member curves
`"ensemble"` -- are alternatives and may also be combined, e.g.
`what=["isolines", "med", "sigma1"]` or `["heatmap", "isolines", "med"]`.
Isolines are drawn in the order of `what` (above the heat map, below the
statistics lines).

By default the lines are coloured by level (`MOD_BH_ISO_CMAP`) on the colour
scale of the figure (`MOD_BH_HEAT_SCALE`, `_VMIN`, `_VMAX`, the scale file) and
the colour bar shows that scale with ticks at the levels. With a `"heatmap"`
in the same panel they are black and the colour bar stays that of the image.
`MOD_BH_STYLE["isolines"]` takes `Axes.contour` keywords (`lw`, `ls`, `color`,
`cmap`, `alpha`, ...). A one-colour set gets the legend entry "density
isolines".

```python
MOD_BH = [dict(sites="all", z_bot=4.0, what=["isolines", "med", "sigma1"],
               xlim=[1., 10000.], iso_levels=[0.05, 0.1, 0.2, 0.4])]
MOD_BH_ISO_SMOOTH = (0, 1)      # one bin along resistivity
MOD_BH_ISO_LABELS = True        # write the levels on the lines
```

Notes: contours are computed on the bin centres, so a density that peaks in
the outermost bin leaves open lines at the edge of the range. The histogram of
a small ensemble is rough (region-wise constant models give straight vertical
runs); `MOD_BH_ISO_SMOOTH` smooths it before contouring. `femtic_mod_plot_bh.py`
(single models) has no density and ignores `"isolines"` with a note.

#### Sharing the colour scale

Colours of two heat maps are only comparable if the **bins** (bin width changes the fractions), the **colour limits** and the **colormap** agree. The defaults leave every figure on its own scale (output unchanged). To compare:

- **Converged and perturbed in one run:** a results file written with `ENS_MODEL_SOURCE = "both"`; both ensembles of a figure are binned on the same edges and share one scale (see above).
- **All figures of a run** (e.g. many sites over several `MOD_BH_PER_FIG` chunks): `MOD_BH_HEAT_SHARE_SCALE = True`. For identical bins in every borehole give an `xlim` (or `MOD_BH_XLIM` / `MOD_CLIM`) and an integer `heat_bins`, or a list of edges; without an `xlim` the bins follow each borehole's own value range.
- **Across runs** (a converged and a perturbed run, other ensembles, `femtic_ens_plot.py`): `MOD_BH_HEAT_SCALE_FILE`. The first run writes the resolved scale, every later run with the same setting reads it:

```python
MOD_BH_HEAT_SCALE_FILE = RESULTS_DIR + "heat_colorscale.json"
MOD_BH_HEAT_SCALE_IO = "auto"       # first run writes, later runs read
```

The file is plain JSON; every key is optional (a missing or `null` key keeps this run's `MOD_BH_HEAT_*` value), so a hand-written file with just `vmax` works:

```json
{"scale": "sqrt", "norm": "fraction", "vmin": 0.0, "vmax": 0.35, "cmap": "Greys",
 "edges": [0.0, 0.1, 0.2, 0.3, 0.4], "info": {"note": "ignored when reading"}}
```

`edges` are log10(Ohm.m) bin edges; `info` is ignored. When a file is read it applies to all heat maps of the run and the read is logged. Notes: a `cmap` set in `MOD_BH_STYLE["heatmap"]` or an entry's `style` still wins over the file's; the file is written only if there is a single scale for the run (`MOD_BH_HEAT_SHARE_SCALE = True`, or all profiles in one figure; otherwise a message says so), and `"edges"` only if all heat maps use the same bins; a missing file with `"read"`, or an invalid one (unknown `scale` / `norm`, negative `vmin`, `"log"` with `vmin <= 0`, unsorted `edges`), stops the run with a message.

Notes:

- **Depth convention:** z is positive downward, as everywhere in FEMTIC. The
  vertical axis increases downward and is labelled depth; values are model z,
  so levels above the datum (topography, `z_top` above sea level) are
  negative. `z_top`, `z_bot` and the figure axis use the same convention.
- Statistics are formed in log10(rho) space and shown in Ohm.m, so `"avg"`
  is the geometric mean, exactly as in the slice panels.
- Air and levels outside the mesh are gaps (NaN). Ocean cells show
  `MOD_OCEAN_RHO` when region 1 is an ocean block; other fixed regions keep
  their template value.
- The tetrahedron containing each level is found once per borehole (exact
  barycentric test, same as `fem.extract_borehole_log`), then reused for all
  statistics and all members.
- Only value-scale statistics (`avg`, `med`, percentiles) can be drawn; the
  spread and sensitivity statistics have different units.
- All members must share the region structure of the best member (as already
  assumed for the statistics block files); otherwise the block is skipped
  with a message.


---

## Output files

`<MOD_BH_FILE>.<fmt>` (one per `MOD_PLOT_FORMAT` entry) and, if `MOD_BH_NPZ`,
`<MOD_BH_FILE>.npz` with `depth_<name>` (m, z down), one array per drawn item
`<key>_<name>` (`avg`, `med`, `p50`, `best`, `ref`, ... in Ohm.m, NaN = air /
outside mesh), `ensemble_<name>` (`n_members x n_levels`, only if drawn),
`heat_<name>` (`n_levels x n_bins` fraction of the members per bin) and
`heat_edges_<name>` (`n_bins + 1` bin edges in log10 Ohm.m), both only with
`"heatmap"` or `"isolines"`, and a JSON `header` (`ensemble_source` (`"converged"` |
`"perturbed"`), member files, best member, `reference_file` (null without a
reference), percentile levels, `heat_unit`, per-borehole position, z range,
keys and `heat_bins`, and `colour_scale`: the heat-map `scale`, `norm`,
`cmap`, `vmin` / `vmax` (one number if the scale is shared by all figures,
else a list with one entry per figure) and `shared`; `null` without a heat
map). For a results file written with `ENS_MODEL_SOURCE = "both"` the same arrays for the perturbed
models are written to `<MOD_BH_FILE>_perturbed.npz` (header
`ensemble_source = "perturbed"`; the heat maps of both files use the same
`heat_edges_<name>`).


The settings of the run are written to `femtic_ens_plot_bh_summary.md` in `ENSEMBLE_DIR`,
followed by the contents of the results `.npz` that was read (every key with shape, type
and meaning). The same list is printed to the console after reading (if `OUT = True`).

---

## Quick start

```bash
conda activate EM
python femtic_ens_post.py          # once: scan, compute, write the .npz
# edit ENSEMBLE_DIR, ENSEMBLE_PREFIX and the MOD_BH list in femtic_ens_plot_bh.py
python femtic_ens_plot_bh.py       # repeat as often as needed
```

Converged and perturbed models together: run `femtic_ens_post.py` with
`ENS_MODEL_SOURCE = "both"`, then this script (`MOD_BH_HEAT_FIGURE`
`"combined"` or `"separate"`). From the same `"both"` file, `ENS_MODEL_SOURCE =
"converged"` or `"perturbed"` in this script draws one of the two alone (the
perturbed one under the name `MOD_BH_FILE + ENS_PERTURBED_SUFFIX`).

---

## Relationship to other scripts

| Script | Purpose |
|---|---|
| `femtic_ens_post.py` | Writes the results `.npz` this script reads. |
| `femtic_ens_plot_slices.py` | Slice figures from the same `.npz`. |
| `femtic_data_misfit.py` | Quality control; its method `"nrms"` draws the nRMS histogram from the same `.npz`. |
| `femtic_ens_plot.py` | Superseded (2026-11-08); its heat-map colour-scale JSON format (`MOD_BH_HEAT_SCALE_FILE`) is still read and written by this script. |
| `femtic_mod_plot_bh.py` | Borehole profiles of single models ("mod" family): one block file, or a list / glob / run directories with an iteration selector, one figure per model and an optional catalog PDF. |

---

## Changelog

| Date | Author | Change |
|---|---|---|
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | Created: the borehole block (`MOD_BH`, step 9) of `femtic_ens_post.py` as a stand-alone script that reads the results `.npz` (including `<P>_ens_perturbed` for the converged-and-perturbed layout). Sampling in `femtic.py` (`sample_boreholes`, `BoreholeMesh`, `heat_scale_*`), drawing in `femtic_viz.py`. Default `z_bot` is `MOD_ZLIM[1]` (else 20 km) instead of the site-derived ROI. |
| 2026-11-09 | Claude Sonnet 5.5 (Anthropic) | New `MOD_TITLE` (figure title: auto / none / text); `BoreholeFigureOptions.suptitle = None` draws no title. Default unchanged. AI-generated; review before production use. |
| 2026-11-10 | Claude Sonnet 5.5 (Anthropic) | `MOD_MESH_SWAP_XY` now defaults to `True` (was `None`); description corrected. Without the swap the mesh is transposed relative to the borehole positions. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `MOD_PANEL_TITLES`, `MOD_BH_HEAT_CBAR_LOCATION`, `MOD_BH_HEAT_CBAR_SHRINK`, `MOD_BH_HEAT_CBAR_THICKNESS` (passed as `BoreholeFigureOptions.panel_titles` / `heat_cbar_location` / `heat_cbar_shrink` / `heat_cbar_thickness`); `MOD_TITLE` accepts `{"default": spec}`. The same settings were added to `femtic_ens_plot_bh_SV.py`. Defaults: figures unchanged (checked pixel by pixel in `plot_boreholes`). Needs the `femtic_viz.py` of the same date. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | New settings `ENS_MODEL_SOURCE` (`"auto"` = as before, `"converged"`, `"perturbed"`, `"both"`) and `ENS_PERTURBED_SUFFIX`; both were only mentioned in comments and are now defined (the suffix was fixed as `"_perturbed"`). The choice is made by `fem.select_ensemble_source()`; for `"perturbed"` from a `"both"` file the statistics are recomputed from the perturbed models. The same change is in `femtic_ens_plot_bh_SV.py`. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-11c | Claude Sonnet 5.5 (Anthropic) | Panel placement with `MOD_BH_HEAT_CBAR_LOCATION` (and `MOD_BH_HEAT_CBAR_THICKNESS`): with several rows of panels (e.g. `MOD_BH_PER_FIG = 2`, `MOD_BH_NCOLS = 1`, converged | perturbed) the x label of a row overlapped the titles of the next row and a wide empty strip was left next to the bar. Fixed in `femtic_viz.plot_boreholes` (the strip for the bar is reserved before the layout); no setting changed in this script. Needs the `femtic_viz.py` of the same date. Default (`MOD_BH_HEAT_CBAR_LOCATION = None`): figures unchanged. AI-generated; review before production use. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | **Contents of the results `.npz`.** The list of the arrays of `ENSEMBLE_RESULTS` (key, shape, type, meaning) is printed after reading (if `OUT`) and appended to `femtic_ens_plot_bh_summary.md` (`fem.print_results_contents()`, `fem.append_results_contents()`; the `femtic.py` of the same date). Nothing else changes. Tested on synthetic results files; not on your data. AI-generated; review before production use. |
| 2026-11-26d | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N` and `(value, "utm")` borehole positions (before: metres). A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only: same output as before for the same positions. AI-generated; review before production use. |
| 2026-12-02b | Claude Sonnet 5.5 (Anthropic) | **log(pdf) density plot.** New `MOD_BH_HEAT_NORM = "pdf"` (fraction per unit log10 rho), `MOD_BH_HEAT_FLOOR`, `MOD_BH_HEAT_CBAR_LOG10`, `MOD_BH_X_LOG10`, `MOD_BH_DEPTH_SCALE` (optional `"log"`: depth below the top) and the entry keys `per_decade` / `z_first` (log-spaced levels). **Changed defaults:** `MOD_BH_STYLE` `"med"` is now black (was crimson), `"sigma1"` red solid (was navy dashed), `"sigma2"` red dashed (was steelblue dotted); set the old values to get the earlier colours. Everything else keeps its default; figures without the new settings and without `"med"` / `"sigma*"` lines are byte-identical to before (checked on five synthetic cases). Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-02c | Claude Sonnet 5.5 (Anthropic) | **White background on any colour scale.** New `MOD_BH_HEAT_WHITE_BG` (`BoreholeFigureOptions.heat_white_bg`): empty bins and bins below `MOD_BH_HEAT_VMIN` are left blank. Before, a linear / sqrt scale drew empty bins in the lowest colour (`MOD_BH_HEAT_FLOOR` had no effect there), and on every scale bins below `MOD_BH_HEAT_VMIN` were drawn in the lowest colour; the comments of `MOD_BH_HEAT_VMIN` / `MOD_BH_HEAT_FLOOR` and this readme said otherwise and are corrected. Default `False`: figures unchanged. Needs `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02d | Claude Sonnet 5.5 (Anthropic) | **Colour-scale norm `"count"`.** `MOD_BH_HEAT_NORM = "count"`: members per bin (fraction x number of members, whole numbers); colour bar `members per bin` (`log10(members per bin)` with `MOD_BH_HEAT_CBAR_LOG10`), integer ticks on a linear / sqrt scale. `MOD_BH_HEAT_VMIN` / `_VMAX` and the isoline levels are then numbers of members. The profile dicts carry `n_ens`; the `.npz` still holds the fractions. Other norms and defaults unchanged. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02 | Claude Sonnet 5.5 (Anthropic) | **Density isolines.** New `what` item `"isolines"`: the density of the ensemble as contour lines, an alternative to (or on top of) `"heatmap"` and `"ensemble"`; same histogram, bins and colour scale as the heat map. New settings `MOD_BH_ISO_LEVELS`, `MOD_BH_ISO_CMAP`, `MOD_BH_ISO_SMOOTH`, `MOD_BH_ISO_LABELS`, `MOD_BH_ISO_LABEL_FMT`, entry keys `iso_levels` / `iso_smooth`, style key `MOD_BH_STYLE["isolines"]`. The `.npz` header lists `"isolines"` under the borehole keys. Needs `femtic.py` and `femtic_viz.py` of the same date. Without `"isolines"` the figures are byte-identical to before (checked on five synthetic cases). Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | **Radius average / median.** New `MOD_BH_RADIUS`, `MOD_BH_RADIUS_STAT`, `MOD_BH_RADIUS_POINTS`, `MOD_BH_RADIUS_MIN_FRAC`, entry keys `radius` / `radius_stat`, `what` items `rad_avg` / `rad_med`. Without a radius figures and `.npz` are unchanged. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
