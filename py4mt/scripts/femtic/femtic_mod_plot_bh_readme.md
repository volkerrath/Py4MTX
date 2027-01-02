# femtic_mod_plot_bh.py - README

1-D resistivity-depth logs along boreholes for single FEMTIC resistivity
models.

The settings are those of `femtic_ens_plot_bh.py` (same `MOD_*` / `MOD_BH_*`
names, same `MOD_BH` entries, lengths in km) without everything that belongs to
ensemble statistics. Several runs can be given, as in `femtic_mod_misfit.py`:
every entry is a model of its own and gets its own figure(s) and profile file.

Sister scripts:
[`femtic_mod_plot_slice.py`](femtic_mod_plot_slice_readme.md),
[`femtic_mod_plot_3d.py`](femtic_mod_plot_3d_readme.md).
Sampling: `femtic.sample_model_boreholes()`; drawing:
`femtic_viz.draw_borehole_figures()` (the routine of the ensemble script).

The defaults are those of `femtic_ens_plot_bh.py`.

AI-generated documentation (Claude Sonnet 5.5, Anthropic, 2026-11-26); review
before use.

---

## Usage

```
python femtic_mod_plot_bh.py                          # RUN_PATHS
python femtic_mod_plot_bh.py kra_rto_0 kra_rto_1      # two run directories
python femtic_mod_plot_bh.py "kra*/"                  # quote globs
python femtic_mod_plot_bh.py -w /data/ann ann_rto_orig-err_0/resistivity_block_iter10.dat
```

Command-line entries replace `RUN_PATHS`; `-w` / `--work-dir` replaces
`WORK_DIR`.

## Runs

| Setting | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `.../annecy2026/RTO/ann_rto_orig-err/` | base of relative paths; `None` / `""` = current directory |
| `RUN_PATHS` | `["ann*/"]` | run directories, block files, `results_iterN.h5` files (= the block file of that iteration) or globs |
| `ITERATION` | `"best"` | for run directories: `"best"`, `"last"`, `N`, or a list |
| `CNV_FILE` | `["femtic.cnv", "FEMTIC-DABIC.cnv"]` | convergence file; first name that exists |

`MOD_MESH`, `MOD_SITE_DAT` and `MOD_REF_FILE` are looked up per run (run
directory first, then `WORK_DIR`; absolute paths serve every run). A model that
fails is reported and skipped. Return code: `0` all models found were plotted,
`1` one failed or none was found, `2` `WORK_DIR` missing.

## Output

```
<dir>/[<OUT_PREFIX>_]<label>_<tag>_boreholes.<fmt>
<dir>/[<OUT_PREFIX>_]<label>_<tag>_boreholes.npz
```

| Setting | Default | Meaning |
|---|---|---|
| `MOD_PLOT_FORMAT` | `["pdf"]` | one or more extensions |
| `OUT_DIR`, `OUT_PREFIX`, `OUT_PREFIX_DIR` | `None`, `None`, `True` | as in the slice script |
| `MOD_BH_FILE` | `None` | explicit path without extension (one model only) |
| `MOD_BH_NPZ` | `True` | write the profiles |
| `MOD_CATALOG` | `None` | multi-page PDF of all figures: `"auto"` (`catalog_boreholes.pdf`) or a path |
| `MOD_DPI` | `400` | resolution |
| `MOD_SHOW_IN_SPYDER` | `True` | show figures inline under Spyder |

More than `MOD_BH_PER_FIG` boreholes give figures `_01`, `_02`, ... The
parameter summary `femtic_mod_plot_bh_summary.md` is written to `WORK_DIR`.

### NPZ contents

| Key | Content |
|---|---|
| `depth_<name>` | m, positive down |
| `model_<name>` | Ohm.m, NaN = air / outside the mesh |
| `ref_<name>` | reference profile, if drawn |
| `header` | JSON: model, iteration, nRMS, alpha, mesh, reference, units, boreholes |

Blanks in `<name>` become `_`.

```python
import json
import numpy as np

z = np.load("ann_rto_orig-err_0_iter10_boreholes.npz")
info = json.loads(str(z["header"]))
depth, rho = z["depth_SITE01"], z["model_SITE01"]   # site name
```

## Mesh and origin

`MOD_MESH`, `MOD_MESH_SWAP_XY` (default `True`: `mesh.dat` holds x = northing,
the positions are x = easting), `MOD_OCEAN`, `MOD_AIR_RHO`, `MOD_OCEAN_RHO`,
`MOD_UTM_ORIGIN_LAT/LON/E/N` (E / N in UTM km), `MOD_UTM_ZONE_OVERRIDE`, `MOD_ORIGIN_METHOD`
(`"box"`, `"average"`, `None`), `MOD_SITE_DAT`, `MOD_DISPLAY_COORDS`
(`"latlon"` default; position text of titles and legend). Mesh and site list
default to `templates/mesh.dat` and `templates/site.dat`.

## Boreholes (`MOD_BH`)

| Key | Default | Meaning |
|---|---|---|
| `name` | required | panel title / legend, key in the NPZ |
| `x`, `y` | required | model-local km, or `(value, "utm")` (UTM km) / `(value, "latlon")` or `(value, "lonlat")` (x = longitude, y = latitude with either tag) |
| `z_top` | `"surface"` | km, positive down, or `"surface"` |
| `z_bot` | `MOD_ZLIM[1]`, else 20 | km |
| `dz` | `0.05` | km |
| `xlim` | `MOD_BH_XLIM` | Ohm.m, this panel |
| `what` | `["model"]` | may add `"ref"`; ensemble items (`"avg"`, `"ensemble"`, `"heatmap"`, ...) are ignored with a note |
| `ref` | | `False` = no reference line in this panel |
| `style` | | overrides of `MOD_BH_STYLE`, e.g. `dict(model=dict(color="red", ls=":"))`; `color`, `ls`, `lw`, `marker` may also be given directly (model line) |
| `sites` | | instead of `x` / `y`: `"all"` or a list of names from `MOD_SITE_DAT`, one borehole per site |
| `n_random`, `seed` | | with `sites`: random selection |

An `MOD_BH` list of `femtic_ens_plot_bh.py` can be used as it is.

Default: one panel per site of the site list, surface to 4 km, 1 to 10000
Ohm.m. Further forms:

```python
MOD_BH = [
    dict(name="SV-108",
         x=(6.053423, "latlon"), y=(45.92574, "latlon"),
         z_top="surface", z_bot=2.0, dz=0.05, xlim=[1.0, 10000.0],
         style=dict(model=dict(color="steelblue", ls="-", lw=3.2))),
    dict(name="local", x=2.0, y=-3.0, z_top=0.0, z_bot=6.0),
    dict(sites="all", n_random=6, seed=1, z_bot=5.0),
]
```

## Reference model

| Setting | Default | Meaning |
|---|---|---|
| `MOD_REF_FILE` | `"templates/referencemodel.dat"` | block file on the same mesh |
| `MOD_REF_BH` | `True` | add it to every panel |
| `MOD_REF_LABEL` | `"reference model"` | legend text |

The default reference line is black and dashed. Without `color` in
`MOD_BH_STYLE["ref"]` or the entry's style it takes the colour of the model
line.

## Radius average / median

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
- `.npz`: `rad_avg_<name>`, `rad_med_<name>` (Ohm.m), `rad_n_<name>` (points
  used per level); header keys `radius_km`, `radius_n_points`,
  `radius_min_frac`.

## Figure

| Setting | Default | Meaning |
|---|---|---|
| `MOD_BH_STYLE` | solid model, black dashed reference | `{"model": {...}, "ref": {...}}`, Line2D keywords |
| `MOD_BH_SHARED` | `False` | `True` = all boreholes of a figure on one axes |
| `MOD_BH_XLIM` | `None` | Ohm.m, log axis; `None` = `10**MOD_CLIM`, else auto (an entry's `xlim` wins) |
| `MOD_CLIM` | `[0, 4]` | log10 range used when `MOD_BH_XLIM` is `None` |
| `MOD_ZLIM` | `None` | default `z_bot` = `MOD_ZLIM[1]` |
| `MOD_BH_PANEL_SIZE` | `[16, 20]` | cm |
| `MOD_BH_NCOLS`, `MOD_BH_PER_FIG` | `2`, `10` | layout |
| `MOD_BH_SHARE_DEPTH` | `True` | one depth range per figure |
| `MOD_BH_LEGEND_LOC` | `"best"` | `None` = no legend |
| `MOD_DEPTH_KM` | `True` | depth axis in km |
| `MOD_TICK_FONTSIZE`, `MOD_LABEL_FONTSIZE`, `MOD_TITLE_FONTSIZE` | `16`, `16`, label size + 10 | points; panel titles use tick size - 2, the legend tick size - 4 |
| `MOD_TITLE` | `"auto"` | none, text with `{label}`, `{tag}`, `{iter}`, `{nrms}`, `{alpha}`, `{file}`, `{prefix}`, or a dict per run label |
| `MOD_PANEL_TITLES` | `True` | name and position above each panel |

### One figure per borehole (optional)

| Setting | Default | Meaning |
|---|---|---|
| `MOD_SINGLE_PANELS` | `False` | `False` = panels in a grid; `True` = one figure per borehole |

With `True` the files are `..._boreholes_01_<name>.<fmt>`, `..._02_<name>`, ...
(characters other than letters, digits, `.`, `_`, `-` become `_`);
`MOD_BH_NCOLS` and `MOD_BH_PER_FIG` are not used. With
`MOD_BH_SHARE_DEPTH = True` all figures of a model have the same depth range.
`MOD_BH_PANEL_SIZE` is the size of each figure. The NPZ file is written once
per model as before. `MOD_BH_SHARED = True` (one axes) takes precedence.

## Annotations (`MOD_BH_MARKERS`)

A list of dicts; `[]` (default) / `None` = none. **Depths are km.**

| Key | Default | Meaning |
|---|---|---|
| `depth` | required | arrow tip, km positive down |
| `rho` | left edge | arrow tip, Ohm.m |
| `rho_text` | `3 * rho` | text position, Ohm.m |
| `depth_text` | `depth - 0.3` | text position, km |
| `text` | `""` | label |
| `borehole` | all panels | name or list of names |
| `arrowprops`, others | | passed to `Axes.annotate` |

A marker whose `depth` lies outside the depth range of a panel is not drawn.

## Dependencies

`femtic.py`, `femtic_viz.py`, `util.py` (Py4MTX, of 2026-11-26 for the first
two), `numpy`, `matplotlib`; `scipy` for the mesh search.

---

## Provenance

Created 2026-05-16 (vrath / Claude Sonnet 4.6). AI-generated; review before use.
Change history: [femtic_mod_plot_bh_changelog.md](femtic_mod_plot_bh_changelog.md)

## Depth reference (2027-01-02, Claude Sonnet 5.6 (Anthropic))

New setting MOD_BH_DEPTH_REF ("sea" default, or "surface").
Needs femtic.py and femtic_viz.py of the same date.
AI-generated; review before use.
