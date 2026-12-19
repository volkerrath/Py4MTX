# femtic_mod_plot_slice.py - README

2-D slice panels (map, N-S, E-W, oblique plane, two-point profile / fault) of
single FEMTIC resistivity models.

The settings are those of `femtic_ens_plot_slices.py` (same `MOD_*` names, same
`MOD_SLICES` entries, lengths in km) without everything that belongs to
ensemble statistics. Several runs can be given, as in `femtic_mod_misfit.py`:
every entry is a model of its own and gets its own figure(s): all slices in one
figure, or optionally one figure per slice (`MOD_SINGLE_PANELS`).

Sister scripts:
[`femtic_mod_plot_bh.py`](femtic_mod_plot_bh_readme.md) (borehole logs),
[`femtic_mod_plot_3d.py`](femtic_mod_plot_3d_readme.md) (3-D view, VTK).
All plotting is done by `femtic_viz.py`.

The defaults are those of `femtic_ens_plot_slices.py`.

AI-generated documentation (Claude Sonnet 5.5, Anthropic, 2026-11-26); review
before use.

---

## Usage

```
python femtic_mod_plot_slice.py                       # RUN_PATHS
python femtic_mod_plot_slice.py kra_rto_0 kra_rto_1   # two run directories
python femtic_mod_plot_slice.py "kra*/"               # quote globs
python femtic_mod_plot_slice.py -w /data/ann ann_rto_orig-err_0/resistivity_block_iter10.dat
```

Command-line entries replace `RUN_PATHS`; `-w` / `--work-dir` replaces
`WORK_DIR`. In Spyder just set the user section and run.

## Runs

| Setting | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `.../krafla2026/krafla_fine/krafla_ens_fine/` | base of relative paths; `None` / `""` = current directory |
| `RUN_PATHS` | `["kra*/"]` | run directories, block files, `results_iterN.h5` files (= the block file of that iteration; the HDF5 file is not read) or globs |
| `ITERATION` | `"best"` | for run directories: `"best"` (lowest nRMS), `"last"` (last row of the convergence file), `N` (`0` = starting model), or a list such as `[0, "best"]` |
| `CNV_FILE` | `["femtic.cnv", "FEMTIC-DABIC.cnv"]` | convergence file; first name that exists |

`MOD_MESH`, `MOD_SITE_DAT`, `MOD_OBSERVE_FILE`, `MOD_REF_FILE` and
`MOD_ALPHA_FILE` are looked up per run: a relative name in the run directory
first, then in `WORK_DIR`; an absolute path serves every run. Mesh centre and
sites are therefore determined run by run.

An entry without a model is reported and skipped; a model that fails is
reported and skipped, the others are still plotted. Return code: `0` all models
found were plotted, `1` one failed or none was found, `2` `WORK_DIR` missing.

## Output

```
<dir>/[<OUT_PREFIX>_]<label>_<tag>_slices.<fmt>
```

`label` = run directory name, `tag` = `iterN`. With `MOD_SINGLE_PANELS = True`
the names are `..._slices_01_<kind>.<fmt>`, `..._02_<kind>`, ... (number of the
displayed slice and its kind).

| Setting | Default | Meaning |
|---|---|---|
| `MOD_PLOT_FORMAT` | `["pdf"]` | one or more extensions |
| `OUT_DIR` | `None` | one directory for all runs; `None` = per run |
| `OUT_PREFIX` | `None` | file-name prefix; with `OUT_DIR = None` also a sub-directory of the run |
| `OUT_PREFIX_DIR` | `True` | `False` = no sub-directory |
| `MOD_QC_FILE` | `None` | explicit path without extension, used when exactly one model is plotted |
| `MOD_CATALOG` | `None` | multi-page PDF, one page per figure: `"auto"` (`catalog_slices.pdf` in `OUT_DIR` or the common parent of the runs) or a path; needs `"pdf"` among the formats |
| `MOD_DPI` | `400` | resolution |
| `MOD_SHOW_IN_SPYDER` | `True` | show figures inline under Spyder |

The parameter summary `femtic_mod_plot_slice_summary.md` is written to
`WORK_DIR`.

## Mesh, ocean, coordinates

| Setting | Default | Meaning |
|---|---|---|
| `MOD_MESH` | `"templates/mesh.dat"` | required |
| `MOD_MESH_SWAP_XY` | `True` | `mesh.dat` holds x = northing, y = easting; `True` gives x = easting. `False` draws such a mesh transposed; `None` = femtic's default |
| `MOD_OCEAN`, `MOD_AIR_RHO`, `MOD_OCEAN_RHO` | `None`, `1e9`, `0.25` | `None` = infer ocean from the block file |
| `MOD_UTM_ORIGIN_LAT/LON/E/N` | `None` | literal mesh-centre origin (degrees; E / N in UTM **km**) |
| `MOD_UTM_ZONE_OVERRIDE` | `None` | force the UTM zone |
| `MOD_ORIGIN_METHOD` | `"box"` | `"box"` / `"average"` of the sites in `MOD_SITE_DAT`; `None` = literals |
| `MOD_DISPLAY_COORDS` | `"utm"` | `"model"` / `"utm"` / `"latlon"` |
| `MOD_TICK_DECIMALS` | `0` | decimals of the tick labels |

Positions tagged `"utm"`, `"latlon"` or `"lonlat"` need the origin; without it the model is
reported as failed.

## Slices (`MOD_SLICES`)

One dict per panel. Positions are model-local **km**, or
`(value, "utm")` (UTM km) / `(value, "latlon")` (degrees). Pairs and
triples state their order in the tag: `"latlon"` = `[lat, lon(, z)]`,
`"lonlat"` = `[lon, lat(, z)]`. Depths are km, positive down.

| `kind` | Keys |
|---|---|
| `"map"` | `z0` |
| `"ns"` | `x0` |
| `"ew"` | `y0` |
| `"plane"` | `point` `[x, y(, z)]`, `strike` (azimuth, clockwise from north), `dip` (towards strike + 90; 90 = vertical) |
| `"profile"` | `p1`, `p2`, `z_top`, `z_bot`, `dip`, `limit_km`, `alpha_outside`, `fade_km` |

Common keys: `title`, `invert_x`, `overlay` (also draw this slice as a line on
the other panels), `panel=False` (overlay line only), `xlim` / `ylim` /
`zlim`.

**All lengths are km**, UTM coordinates too (as in the ensemble script):

- `kind="profile"`: `p1` / `p2` without tag are model-local km, tagged
  `"utm"` UTM km; `z_top` / `z_bot` are km.
- Per-panel `xlim` / `ylim` / `zlim` are km. For a `"plane"`, `xlim` / `ylim`
  are relative to `point` (along strike / down dip).

A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Coordinates read from files (`site.dat`) stay in metres.

Default: maps at 0, 1, 2, 3, 4 and 5 km. Further forms:

```python
MOD_SLICES = [
    dict(kind="map", z0=2.0),                     # km
    dict(kind="ns",  x0=0.0),                     # km, model-local
    dict(kind="ew",  y0=(45.9383, "latlon")),
    dict(kind="plane", point=[0.0, 0.0], strike=45.0, dip=90.0),
    dict(kind="profile",
         p1=([45.962166, 6.030869], "latlon"),   # [lat, lon]
         p2=([45.910655, 6.115936], "latlon"),
         dip=110.0, z_top=0.0, z_bot=20.0,        # km
         overlay=dict(color="k", linewidth=1.5), panel=False),
]
```

In a figure with several rows that mixes maps and sections, axis labels and
panel titles can overlap (layout of `fviz.plot_model_slices()`, which the
ensemble script uses too). Use one row (`MOD_NROWS = 1`, `MOD_NCOLS` = number
of slices) or `MOD_SINGLE_PANELS = True`.

Fault planes in detail: `femtic_viz_readme.md`, "Fault planes: a panel and an
overlay".

## Sites and markers

| Setting | Default | Meaning |
|---|---|---|
| `MOD_SITE_DAT` | `"templates/site.dat"` | `name,lat,lon,elev,sitenum,easting,northing`; `None` = off |
| `MOD_OBSERVE_FILE`, `MOD_SITE_NUMBER` | `"templates/observe.dat"`, `None` | fallback site source |
| `MOD_SITE_NAMES` | `None` | names to plot; `None` = all |
| `MOD_PLOT_SITES_MAPS`, `MOD_PLOT_SITES_SLICES` | `True`, `False` | draw site markers |
| `MOD_PROJECTION_DIST` | `1.0` | km from a section plane; `None` = all sites |
| `MOD_SITE_MARKER`, `MOD_SITE_MARKER_SLICES` | black triangles, `None` | marker style |
| `MOD_MAP_MARKERS` | model centre (black cross) | point markers: `latlon` `[lat, lon]` or `lonlat` `[lon, lat]`, `depth`, `depth_err`, `max_dist` (km), `kinds`, `name`, Line2D keywords |
| `MOD_SHOW_MODEL_CENTRE` | `True` | mark the origin on maps (`"utm"` / `"latlon"` display) |

## Polylines (`MOD_POLYLINES`)

`{name: entry}`; `{}` = none. `points` are model-local km (z = depth) or
`(pts, "utm")` (E, N in UTM km, z km) / `(pts, "latlon")` (lat, lon, z km) /
`(pts, "lonlat")` (lon, lat, z km); optional
`style`, `label`, `kinds`, `max_dist` (km), `z_range` (km), `panels`. See
`femtic_viz_readme.md` for the drawing rules.

## Reference model

| Setting | Default | Meaning |
|---|---|---|
| `MOD_REF_FILE` | `"templates/referencemodel.dat"` | block file on the same mesh |
| `MOD_REF_SLICES` | `False` | draw it as iso-resistivity lines |
| `MOD_REF_LEVELS` | `None` | log10 levels; `None` = integer decades inside `MOD_CLIM` |
| `MOD_REF_STYLE`, `MOD_REF_LABEL` | black lines | style and legend text |

## Limits, colours, blanking

| Setting | Default | Meaning |
|---|---|---|
| `MOD_XLIM`, `MOD_YLIM`, `MOD_ZLIM` | `None` | km; `None` = auto |
| `MOD_ROI_AUTO`, `MOD_ROI_PAD_XY`, `MOD_ROI_ZLIM` | `True`, `2.0`, `[-1, 6]` | x / y limits from the sites of each run, z limits as given |
| `MOD_CMAP`, `MOD_CLIM` | `"jet_r"`, `[0, 4]` | log10(Ohm.m) |
| `MOD_OCEAN_COLOR`, `MOD_AIR_COLOR`, `MOD_AIR_BGCOLOR` | grey, whitesmoke, `None` | |
| `MOD_ALPHA_FILE` | `None` | block file whose region values are log10 weights |
| `MOD_ALPHA_MODE`, `MOD_ALPHA_BLANK_THRESH` | `"fade"`, `0.0` | `"fade"` or `"blank"` below the threshold |
| `MOD_NRMS_ANNOTATE`, `MOD_NRMS_PANEL` | `True`, `None` | nRMS / alpha box, from the run's own convergence file; none if it has no row for the iteration |

## Layout, titles, colour bar

### Panel alignment

`MOD_PANEL_ALIGN` aligns the panels stacked in one grid column (`MOD_NCOLS`):
`"center"` (default; frame centres in one line, as before with a joint colour
bar), `"left"`, `"right"`, or `"point"`.
With `"point"`, `MOD_ALIGN_POINT` -- `([lat, lon], "latlon")`,
`([lon, lat], "lonlat")`, `([E, N], "utm")` in km, or `[x, y]` model-local km,
default `None` -- sits at the same horizontal place in every panel (northing on
N-S, easting on E-W sections and maps, distance along a plane / profile
section). A geographic or UTM point needs the mesh-centre origin. Panel sizes
and km scales do not change. No effect with `MOD_SINGLE_PANELS`. Needs the
`femtic_viz.py` of 2026-11-30.

### One figure per slice (optional)

| Setting | Default | Meaning |
|---|---|---|
| `MOD_SINGLE_PANELS` | `False` | `False` = one figure per model with all slices; `True` = one figure per model and slice |

With `True`:

- `panel=False` entries get no figure; `overlay` lines (fault traces) appear on
  the other slices as in the combined figure.
- All figures of a model share the colour scale (automatic limits are taken from
  the whole model).
- `MOD_NROWS` / `MOD_NCOLS` are not used; `MOD_FIGSIZE` and the title apply to
  every figure.
- `MOD_NRMS_PANEL = None` puts the nRMS box on every figure; a number only on
  that slice.
- The mesh is read once per figure and format, so large meshes take longer.

| Setting | Default |
|---|---|
| `MOD_EQUAL_ASPECT`, `MOD_VERT_EXAG` | `True`, `None` |
| `MOD_DEPTH_KM`, `MOD_HORIZ_KM` | `True`, `True` |
| `MOD_NROWS`, `MOD_NCOLS` | `3`, `3` |
| `MOD_PANEL_HEIGHT`, `MOD_PANEL_WIDTH`, `MOD_FIGSIZE` | `20.0`, `None`, `None` (cm) |
| `MOD_TICK_FONTSIZE`, `MOD_LABEL_FONTSIZE`, `MOD_TITLE_FONTSIZE` | `16`, `16`, label size + 10 |
| `MOD_TITLE` | `"auto"` (block file; run, iteration, nRMS) |
| `MOD_PANEL_TITLES` | `True` |
| `MOD_CBAR_LOCATION`, `MOD_CBAR_SHRINK`, `MOD_CBAR_THICKNESS` | `"bottom"`, `0.7`, `None` |

`MOD_TITLE`: `"auto"`, `None` / `False` / `""` (none), text with `{label}`
(= `{run}`, `{key}`, `{best}`), `{tag}`, `{iter}`, `{nrms}`, `{alpha}`,
`{file}`, `{prefix}`, or a dict per run label with `"default"`.

## Dependencies

`femtic.py`, `femtic_viz.py`, `util.py` (Py4MTX, of 2026-11-26 for the first
two), `numpy`, `matplotlib`.

---

## Provenance

Created 2026-05-06 (vrath / Claude Sonnet 4.6). AI-generated; review before use.
Change history: [femtic_mod_plot_slice_changelog.md](femtic_mod_plot_slice_changelog.md)
