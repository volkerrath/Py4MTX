# `cluster.py` — Fuzzy c-means / SOM Clustering

Clusters MT resistivity/conductivity + seismic tomography properties
(Vp, Vs, Vp/Vs, density) that have already been interpolated onto a
common grid by `interpolate.py`, via fuzzy c-means or a
self-organizing map (SOM), and plots depth-slice maps using the same
basemap engine and styling conventions as the MT and seismic plot
pipelines (`README_mt.md`, `README_seis.md`).

This is the clustering half of the pipeline; see `README_interpolate.md`
for `interpolate.py`, which produces this script's input.

Authors: Svetlana Byrdina (SMB) & Volker Rath (DIAS)
AI-assisted development: Claude (Anthropic)
License: GNU General Public License v3 (GPL-3.0-or-later)
AI-generated code — review before use in production.

---

## Pipeline

```
precompute.py  →  interpolate.py  →  {SITE_PREFIX}_interp_<method>.nc  →  cluster.py  →  {SITE_PREFIX}_clusters.nc + figures
```

`cluster.py` reads `INTERP_FILE` — no grid-building or
interpolation of its own — and is therefore completely agnostic to
which interpolation method (`rbf`/`kriging`/`idw`/`nearest`) or target-
grid choice (`joint`/`seismic`) produced it. Point `INTERP_FILE` at
whichever `interpolate.py` run you want to cluster. You can also
interpolate a superset of variables once and cluster on different
`CLUSTER_VARS` subsets without re-running `interpolate.py`.

`tomomt.py` must sit alongside `cluster.py` — the shared helper module
also used by the MT and seismic plot scripts.

---

## What this script does

1. Reads `INTERP_FILE` (`interpolate.py`'s output) — grid
   coords/dims, per-variable interpolated fields and their units, and
   enough attributes (`target_grid_mode`, `interp_vars`) to know how to
   plot it.
2. Picks `CLUSTER_VARS`, a subset of whatever variables are actually in
   `INTERP_FILE` (`None` = every one of them) — so you can interpolate a
   superset once and cluster on different subsets without re-running
   `interpolate.py`.
3. Builds one feature table, drops any grid cell with a NaN in a
   selected variable, optionally standardizes (`STANDARDIZE`, z-score)
   each feature, then weights (`CLUSTER_WEIGHTS`).
4. Clusters via `CLUSTERING_METHOD`:
   - **`"fcm"`** — fuzzy c-means (Bezdek, 1981), self-contained NumPy
     implementation, `N_CLUSTERS` discrete classes. Reports the fuzzy
     partition coefficient (FPC) as a quick quality check.
   - **`"som"`** — self-organizing map (Kohonen, 1982), self-contained
     NumPy implementation, `SOM_ROWS x SOM_COLS` neurons; every point is
     labelled with its best-matching unit (BMU) over the **full**
     neuron grid (`SOM_ROWS*SOM_COLS` classes, not collapsed to
     `N_CLUSTERS`), colored with a topological colormap
     (`som_grid_colormap()`) so visually similar map colors reflect
     genuinely similar feature-space neighbors. Reports mean
     quantization error and topographic error.
5. Reconstructs the hard label + membership/quantization-error back onto
   the grid and saves `{SITE_PREFIX}_clusters.nc` /
   `{SITE_PREFIX}_cluster_centers.csv`.
6. Plots horizontal cluster maps at `PLOT_DEPTHS_KM`. The cluster
   overlay switches on `target_grid_mode` (read from `INTERP_FILE`'s
   attributes): `imshow(extent=...)` for a regular `"joint"` grid,
   `pcolormesh(shading="nearest")` against the reused `"seismic"`
   grid's own 2-D `utm_easting_km`/`utm_northing_km` coordinates
   otherwise.

Writes:

| Output file                    | Contents                                   |
|----------------------------------|---------------------------------------------|
| `{SITE_PREFIX}_clusters.nc`               | Hard label + membership/quantization-error on the grid read from `INTERP_FILE` |
| `{SITE_PREFIX}_cluster_centers.csv`       | Cluster/class centers in raw (physical) units, point counts, fractions, and the `weight` row used |
| `clusters_{depth}km_{SITE_PREFIX}.{ext}`  | Plain cluster map, one per `PLOT_DEPTHS_KM` entry, one file per `PLOT_FORMATS` entry |
| `clusters_{depth}km_{SITE_PREFIX}_annotated.{ext}` | The same map, additionally annotated with seismicity/MT-sites/volcanoes/cities — produced in parallel, not instead of, the plain map; toggle with `SHOW_SPECIFIC_PLOT` |

Both `{SITE_PREFIX}_clusters.nc` and `{SITE_PREFIX}_cluster_centers.csv`
are written into `NC_DIR`, alongside `INTERP_FILE`.

---

## Per-variable weighting

`CLUSTER_WEIGHTS` lets individual variables count more or less toward
cluster/BMU assignment than a plain (unweighted) Euclidean distance
would give them. Each standardized feature is scaled by
`sqrt(weight)` before clustering — equivalent to the weighted Euclidean
distance `d² = Σⱼ weightⱼ · (xⱼ − cⱼ)²` — and the resulting centers are
divided back by the same `sqrt(weight)` afterward, before undoing
standardization, so `{SITE_PREFIX}_cluster_centers.csv` and
`{SITE_PREFIX}_clusters.nc` always report centers in true physical
units. Every variable not listed in `CLUSTER_WEIGHTS` defaults to `1.0`
(no effect).

## Specific (annotated) cluster maps

A second map per `PLOT_DEPTHS_KM` entry, in addition to (never instead
of) the plain cluster map. Reuses `_draw_cluster_overlay()` on the same
basemap, then layers `{SITE_PREFIX}_plot_seis.py`-style feature
markers/labels via `draw_specific_features()` — same CSVs, on/off
switches, and marker/label style dicts as `{SITE_PREFIX}_plot_seis.py`.

---

## Coordinate convention

**UTM Zone 19S (EPSG:32719)**, distances in km, depth in km positive
down. A `"joint"`-mode `{SITE_PREFIX}_clusters.nc` has a genuine,
uniformly-spaced regular `(depth, northing, easting)` grid; a
`"seismic"`-mode one inherits whatever native `(depth, row, col)`
resolution the reference seismic-tomography variable has, with 2-D
`utm_easting_km`/`utm_northing_km` aux coordinates rather than 1-D
regular axes — see `README_interpolate.md`.

## Figure titles (`FIGURE_TITLE`)

Added 2026-11-11 (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use). `cluster.py` has a new setting `FIGURE_TITLE`; the default `"auto"` gives the titles of before.

| Value | Title |
|---|---|
| `"auto"` or `True` | the titles of before |
| `None`, `False`, `""` | no title |
| a string | used as given; `{method}`, `{vars}` (the cluster variables, comma separated), `{section}` (vertical sections) or `{depth}` (depth maps, km), and `{key}` (the kind of figure) are filled in (`str.format`); text with other braces (or an unknown name) is used as it stands and a note is printed |
| a dict | `{"section": spec, "map": spec, "default": spec}` with `"default"` for the rest (else `"auto"`) |

The logic is `tomomt.resolve_title` (the same as `femtic_viz.resolve_title` and `util.resolve_title`).

The position of the colour bar is the existing `COLORBAR_POSITION` (`"right"`, `"left"`, `"bottom"`, `"top"`); blanks around the value are now ignored (`tomomt.build_panel_figure`, `finish_panel_colorbar`).

## Dependencies

```
numpy, xarray, pandas, matplotlib
```
plus the local `tomomt.py` helper module. No `scikit-fuzzy`/`MiniSom`
dependency — both clustering implementations are self-contained.

## Typical run

```bash
python3 precompute.py      # must be run first (or already have been)
python3 interpolate.py     # see README_interpolate.md
python3 cluster.py         # reads {SITE_PREFIX}_interp_<method>.nc, clusters
                            # (fcm/som), writes {SITE_PREFIX}_clusters.nc /
                            # {SITE_PREFIX}_cluster_centers.csv and the maps
```

Re-run `cluster.py` (no need to re-run `interpolate.py`)
whenever `CLUSTER_VARS`, `CLUSTER_WEIGHTS`, `STANDARDIZE`,
`CLUSTERING_METHOD` or its `N_CLUSTERS`/`FUZZINESS`/`SOM_*` settings, or
any plotting setting change. Re-run `interpolate.py` first (see
`README_interpolate.md`) whenever the interpolated grid itself needs to
change.

## Changes 2026-11-27 (sizes in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

`cluster.py`: `COLORBAR_PAD` is in **cm** (before: inch); the default `0.254` is the former
`0.10`. Multiply a personal value by 2.54.

## Changes 2026-11-29 ("latlon" and "lonlat")

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

`cluster.py`: the `VSLICES` key `coord` states the order of `p1` / `p2`:
`"lonlat"` = `[lon, lat]` (default), `"latlon"` = `[lat, lon]`, `"utm"` =
`[E, N]` in km. Before, `"latlon"` meant `[lon, lat]`. The entries supplied are
now tagged `"lonlat"`; **own `coord="latlon"` entries written `[lon, lat]` must
be retagged** (they stop with an error: position does not fit UTM zone 19).

