# femtic_mod_plot_bh -- changelog

Change history of `femtic_mod_plot_bh.py` and its readme `femtic_mod_plot_bh_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2027-01-02  Claude Sonnet 5.6 (Anthropic)

New setting MOD_BH_DEPTH_REF ("sea" default, or "surface").
Needs femtic.py and femtic_viz.py of the same date.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_mod_plot_bh_readme.md`)

### Migration from the earlier version (2026-11-26)

| Old | New |
|---|---|
| `MODEL_FILE`, `MODEL_ITER` | `RUN_PATHS`, `ITERATION` (default now `"best"`) |
| `BOREHOLE_FILE` | `MOD_BH_FILE` (no extension) + `MOD_PLOT_FORMAT` |
| `BATCH_OUT_DIR`, `BATCH_FORMATS`, `BATCH_CATALOG`, `BATCH_TITLE` | `OUT_DIR`, `MOD_PLOT_FORMAT`, `MOD_CATALOG`, `MOD_TITLE` |
| `MESH_FILE`, `MESH_SWAP_XY` | `MOD_MESH`, `MOD_MESH_SWAP_XY` |
| `BOREHOLE_SITES` (m; style keys in the entry) | `MOD_BH` (km; `style`) |
| `BOREHOLE_STYLE` | `MOD_BH_STYLE` (keyed `"model"`, `"ref"`) |
| `BOREHOLE_XLIM`, `BOREHOLE_SHARED`, `BOREHOLE_NPZ` | `MOD_BH_XLIM`, `MOD_BH_SHARED`, `MOD_BH_NPZ` |
| `BOREHOLE_MARKERS` (m) | `MOD_BH_MARKERS` (km) |
| `FIGURE_TITLE`, `PANEL_TITLES` | `MOD_TITLE`, `MOD_PANEL_TITLES` |
| `PLOT_DPI` | `MOD_DPI` |
| `LEGEND_FONTSIZE` | gone: legend and panel titles follow `MOD_TICK_FONTSIZE` |
| `TICK_FONTSIZE`, `LABEL_FONTSIZE`, `FIGURE_TITLE_FONTSIZE` | `MOD_TICK_FONTSIZE`, `MOD_LABEL_FONTSIZE`, `MOD_TITLE_FONTSIZE` |
| `SITE_DAT`, `AIR_RHO`, `OCEAN_RHO`, `UTM_*`, `ORIGIN_METHOD` | same name with `MOD_` in front |

The NPZ keys changed as listed above.

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-05-16 | vrath / Claude Sonnet 4.6 | Borehole step created inside `femtic_mod_plot.py` |
| 2026-06-03 | Claude Sonnet 4.6 | Carried into `femtic_mod_plot_slice.py` after script split from `femtic_mod_plot.py`. `BOREHOLE_XLIM` in Ω·m; `z_top="surface"`; lat/lon legend; per-trace line-style keys; `BOREHOLE_NPZ` |
| 2026-06-04 | vrath / Claude Sonnet 4.6 | **Split** from `femtic_mod_plot_slice.py` into this dedicated script. `PLOT_BOREHOLE` flag removed (script is the flag). `BOREHOLE_IN_SLICE` removed (handled in `femtic_mod_plot_slice.py`). UTM origin preamble retained so script runs independently |
| 2026-06-04 | vrath / Claude Sonnet 4.6 | Added `BOREHOLE_MARKERS` (free arrow + text annotations) and `LEGEND_FONTSIZE`; forwarded to `fviz.plot_borehole_logs` |
| 2026-06-26 | vrath / Claude Sonnet 4.6 | Added `TICK_FONTSIZE` and `LABEL_FONTSIZE` (both default `None` → derived from `LEGEND_FONTSIZE`); forwarded to `fviz.plot_borehole_logs` as `tick_fontsize` / `label_fontsize`. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_mod_plot_bh_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_mod_plot_bh_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | **Several models in one run:** `MODEL_FILE` may be a list, a glob or run directories (`MODEL_ITER` selects the iteration), giving one figure and NPZ per model plus an optional catalog PDF (`BATCH_*`); new `femtic.resolve_model_files`, `fviz.append_catalog_page`; `fviz.plot_borehole_logs` now returns its figure. One model behaves exactly as before (checked: figure and NPZ identical). AI-generated; review before production use. |
| 2026-11-10 | Claude Sonnet 5.5 (Anthropic) | New `MESH_SWAP_XY` (default `True`), applied before the mesh is read; without it the mesh is transposed relative to the borehole positions and the logs are taken at the wrong places. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `FIGURE_TITLE` takes the forms of all plot scripts (`"auto"`, none, text with placeholders, dict per model label); new `FIGURE_TITLE_FONTSIZE`, `PANEL_TITLES`; `BATCH_TITLE` also knows `{file}`. Defaults: figures unchanged. Needs the `femtic_viz.py` of the same date. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | New `CNV_FILE` (one name or a list of candidate names; default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`), passed to `fem.resolve_model_files()` as `cnv_name`. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | Rewritten with the settings of `femtic_ens_plot_bh.py` (without the ensemble statistics) and several runs as in `femtic_mod_misfit.py` (`RUN_PATHS`, command line, `-w`, `ITERATION`). `MOD_BH` / `MOD_BH_*` / `MOD_*` names, depths in km, `sites` templates, `MOD_REF_*`, `MOD_CATALOG`; per-run mesh, site list and reference. Profiles by `femtic.sample_model_boreholes()`, figures by `femtic_viz.draw_borehole_figures()`; NPZ arrays `depth_<name>`, `model_<name>`, `ref_<name>` and a JSON header. This readme was rewritten. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26b | Claude Sonnet 5.5 (Anthropic) | Optional single-panel output (`MOD_SINGLE_PANELS`, default `False`): one figure per borehole. Needs `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26c | Claude Sonnet 5.5 (Anthropic) | Defaults replaced by those of `femtic_ens_plot_bh.py` (paths in `templates/`, `RUN_PATHS = ["ann*/"]`, one panel per site to 4 km, black dashed reference, `MOD_CLIM` [0, 4], panel and font sizes). No change of the code. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26d | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N` and `(value, "utm")` borehole positions (before: metres). A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only: same output as before for the same positions. AI-generated; review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | Borehole `x` / `y` may be tagged `"latlon"` or `"lonlat"` (x = longitude, y = latitude with either). Needs `femtic.py`, `femtic_viz.py`, `util.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | **Radius average / median.** New `MOD_BH_RADIUS`, `MOD_BH_RADIUS_STAT`, `MOD_BH_RADIUS_POINTS`, `MOD_BH_RADIUS_MIN_FRAC`, entry keys `radius` / `radius_stat`. Without a radius figures and `.npz` are unchanged. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |

## From the module docstring (`femtic_mod_plot_bh.py`)

```text
@modified 2026-12-12 (Claude Sonnet 5.5, Anthropic)

    2026-06-04  vrath / Claude Sonnet 4.6 (Anthropic)
                Split from femtic_mod_plot_slice.py.  Borehole config block
                (BOREHOLE_*, PLOT_BOREHOLE) and execution step moved here.
                fviz (femtic_viz) used directly.
    2026-06-04  vrath / Claude Sonnet 4.6 (Anthropic)
                Added BOREHOLE_MARKERS config block for free annotations
                (arrows + text) and LEGEND_FONTSIZE for the legend / panel
                title font size.  Both forwarded to
                ``fviz.plot_borehole_logs``.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N and (value, 'utm') borehole positions. Needs femtic.py of
              the same date. Tested on synthetic files only. AI-generated;
              review before production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Borehole x / y may be tagged "latlon" or "lonlat" (x =
              longitude, y = latitude with either). Needs femtic.py,
              femtic_viz.py and util.py of the same date. Tested on
              synthetic files only. AI-generated; review before production
              use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Radius average / median around a borehole: new settings
              MOD_BH_RADIUS (km, None = off), MOD_BH_RADIUS_STAT,
              MOD_BH_RADIUS_POINTS, MOD_BH_RADIUS_MIN_FRAC, entry keys
              "radius" / "radius_stat", MOD_BH_STYLE keys "rad_avg" /
              "rad_med". The .npz gets rad_avg_<name>, rad_med_<name> and
              rad_n_<name>. Without a radius figures and results are
              unchanged. Needs femtic.py and femtic_viz.py of the same date.
              Tested on synthetic files only.
              AI-generated; review before production use.
```
