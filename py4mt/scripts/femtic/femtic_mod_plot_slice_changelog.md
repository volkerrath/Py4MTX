# femtic_mod_plot_slice -- changelog

Change history of `femtic_mod_plot_slice.py` and its readme `femtic_mod_plot_slice_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_mod_plot_slice_readme.md`)

### Migration from the earlier version (2026-11-26)

| Old | New |
|---|---|
| `MODEL_FILE`, `MODEL_ITER` | `RUN_PATHS`, `ITERATION` (default now `"best"`) |
| `PLOT_FILE` | `MOD_QC_FILE` (no extension) + `MOD_PLOT_FORMAT` |
| `BATCH_OUT_DIR`, `BATCH_FORMATS`, `BATCH_CATALOG`, `BATCH_TITLE` | `OUT_DIR`, `MOD_PLOT_FORMAT`, `MOD_CATALOG`, `MOD_TITLE` |
| `FIGURE_TITLE` (default none) | `MOD_TITLE` (default `"auto"`) |
| `MESH_FILE` | `MOD_MESH` |
| `PLOT_SLICES`, `PLOT_POLYLINES` (m) | `MOD_SLICES`, `MOD_POLYLINES` (km) |
| `PLOT_XLIM/YLIM/ZLIM` (m) | `MOD_XLIM/YLIM/ZLIM` (km) |
| `PROJECTION_DIST` (m) | `MOD_PROJECTION_DIST` (km) |
| `MAP_MARKERS` (`depth`, `depth_err`, `max_dist` in m) | `MOD_MAP_MARKERS` (km) |
| `CNV_PANEL` | `MOD_NRMS_PANEL` |
| `PLOT_<name>` | `MOD_<name>` |
| other plot settings (`SITE_*`, `ALPHA_*`, `CBAR_*`, `UTM_*`, ...) | same name with `MOD_` in front |

File names are now `<run>_iterN_slices.<fmt>` unless `MOD_QC_FILE` is set.

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-05-06 | vrath / Claude Sonnet 4.6 | Created as part of `femtic_mod_plot.py` |
| 2026-05-06 | vrath / Claude Sonnet 4.6 | Lat/lon and UTM slice positions; auto UTM zone |
| 2026-05-13 | vrath / Claude Sonnet 4.6 | Config block harmonised with `femtic_mod_edit.py` |
| 2026-05-16 | vrath / Claude Sonnet 4.6 | Borehole step added; `BOREHOLE_*` config block |
| 2026-05-23 | vrath / Claude Sonnet 4.6 | Geographic helpers moved to `util.py`; model-local helpers to `femtic.py` |
| 2026-05-23 | vrath / Claude Sonnet 4.6 | `SITE_DAT` in `mt_make_sitelist.py` CSV format |
| 2026-05-24 | vrath / Claude Sonnet 4.6 | Ensemble step removed (→ `snippets.py`); borehole renumbered step 6 |
| 2026-05-25 | vrath / Claude Sonnet 4.6 | `PLOT_SITES_MAPS`/`_SLICES`, `PROJECTION_DIST`, `DEPTH_KM`, `HORIZ_KM`, `PLOT_NROWS`/`NCOLS`, panel sizing in cm |
| 2026-05-26 | Claude Sonnet 4.6 | `plot_model_slices`/`plot_borehole_logs` moved into `femtic_viz.py`; `ALPHA_FILE`/`ALPHA_MODE`/`ALPHA_BLANK_THRESH` added |
| 2026-05-27 | vrath / Claude Sonnet 4.6 | `PLOT_XLIM/YLIM/ZLIM` passed to slice panels |
| 2026-05-31 | vrath / Claude Sonnet 4.6 | `invert_x` per-panel key; origin estimation before UTM zone derivation |
| 2026-06-03 | Claude Sonnet 4.6 | **Split** from `femtic_mod_plot.py` → `femtic_mod_plot_slice.py` + `femtic_mod_plot_3d.py`. `BOREHOLE_IN_SLICE`: embedded borehole columns via `plot_model_slices(borehole_sites=...)`; `BOREHOLE_XLIM` now in Ω·m; `z_top="surface"` supported; lat/lon legend; per-trace line-style keys; `BOREHOLE_NPZ` added |
| 2026-06-04 | vrath / Claude Sonnet 4.6 | **Split** from `femtic_mod_plot_slice.py`: standalone borehole step (step 6) and `PLOT_BOREHOLE` flag moved to new `femtic_mod_plot_bh.py`. `BOREHOLE_IN_SLICE` retained here for embedded columns only |
| 2026-06-19 | Claude Sonnet 4.6 | `kind="profile"` added to `PLOT_SLICES`: vertical fence section defined by two endpoint positions (`p1`, `p2`) each accepting model-local / UTM / latlon CRS tags; `strike` derived from p1→p2 azimuth; `dip` fixed at 90°. New helper `resolve_pos_two_point_profile()` in `femtic.py`; `resolve_slice_positions()` extended. |
| 2026-06-26 | vrath / Claude Sonnet 4.6 | Added `TICK_FONTSIZE` (default `7`) and `LABEL_FONTSIZE` (default `8`) config constants; forwarded to `plot_model_slices` as `tick_fontsize` / `label_fontsize`. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_mod_plot_slice_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | Added `SHOW_MODEL_CENTRE` (default `True`): marks the model origin on `"map"` panels whenever `DISPLAY_COORDS` is `"utm"`/`"latlon"`, via `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override style with a `MAP_MARKERS` entry carrying `"is_model_centre": True`. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_mod_plot_slice_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | **Several models in one run:** `MODEL_FILE` may be a list, a glob or run directories (`MODEL_ITER` selects the iteration), giving one figure per model plus an optional catalog PDF (`BATCH_*`); new `femtic.resolve_model_files`, `fviz.plot_model_slices_robust`, `fviz.append_catalog_page`. One model behaves exactly as before (checked: the figure is pixel-identical). Takes over the per-member figures of the former `femtic_ens_plot.py`. AI-generated; review before production use. |
| 2026-11-09 | Claude Sonnet 5.5 (Anthropic) | Dipping planes (`kind="plane"`, `dip != 90`) fixed in `femtic_viz.plot_model_slices`: `strike` is the azimuth for every dip, axes are along-strike / down-dip distance from `point`, default extent = plane cut with the `PLOT_XLIM` x `PLOT_YLIM` x `PLOT_ZLIM` box, per-slice `xlim` / `ylim` = along-strike / down-dip range (m, relative to `point`). The CRS-tagged `point` (`"model"` / `"utm"` / `"latlon"`) was already supported by this script. Needs the `femtic_viz.py` of the same date. |
| 2026-11-10 | Claude Sonnet 5.5 (Anthropic) | New `MESH_SWAP_XY` (default `True`), applied before the mesh is read. Slice maps were drawn transposed (x = easting and y = northing exchanged; a NNE structure appeared as ENE). Cause: since 2026-10-11 `femtic.read_femtic_mesh` does not swap the node columns by default, but `mesh.dat` holds x = northing, y = easting. `None` keeps femtic's default, `False` forces no swap. Only the orientation changes. Checked on a synthetic mesh with a N30E block, not on real data. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `PLOT_POLYLINES = {name: entry}` (metres; `{}` = none): lines drawn on the slice panels. Maps: plan view, optional `z_range`; ns / ew / plane / profile sections: the parts within `max_dist` (default `PROJECTION_DIST`) of the section plane, projected into it. Points model-local m or CRS-tagged (`"utm"` metres, `"latlon"` degrees, longitude first); `style`, `label`, `kinds`. Passed to `fviz.plot_model_slices(polylines=...)` in the shared options (every figure of a batch). The intersection line of two slices is available as `fviz.slice_intersection_polyline` / `slice_intersection_polylines` (example in the section above); it is not drawn automatically. With `PLOT_POLYLINES = {}` the figures are unchanged. Needs the `femtic_viz.py` of the same date. Tested on a synthetic mesh only. AI-generated; review before production use. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | Titles and colour bars: `FIGURE_TITLE` takes the forms of all plot scripts (`"auto"`, none, text with `{label}`, `{tag}`, `{iter}`, `{nrms}`, `{alpha}`, `{file}`, dict per model label); `BATCH_TITLE` also knows `{alpha}`, `{file}`; new `PANEL_TITLES`, `CBAR_LOCATION` (`"panel"` default), `CBAR_SHRINK`, `CBAR_THICKNESS`. Defaults: figures unchanged. Needs the `femtic_viz.py` of the same date. |
| 2026-11-11c | Claude Sonnet 5.5 (Anthropic) | Convergence file from a list of names: `CNV_FILE` is now a name or a list of candidate names (default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`), no longer `WORK_DIR + "femtic.cnv"`; it is passed to `fem.resolve_model_files()` and, for the annotation of a single model, searched first in the directory of the model file, then in `WORK_DIR`. The last row is read by column name (`fem.read_cnv_last()`); the setting `DISTORTION` and the guess from the number of columns are removed. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-12 | Claude Sonnet 5.5 (Anthropic) | Fault from two surface points. `kind="profile"` takes `dip` (default 90 = as before; otherwise the dipping plane through p1 -> p2, dipping to the right of p1 -> p2) and any slice may carry `overlay` (`True` or `Line2D` keywords, + `label`): that plane is also drawn on every other panel (trace on maps, dipping line on sections). New polyline-entry key `panels`. Documentation block and commented example in the script. Needs `femtic.py` and `femtic_viz.py` of the same date. Without `dip` / `overlay` the figures are unchanged. Tested on a synthetic mesh only. AI-generated; review before production use. New slice-spec key `panel=False`: the entry is no panel, it only draws its `overlay` line on all the other panels (fault trace without a fault panel). |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | Rewritten with the settings of `femtic_ens_plot_slices.py` (without the ensemble statistics) and several runs as in `femtic_mod_misfit.py` (`RUN_PATHS`, command line, `-w`, `ITERATION`). `MOD_*` names, lengths in km, new `OUT_DIR` / `OUT_PREFIX`, `MOD_QC_FILE`, `MOD_CATALOG`, `MOD_REF_*`, `MOD_ROI_*`; per-run mesh, site list, reference and alpha file; titles on by default. Fixes the broken `WORK_DIR` line (`NameError`). This readme was rewritten; its sections on embedded borehole columns described settings that the script no longer had. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26b | Claude Sonnet 5.5 (Anthropic) | Optional single-panel output (`MOD_SINGLE_PANELS`, default `False`): one figure per displayed slice. `RUN_PATHS` defaults to `["*_L2"]` (several runs) instead of one block file. Needs `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26c | Claude Sonnet 5.5 (Anthropic) | Defaults replaced by those of `femtic_ens_plot_slices.py` (paths in `templates/`, `RUN_PATHS = ["kra*/"]`, maps at 0-5 km, UTM display, sites on maps, region of interest from the sites, `jet_r` [0, 4], 3 x 3 layout, bottom colour bar). No change of the code. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26d | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N`, `"utm"` positions, profile `p1` / `p2` / `z_top` / `z_bot`, per-panel limits and polyline points (before: metres). A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only: same output as before for the same positions. AI-generated; review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | `"latlon"` = `[lat, lon]`, new `"lonlat"` = `[lon, lat]`. **Breaking:** `[lon, lat]` pairs tagged `"latlon"` (`p1` / `p2`, plane `point`, polylines) need `"lonlat"`. Needs `femtic.py`, `femtic_viz.py`, `util.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-30 | Claude Sonnet 5.5 (Anthropic) | New `MOD_PANEL_ALIGN` (`"center"` default, `"left"`, `"right"`, `"point"`) and `MOD_ALIGN_POINT`. Needs the `femtic_viz.py` of the same date. Tested on a synthetic mesh only. AI-generated; review before production use. |

## From the module docstring (`femtic_mod_plot_slice.py`)

```text
@modified 2026-11-26 (Claude Sonnet 5.5, Anthropic)

Provenance
----------
    2026-05-06  vrath / Claude Sonnet 4.6   Created, modelled on
                femtic_mod_edit.py plotting section.
    2026-05-06  vrath / Claude Sonnet 4.6   Added lat/lon and UTM slice-
                position input; pure-Python UTM forward projection;
                auto-derived UTM zone from mesh origin coordinates.
    2026-05-06  vrath / Claude Sonnet 4.6   Added estimate_utm_origin:
                least-squares mesh-centre estimation from N calibration
                sites with known model-local and geographic coordinates.
    2026-05-13  vrath / Claude Sonnet 4.6   Harmonised plotting config block
                with femtic_mod_edit.py: unified variable names, comments,
                and section header.
    2026-05-16  vrath / Claude Sonnet 4.6   Added borehole resistivity log
                step: BOREHOLE_* config block; CRS tagging on x/y positions.
    2026-05-23  vrath / Claude Sonnet 4.6   Moved pure geographic helpers to
                util.py; model-local helpers to femtic.py.  Script-level
                wrappers delegate to both.  SITE_NUMBER accepts list.
    2026-05-23  vrath / Claude Sonnet 4.6   SITE_DAT in mt_make_sitelist.py
                CSV format; read_site_dat() rewritten.
    2026-05-23  vrath / Claude Sonnet 4.6   PLOT_EQUAL_ASPECT config flag.
    2026-05-24  vrath / Claude Sonnet 4.6   Removed ENS_* block (moved to
                snippets.py).
    2026-05-24  vrath / Claude Sonnet 4.6   Moved read_site_position(),
                read_site_dat(), estimate_utm_origin(), _point_in_tet(),
                extract_borehole_log() to femtic.py.
    2026-05-25  vrath / Claude Sonnet 4.6   Added PLOT_SITES_MAPS /
                PLOT_SITES_SLICES, PROJECTION_DIST, SITE_MARKER_SLICES,
                DEPTH_KM, HORIZ_KM, PLOT_NROWS/NCOLS, PLOT_PANEL_HEIGHT/
                WIDTH/FIGSIZE.  UTM display in km.  Cmap deprecation fix.
    2026-05-26  Claude Sonnet 4.6 (Anthropic)
                Moved plot_model_slices / plot_borehole_logs into
                femtic_viz.py.  Added ALPHA_FILE / ALPHA_MODE /
                ALPHA_BLANK_THRESH config vars.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                Passed PLOT_XLIM/YLIM/ZLIM to slice panels.
    2026-05-31  vrath / Claude Sonnet 4.6 (Anthropic)
                Added invert_x per-panel key in PLOT_SLICES.
                Origin estimation now runs before UTM zone derivation.
                Hard-coded UTM_ORIGIN_* set to None (derived at runtime).
    2026-06-03  Claude Sonnet 4.6 (Anthropic)
                Split from femtic_mod_plot.py into femtic_mod_plot_slice.py
                (2-D slices + boreholes) and femtic_mod_plot_3d.py (PyVista
                3-D rendering).  Borehole: BOREHOLE_XLIM now in Ohm*m;
                z_top="surface" supported; lat/lon legend annotation and
                per-trace line-style keys in BOREHOLE_SITES.
                BOREHOLE_NPZ config var for NPZ data export.
                BOREHOLE_IN_SLICE config var: when True, borehole panels are
                embedded inside the slice figure as extra columns to the right
                via plot_model_slices(borehole_sites=...).
                _resolve_borehole_xy removed: CRS conversion for boreholes now
                handled natively in _sample_borehole_logs via utm_zone /
                utm_origin_e/n parameters (no longer needed in script).
                Standalone plot_borehole_logs call updated to pass utm_zone /
                utm_northern / utm_origin_e / utm_origin_n directly.
    2026-06-04  vrath / Claude Sonnet 4.6 (Anthropic)
                Borehole config block (BOREHOLE_*, PLOT_BOREHOLE) and step (6)
                moved to new sister script femtic_mod_plot_bh.py.
                plot_model_slices call: borehole_* parameters removed.
    2026-06-19  Claude Sonnet 4.6 (Anthropic)
                Added kind="profile" to PLOT_SLICES: a vertical fence section
                defined by two endpoint positions (p1, p2) each accepting
                model-local / UTM / latlon CRS tags; strike is derived from
                the p1→p2 azimuth; dip is fixed at 90.  New helper
                resolve_pos_two_point_profile() added to femtic.py;
                resolve_slice_positions() extended with the "profile" branch.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_mod_plot_slice_summary.md output at end of
                run: writes user-set (UPPERCASE) parameters, script path,
                and run date/time via utl.write_param_summary().
    2026-09-06  Claude Sonnet 5 (Anthropic)
                Added SHOW_MODEL_CENTRE (default True): marks the model
                origin on "map" panels whenever DISPLAY_COORDS is
                "utm"/"latlon" via fviz.plot_model_slices'
                show_model_centre parameter; override style with a
                MAP_MARKERS entry carrying "is_model_centre": True.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_mod_plot_slice_summary.md is
                now written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-08  Claude Sonnet 5.5 (Anthropic)
                Several models in one run: MODEL_FILE may be a list, a glob
                or run directories (MODEL_ITER selects the iteration; see the
                docstring), giving one figure per model plus an optional
                catalog PDF (BATCH_* settings; femtic.resolve_model_files,
                fviz.plot_model_slices_robust, fviz.append_catalog_page).
                One model behaves exactly as before. Takes over the
                per-member "single" figures of the former femtic_ens_plot.py.
                AI-generated; review before production use.
    2026-11-09  Claude Sonnet 5.5 (Anthropic)
                Dipping planes (kind="plane", dip != 90) fixed in
                fviz.plot_model_slices: strike is the geographic azimuth
                for every dip (dip towards strike + 90), the axes are the
                along-strike and down-dip distance from `point` [m], the
                default extent is the plane cut with the PLOT_XLIM x
                PLOT_YLIM x PLOT_ZLIM box; per-slice xlim = along-strike and
                ylim = down-dip range [m] relative to `point`. `point` may
                be model-local m, ([x, y, z], "model"), ([E, N, z], "utm")
                or ([lon, lat, z], "latlon") as before (resolved by
                fem.resolve_slice_positions). Needs the femtic_viz.py of
                the same date; vertical sections and other kinds unchanged.
                AI-generated; review before production use.

    2026-11-10  Claude Sonnet 5.5 (Anthropic)
                Slice maps were transposed (x = easting and y = northing
                exchanged: a NNE structure was drawn ENE). Cause: since
                2026-10-11 femtic.read_femtic_mesh no longer swaps the
                node columns by default, but mesh.dat holds x = northing,
                y = easting, while femtic_viz, the sites from site.dat and
                the slice positions use a geographic frame. New setting
                MESH_SWAP_XY (default True) sets fem.MESH_SWAP_XY before the
                mesh is read; None leaves femtic's default (no swap), False
                forces it. Only the orientation changes; values, colours and
                the slice geometry are as before. Checked on a synthetic
                mesh with a N30E block, not on real data.
                AI-generated; review before production use.

    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                Polylines. New PLOT_POLYLINES = {name: entry} (metres; {} =
                none): lines (faults, profiles, boundaries, ...) drawn on the
                slice panels. Maps show the polyline in plan view (optional
                z_range); vertical sections (ns, ew, plane, profile) show the
                parts within max_dist of the section plane, projected into it.
                Points may be model-local m or CRS-tagged ("utm" metres,
                "latlon" degrees, longitude first). Passed to
                fviz.plot_model_slices(polylines=...) with the other
                shared options. The intersection line of two slices can be
                computed with fviz.slice_intersection_polyline (comment under
                PLOT_POLYLINES). Needs the femtic_viz.py of the same date.
                With PLOT_POLYLINES = {} the figures are unchanged. Tested on
                a synthetic mesh only.
                AI-generated; review before production use.

    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                Titles and colour bar position. FIGURE_TITLE (and
                BATCH_TITLE) now take "auto" (block-file name; None keeps
                that meaning here), "" / False (none, default), text with
                placeholders ({label}, {tag}, {iter}, {nrms}, {alpha}, {file},
                {key}) or a dict per model (resolve_title in femtic_viz.py);
                new PANEL_TITLES (default True) and the colour bar settings
                CBAR_LOCATION ("panel" = one per panel, as before; "right" /
                "left" / "top" / "bottom" = one joint bar), CBAR_SHRINK,
                CBAR_THICKNESS [cm], passed to fviz.plot_model_slices as
                panel_titles, cbar_location, cbar_shrink, cbar_thickness. The
                defaults leave the figures unchanged (a title given through
                BATCH_TITLE is now filled in by the same function; "{nrms}"
                still shows 3 decimals). Needs the femtic_viz.py of the same
                date.
                AI-generated; review before production use.

    2026-11-11c Claude Sonnet 5.5 (Anthropic)
                Convergence file from a list of names. CNV_FILE is now a name
                or a list of candidate names (default ["femtic.cnv",
                "FEMTIC-DABIC.cnv"]; the first one that exists is used, names
                are also matched ignoring case; a full path still works),
                no longer WORK_DIR + "femtic.cnv". It is passed on to
                fem.resolve_model_files() (cnv_name) and, for the nRMS /
                alpha annotation of a single model, searched first in the
                directory of the model file, then in WORK_DIR. The last row
                is read by column name (fem.read_cnv_last()); the setting
                DISTORTION and the guess from the number of columns (10 =
                distortion) are removed, since the header row decides. Needs
                the femtic.py of the same date.
                AI-generated; review before production use.

    2026-11-12  Claude Sonnet 5.5 (Anthropic)
                Fault from two surface points. kind="profile" takes an
                optional `dip` (default 90 = vertical fence as before): with
                dip != 90 it is the dipping plane through p1 -> p2 (dips to
                the right of p1 -> p2). Any slice entry may carry `overlay`
                (True or Line2D keywords, + label): that plane is also drawn
                on every other panel (trace on maps, dipping line on
                sections). Documentation block and commented example under
                PLOT_SLICES. Needs femtic.py and femtic_viz.py of the same
                date. Entries without `dip` / `overlay`: figures unchanged.
                Tested on a synthetic mesh only.
                AI-generated; review before production use.

    2026-11-12  Claude Sonnet 5.5 (Anthropic)
                Fault trace without a fault panel: `panel=False` on an
                entry with `overlay` makes it no panel, it only draws its
                line on all the other panels. Documentation block and
                commented example under PLOT_SLICES extended. Needs
                femtic_viz.py of the same date. Tested on a synthetic mesh
                only.
                AI-generated; review before production use.

    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                Rewritten with the settings of femtic_ens_plot_slices.py
                (without the ensemble statistics) and several runs as in
                femtic_mod_misfit.py. CHANGED: MODEL_FILE / PLOT_FILE /
                MODEL_ITER / BATCH_* -> RUN_PATHS, ITERATION (default "best"),
                command line and -w / --work-dir; OUT_DIR, OUT_PREFIX,
                OUT_PREFIX_DIR, MOD_QC_FILE, MOD_CATALOG, MOD_PLOT_FORMAT.
                PLOT_* and unprefixed settings are now MOD_*, and lengths are
                km (model-local positions, z0, limits, projection distance,
                polylines, markers). New: MOD_REF_*, MOD_ROI_*, MOD_VERT_EXAG,
                MOD_TICK_DECIMALS, MOD_SHOW_IN_SPYDER, main(). Figure titles
                are on by default (MOD_TITLE = "auto"). Mesh, site list,
                reference and alpha file, mesh centre and sites are per run.
                nRMS box and title use the row of the plotted iteration in the
                run's own convergence file (before: one model = last row, with
                WORK_DIR as fall-back). Fix: the broken WORK_DIR line raised
                NameError. Needs femtic.py and femtic_viz.py of the same date.
                Tested on synthetic files only.
                AI-generated; review before production use.

    2026-11-26b Claude Sonnet 5.5 (Anthropic)
                Optional single-panel output: new MOD_SINGLE_PANELS (default
                False) draws one figure per displayed slice
                (fviz.single_panel_jobs). RUN_PATHS now defaults to the glob
                "*_L2" (all run directories, ITERATION) instead of one block
                file. Needs femtic_viz.py of the same date. Tested on
                synthetic files only. AI-generated; review before production
                use.
    2026-11-26c Claude Sonnet 5.5 (Anthropic)
                Default settings replaced by those of
                femtic_ens_plot_slices.py; the former ones (carried over from
                the earlier script) did not fit the current surveys: WORK_DIR
                (Krafla ensemble), RUN_PATHS ["kra*/"], mesh, site list,
                observe and reference file in templates/, MOD_SLICES (maps at
                0 ... 5 km), MOD_MAP_MARKERS (model centre), UTM display,
                sites on maps, region of interest from the sites
                (MOD_ROI_AUTO, MOD_*LIM None), "jet_r" [0, 4], 3 x 3 layout,
                one colour bar at the bottom, font sizes, MOD_DPI 400. No
                change of the code. Tested on synthetic files only.
                AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N, (value, 'utm') positions, profile p1 / p2 / z_top / z_bot
              / xlim / ylim, per-panel limits and polylines. Needs femtic.py
              of the same date. Tested on synthetic files only.
              AI-generated; review before production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Geographic CRS tags: "latlon" = [lat, lon], new "lonlat" =
              [lon, lat], in MOD_SLICES, MOD_POLYLINES and MOD_MAP_MARKERS
              (lonlat=...). BREAKING: [lon, lat] pairs tagged "latlon" in p1
              / p2, plane points or polylines (older entries above) need
              "lonlat". The origin check recognises both tags; commented
              examples retagged. Needs femtic.py, femtic_viz.py, util.py of
              the same date. Tested on synthetic files only. AI-generated;
              review before production use.

    2026-11-30  Claude Sonnet 5.5 (Anthropic)
                New MOD_PANEL_ALIGN ("center" default, "left", "right",
                "point"; None = no alignment step) and MOD_ALIGN_POINT (position for "point", None by
                default): horizontal alignment of the panels stacked in one
                grid column (no effect with MOD_SINGLE_PANELS). A tagged
                MOD_ALIGN_POINT is included in the origin check. Needs the
                femtic_viz.py of the same date. Tested on a synthetic mesh
                only.
                AI-generated; review before production use.
```
