# femtic_mod_plot_3d -- changelog

Change history of `femtic_mod_plot_3d.py` and its readme `femtic_mod_plot_3d_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_mod_plot_3d_readme.md`)

### Migration from the earlier version (2026-11-26)

| Old | New |
|---|---|
| `MODEL_FILE` | `RUN_PATHS`, `ITERATION` |
| `MESH_FILE` | `MOD_MESH` |
| `OCEAN`, `AIR_RHO`, `OCEAN_RHO` | `MOD_OCEAN`, `MOD_AIR_RHO`, `MOD_OCEAN_RHO` |
| `PLOT_XLIM/YLIM/ZLIM` (m) | `MOD_XLIM/YLIM/ZLIM` (km) |
| `PLOT3D_FILE` | `MOD_PLOT_FORMAT`, `MOD_3D_FILE` |
| `PLOT3D_VTU_FILE` | `MOD_3D_VTU` |
| `PLOT3D_CLIM`, `PLOT3D_CMAP` | `MOD_CLIM`, `MOD_CMAP` |
| `PLOT3D_SLICE_*` (m) | `MOD_3D_SLICE_*` (km) |
| `PLOT3D_<name>` | `MOD_3D_<name>` |
| `PLOT_DPI` (unused) | `MOD_3D_SCREENSHOT_SCALE` |
| `SITE_DAT`, `UTM_*`, `ORIGIN_METHOD` | `MOD_SITE_DAT`, `MOD_UTM_*`, `MOD_ORIGIN_METHOD` (for the region of interest) |

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-05-13 | vrath / Claude Sonnet 4.6 | Created as step (5) inside `femtic_mod_plot.py`; `PLOT3D` config block |
| 2026-05-26 | Claude Sonnet 4.6 | `plot_model_3d` moved into `femtic_viz.py`; `PLOT3D_VTU_FILE` added; `PLOT3D_FILE` default changed to `.png` |
| 2026-05-27 | vrath / Claude Sonnet 4.6 | `PLOT_XLIM/YLIM/ZLIM` passed for spatial clipping of VTU export and scene |
| 2026-05-31 | vrath / Claude Sonnet 4.6 | Origin estimation before UTM zone derivation; hard-coded `UTM_ORIGIN_*` set to `None` |
| 2026-06-03 | Claude Sonnet 4.6 | **Split** from `femtic_mod_plot.py` → `femtic_mod_plot_3d.py` (this script) + `femtic_mod_plot_slice.py` |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_mod_plot_3d_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_mod_plot_3d_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | Settings named as in the other plot scripts (`MOD_*`, km) and several runs as in `femtic_mod_misfit.py` (`RUN_PATHS`, command line, `-w`, `ITERATION`); `OUT_DIR` / `OUT_PREFIX`, `MOD_PLOT_FORMAT`, `MOD_3D_VTU`, `MOD_3D_FILE`. UTM origin and `SITE_DAT` settings removed (unused for the scene). Fixes: `MOD_MESH_SWAP_XY` (default `True`) now sets the x/y orientation; region 1 gets the ocean resistivity only if the model has an ocean. This readme was rewritten. Run with a PyVista stand-in only. AI-generated; review before production use. |
| 2026-11-26c | Claude Sonnet 5.5 (Anthropic) | Defaults as in `femtic_ens_plot_slices.py` (`WORK_DIR`, `RUN_PATHS = ["kra*/"]`, mesh in `templates/`, `jet_r` [0, 4], no fixed clip box); new `MOD_ROI_*`, `MOD_SITE_DAT`, `MOD_UTM_*`, `MOD_ORIGIN_METHOD`; `MOD_3D_SLICE_Z` [1, 3] km. Run with a PyVista stand-in only. AI-generated; review before production use. |
| 2026-11-26d | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N` are UTM km (before: m). A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only: same output as before for the same positions. AI-generated; review before production use. |

## From the module docstring (`femtic_mod_plot_3d.py`)

```text
@modified 2026-11-26 (Claude Sonnet 5.5, Anthropic)

Provenance
----------
    2026-05-13  vrath / Claude Sonnet 4.6   Created as part of
                femtic_mod_plot.py; PLOT3D config block with axis-aligned
                x/y/z slices, oblique planes, and iso-surfaces via
                fviz.plot_model_3d.  Output: interactive HTML or screenshot.
    2026-05-26  Claude Sonnet 4.6 (Anthropic)
                Added PLOT3D_VTU_FILE config var; changed PLOT3D_FILE default
                from .html to .png.  plot_model_3d moved into femtic_viz.py.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                Passed PLOT_XLIM/YLIM/ZLIM to plot_model_3d for spatial
                clipping of the VTU export and PyVista scene.
    2026-05-31  vrath / Claude Sonnet 4.6 (Anthropic)
                Origin estimation now runs before UTM zone derivation.
                Hard-coded UTM_ORIGIN_* set to None (derived at runtime).
    2026-06-03  Claude Sonnet 4.6 (Anthropic)
                Split from femtic_mod_plot.py into femtic_mod_plot_slice.py
                (2-D slices + boreholes) and femtic_mod_plot_3d.py (this
                script, PyVista 3-D rendering only).
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_mod_plot_3d_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_mod_plot_3d_summary.md is now
                written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.

    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                Settings named as in the other plot scripts and several runs as
                in femtic_mod_misfit.py. CHANGED: MODEL_FILE -> RUN_PATHS,
                ITERATION (default "best"), command line and -w / --work-dir;
                OUT_DIR, OUT_PREFIX, OUT_PREFIX_DIR; PLOT3D_FILE ->
                MOD_PLOT_FORMAT / MOD_3D_FILE (file names
                <run>_iterN_3d.<ext>); PLOT3D_VTU_FILE -> MOD_3D_VTU; PLOT_*
                and PLOT3D_* -> MOD_* / MOD_3D_*, with slice positions, plane
                origins and limits in km; MOD_CLIM and MOD_3D_ISOVALUES are
                log10(Ohm.m) for both scalars; PLOT_DPI (unused) ->
                MOD_3D_SCREENSHOT_SCALE. Removed: the UTM origin and SITE_DAT
                settings (computed and printed only, not used for the scene;
                the script stopped without them). New: main().
                Fix: MOD_MESH_SWAP_XY (default True) now sets
                fem.MESH_SWAP_XY; without it x / y followed the mesh file
                (x = northing) instead of x = easting as documented.
                Fix: region 1 was always set to MOD_OCEAN_RHO; now only if
                the model has an ocean (MOD_OCEAN).
                Needs femtic.py and femtic_viz.py of the same date. Run with
                a PyVista stand-in only (no rendering tested).
                AI-generated; review before production use.
    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                Default settings taken from the femtic_ens_plot_* scripts:
                WORK_DIR (Krafla ensemble), RUN_PATHS ["kra*/"], MOD_MESH in
                templates/, MOD_CMAP "jet_r", MOD_CLIM [0, 4], no fixed clip
                box (MOD_XLIM / YLIM / ZLIM None). New: MOD_ROI_AUTO,
                MOD_ROI_PAD_XY, MOD_ROI_ZLIM, MOD_SITE_DAT, MOD_UTM_* and
                MOD_ORIGIN_METHOD (clip box from the sites, as in the slice
                script). MOD_3D_SLICE_Z [1, 3] km. Run with a PyVista
                stand-in only. AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N. Needs femtic.py of the same date. Tested on synthetic
              files only. AI-generated; review before production use.
```
