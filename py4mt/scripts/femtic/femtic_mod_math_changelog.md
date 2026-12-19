# femtic_mod_math -- changelog

Change history of `femtic_mod_math.py` and its readme `femtic_mod_math_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_mod_math_readme.md`)

### Changelog

| Date | Author | Change |
|---|---|---|
| 2026-06-11 | vrath / Claude Sonnet 4.6 (Anthropic) | Created. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_mod_math_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_mod_math_summary.md` is now written to `ENSEMBLE_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `CNV_FILE` (one name or a list of candidate names; default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`). The file is found with `fem.find_cnv_file()` and its last row is read by column name (`fem.read_cnv_last()`) instead of the fixed positions 0 and 8, which fitted only the layout with distortion columns. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | Optional single-panel output (`PLOT_SINGLE_PANELS`, default `False`): one figure per slice. Needs `femtic_viz.py` of the same date. Tested on synthetic files only. AI-generated; review before production use. |
| 2026-11-26b | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `SMOOTH_SIGMA` (3.0), `PLOT_SLICES`, `PLOT_XLIM / YLIM / ZLIM`, `PROJECTION_DIST`, `UTM_ORIGIN_E / _N`, `MAP_MARKERS` (before: metres; the defaults are the same lengths written in km). Personal settings in metres must be converted; a value that looks like metres stops with an error (`fem.KmUnitError`), smaller values given in metres are read as km. Needs `femtic.py` of the same date. Tested on synthetic files only: same model files and figures as before. AI-generated; review before production use. |

## From the module docstring (`femtic_mod_math.py`)

```text
Provenance
----------
    2026-06-11  vrath / Claude Sonnet 4.6 (Anthropic)
                Created, modelled on femtic_rto_post.py (ensemble loading /
                nRMS filter) and femtic_mod_edit.py (smooth operation, plotting
                config, insert_model I/O).  New SUBSET_LIST / BLOCK_FILES
                input modes.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_mod_math_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_mod_math_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                New setting CNV_FILE (one name or a list of candidate names
                of the convergence file; default ["femtic.cnv",
                "FEMTIC-DABIC.cnv"]). The file is found with
                fem.find_cnv_file() and its last row is read by column name
                (fem.read_cnv_last()) instead of fixed positions 0 and 8,
                which fitted only the layout with distortion columns. Needs
                the femtic.py of the same date. AI-generated; review before
                production use.
    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                Optional single-panel output: new PLOT_SINGLE_PANELS (default
                False) draws one figure per slice (fviz.single_panel_jobs).
                Needs femtic_viz.py of the same date. Tested on synthetic
                files only. AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns SMOOTH_SIGMA (3.0),
              PLOT_SLICES, PLOT_XLIM / YLIM / ZLIM, PROJECTION_DIST,
              UTM_ORIGIN_E / _N and MAP_MARKERS. Needs femtic.py of the same
              date. Tested on synthetic files only. AI-generated; review
              before production use.
```
