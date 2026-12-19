# femtic_convergence_plot -- changelog

Change history of `femtic_convergence_plot.py` and its readme `femtic_convergence_plot_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_convergence_plot_readme.md`)

### Provenance table (readme)

| Date       | Author | Change                                       |
|------------|--------|----------------------------------------------|
| 2025       | vrath  | Created.                                     |
| 2026-03-03 | Claude | Renamed user-set parameters to UPPERCASE.    |
| 2026-08-13 | Claude Sonnet 5 | Added `femtic_convergence_plot_summary.md` output at end of run: user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-08 | Claude Sonnet 5.5 | Convergence file name configurable via `CNV_FILE` (default `femtic.cnv`; list of candidates allowed); column positions now read from the header row via `fem.read_cnv()` instead of fixed indices. AI-generated; review before production use. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_convergence_plot_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `CNV_FILE` now defaults to the list `["femtic.cnv", "FEMTIC-DABIC.cnv"]` (as in the other `femtic_*` scripts); a run directory without any of the files is skipped with a message (`read_cnv` raises `FileNotFoundError`, now caught). Needs the `femtic.py` of the same date. AI-generated; review before production use. |

## From the module docstring (`femtic_convergence_plot.py`)

```text
Provenance:
    2025       vrath   Created.
    2026-03-03 Claude  Renamed user-set parameters to UPPERCASE.
    2026-08-13 Claude Sonnet 5 (Anthropic)
                       Added femtic_convergence_plot_summary.md output at
                       end of run: writes user-set (UPPERCASE) parameters,
                       script path, and run date/time via
                       utl.write_param_summary().
    2026-10-08 Claude Sonnet 5.5 (Anthropic)
                Convergence file name is now configurable (CNV_FILE,
                default "femtic.cnv"; a list of candidates is allowed,
                first existing wins) via fem.resolve_cnv_path(), which
                requires the femtic.py of the same date. Also replaced the
                hard-coded column indices (nline[5], [7], [8]) by
                fem.read_cnv(), which reads column positions from each
                file's header row, as in the other femtic_* scripts.
                AI-generated; review before production use.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_convergence_plot_summary.md
                is now written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                New PLOT_TITLE in the form of the title settings of all
                plot scripts: "auto" (default; the title of before: the
                PLOT_NAME and the first alpha), None / False / "" (no
                title), text (placeholders {plot_name}, {alpha}, {what},
                {dir}, {run}) or a dict {run directory name: spec, "default":
                spec}, via fviz.resolve_title() (femtic_viz.py of the same
                date). The figures with the default are unchanged.
                AI-generated; review before production use.
    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                CNV_FILE now defaults to the list ["femtic.cnv",
                "FEMTIC-DABIC.cnv"] (as in the other femtic_* scripts); a run
                directory without any of the files is skipped with a message
                (read_cnv raises FileNotFoundError, now caught). Needs the
                femtic.py of the same date. AI-generated; review before
                production use.
```
