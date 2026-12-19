# femtic_rto_rough -- changelog

Change history of `femtic_rto_rough.py` and its readme `femtic_rto_rough_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_rto_rough_readme.md`)

### Provenance table (readme)

| Date       | Author | Change                                       |
|------------|--------|----------------------------------------------|
| 2025-07-24 | vrath  | Created.                                     |
| 2026-03-03 | Claude | Renamed user-set parameters to UPPERCASE.    |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_rto_rough_summary.md` output at end of run: user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | `get_roughness` and `check_sparse_matrix` now called from `ensembles` (`ens.`), where they live; `fem.` calls raised `AttributeError`. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_rto_rough_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |

## From the module docstring (`femtic_rto_rough.py`)

```text
Provenance:
    2025-07-24  vrath   Created.
    2026-03-03  Claude  Renamed user-set parameters to UPPERCASE.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_rto_rough_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_rto_rough_summary.md is now
                written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
```
