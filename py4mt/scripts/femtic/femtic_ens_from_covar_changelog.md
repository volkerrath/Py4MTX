# femtic_ens_from_covar -- changelog

Change history of `femtic_ens_from_covar.py` and its readme `femtic_ens_from_covar_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_ens_from_covar_readme.md`)

### Provenance table (readme)

| Date       | Author | Change                                       |
|------------|--------|----------------------------------------------|
| 2025       | vrath  | Created.                                     |
| 2026-03-03 | Claude | Renamed user-set parameters to UPPERCASE.    |
| 2026-08-13 | Claude Sonnet 5 | Added `femtic_ens_from_covar_summary.md` output at end of run: user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_ens_from_covar_summary.md` is now written to `NEW_ENSEMBLE_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=NEW_ENSEMBLE_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | `femtic_ens_from_covar_summary.md` ends with the contents of the results `.npz` that was read (`COVAR_RESULTS`): every key with shape, type and meaning (`fem.append_results_contents()`; needs the `femtic.py` of the same date). Nothing else changes. AI-generated; review before production use. |

## From the module docstring (`femtic_ens_from_covar.py`)

```text
Provenance:
    2025       vrath   Created.
    2026-03-03 Claude  Renamed user-set parameters to UPPERCASE.
    2026-08-13 Claude Sonnet 5 (Anthropic)
                       Added femtic_ens_from_covar_summary.md output at end
                       of run: writes user-set (UPPERCASE) parameters,
                       script path, and run date/time via
                       utl.write_param_summary().
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                       The parameter summary
                       femtic_ens_from_covar_summary.md is now written to
                       the working directory set in this script
                       (NEW_ENSEMBLE_DIR) instead of next to the script:
                       utl.write_param_summary(fname,
                       out_dir=NEW_ENSEMBLE_DIR). Needs the util.py of the
                       same date (new out_dir argument). AI-generated;
                       review before production use.
    2026-11-22  Claude Sonnet 5.5 (Anthropic)
                       femtic_ens_from_covar_summary.md now ends with the
                       contents of the results .npz that was read
                       (COVAR_RESULTS): every key with shape, type and
                       meaning (fem.append_results_contents(), femtic.py of
                       the same date). Nothing else changes. AI-generated;
                       review before production use.
```
