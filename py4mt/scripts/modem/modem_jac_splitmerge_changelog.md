# modem_jac_splitmerge -- changelog

Change history of `modem_jac_splitmerge.py` and its readme `modem_jac_splitmerge_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_jac_splitmerge_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`WORK_DIR`, `TASK`, `MERGED_FILE`, `M_FILES`, `S_FILE`, `SPLIT`, `PER_INTERVALS`). |
| **Shadow variable** | Renamed local `nF` in split-by-freq to `nBands` to avoid shadowing the outer `nF`. |
| **Provenance line** | Added cleanup date to docstring. |
