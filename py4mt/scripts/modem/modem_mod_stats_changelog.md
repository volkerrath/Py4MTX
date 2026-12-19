# modem_mod_stats -- changelog

Change history of `modem_mod_stats.py` and its readme `modem_mod_stats_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_mod_stats_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`HPADS`, `VPADS`, `OUT_FORMAT`, `BLANK`, `RHOAIR`, `MOD_HIST`, `PLOT_FORMAT`, `WORK_DIR`, `M_FILE`, `MODELS`, `PDF_CATALOG`, `PDF_CATALOG_NAME`, `MOD_FILE_ENS`). |
| **Unused imports** | Removed `time` (not used). |
| **Unused variables** | Removed `rng`, `blank` (shadowed), `rhoair` (shadowed by constant). |
| **Fragile counter** | Replaced `imod = -1` + increment with `enumerate()`. |
| **Fragile ensemble init** | Replaced `imod == 0` check with `ModEns is None` guard. |
| **Provenance line** | Added cleanup date to docstring. |

### Changes 2026-11-11 (titles)

`HIST_TITLE` (table above). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before; the script was not run (needs ModEM models).
