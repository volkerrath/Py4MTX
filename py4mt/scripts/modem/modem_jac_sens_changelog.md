# modem_jac_sens -- changelog

Change history of `modem_jac_sens.py` and its readme `modem_jac_sens_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_jac_sens_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`BLANK`, `RHOAIR`, `INP_FORMAT`, `OUT_FORMAT`, `MOD_EXT`, `WORK_DIR`, `J_NAME`, `J_FILE`, `M_FILE`, `M_ORIG`, `SIZ_EXTRACT`, `TOPO_EXTRACT`, `SPLITS`, `NO_REIM`, `NORM_LOCAL`, `PER_INTERVALS`, `TYPE`, `TRANSFORM`, `SENS_DIR`). |
| **Unused variables** | Removed `rng` (never used). |
| **Provenance line** | Added cleanup date to docstring. |
