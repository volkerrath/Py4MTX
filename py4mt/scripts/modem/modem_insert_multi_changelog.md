# modem_insert_multi -- changelog

Change history of `modem_insert_multi.py` and its readme `modem_insert_multi_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_insert_multi_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`BLANK`, `RHOAIR`, `MOD_DIR_IN`, `MOD_DIR_OUT`, `MOD_FILE_IN`, `MOD_FILE_OUT`, `MOD_ORIG`, `SVD_FILE`, `MOD_OUT_SINGLE`, `PADDING`, `BODY_MASK`, `BODY_VAL`, `FLIP`, `MODEL_SET`, `METHOD`). |
| **Unused imports** | Removed `numpy.linalg` (not used). |
| **Unused variables** | Removed `rng`, `nan` (never used). |
| **Provenance line** | Added cleanup date to docstring. |
