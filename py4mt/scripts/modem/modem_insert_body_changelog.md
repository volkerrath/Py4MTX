# modem_insert_body -- changelog

Change history of `modem_insert_body.py` and its readme `modem_insert_body_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_insert_body_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`RHOAIR`, `MOD_FILE_IN`, `MOD_FILE_OUT`, `ACTION`, `CONDITION`, `ELL`, `BODIES`, `ADDITIVE`, `SMOOTHER`). |
| **Unused imports** | Removed `jac_proc` (not used in this script). |
| **Unused variables** | Removed `rng`, `nan` (never used). |
| **Provenance line** | Added cleanup date to docstring. |

### Changes 2 Aug 2026

| Change | Description |
|--------|-------------|
| **`outside` parameter** | `modem.insert_body` and `modem.insert_body_condition` gained an `outside=None` keyword to replace every cell outside the inserted body's geometry with a fixed resistivity value or `NaN`. See "Masking the exterior" above. Default `None` preserves prior behaviour exactly. |
| **`OUTSIDE` config constant** | Added to `modem_insert_body.py` and threaded into both the `insert_body_condition` (non-additive) and `insert_body` (additive) calls. |
