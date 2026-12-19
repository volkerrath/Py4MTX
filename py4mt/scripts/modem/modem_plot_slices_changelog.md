# modem_plot_slices -- changelog

Change history of `modem_plot_slices.py` and its readme `modem_plot_slices_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_plot_slices_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`RHOAIR`, `COMPONENTS`, `USE_ANISO`, `WORK_DIR`, `MOD_FILE`, `PLOT_FILE`). |
| **Unused variables** | Removed `rng = np.random.default_rng()` and `nan = np.nan` (never used). |
| **Hard-coded paths** | Replaced hard-coded `mypath` with `PY4MTX_ROOT` env var (consistent with other scripts). |
| **Provenance line** | Added cleanup date to docstring. |
