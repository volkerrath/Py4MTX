# mt_plot_strikes -- changelog

Change history of `mt_plot_strikes.py` and its readme `mt_plot_strikes_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_plot_strikes_readme.md`)

### Bugs fixed during earlier cleanup (2 Mar 2026)

| Bug | Description |
|-----|-------------|
| **Wrong docstring** | Said "produces a site list". Replaced. |
| **Unused imports** | `getpass`, `datetime`, `contextily`, `PdfPages` removed. |
| **Hard-coded `PY4MTX_DATA`** | Removed override. |
| **Unused variables** | `rng`, `nan`, `blank`, `rhoair` removed. |
| **Hard-coded survey name** | `'enfield'` changed to use `SURVEY_NAME`. |

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`EPSG`, `WORK_DIR`, `EDI_DIR`, `SURVEY_NAME`, `COLLECTION`, `FROM_EDIS`, `PLT_DIR`, `PLOT_FMT`, `DPI`, `PDF_CATALOG`, `PDF_CATALOG_NAME`). |
| **Import fix** | `from dtpy import …` corrected to `from mtpy import …` (dtpy is not a real package; this was likely a typo or alias). |
| **Provenance line** | Added cleanup date to docstring. |
