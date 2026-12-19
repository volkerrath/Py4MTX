# mt_plot_rjmcmc -- changelog

Change history of `mt_plot_rjmcmc.py` and its readme `mt_plot_rjmcmc_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_plot_rjmcmc_readme.md`)

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`WORK_DIR`, `EDI_DIR`, `RES_DIR`, `PLT_DIR`, `PLOT_FMT`, `RHO_PLOT_LIM`, `DEPTH_PLOT_LIM`, `LOG_DEPTH`, `COLOR_MAP`, `PDF_CATALOG`, `PDF_CATALOG_NAME`, `OUT_STRNG`, `DATA_OUT`, `DATA_NAME`, `W_REF`). |
| **Provenance line** | Added cleanup date to docstring. |

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` (table above). The position of the colour bar cannot be chosen in `plotrjmcmc` (hand-placed axes); see `plotrjmcmc_readme.md`. Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-27 (figure size in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New setting
`PLOT_SIZE = (27.94, 20.32)` [cm] (width, height of the station figures; before:
`"11x8"` inch, fixed in the code).  Checked only as far as the value that is
passed to `plotrjmcmc`; the script was not run on rjmcmc results.
