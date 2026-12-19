# mt_kmz_waldim -- changelog

Change history of `mt_kmz_waldim.py` and its readme `mt_kmz_waldim_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_kmz_waldim_readme.md`)

### Bugs fixed during earlier cleanup (2 Mar 2026)

| Bug | Description |
|-----|-------------|
| **`kml` variable shadow** | Boolean flag overwritten by KML object. Renamed: `SAVE_KML`/`SAVE_KMZ` for flags, `kml_obj` for the object. |
| **Duplicated styling code** | Extracted into `_style_site()` helper. |
| **Unused variable** | `bnd_name` defined but never used. Removed. |

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`WORK_DIR`, `EDI_DIR`, `USE_FREQS`, `CLASS3`, `SAVE_KML`, `SAVE_KMZ`, `SITE_ICON`, `SITE_TCOLOR`, `SITE_TSCALE`, `SITE_ISCALE`, `KML_DIR`, `KML_FILE`, `DIM_FILE`, `DIM_DIR`, `ICON_DIR`, `DESC`). |
| **Provenance line** | Added cleanup date to docstring. |
