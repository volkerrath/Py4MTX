# util -- changelog

Change history of `util.py` and its readme `util_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`util_readme.md`)

### Testing (DEM)

The former `dem.py` was tested through
`scripts/general/test_femtic_plot_sitemap.py` on synthetic files, with a
stand-in for `rasterio` and without network access. The reading of real GeoTIFF
files, the warping of projected rasters and the downloads have not been run.

---

Author: Volker Rath (DIAS)
Modified: 2026-03-25 — added ft_convention.py section; Claude Sonnet 4.6 (Anthropic)  
Modified: 2026-03-26 — added unpack_compressed(), pack_compressed(), run_queue() sections; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-04-02 — added petrophysical models section (merged from resistivity_models.py); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-05-25 — moved numerical utilities (KL divergence, L-curve, DCT, residual norms) to `inverse.py`; removed shims; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-07-27 — `utm_zone_from_latlon`: raises a clear, actionable `ValueError` when `lat`/`lon` are `None` (or non-numeric) instead of an opaque `TypeError` from `float(None)`; also validates that a real `lat` is still supplied when `override` is given (needed for the hemisphere sign). No change to normal-case behavior. Claude Sonnet 5 (Anthropic)
Modified: 2026-10-28 -- `write_param_summary(fname, namespace=None, out_path=None, out_dir=None)`: new `out_dir` argument. The per-script `<script>_summary.md` is written to `out_dir` (created if missing) -- the scripts pass their own working directory (`WORK_DIR`, `ENSEMBLE_DIR`, ...) -- instead of next to the script; without `out_dir`, or if it cannot be written, the old location (script directory) is used; `out_path` still overrides both. Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-20 -- new `utm_common_zone()`, `utm_central_meridian()`, `utm_scale_factor()` (one UTM zone for a survey that crosses a zone boundary; used by `mt_make_sitelist.py`); tests in `scripts/general/test_utm_common_zone.py`. Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-27 -- DEM routines written as `modules/dem.py` (from `femtic_plot_sitemap.py`). Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use  
Modified: 2026-11-29 -- new `GEO_TAGS`, `geo_to_latlon()`, `check_lon_in_zone()`: `"latlon"` = `[lat, lon]` and `"lonlat"` = `[lon, lat]` for all CRS-tagged positions. Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use  
Modified: 2026-11-29 -- merged `dem.py` and `dem_readme.md` (section "Digital elevation models (DEM)"). Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use

## From the module docstring (`util.py`)

```text
Modified: 2026-03-25 — added section headers; docstrings for undocumented functions; get_percentile verbose parameter; cleanup; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-03-26 — added unpack_compressed(), pack_compressed(), run_queue(); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-04-02 — merged resistivity_models.py (petrophysical models); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-05-23 — added utm_zone_from_latlon(), latlon_to_utm_zn(), utm_to_latlon_zn() (zone+hemisphere API with pyproj-primary / Helmert fallback); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-05-25 — moved KL divergence, L-curve, DCT wrappers, fractional derivative, and residual-norm helpers to inverse.py; removed shims; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-08-13 — added write_param_summary() (writes a per-script Markdown summary of UPPERCASE user-set parameters, script path, and run date/time); Claude Sonnet 5 (Anthropic)
Modified: 2026-10-28 -- write_param_summary(): new out_dir argument, so the summary can be written to the working directory set in the calling script instead of next to it (falls back to the script directory if out_dir cannot be used); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-11 -- new section "Plot title and colour bar settings": resolve_title() and check_cbar_location(), the title and colour bar location settings shared by the plot scripts (same logic as femtic_viz.resolve_title / check_cbar_location, repeated here so that scripts need no femtic_viz); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-20 -- new utm_common_zone(), utm_central_meridian() and utm_scale_factor() (one UTM zone for a whole survey, so that sites on both sides of a zone boundary share one grid; used by mt_make_sitelist.py); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-29 -- new GEO_TAGS, MAX_ZONE_OFFSET_DEG, geo_to_latlon() and check_lon_in_zone(): one definition of the two geographic CRS tags, "latlon" = [lat, lon] and "lonlat" = [lon, lat], with a plausibility check against exchanged latitude and longitude; Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-29 -- merged modules/dem.py (new section "Digital elevation models (DEM)", code unchanged; dem.py removed, use util instead); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
```
