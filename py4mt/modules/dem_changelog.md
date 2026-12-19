# dem -- changelog

Change history of `dem.py` and its readme `dem_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`dem_readme.md`)

### Testing

Tested through `scripts/general/test_femtic_plot_sitemap.py` on synthetic files,
with a stand-in for `rasterio` and without network access. The reading of real
GeoTIFF files, the warping of projected rasters and the downloads have not been
run.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | Created from the DEM functions of `femtic_plot_sitemap.py` (written 2026-11-21, Claude): explicit `say` and `user_agent` arguments; `_raster_errors()` / `_tile_report()` are now `raster_errors()` / `tile_report()`; constants without leading underscore; new `load_dem()` and `dem_credit()`. AI-generated; review before production use. |

## From the module docstring (`dem.py`)

```text
Changelog
---------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            created. The DEM functions of femtic_plot_sitemap.py (written
            2026-11-21, Claude) moved here; changes: explicit `say` and
            `user_agent` arguments; _raster_errors() and _tile_report() are now
            raster_errors() and tile_report(); the constants have lost their
            leading underscore; load_dem() and dem_credit() are new (the DEM
            steps of the script's run()). Tested on synthetic files only, with
            a stand-in for rasterio and without network access.

@modified 2026-11-27
```
