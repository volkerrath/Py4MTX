# mt_make_sitelist -- changelog

Change history of `mt_make_sitelist.py` and its readme `mt_make_sitelist_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_make_sitelist_readme.md`)

### Provenance table (readme)

| Modified | 2026-05-23 — UTM zone auto-derived per site via `util.utm_zone_from_latlon` / `util.latlon_to_utm_zn`; FEMTIC output now includes easting & northing; removed COORDS/EPSG; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-11-20 -- sites may lie in different UTM zones: one common zone for the whole survey (`UTM_ZONE_MODE = "common"`, default); zone report, scale warning, zone comment line; Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use |
| Modified | 2026-11-22 -- `WHAT_FOR = "femticpy"` merged in from `mt_make_sitelist_more.py` (tab-separated list: name, easting km, northing km, depth); format resolved once into `FORMAT`; FEMTIC option renamed `"femtic_site"` (was `"fem"`/`"femtic"`); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use |

### Tests

`test_utm_common_zone.py` (69 cases): zone choice (boundary, majority side,
antimeridian, equator, override, non-finite values), central meridian and scale
factor, grid distance = ground distance x k across the boundary, agreement with
an independent Krueger-series (Karney 2011) reference up to 9 deg from the
central meridian, and end-to-end runs of this script on a synthetic survey
across 12 deg E in both modes.  Since 2026-11-22 it also runs the script for
every `WHAT_FOR` format (`"wal"`, `"femtic_site"`, `"kml"`, other, `"femticpy"`
including zone override and missing `ELEV`).  The end-to-end tests find the
active `WORK_DIR` / `WHAT_FOR` line by pattern, so editing them in the script
does not break the tests.  Run from `scripts/general`:
`python -m pytest -q test_utm_common_zone.py`.

### Changes (2026-11-22)

| Change | Description |
|--------|-------------|
| **`"femticpy"` format** | Called `"utm_py"` in `mt_make_sitelist_more.py`; renamed the same day.  Tab-separated `name, easting_km, northing_km, -elev` (2 decimals, 10 m) in `WORK_DIR/Sitelist_UTM.csv`; no `#` lines.  Output checked byte for byte against the `_more` version on the same EDI files |
| **`"femtic_site"`** | The FEMTIC site list option (formerly `"fem"` / `"femtic"`, default `"fem"`) is called `"femtic_site"`, and it is the default.  Options are matched by their exact names, so no ordering trick is needed between `"femticpy"` and the FEMTIC option any more.  `"fem"` and `"femtic"` now count as unknown: same file, plus a console note.  The references `WHAT_FOR="femtic"` in `femtic_readme.md`, `data_proc_readme.md`, `femtic_mod_plot_slice.py` and `femtic_mod_plot_bh.py` were changed to `"femtic_site"` |
| **`FORMAT`** | `WHAT_FOR` is resolved once (`wal` / `femtic_site` / `kml` / `femticpy` / `other`); the zone step, the file name and the rows all use it instead of repeating substring tests |
| **File name printed after it is known** | The `_more` version printed `site.dat` and then wrote `Sitelist_UTM.csv`; the message now names the file that is written |
| **Missing `ELEV`** | `"femticpy"` stops with the names of the EDI files before opening the output (the `_more` version failed with a `TypeError` at `-elev`); the other formats are unchanged (an empty field) |
| **Unknown `WHAT_FOR`** | Still writes the seven-column list, now with a console note.  This includes the former names `"fem"`, `"femtic"` and `"utm_py"`, which are not kept as aliases |
| **Not taken over** | From the `_more` version only the `WHAT_FOR` handling; its `WORK_DIR`, `EDI_DIR` and `UTM_ZONE_OVERRIDE = 19` settings, and its per-site zone, are not (the common zone of 2026-11-20 stays).  With `UTM_ZONE_OVERRIDE = 19` the output is the same |

### Changes (2026-11-20)

| Change | Description |
|--------|-------------|
| **Common zone** | `UTM_ZONE_MODE = "common"` (default) puts all sites in one zone, chosen by `util.utm_common_zone()`; `"per_site"` keeps the old behaviour |
| **Report** | Per-site table (zone, own zone, E, N, distance from the central meridian, scale factor) and a summary: zones used and zones the sites belong to, number of sites outside the zone, scale-factor range |
| **Warnings** | Different zones in `"per_site"` mode; scale-factor range above `UTM_MAX_SCALE_SPREAD` |
| **Zone comment** | `# utm_zone=...` lines at the top of FEMTIC/CSV lists (`WRITE_ZONE_HEADER`) |
| **Order of work** | All EDI files are read first, the list is written afterwards (no half-written file if an EDI has no valid LAT/LONG, which now stops the script with the file name) |
| **Formats** | `"kml"`/other write the same seven columns as FEMTIC (as the code always did; the table in the old README was wrong); `"wal"` no longer computes UTM coordinates |

### Changes (2026-05-23)

| Change | Description |
|--------|-------------|
| **Zone auto-derive** | `utm_zone_from_latlon(lat, lon, override=UTM_ZONE_OVERRIDE)` replaces old EPSG-integer path |
| **UTM conversion** | `latlon_to_utm_zn(lat, lon, zone, northern)` replaces `proj_latlon_to_utm(EPSG=...)` |
| **FEMTIC columns** | Row is now `[name, lat, lon, elev, sitenum, easting, northing]` |
| **Removed** | `COORDS`, `EPSG` config variables; `sys.exit` on missing EPSG |
| **Added** | `UTM_ZONE_OVERRIDE = None` config; per-site diagnostic print of zone and UTM coords |

## From the module docstring (`mt_make_sitelist.py`)

```text
Modified: 2026-05-23 — use utm_zone_from_latlon / latlon_to_utm_zn after
    reading each EDI; FEMTIC output now includes easting and northing after
    sitenum; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-11-20 -- sites may lie in different UTM zones: by default ONE
    zone is chosen for the whole survey (UTM_ZONE_MODE = "common", zone of
    the mean position, util.utm_common_zone) and every site is projected
    into it, so that eastings/northings share one grid.  The old behaviour
    (own zone per site, which mixes grids when the survey crosses a zone
    boundary) is UTM_ZONE_MODE = "per_site".  New: report of the zones the
    sites belong to and of the grid scale range, warning when the scale
    varies by more than UTM_MAX_SCALE_SPREAD, and a "#" comment line with the
    zone at the top of the FEMTIC/CSV list (WRITE_ZONE_HEADER; all py4mt
    readers skip "#" lines).  All EDIs are read first, the file is written
    afterwards.  Claude Sonnet 5.5 (Anthropic)
Modified: 2026-11-22 -- WHAT_FOR option "femticpy" (called "utm_py" in
    mt_make_sitelist_more.py) merged in: tab-separated list written to
    WORK_DIR + "Sitelist_UTM.csv" with name, easting [km], northing [km]
    (2 decimals) and depth = -elev; no "#" lines.  The format is now resolved
    once from WHAT_FOR (FORMAT: wal / femtic_site / kml / femticpy / other)
    and used for the zone step, the file name and the rows; the file name is
    printed after it is known.  A missing ELEV stops "femticpy" before
    anything is written.  The FEMTIC site list option is now called
    "femtic_site" (was "fem"/"femtic", default is "femtic_site"); options are
    matched by their exact names, so "fem" and "femtic" now count as unknown
    (same seven-column file, with a console note).  Common-zone logic of
    2026-11-20 unchanged.  Claude Sonnet 5.5 (Anthropic)
```
