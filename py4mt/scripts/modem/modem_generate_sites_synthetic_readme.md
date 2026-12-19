# modem_generate_sites_synthetic.py

Generate synthetic MT site locations and EDI files on a regular grid.

## Provenance

| Field | Value |
|-------|-------|
| Script | `modem_generate_sites_synthetic.py` |
| Authors | sb & vr (July 2020) |
| Part of | **py4mt** — Python for Magnetotellurics |
| README generated | 3 March 2026 by Claude (Anthropic), from cleaned source |

## Purpose

Creates a rectangular grid of magnetotelluric (MT) station locations and
writes one EDI file per site, using an existing EDI template for frequency
content and data structure.  Designed for setting up forward-modelling
studies where a controlled site layout is needed.

## Workflow

1. Define geographic bounds (lat/lon limits) and grid spacing.
2. Convert to UTM, compute grid dimensions, and ensure even counts.
3. Build a meshgrid of UTM coordinates and project back to lat/lon.
4. For each grid node, clone the EDI template with updated coordinates and
   station name, then write the new EDI file.

## Configuration constants

| Constant | Description |
|----------|-------------|
| `EDI_TEMPLATE` | Path to the EDI file used as a template. |
| `OUT_DIR` | Output directory for generated files. |
| `OUT_FILES` | `"edi"`, `"npz"` or both. |
| `OUT_NAME` | Prefix for station names and file names (e.g. `"Krafla_"`). |
| `EDI_GEN` | Generation mode — `"rect regular"` or `"rect random"`. |
| `LAT_LIMITS` | Latitude range of the study area (south, north). |
| `LON_LIMITS` | Longitude range of the study area (west, east). |
| `CENTER_LATLON` | Centre of the grid (computed from limits by default). |
| `DX`, `DY` | Grid spacing in metres. |
| `SET_ERRORS`, `ERRORS` | Replace errors; `ERRORS` holds `set_errors` keywords (`Z_rel`, `T_abs`, `PT_abs`). |
| `INTERPOLATE`, `FREQ_PER_DEC`, `INT_METHOD` | Resample to a new grid; `"gcvspline"`, `"pchip"` or `"gcv_full"`. |

## Inputs

| Item | Description |
|------|-------------|
| EDI template file | Provides frequency list, data structure, and metadata skeleton. |

## Outputs

| Item | Description |
|------|-------------|
| `<OUT_NAME><NNN><mode>.edi`, `.npz` | One file per grid node and format, written to `OUT_DIR`. |

## Dependencies

`numpy` (and `pyproj` through `util`); py4mt modules: `util`, `data_proc`, `version`.

## Note

`EDI_GEN = "rect random"` is not implemented: it gives the regular grid, with `rect_random` in the file names.

## Changes

2026-12-13 -- repaired for the current `data_proc` / `util` interfaces (imports, template loading, UTM
projection, `set_errors`, `interpolate_data`; interpolation now precedes the derived quantities; unused
`import modem` removed); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use.
