# mt_plot_strikes.py

Plot impedance strike directions from MT station data.

## Provenance

| Field | Value |
|-------|-------|
| Script | `mt_plot_strikes.py` |
| Authors | sb & vr (Dec 2019) |
| Part of | **py4mt** — Python for Magnetotellurics |
| README generated | 2 March 2026 by Claude (Anthropic), from cleaned source |
| Last cleanup | 4 March 2026 by Claude (Anthropic) |

Change history: [mt_plot_strikes_changelog.md](mt_plot_strikes_changelog.md)

## Purpose

Uses mtpy to generate strike-direction rose diagrams from MT impedance
data. Produces station map, aggregate strike plot, per-decade strike
plot, and individual per-station strike diagrams. Optionally assembles
a PDF catalogue.

## Workflow

1. Build an `MTData` dataset from EDI files (or load from an HDF5 collection).
2. Plot station locations on a map.
3. Plot aggregate strike rose diagram (all data).
4. Plot per-decade strike roses (impedance, tipper, phase tensor, invariants).
5. Loop over stations and plot individual strike diagrams.
6. Optionally build a PDF catalogue.

## Configuration

| Constant | Description |
|----------|-------------|
| `EPSG` | UTM zone for coordinate projection |
| `WORK_DIR` / `EDI_DIR` | Path to EDI files |
| `SURVEY_NAME` | Survey identifier for mtpy metadata |
| `FROM_EDIS` | `True` to build dataset from EDI files; `False` to load from HDF5 |
| `PLOT_FMT` | List of plot formats (e.g. `['.png']`) |
| `PDF_CATALOG` | Assemble per-station plots into a PDF |

## Dependencies

`numpy`, `matplotlib`, `mtpy`, py4mt: `data_proc`, `util`, `version`.
