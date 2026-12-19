# mt_plot_data.py

Plot MT station data (apparent resistivity, phase, tipper, phase tensor).

## Provenance

| Field | Value |
|-------|-------|
| Script | `mt_plot_data.py` |
| Author | vrath |
| Part of | **py4mt** — Python for Magnetotellurics |
| README generated | 2 March 2026 by Claude (Anthropic), from cleaned source |
| Last cleanup | 4 March 2026 by Claude (Anthropic) |

Change history: [mt_plot_data_changelog.md](mt_plot_data_changelog.md)

## Purpose

Reads MT station data from `.npz` files (see *Input* below) and generates
per-station 3×2 diagnostic subplot figures showing apparent resistivity,
impedance phase, tipper, and phase tensor. Optionally assembles all plots
into a PDF catalogue.

## Input

Station files as written by `data_proc.save_npz` (`mt_data_processor.py`, token
`npz`): `freq` `(n,)`, `Z` `(n,2,2)`, optionally `Z_err`, `T`, `P` and their errors,
and `station`. Files with one 1-D array per column (`freq`, `rho_xy`, `phi_xy`, ...,
`station`) work as well. `*_collection.npz` files are not read. The files are loaded
with `allow_pickle=True` (needed for the text entries): only use files you trust.

## Plot layout

| Row | Left | Right |
|-----|------|-------|
| 1 | ρ_a (xy, yx) | Phase (xy, yx) |
| 2 | ρ_a (xx, yy) | Phase (xx, yy) |
| 3 | Tipper | Phase tensor |

Empty axes are automatically removed.

## Configuration

| Constant | Description |
|----------|-------------|
| `DAT_DIR` | Directory containing data files |
| `USE_EDI` / `USE_NPZ` / `USE_DAT` | Select input format (only one should be `True`). Only `USE_NPZ` works: the plotting loop does not read `.edi` or `.dat` files |
| `PLT_FMT` | List of output formats (e.g. `['.png', '.pdf']`) |
| `CATALOG` | Assemble a PDF catalogue of all plots |
| `PHASE_WRAP_MODE`, `PHASE_WRAP_STYLE` | Phase panels: a phase curve that jumps by more than 180 deg between two periods (it leaves the +-180 deg window) is interrupted and the two points joined by a separate line. Mode `"direct"` (default, straight line), `"short"` (through the window edge), `"off"` (as before); style = dict of Matplotlib line properties over the dotted default (`None` = dotted, `False` = gap only). Passed to `add_phase` only |
| `LINE_KW` | Matplotlib line keywords for the `add_rho` / `add_phase` curves, taken from `PLTARGS` (`{"linewidth": PLTARGS["Linewidths"][0]}`) |
| `FIGURE_TITLE` | Figure title of the station figures. `"auto"` = the station name as before; `None`, `False`, `""` = none; text with `{station}`, `{key}`; dict `{"<station>": spec, "default": spec}`. |

## Dependencies

`numpy`, `matplotlib`, py4mt: `data_proc` (needs `pandas`, `scipy`), `data_viz`, `util`,
`version`.
