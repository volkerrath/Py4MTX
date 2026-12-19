# mt_plot_data -- changelog

Change history of `mt_plot_data.py` and its readme `mt_plot_data_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_plot_data_readme.md`)

### Bugs fixed during earlier cleanup (2 Mar 2026)

| Bug | Description |
|-----|-------------|
| **Wrong docstring** | Described the RTO algorithm. Replaced. |
| **Axis iteration** | `for ax in axs` iterated over rows. Fixed: `for ax in axs.flat`. |
| **Missing path separator** | `PLT_DIR` lacked trailing `/`. |
| **EDI branch dead code** | EDI branch computed `edi_files` then ignored them. |
| **Unused imports** | Removed 14 unused imports. |

### Changes in this cleanup (4 Mar 2026)

| Change | Description |
|--------|-------------|
| **UPPERCASE config** | All configuration constants renamed to `UPPER_SNAKE_CASE` (`DAT_DIR`, `PLT_DIR`, `USE_EDI`, `USE_NPZ`, `USE_DAT`, `DAT_LIST`, `STRNG_OUT`, `FILES_ONLY`, `PLT_FMT`, `CAT_NAME`, `CATALOG`, `NCOLS`, `PLTARGS`). |
| **Directory creation** | Added `os.makedirs(PLT_DIR)` guard before plotting. |
| **Removed unused RNG** | `rng = np.random.default_rng()` and `nan = np.nan` were unused. Removed. |
| **Provenance line** | Added cleanup date to docstring. |

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` (table above), via `util.resolve_title` (needs the `util.py` of the same date). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-20 (phase wraps)

`PHASE_WRAP_MODE` / `PHASE_WRAP_STYLE` (table above), through `data_viz.add_phase` (needs the `data_viz.py` of the same
date). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

One more change, needed to run the script at all: the whole `PLTARGS` dict (keys such as `"Fontsize"`, `"Labelsize"`,
`"Colors"`) was passed to `add_rho` / `add_phase`, which hand unknown keywords on to Matplotlib (`AttributeError:
Line2D.set() got an unexpected keyword argument 'Fontsize'`). The curves now get `LINE_KW` (the line width of `PLTARGS`);
`PLTARGS` itself is unchanged. Ran end to end on a synthetic `observation.npz` (PNG, PDF and catalogue written).
Not changed: `pd.DataFrame(np.load(...))` on an `NpzFile` gave an empty-looking frame with pandas 3.0 in the test
environment, and `mpl.backends.backend_pdf` is not always imported by then; both depend on the installed versions.

### Changes 2026-11-27 (figure size in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New setting
`FIG_SIZE = (20.32, 35.56)` [cm] (width, height of the station figures; before:
8 x 14 inch, fixed in the code).

### Changes 2026-11-28 (script stopped before plotting)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.

| Error | Cause | Fix |
|-------|-------|-----|
| `AttributeError: module 'matplotlib.backends' has no attribute 'backend_pdf'` | the submodule was used without importing it | `from matplotlib.backends.backend_pdf import PdfPages` |
| `ValueError: Object arrays cannot be loaded when allow_pickle=False` (processor files) | `np.load` without `allow_pickle` | `data_proc.load_npz`; `station` is a `str` |
| `KeyError: 'freq'` (pandas 3.0.5) | `pd.DataFrame` on the open `.npz` file | `data_viz.datadict_to_plot_df` (one column per component from `Z`, `T`, `P`) |

Settings, panel layout and output file names are unchanged. New test:
`test_mt_plot_data.py` (runs the script on small station files).
Not changed: `USE_EDI` / `USE_DAT` (see *Configuration*).

## From the module docstring (`mt_plot_data.py`)

```text
@modified: 2026-11-11 -- FIGURE_TITLE: title of the station figures ("auto" = the
           station name as before; None / "" = none; text with {station}; dict
           per station); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified: 2026-11-20 -- phase curves that leave the +-180 deg window are
           interrupted and the two points joined by a dotted line (new
           PHASE_WRAP_MODE / PHASE_WRAP_STYLE, passed to add_phase; needs the
           data_viz.py of the same date). The Matplotlib line settings are now
           taken from PLTARGS as LINE_KW (the whole PLTARGS dict, with keys such as
           "Fontsize", was passed to add_rho / add_phase, which hand unknown
           keywords on to Matplotlib: the script stopped there);
           Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-27 -- new setting FIG_SIZE [cm] (before: 8 x 14 inch, fixed in the code; the
            default gives the same figures);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-28 -- two errors that stopped the script: PdfPages is now imported from
            matplotlib.backends.backend_pdf (mpl.backends.backend_pdf is only there if
            something else has imported it); the station file is read with
            data_proc.load_npz (allow_pickle, station as str) and turned into the
            plotting table with data_viz.datadict_to_plot_df (pd.DataFrame on the open
            .npz file gave KeyError: 'freq' under pandas 3.0);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
