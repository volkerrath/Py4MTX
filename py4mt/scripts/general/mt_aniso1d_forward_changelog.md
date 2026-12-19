# mt_aniso1d_forward -- changelog

Change history of `mt_aniso1d_forward.py` and its readme `mt_aniso1d_forward_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_aniso1d_forward_readme.md`)

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` and `PANEL_TITLES` (table above); both work through `util.resolve_title` (needs the `util.py` of the same date). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-20 (phase wraps)

`PHASE_WRAP_MODE` / `PHASE_WRAP_STYLE` (table above), through `viz.plot_rhophas` (needs the `viz.py` and `data_viz.py` of the same date). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Ran end to end on the model of the script (all three figures written); the dotted connections show in the xx/yy phase panel.

### Bugs fixed during cleanup

| Bug | Description |
|-----|-------------|
| **PhTFile = RhoFile** | Phase tensor output filename was identical to `RhoFile`, causing overwrite. Fixed: separate `phstens.dat`. |
| **Legend typo** | ρ_a legend showed "xy, xy" instead of "xy, yx". |
| **Impedance interlace write** | `ImpOut` block applied `.real`/`.imag` to already-real interlaced array; rewrote to index columns directly. |
| **Cross-block variable dependency** | `RhoPlt` block used `rhoa2`/`phas2` from `RhoOut` block; merged into single compute-once block. |
| **Dead code** | ~100 lines of commented-out alternative models and old loop removed. |
| **Unused import** | `mu0` defined but never used; removed. |

### Changes 2026-11-27 (figure size in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  The figure sizes are
settings in cm: `FIG_SIZE = (40.64, 40.64)` (impedance and rho/phase figures)
and `FIG_SIZE_PT = (40.64, 20.32)` (phase tensor figure). Before, they were
fixed in the code in inch; the defaults give the same figures.

## From the module docstring (`mt_aniso1d_forward.py`)

```text
@modified:  2026-11-11 -- FIGURE_TITLE / PANEL_TITLES: titles of the three
            figures ("auto" = PLTARGS["suptitle"] as before; None / "" = none;
            text; dict per figure "imped" / "rhophas" / "phstens"), and the
            panel titles can be switched off; Claude Sonnet 5.5 (Anthropic),
            AI-generated, review before use
@modified:  2026-11-20 -- phase panels of the rho/phase figure: a phase curve
            that jumps by more than 180 deg between two periods (it leaves the
            +-180 deg window) is interrupted and the two points are joined by a
            dotted line (new PHASE_WRAP_MODE / PHASE_WRAP_STYLE, passed to
            viz.plot_rhophas; needs the viz.py and data_viz.py of the same
            date); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-27 -- figure sizes are settings in cm: FIG_SIZE and FIG_SIZE_PT (before: fixed
            in the code, in inch; the defaults give the same figures);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
