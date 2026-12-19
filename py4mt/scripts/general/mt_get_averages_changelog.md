# mt_get_averages -- changelog

Change history of `mt_get_averages.py` and its readme `mt_get_averages_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_get_averages_readme.md`)

### Provenance table (readme)

| Modified | 2026-06-12 — initial version; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-12 — annotation to axes-fraction lower-left; `LEGEND_SITES` switch; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-12 — legend fontsize/ncol scaled by `LEGEND_SITES`; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-12 — `PLOT_SSQ` / `PLOT_DET` switches; unified `_rho_phi_from_zinvar` and `_plot_invar`; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — `PLOT_AVG`: Zavg = sqrt(Zxy·Zyx) off-diagonal geometric mean; `_plot_invar` returns averages; NPZ save per quantity; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — removed `PLOT_XY` / `PLOT_YX`; added `FREQ_RANGE` frequency mask; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — `PLOT_AVG` switched to direct `"Zavg"` key lookup; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — `FIG_SIZE_CM`; `PLOT_ERRORS` / `ERR_ALPHA` shaded std bands on all three averages; `rho_std` / `phi_std` added to NPZ; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — Zavg phase folded to [0°, 90°] via `fold_phase` flag; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-06-13 — `ERRORS` switch (`"std"`/`"bootstrap"`/`None`); bootstrap std-of-the-mean per bin and globally; global interval in print/annotation; `rho_global_std` in NPZ; Claude Sonnet 4.6 (Anthropic) |
| Modified | 2026-09-07 — `BUILD_FROM_EDI` switch: collection can now be built directly from `EDI_DIR` via the new `data_proc.make_collection()` instead of requiring a pre-existing `COLL_FILE`; optional `SAVE_COLLECTION` caches the built collection to `COLL_FILE`; added `PY4MTX_ROOT` sys.path setup and `data_proc` import; Claude Sonnet 5 (Anthropic) |

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` (table *Plot appearance*). Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-20 (phase wraps)

`PHASE_WRAP_MODE` / `PHASE_WRAP_STYLE` (table *Plot appearance*): the phase panel uses `data_viz.mark_phase_wraps` for the
site curves and the average, and cuts the std band where the average wraps (`data_viz.phase_wrap_index`). Needs the
`data_viz.py` of the same date. Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Ran on a synthetic
collection (three sites that wrap at slightly different periods).

Caveat, not changed: the frequency-wise phase average is the arithmetic mean over the sites. In a bin where some sites
are just below +180 deg and others just above -180 deg the mean falls in the middle of the window (and the std is
large), whatever the plot does with the wrap; a circular mean would be needed there.

## From the module docstring (`mt_get_averages.py`)

```text
@modified:  2026-06-12 — initial version; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-12 — annotation to axes-fraction lower-left; LEGEND_SITES switch; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-12 — legend fontsize/ncol scaled by LEGEND_SITES (fs=10/ncol=1 vs fs=5/ncol=4); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-12 — PLOT_SSQ / PLOT_DET switches; unified _rho_phi_from_zinvar and _plot_invar; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — PLOT_AVG: Zavg = sqrt(Zxy*Zyx) off-diagonal geometric mean; _plot_invar returns averages; NPZ save per quantity; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — removed PLOT_XY/YX; added FREQ_RANGE frequency mask; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — PLOT_AVG switched to direct "Zavg" key lookup (analog to Zdet/Zssq); Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — FIG_SIZE_CM parameter; PLOT_ERRORS/ERR_ALPHA: per-bin std shading on rho and phase for all three averages; rho_std/phi_std added to NPZ output; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — Zavg phase folded to [0°,90°] via fold_phase flag in _INVAR_SPEC; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — ERRORS switch ("std"/"bootstrap"/None); bootstrap std-of-the-mean per bin and globally; global interval in print/annotation; rho_global_std in NPZ; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-06-13 — fix global error: resample per-site log-means (not pooled values), stay in log space, report multiplicative factor ×/÷ σ_g; Claude Sonnet 4.6 (Anthropic)
@modified:  2026-09-07 — BUILD_FROM_EDI switch: collection can now be built directly from an EDI_DIR via the new data_proc.make_collection() instead of requiring a pre-existing COLL_FILE; optional SAVE_COLLECTION caches the built collection to COLL_FILE; added PY4MTX_ROOT sys.path setup and data_proc import; Claude Sonnet 5 (Anthropic)
@modified:  2026-11-11 — FIGURE_TITLE: title of the figures ("auto" = "<label> — apparent resistivity & phase" as before; None / "" = none; text with {label}, {tag}; dict per quantity "ssq" / "det" / "avg"); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-20 -- phase panel: a phase curve (site curves, average) that jumps by more than 180 deg between two neighbouring periods (it leaves the +-180 deg window) is interrupted and the two points are joined by a dotted line, the +-1 std band is cut there; new PHASE_WRAP_MODE / PHASE_WRAP_STYLE (data_viz.mark_phase_wraps, needs the data_viz.py of the same date); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
