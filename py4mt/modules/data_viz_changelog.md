# data_viz -- changelog

Change history of `data_viz.py` and its readme `data_viz_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the module docstring (`data_viz.py`)

```text
Modified: 2026-03-16 — add_rhoplus (D+/rho+ test plot), MT unit fix (mV/km/nT) for rho_a; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-03-17 — xlim/ylim parameters for all plotters (add_rho, add_rhoplus, add_phase, add_tipper, add_pt); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-03-30 — pop linestyle from **line_kw in add_rho/add_phase/add_tipper/add_pt (TypeError fix); add linestyle override to add_tipper/add_pt; remove bogus required-key guard from add_tipper/add_pt (checked "Z" key but tipper needs "T"; also broke DataFrame input); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-04-12 — remove hardcoded marker="o" from add_rho, add_phase, add_rhoplus; pop marker from **line_kw (default None = no marker) so callers control markers without TypeError; add marker override to add_tipper and add_pt (uniform override, same pattern as existing linestyle override); Claude Sonnet 4.6 (Anthropic)
Modified: 2026-11-20 -- add_phase: where a phase curve leaves the +-180 deg window and re-enters on the other side, the solid line and the error band are no longer drawn straight through the jump (long vertical streak); the curve is broken there and the two points are connected by one dotted line (wrap_mode="direct", default) or by two short dotted stubs through the window edge (wrap_mode="short"). The style of the connection is a dict of Line2D keywords (wrap_style, module default PHASE_WRAP_STYLE; False = no connection; wrap_mode="off" = old behaviour). Marker-only calls (linestyle "none") get no connection. "ls" is accepted as alias of "linestyle". Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use

Modified: 2026-11-20 (b) -- public helpers `mark_phase_wraps(ax, line, ...)` (interrupt an already drawn phase line at its wraps, add the connection, return the wrap indices) and `phase_wrap_index(x, y, lo, hi)`, constant `PHASE_WRAP_GID` (gid of the connection lines); `add_phase` now uses `mark_phase_wraps`; `wrap_style=True` accepted (= default style). For the other plotters (femtic_misfit, femtic_viz.plot_data_ensemble, viz.plot_rhophas, mt_get_averages, ...). Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use

Modified: 2026-12-13 -- (1) error bands from a data dict with err_kind="var" used the variances as standard deviations (tipper, phase tensor, Z); the square root is taken now, and a real T_err applies to Re and Im (the Im band had zero width). (2) apparent resistivity bands (add_rho, add_rhoplus) are drawn from rho/(1 + err/rho) to rho + err, so an error larger than rho no longer runs to the bottom of the log axis. Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
```
