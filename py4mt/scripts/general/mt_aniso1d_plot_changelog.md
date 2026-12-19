# mt_aniso1d_plot -- changelog

Change history of `mt_aniso1d_plot.py` and its readme `mt_aniso1d_plot_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_aniso1d_plot_readme.md`)

### Changes 2026-11-11 (titles)

`FIGURE_TITLE` (table above), via `util.resolve_title` (needs the `util.py` of the same date). The figure has no panel titles of its own, so there is no `PANEL_TITLES`. Claude Sonnet 5.5 (Anthropic): AI-generated; review before use. Defaults give the figures of before. Only compile-checked and tested at the level of the title logic (`util.resolve_title`, `test_util_titles.py`); the script was not run end to end.

### Changes 2026-11-27 (figure size in cm)

Claude Sonnet 5.5 (Anthropic): AI-generated; review before use.  New setting
`FIG_SIZE = (20.32, 20.32)` [cm] (width, height of the station figures; before:
8 x 8 inch, fixed in the code).

## From the module docstring (`mt_aniso1d_plot.py`)

```text
@modified:  2026-11-11 -- FIGURE_TITLE: title of the figures ("auto" = station | domain:set as before; None / "" = none; text with {station}, {domain}, {param_set}, {key}); PANEL_TITLES is not needed (the panels of mv.plot_paramset_threepanel are labelled by their axes); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-11-27 -- new setting FIG_SIZE [cm] (before: 8 x 8 inch, fixed in the code; the
            default gives the same figures);
            Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
