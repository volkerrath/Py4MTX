# misfit_measures -- changelog

Change history of `misfit_measures.py` and its readme `misfit_measures_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`misfit_measures_readme.md`)

### Testing

`scripts/general/test_femtic_misfit_measures.py` and
`scripts/modem/test_modem_data_misfit_measures.py`, on synthetic data.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | New module. `sample_moments`, `fit_measures` and `qq_quartile_line` moved here from `femtic_misfit.py` without a change of their results; new: the choice of the plotted measures. AI-generated; review before production use. |

## From the module docstring (`misfit_measures.py`)

```text
Changelog
---------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            new module. sample_moments(), fit_measures() and
            qq_quartile_line() moved here from femtic_misfit.py without a
            change of their results; new: the selection of the plotted
            measures (site_measures, box_items, box_text, hist_scale,
            site_value and the constants). Tested on synthetic data only.
```
