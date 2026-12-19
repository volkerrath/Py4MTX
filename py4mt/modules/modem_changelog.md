# modem -- changelog

Change history of `modem.py` and its readme `modem_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_readme.md`)

### Changelog

#### Changelog (2026-09-26) --- data-misfit helpers

Claude Sonnet 5 (Anthropic), 2026-09-26: added `read_data_rows`,
`read_data_calc`, `match_data_rows`, `read_data_misfit`,
`modem_is_real_only_datatype`, `MODEM_REAL_ONLY_DATATYPES`,
`MODEM_COMPLEX_DATATYPES` (placed just after `read_data()`), for the new
`modem_data_misfit.py` script (observed-vs-calculated crossplot/
histogram/Q-Q diagnostics, modelled on `femtic_data_misfit.py`). Real-
valued vs. complex data rows are now told apart by column count (10 vs.
11), resolving the ambiguity `modem_data_split.py`'s `parse_modem_dat()`
flags as an unverified assumption. AI-generated; verified with
`ast.parse()` and a synthetic-data smoke test (see
`modem_data_misfit_readme.md`), not yet run against real ModEM output.

## From the module docstring (`modem.py`)

```text
Changelog
---------
2026-09-26  Claude Sonnet 5 (Anthropic): added data-misfit helpers
            (read_data_rows, read_data_calc, match_data_rows,
            read_data_misfit, modem_is_real_only_datatype,
            MODEM_REAL_ONLY_DATATYPES, MODEM_COMPLEX_DATATYPES), placed
            just after read_data(). Written for modem_data_misfit.py
            (observed-vs-calculated crossplot/histogram/Q-Q diagnostics,
            modelled on femtic_data_misfit.py). AI-generated; reviewed by
            ast.parse() and a synthetic-data smoke test (see
            modem_readme.md), not yet run against real ModEM output.
```
