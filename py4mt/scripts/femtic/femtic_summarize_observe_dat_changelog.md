# femtic_summarize_observe_dat -- changelog

Change history of `femtic_summarize_observe_dat.py` and its readme `femtic_summarize_observe_dat_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_summarize_observe_dat_readme.md`)

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-06-10 | Claude Sonnet 4.6 (Anthropic) | Created. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_summarize_observe_dat_summary.md` output after CLI argument parsing: writes the resolved `paths` argument, script path, and run date/time via a self-contained, stdlib-only helper. |
| 2026-10-24 | Claude Sonnet 5.5 (Anthropic) | Added the usual Py4MTX header (`PY4MTX_DATA` / `PY4MTX_ROOT` from the environment, `py4mt/modules` and `py4mt/scripts` on `sys.path`, `version` / `util` title line). With `femtic.py` now found, the table is printed by the script in plain ASCII instead of `femtic._print_observe_summary()` (Unicode box characters); parsing stays with `femtic.py`. Added a USER SECTION (`PATHS`); the fallback message now gives the import error; the fallback also counts dummy stations. README rewritten in plain ASCII with a real example. Tested with the real `femtic.py` and stub `version` / `util` / `ensembles` modules on a synthetic file; both parser routes gave identical tables. |
| 2026-10-24 | Claude Sonnet 5.5 (Anthropic) | Added the optional LaTeX table: user parameters `LATEX_FILE`, `LATEX_CAPTION`, `LATEX_LABEL`, `LATEX_STANDALONE` and the builder `latex_table()`; one table for all files, with per-file block rows, a total row and escaped paths. Compiled with pdflatex (standalone use); printed output unchanged. |

## From the module docstring (`femtic_summarize_observe_dat.py`)

```text
Provenance
----------
    2026-06-10  Claude Sonnet 4.6 (Anthropic)   Created.
    2026-06-12  Claude Sonnet 4.6 (Anthropic)   Replaced Unicode box chars with plain ASCII.
    2026-08-13  Claude Sonnet 5 (Anthropic)     Added femtic_summarize_observe_dat_summary.md
                output: writes CLI parameters, script path, and run date/time via a
                self-contained _write_param_summary() helper (no femtic/util dependency).
    2026-10-24  Claude Sonnet 5.5 (Anthropic)
                Added the usual Py4MTX header (PY4MTX_DATA / PY4MTX_ROOT from
                the environment, py4mt/modules and py4mt/scripts on sys.path,
                version/util title line). Because femtic.py is now found, the
                table is no longer printed by femtic._print_observe_summary
                (it uses Unicode box characters) but always by this script, in
                plain ASCII; parsing is still delegated to femtic.py. Added a
                USER SECTION (PATHS); command-line paths still replace it.
                The fallback message now says why femtic.py could not be
                imported (femtic.py itself needs ensembles.py on the path).
                Added the AI-generated notice above.
    2026-10-24  Claude Sonnet 5.5 (Anthropic)
                Added the optional LaTeX table (LATEX_FILE, LATEX_CAPTION,
                LATEX_LABEL, LATEX_STANDALONE in the USER SECTION; builder
                latex_table()). The printed summary is unchanged.
```
