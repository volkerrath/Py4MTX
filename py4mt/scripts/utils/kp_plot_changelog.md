# kp_plot -- changelog

Change history of `kp_plot.py` and its readme `kp_plot_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`kp_plot_readme.md`)

### Testing

`test_kp_plot_title.py` (titles). The figure size was checked on made-up data;
the download from GFZ was not run.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-10-17 | Volker Rath (DIAS), with the help of ChatGPT (GPT-6) | script created |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `--title` / `plot_kp(title=...)`. AI-generated; review before use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | `--size` / `plot_kp(size=...)`: figure size in cm, default 33.02 x 11.43 (the former 13 x 4.5 inch, fixed in the code). Readme written. AI-generated; review before use. |

## From the module docstring (`kp_plot.py`)

```text
Changes
-------
2026-11-11  --title / plot_kp(title=...): "auto" (default) = the title of
            before; "" (or None) = no title; any other text is used as given,
            with {start} and {end} replaced by the first and last date of the
            data. Claude Sonnet 5.5 (Anthropic), AI-generated, review before
            use.
2026-11-27  --size WIDTH HEIGHT / plot_kp(size=...): figure size in cm
            (default 33.02 x 11.43 = the former 13 x 4.5 inch, fixed in the
            code). Claude Sonnet 5.5 (Anthropic), AI-generated, review
            before use.
```
