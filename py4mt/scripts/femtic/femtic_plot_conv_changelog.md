# femtic_plot_conv -- changelog

Change history of `femtic_plot_conv.py` and its readme `femtic_plot_conv_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_plot_conv_readme.md`)

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-09-07 | Claude Sonnet 5 (Anthropic) | Created. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_plot_conv_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `PLOT_TITLE` takes the forms of the title settings of all plot scripts (`"auto"` = the former text, which is still the default). The figure with the default is unchanged. Needs the `femtic_viz.py` of the same date. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `CNV_FILE` (one name or a list of candidate names; default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`), passed to `fem.read_cnv()`. Needs the `femtic.py` of the same date. AI-generated; review before production use. |

## From the module docstring (`femtic_plot_conv.py`)

```text
Provenance:
    2026-09-07  Claude Sonnet 5 (Anthropic)
                Created. Uses fem.read_cnv(source, columnar=True) and
                reads exclusively from its "data" dict (the optional,
                columnar=True-only entry: column name -> full 1-D array
                over the run's convergence history) for every quantity
                plotted here, rather than re-deriving arrays by looping
                over "rows" by hand -- this script's whole purpose is
                showing entire per-iteration columns, which is exactly
                what the columnar output was added for. One or more run
                directories are supported (RUN_DIRS explicit list, or a
                WORK_DIR + SEARCH_STRNG glob when RUN_DIRS is None); a
                single directory is just a one-element case of the same
                path. Retrials (multiple rows sharing one Iter#) are
                plotted against a running row index (0, 1, 2, ...), not
                Iter# itself, so every row is visible rather than several
                rows overplotting at the same x position.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_plot_conv_summary.md is now
                written to the working directory set in this script
                (WORK_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                PLOT_TITLE takes the forms of the title settings of all plot
                scripts: "auto" (the default text, "FEMTIC convergence
                history"), None / False / "" (no title), text (placeholders
                {n_runs}, {fields}) or a dict {"default": spec}; resolved by
                fviz.resolve_title() (femtic_viz.py of the same date). The
                figure with the default setting is unchanged. AI-generated;
                review before production use.
    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                New setting CNV_FILE (one name or a list of candidate names
                of the convergence file; default ["femtic.cnv",
                "FEMTIC-DABIC.cnv"]), passed to fem.read_cnv(); a run
                directory without any of them is skipped with a message.
                Needs the femtic.py of the same date. AI-generated; review
                before production use.
```
