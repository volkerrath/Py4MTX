# femtic_lcurve_plot -- changelog

Change history of `femtic_lcurve_plot.py` and its readme `femtic_lcurve_plot_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-29  Claude Sonnet 5.6 (Anthropic)

One curve per beta if the runs form an alpha x beta grid; `beta` added to LC_dat.npz.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_lcurve_plot_readme.md`)

### Provenance table (readme)

| Date | Author | Description |
|------|--------|-------------|
| 2025 | vrath | Created |
| 2026-03-03 | vrath / Claude Sonnet 4.6 | Renamed user-set parameters to UPPERCASE |
| 2026-06-17 | vrath / Claude Sonnet 4.6 | Added `PLOT_LOG_X` / `PLOT_LOG_Y` for independent log₁₀ axes |
| 2026-06-18 | vrath / Claude Sonnet 4.6 | Added `PLOT_XLIM` / `PLOT_YLIM`; offset annotations from markers via `xytext` |
| 2026-07-05 | vrath / Claude Sonnet 5 | Added `SCALE_ROUGH` / `SCALE_MISFIT` optional axis scaling factors, displayed as "×10ⁿ" in the axis label; not applied to `nrms` or to saved `LC_dat.npz`; `PLOT_XLIM`/`PLOT_YLIM` auto-rescaled to match |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_lcurve_plot_summary.md` output at end of run: user-set (UPPERCASE) parameters, script path, and run date/time |
| 2026-09-07 | Claude Sonnet 5 (Anthropic) | Removed `DISTORTION` and the raw-token-count / index-based column lookup (8 vs 10 columns) it drove: that heuristic silently matched only those two specific `femtic.cnv` layouts and misread nRMS (e.g. reading `Distortion` or `Misfit` instead of `RMS`) for any other column count. Now uses `fem.read_cnv()`, which reads column positions from each file's own header row (case-insensitive substring match), same fix already applied to `femtic_ens_post.py`'s `get_nrms()` and (2026-09-07) `femtic_ens_plot.py` / `femtic_ens_repair.py`. |
| 2026-10-08 | Claude Sonnet 5.5 (Anthropic) | Convergence file name configurable via `CNV_FILE` (default `femtic.cnv`), passed to `fem.read_cnv(..., filename=)`. AI-generated; review before production use. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_lcurve_plot_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `PLOT_TITLE` takes the forms of the title settings of all plot scripts (`"auto"` = `L-curve`, none, text with `{what}`, dict). A plain string works as before. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | A run directory without any of the `CNV_FILE` names is skipped with a message instead of stopping the script (`read_cnv` raises `FileNotFoundError`, now caught). Needs the `femtic.py` of the same date. AI-generated; review before production use. |

## From the module docstring (`femtic_lcurve_plot.py`)

```text
Provenance:
    2025       vrath   Created.
    2026-03-03 Claude  Renamed user-set parameters to UPPERCASE.
    2026-06-17 Claude  Added PLOT_LOG_X / PLOT_LOG_Y for independent log10 axes.
    2026-06-18 Claude  Added PLOT_XLIM / PLOT_YLIM; offset annotations from markers.
    2026-06-26 Claude  DISTORTION defaults to None; auto-detected from cnv column
                       count (10 cols → distortion, 8 cols → no distortion).
                       Explicit True/False still overrides.
    2026-07-05 Claude  Added SCALE_ROUGH / SCALE_MISFIT optional scaling factors,
                       shown as "x10^n" next to the roughness / misfit axis label.
                       Not applied when PLOT_WHAT = "nrms". PLOT_XLIM / PLOT_YLIM
                       are now auto-rescaled to match, so limits stay valid.
    2026-07-05 Claude  Flipped exponent sign in scale-factor label: since data
                       is divided by SCALE_*, a scale of 1e3 now shows "x10^-3"
                       (previously showed "x10^3").
    2026-08-13 Claude Sonnet 5 (Anthropic)
                       Added femtic_lcurve_plot_summary.md output at end of
                       run: writes user-set (UPPERCASE) parameters, script
                       path, and run date/time via utl.write_param_summary().
    2026-09-07 Claude Sonnet 5 (Anthropic)
                       Removed DISTORTION and the raw-token-count / index
                       based column lookup (8 vs 10 columns) it drove:
                       that heuristic silently matched only those two
                       specific femtic.cnv layouts and misread nRMS (e.g.
                       reading Distortion or Misfit instead of RMS) for
                       any other column count. Now uses fem.read_cnv(),
                       which reads column positions from each file's own
                       header row (case-insensitive substring match), same
                       fix already applied to femtic_ens_post.py's
                       get_nrms() and (2026-09-07) femtic_ens_plot.py /
                       femtic_ens_repair.py.
    2026-10-08 Claude Sonnet 5.5 (Anthropic)
                       Convergence file name is now configurable (CNV_FILE,
                       default "femtic.cnv"; a list of candidates is allowed,
                       first existing wins), passed to fem.read_cnv() as
                       filename=. Requires the femtic.py of the same date.
                       AI-generated; review before production use.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                       The parameter summary femtic_lcurve_plot_summary.md
                       is now written to the working directory set in this
                       script (WORK_DIR) instead of next to the script:
                       utl.write_param_summary(fname, out_dir=WORK_DIR).
                       Needs the util.py of the same date (new out_dir
                       argument). AI-generated; review before production
                       use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                       PLOT_TITLE takes the forms of the title settings of
                       all plot scripts: "auto" ("L-curve"), None / False /
                       "" (no title), text (placeholder {what} = PLOT_WHAT) or
                       a dict {"default": spec}, via fviz.resolve_title()
                       (femtic_viz.py of the same date). A plain string works
                       as before. AI-generated; review before production use.
    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                       A run directory without any of the CNV_FILE names is
                       skipped with a message instead of stopping the script
                       (read_cnv raises FileNotFoundError, now caught).
                       Needs the femtic.py of the same date. AI-generated;
                       review before production use.
```
