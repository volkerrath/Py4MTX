# femtic_lcurve_post -- changelog

Change history of `femtic_lcurve_post.py` and its readme `femtic_lcurve_post_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-29  Claude Sonnet 5.6 (Anthropic)

New `DIST_WEIGHT` to select the L-curve of one beta; output names get `_b<beta>`.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_lcurve_post_readme.md`)

### Test status

Tested with synthetic Tikhonov L-curves (13 runs, known corner at
alpha = 4.2e-4), written in the format of `femtic.cnv`. The test was run
first with a local copy of the Menger code and again after the switch to
`inverse.py` (the repository version, identical to the uploaded file): the
reports are identical and the curvature values agree to 3e-15.

| Method | Result | Note |
|--------|--------|------|
| `"menger"` | 3e-4 | Nearest run to the true corner (runs only) |
| `"spline"` | 5.3e-4 | Between the runs |

Monte Carlo (60 trials per case, 0.5 and 0.25 decade spacing, 0 / 2 / 5 %
noise): noise-free at 0.5 decade spacing the interpolating spline had a
median error of 0.05 decade against 0.13 decade for Menger. With noise the
advantage was small or gone; `"gcv"` smoothing was about equal or slightly
better than interpolation; a fixed `lam = 1e-2` oversmoothed.

Also tested: 3 runs (Menger works, spline stops with "needs at least 4
runs"), 4 runs, 5 runs for `"gcv"`, duplicate alpha, two runs with identical
roughness and nRMS (Menger: "no estimate", `"menger"` stops cleanly,
`"spline"` still works), missing or invalid convergence files, corner at the
edge of the sampled range, an opposite bend, missing or empty `ENSEMBLE_DIR`,
bad `CORNER_METHOD` / `SPLINE_SMOOTH`, and the plot options (no curvature
figure, single format, no title, linear axes with limits, title placeholder).

**Not tested:** real FEMTIC output (no access to any), and the Py4MTX
modules `femtic`, `femtic_viz`, `inverse`, `util` were used as in the repository, but
uninstalled third-party packages (h5py, pyvista, ...) had to be stubbed in
the test environment. Run it on one real study and check the plot before
relying on the number.

Known cosmetic limit: point labels overlap where runs cluster near the
corner in the 8.5 cm figure.

### Provenance table (readme)

| Date | Author | Description |
|------|--------|-------------|
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Created. Built from `femtic_lcurve_plot.py` and `lc.py`; spline corner added as option. AI-generated; review before production use. |
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Revised on request: Menger corner and smoothing splines are imported from `inverse.py` instead of local copies; collinear / coincident points now give "no menger estimate". AI-generated; review before production use. |
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Corner marker in the L-curve is a yellow star by default; `CORNER_COLOR`, `CORNER_MARKER`, `CORNER_SIZE` added. AI-generated; review before production use. |
| 2026-11-18 | Claude Sonnet 5.5 (Anthropic) | Scale factors for linear axes (`SCALE_X`, `SCALE_Y`, "auto" or a number) shown in the axis titles; `PLOT_XLIM` / `PLOT_YLIM` now in data units. AI-generated; review before production use. |

## From the module docstring (`femtic_lcurve_post.py`)

```text
Provenance:
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Created (date generated: 2026-11-17).  Author: Claude,
                Anthropic.  Built from femtic_lcurve_plot.py (run
                harvesting, plot style, CNV_FILE, PLOT_TITLE via
                fviz.resolve_title) and lc.py (Menger curvature corner);
                spline corner added as option.  Not carried over from
                femtic_lcurve_plot.py: SCALE_ROUGH / SCALE_MISFIT (the plot
                is log-log by default) and the LC_dat.npz file (replaced by
                <PLOT_NAME>_corner.npz).
                AI-generated code; review before production use.
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Revised on request: the Menger corner now comes from
                inverse.py (calc_lc_corner, curvature) and the smoothing
                splines from inverse.make_spline, instead of local copies;
                the local vectorised Menger code was removed.  Differences
                in behaviour: the +1 index offset of calc_lc_corner is
                applied here, and collinear or coincident points give "no
                menger estimate" (no per-point treatment any more).
                AI-generated code; review before production use.
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Corner marker in the L-curve plot is now a yellow star with
                black edge by default (was red); CORNER_COLOR,
                CORNER_MARKER and CORNER_SIZE added to the USER SECTION.
                AI-generated code; review before production use.
    2026-11-18  Claude Sonnet 5.5 (Anthropic)
                Scale factors for linear axes (SCALE_X, SCALE_Y; "auto" or
                a number) with the factor shown as "/ 10^n" in the axis
                titles; PLOT_XLIM / PLOT_YLIM are now in data units.
                AI-generated code; review before production use.
```
