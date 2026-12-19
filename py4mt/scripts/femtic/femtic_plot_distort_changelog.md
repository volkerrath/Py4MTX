# femtic_plot_distort -- changelog

Change history of `femtic_plot_distort.py` and its readme `femtic_plot_distort_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_plot_distort_readme.md`)

### Verification performed

- `ast.parse()` syntax check.
- Smoke-tested against synthetic distortion/site files (stub `femtic`/
  `util` modules, `BASEMAP_ENABLE = False`) for all three `DISPLAY_COORDS`
  values, both `DISTORTION_KIND` options, and all three `COLOR_BY` metrics.
  An identity-matrix test site correctly rendered as a perfect circle at
  the minimum of the colour scale; a strongly distorted test site rendered
  as a visibly elongated, rotated ellipse at the maximum.
- The SRTM download/reprojection path (`elevation` + `rasterio`) could
  **not** be exercised in the environment this script was written in (no
  network access) -- it is implemented per the documented `elevation`/
  `rasterio` APIs but is untested end-to-end. Treat it as the least-proven
  part of this script until run once against a real DEM fetch.
- `_gb_decompose`'s `T(twist) @ S(shear) @ A(s)` parameterisation was
  verified numerically: 200 randomly generated positive-determinant 2x2
  matrices were reconstructed via the multi-start least-squares fit to a
  maximum element-wise error of `~9e-8`, with zero fit failures. This
  confirms the fit is mathematically well-posed and correctly implemented
  against its own model; it has **not** been cross-checked against an
  independent Groom-Bailey implementation or real MT data. The
  negative-determinant flagging path was smoke-tested with a synthetic
  `det(C) = -1` site and correctly excluded from the fit/colour scale.
- Multi-format output (`OUTPUT_FORMATS = ["pdf", "jpg", "png"]`) and the
  GB panel were smoke-tested together against the same synthetic
  distortion/site files; all six expected files (2 figures x 3 formats)
  were written successfully.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-09-13 | Claude Sonnet 5 (Anthropic) | Created: `plot_distortion_ellipses()` -- distortion-ellipse map plot with optional SRTM hillshade basemap, `model`/`utm`/`latlon` coordinate choice, `full`/`prime` distortion-kind choice, and `condition`/`determinant`/`gain` severity colouring. AI-generated; not verified against a real FEMTIC run (see "Verification performed" above). |
| 2026-09-13 | Claude Sonnet 5 (Anthropic) | Added optional Groom-Bailey decomposition panel (`GB_DECOMP_ENABLE`, `_gb_decompose`, `_plot_gb_panel`) -- 2x2 grid of twist/shear/gain/anisotropy maps, with negative-determinant sites flagged and excluded per Lilley (2016). Replaced single `OUTPUT_FILE` with `OUTPUT_BASENAME` + `OUTPUT_FORMATS` list (`_savefig_multi`), so both figures can be saved in one or more formats (e.g. `["pdf", "jpg"]`) in one run. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | Titles and colour bars in the form of all plot scripts: `TITLE` and new `GB_TITLE` / `GB_PANEL_TITLES`; new `CBAR_LOCATION` / `CBAR_SHRINK` / `CBAR_THICKNESS` and `GB_CBAR_*`; colour bars drawn by `fviz.add_colorbar`. Default figures unchanged. Needs the `femtic_viz.py` of the same date. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | `UTM_ORIGIN_E` / `UTM_ORIGIN_N` are UTM **km** (before: m); a personal setting in metres must be converted. A value that looks like metres stops with an error (`fem.KmUnitError`). Needs `femtic.py` of the same date. Tested on synthetic data only: same model coordinates as before for the same origin. AI-generated; review before production use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | `FIGSIZE` and `GB_FIGSIZE` are in cm (before: inch); the defaults `(20.32, 17.78)` and `(22.86, 20.32)` are the former `(8, 7)` and `(9, 8)`. Multiply personal values by 2.54. AI-generated; review before use. |
