# femtic_distcorr -- changelog

Change history of `femtic_distcorr.py` and its readme `femtic_distcorr_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_distcorr_readme.md`)

### Verification performed

Synthetic files only (no real FEMTIC run was available); 20 tests in
`test_femtic_distcorr.py`, all passing:

- `Z_obs = C Z` built from a known `Z`: `"remove"` recovers `Z` to 1e-15.
- Propagated errors compared with a Monte Carlo estimate (400 000 draws): agree
  within 2 %. One value also checked by hand (site 1, first frequency).
- `"remove"` followed by `"apply"` gives back the original data (1e-9).
- Statuses `corrected` / `identity` / `singular` / `no distortion row`; VTF and
  PT data unchanged; unchanged sites bit-identical.
- Station lines (also with owner column and dummy VTF stations with 0
  frequencies), preamble and `END` line preserved; original file untouched.
- Legacy `name x y z` layout via `MATCH_BY = "auto"` -> `"order"`; unequal
  counts, no matching IDs, `MISSING_SITES = "error"`, output equal to input:
  all refused with a clear message.
- Iteration choice (`"best"`, `"last"`, number) from a synthetic `femtic.cnv`.
- Distortion-type check with a mocked `read_results_distortion` (type 1 passes,
  type 2 stops); the real HDF5 path was **not** run (no `h5py` here).
- The built-in `VERIFY_OUTPUT` detects a tampered output file.
- The report is plain ASCII.
- Plots: file names and formats (png, pdf), file contents (PNG header, size),
  titles (auto, none, text with placeholders, dict), choice of sites (N most
  distorted, all, IDs / names, unknown name -> warning), `"apply"` wording,
  recolouring per component, and a failing plot step leaves the output file in
  place. The figures of one synthetic site were also looked at (dashed curve of
  a component has the colour of its solid curve, legend correct).

Not tested: real FEMTIC files, files with many sites (the overview with many
sites is crowded; use `PLOT_OVERVIEW_NSITES`), the `h5py` path.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-13 | Claude Sonnet 5.5 (Anthropic) | Created: `femtic_distcorr.py` reads `observe.dat` and `distortion_iter<N>.dat` (N from `femtic.cnv`: best / last / number), corrects (or applies) the distortion matrices of the MT sites with first-order error propagation, writes a new observations file and a per-site report, and re-reads the written file as a check. Tests with synthetic files in `test_femtic_distcorr.py`. AI-generated; review before production use. |
| 2026-11-13b | Claude Sonnet 5.5 (Anthropic) | Plots of the original and the corrected data with `femtic_viz.plot_data_ensemble`: overview of all MT sites and one figure per site for the most distorted sites; curves recoloured per component so that solid and dashed curves match. New settings `PLOT`, `PLOT_OVERVIEW`, `PLOT_OVERVIEW_NSITES`, `PLOT_SITES`, `PLOT_WHAT`, `PLOT_COMPS`, `PLOT_ERRORS`, `PLOT_PERIOD_LIMITS`, `PLOT_FILE`, `PLOT_FORMATS`, `PLOT_DPI`, `PLOT_TITLE`, `SHOW`. Needs `femtic_viz.py` and `data_viz.py` of the project. AI-generated; review before use. |
| 2026-11-20 | Claude Sonnet 5.5 (Anthropic) | Phase curves of the data plots that leave the +-180 deg window are interrupted and the two points joined by a dotted line: new settings `PLOT_PHASE_WRAP_MODE` / `PLOT_PHASE_WRAP_STYLE`, passed to `femtic_viz.plot_data_ensemble`. Needs `femtic_viz.py` / `data_viz.py` of the same date. AI-generated; review before use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | New setting `PLOT_PANEL_SIZE` [cm] for the data figures (before: 5.0 x 3.8 inch per column, fixed in the code; the default is the same size), keyword `panel_size` of `plot_orig_vs_corrected`. AI-generated; review before use. |

### 2026-12-13 -- legend word of the second data set

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
The data plots pass `pert_label` = "corrected" / "distorted" to
`plot_data_ensemble`, so no legend calls these data "perturbed".

## From the module docstring (`femtic_distcorr.py`)

```text
Provenance
----------
    2026-11-13  Claude Sonnet 5.5 (Anthropic)
                Created. Reads observe.dat and distortion_iter<N>.dat (N from
                femtic.cnv: "best", "last" or a number), corrects (or applies)
                the distortion matrices of the MT sites with first-order error
                propagation, writes a new observe file and a per-site report,
                and re-reads the written file as a check. AI-generated; review
                before production use.
    2026-11-13b Claude Sonnet 5.5 (Anthropic)
                Plots of the original and the corrected data with
                femtic_viz.plot_data_ensemble: overview of all MT sites and one
                figure per site for the most distorted sites (new settings
                PLOT, PLOT_OVERVIEW, PLOT_SITES, PLOT_WHAT, PLOT_COMPS,
                PLOT_ERRORS, PLOT_PERIOD_LIMITS, PLOT_FILE, PLOT_FORMATS,
                PLOT_DPI, PLOT_TITLE, SHOW). Needs the femtic_viz.py /
                data_viz.py of the project. AI-generated; review before use.
    2026-11-20  Claude Sonnet 5.5 (Anthropic)
                Phase curves of the data plots that leave the +-180 deg window
                are interrupted and the two points joined by a dotted line:
                new settings PLOT_PHASE_WRAP_MODE ("direct" | "short" | "off")
                and PLOT_PHASE_WRAP_STYLE (dict of Matplotlib line properties;
                None = dotted; False = gap only), passed to
                femtic_viz.plot_data_ensemble. Needs the femtic_viz.py /
                data_viz.py of the same date. AI-generated; review before use.
    2026-11-27  Claude Sonnet 5.5 (Anthropic)
                New setting PLOT_PANEL_SIZE [cm] (width of one panel column,
                height of the data figures), passed to the new keyword
                panel_size of plot_orig_vs_corrected (before: 5.0 x 3.8 inch,
                fixed in the code; the default is the same size).
                AI-generated; review before use.
    2026-12-13  Claude Sonnet 5.5 (Anthropic)
                Data plots pass pert_label ("corrected" / "distorted") to
                femtic_viz.plot_data_ensemble, whose legend now names the two
                data sets. Needs the femtic_viz.py of the same date. Not run
                here (syntax checked). AI-generated; review before use.
```
