# femtic_distort_stat -- changelog

Change history of `femtic_distort_stat.py` and its readme `femtic_distort_stat_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_distort_stat_readme.md`)

### Verification performed

Synthetic ensembles only; 27 tests in `test_femtic_distort_stat.py`, all
passing (pytest or `python test_femtic_distort_stat.py`):

- Elements of `C` and `C'`; condition number, gain and determinant against
  `numpy.linalg.svd` / `det` for 50 random matrices; NaN stays NaN, a singular
  matrix gives `inf`; wrong quantity or kind -> `ValueError`.
- Best-iteration rule (iteration 0 excluded, ties -> lower iteration).
- Member scan with every status: accepted, accepted by fallback, rejected by
  nRMS, fallback with nRMS above the limit, no distortion file, no / unreadable
  convergence file, no iteration > 0, `FEMTIC-DABIC.cnv`, a file and a
  non-matching directory in the ensemble directory; `ITER_FALLBACK = False`;
  `NRMS_MAX` applied to the best iteration.
- The file of the best iteration is read, not a later one (a different `C` was
  written for iteration 7); members with different site sets give NaN; a
  malformed file drops that member only.
- Statistics (n, mean, std, percentiles) with NaN values and with one value;
  pooled and per-site rows; mean and spread of 40 synthetic members agree with
  the true values; CSV is plain ASCII with the expected header.
- Choice of sites for the per-site figures (`None`, `"all"`, IDs and names,
  unknown site -> warning).
- Distortion-type check with a mocked `read_results_distortion` (type 1 passes,
  other types stop, no group / no `h5py` -> note); the real HDF5 path was
  **not** run.
- Figures: number of panels and hidden panels, title, no legend for one series,
  all values counted in the bins, constant and all-NaN data, `RANGE`, caption.
- `main()` end to end: files written, rejected member left out, iteration used,
  `C` in the `.npz` equal to the files, pooled count and mean in the CSV,
  titles (auto, text with placeholders, dict, none), `"prime"` kind, stop
  without members, stop for another distortion type; site names from a
  sitelist CSV (`SITE_DAT`) in the CSV and for `PER_SITE`.
- Output formats: names normalised (case, dot, separators, duplicates, bad and
  empty input); the files of png, pdf, jpg, svg, tif and eps have the right
  signature; pdf text is embedded as Type 42 (and the default would not be);
  JPEG quality changes the file size; `DPI` changes only raster files;
  `main()` with `"pdf, .JPG"` writes the pooled and the per-site figure in both
  formats; an unknown format or a `JPEG_QUALITY` outside 1 - 100 stops before
  anything is read or written.
- Layout: title and caption lie inside the figure and do not overlap the
  panels (font sizes 8 and 12, 1, 2 and 5 panels, a long title); count axes
  have whole-number ticks.
- Best-fit table: values, condition number and determinant against `numpy`,
  `det<0` flag, names column, a site missing in the member, `"prime"` kind,
  fallback note; `main()` prints the member with the smallest nRMS (with the
  matrix of the right site) and nothing with `PRINT_BEST = False`.
- Member selection: every selector form (`"best"`, name, pattern, number as int
  and as string, order, repeats, numpy integer), the errors (unknown name,
  pattern without match, ambiguous number, empty list, `True`, float, `None` in
  a list), names consisting of digits; file-name tags. `main()`: one member
  (figure data equal to that member's matrices, statistics and `.npz` still
  from all members, `PER_SITE` skipped), a list of two (pooled and per-site
  figure from exactly those members, marker = the better of the two, file
  names), a selection of every member (default names and title), `"best"` with
  the `{members}` / `{n_members}` placeholders, and a failing selector that
  stops before anything is written.
- Both source files contain plain ASCII only.
- Figures of an 80-member, 6-site synthetic ensemble were looked at (pooled and
  per-site, as jpg and png): an overlap of the "no distortion" label with the
  statistics text was found and removed (caption instead of per-panel labels);
  with font size 12 the caption was clipped at both edges and the count axis
  showed 2.5 / 7.5, both fixed (caption and title wrapped to the figure width,
  whole-number count ticks). The pdf files were checked for signature and
  fonts, not looked at.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-13 | Claude Sonnet 5.5 (Anthropic) | Created: `femtic_distort_stat.py` reads `distortion_iter<best>.dat` of the accepted ensemble members (selection as in `femtic_ens_post.py`), pooled and per-site histograms of the elements, condition number, determinant and gain of `C`, statistics CSV and results `.npz`. Tests with synthetic ensembles in `test_femtic_distort_stat.py`. AI-generated; review before production use. |
| 2026-11-13b | Claude Sonnet 5.5 (Anthropic) | `OUTPUT_FORMATS` accepts a list or one string and any format matplotlib writes (png, pdf, jpg, svg, eps, tif, ...); names are normalised and checked at the start; new `JPEG_QUALITY`; text stays text in pdf / eps / ps. Title and caption are wrapped to the figure width (the caption was clipped with font size 12); count axes have whole-number ticks. Built on the user's version of the script (`BINS = 20`, `DPI = 400`, font sizes 12, `TITLE = ""` kept). AI-generated; review before production use. |
| 2026-11-13c | Claude Sonnet 5.5 (Anthropic) | New `PRINT_BEST`: table of the distortion matrices (elements of `C` or `C'`, `cond(C)`, `det(C)`) of the best-fit member for every site. AI-generated; review before production use. |
| 2026-11-14 | Claude Sonnet 5.5 (Anthropic) | New `PLOT_MEMBERS`: figures for one member or a short list of members (`"best"`, directory names, patterns, numbers); figure file names carry the members' names; `PER_SITE` needs two or more members; statistics and best-fit table still cover all members. AI-generated; review before production use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | `FIGSIZE_PANEL` is in cm (before: inch); the default `(9.144, 7.366)` is the former `(3.6, 2.9)`. Multiply personal values by 2.54. AI-generated; review before use. |

## From the module docstring (`femtic_distort_stat.py`)

```text
Provenance
----------
    2026-11-13  Claude Sonnet 5.5 (Anthropic)
                Created. Collects distortion_iter<best>.dat of the accepted
                members (selection as in femtic_ens_post.py), pooled and
                per-site histograms of the elements, condition number,
                determinant and gain of C, statistics CSV and results NPZ.
                AI-generated; review before production use.
    2026-11-13b Claude Sonnet 5.5 (Anthropic)
                OUTPUT_FORMATS: one string or a list, any format matplotlib
                writes (png, pdf, jpg, svg, eps, tif, ...); names are
                normalised and checked before the ensemble is read; new
                JPEG_QUALITY; text stays text in pdf / eps / ps.
                AI-generated; review before production use.
    2026-11-13c Claude Sonnet 5.5 (Anthropic)
                New PRINT_BEST: table of the distortion matrices of the
                best-fit member (smallest nRMS) for every site.
                AI-generated; review before production use.
    2026-11-14  Claude Sonnet 5.5 (Anthropic)
                New PLOT_MEMBERS: figures for one member or a short list of
                members ("best", names, patterns, numbers); the file names
                carry the members' names; PER_SITE needs two or more members.
                AI-generated; review before production use.
    2026-11-27  Claude Sonnet 5.5 (Anthropic)
                FIGSIZE_PANEL is in cm (before: inch); the default
                (9.144, 7.366) is the former (3.6, 2.9). Multiply own values
                by 2.54. AI-generated; review before production use.
```
