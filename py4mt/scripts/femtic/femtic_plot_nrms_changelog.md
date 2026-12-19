# femtic_plot_nrms -- changelog

Change history of `femtic_plot_nrms.py` and its readme `femtic_plot_nrms_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_plot_nrms_readme.md`)

### Verification performed

*(2026-10-11: items below about `femtic_hdf5_readers` stubs, `attrs["iteration"]`
and `DATA_ITER_TEMPLATE` describe the earlier reader and are kept as history.
After the migration only the pooling arithmetic and the `site_id` matching
were re-tested, on synthetic rows; see the accuracy note.)*

- `ast.parse()` syntax check.
- **Iteration selection**: a synthetic `femtic.cnv` with four iterations
  (nRMS `3.5, 2.1, 1.05, 1.4`) correctly selected iteration 2 (the
  smallest) via `fem.get_nrms`, and that iteration number was correctly
  substituted into `DATA_ITER_TEMPLATE` to build the HDF5 path actually
  requested (checked with an assertion inside the test's `read_data_hdf5`
  stub, so a wrong iteration number would have failed the test outright,
  not just produced a wrong plot).
- **Per-site nRMS arithmetic**: built synthetic `MT` (8-component, 2
  records/site) and `VTF` (4-component, 1 record/site) station-type
  blocks with known random `cal`/`err`/`obs` values (one deliberately
  grossly-misfit site among three), computed each site's expected pooled
  nRMS independently in the test script (plain numpy), and confirmed
  `_load_nrms_per_site` reproduced those exact values to full float
  precision (`0.657295`, `4.999105`, `1.056280`) when pooling both types.
- **`_resolve_station_ids`**: tested a full direct match, a full
  0-based-needs-`+1` match (correctly warned and corrected), and a
  deliberately partial-overlap case (`[1, 2, 99]` against valid sitenums
  `{1, 2, 3}`, which partially "matches" both as-is and with `+1`) --
  confirmed this correctly **raises** rather than silently accepting a
  coincidental partial match. This test caught and fixed a real bug in an
  earlier draft (an "any overlap" check that would have silently
  mis-mapped a genuinely 0-based station_id array without applying the
  `+1` correction, because 2 of 3 IDs happened to coincide with valid
  sitenums as-is).
- **Iteration-attribute cross-check**: a stubbed `data_iter2.h5` with a
  deliberately mismatched `attrs["iteration"] = 99` correctly triggered
  the mismatch warning while still proceeding with the file as given.
- The above used a hand-written stub standing in for
  `femtic_hdf5_readers.py` (matching its real `FemticStationData`/
  `FemticData` field names) because `h5py` could not be installed in the
  environment this script was written in (no network access) -- so what's
  verified is this script's own logic (iteration selection, residual
  pooling, station_id matching, plotting), **not** `femtic_hdf5_readers.py`
  reading a real `.h5` file, which remains exactly as unverified as that
  module's own readme already states.
- The SRTM download/reprojection path (`elevation` + `rasterio`) also
  could not be exercised (no network access) -- untested end-to-end, as
  with `femtic_plot_distort.py`.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-09-13 | Claude Sonnet 5 (Anthropic) | Created (v1): per-site nRMS glyph map computed directly from `result_XXX.txt` residuals -- **superseded**, no tie to a specific FEMTIC iteration. |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | Migrated HDF5 input from the absent `femtic_hdf5_readers.read_data_hdf5` (`data_iter<N>.h5`) to `femtic.read_results_data` (`results_iter<N>.h5`); `DATA_ITER_TEMPLATE` -> `RESULTS_ITER_TEMPLATE`; imaginary parts now pooled (skipped for real-valued types); unmappable data types are skipped with a warning. Arithmetic checked on synthetic rows; file reading untested (no h5py). |
| 2026-09-13 | Claude Sonnet 5 (Anthropic) | Rewritten (v2): best iteration now selected from `femtic.cnv` via `fem.get_nrms`; per-site residuals read from that iteration's `data_iter<N>.h5` via `femtic_hdf5_readers.read_data_hdf5`. Added `_resolve_station_ids` (station_id/sitenum matching with a 0-based/1-based fallback, full-containment check only) and `TITLE_SHOW_ITERATION`. Verified against a hand-written `femtic_hdf5_readers` stub (see "Verification performed"); found and fixed a partial-overlap matching bug during that testing. AI-generated; the real `femtic_hdf5_readers.py` HDF5 schema itself remains unverified against a live file (inherited from that module's own readme). |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | Title and colour bar in the form of all plot scripts: `TITLE` (`"auto"`, none, text with `{iter}` / `{nrms}`, dict), new `CBAR_LOCATION` / `CBAR_SHRINK` / `CBAR_THICKNESS`; the colour bar is drawn by `fviz.add_colorbar`. Default figure unchanged. `TITLE = ""` now means no title. Needs the `femtic_viz.py` of the same date. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `CNV_FILE` (one name or a list of candidate names; default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`), passed to `fem.get_nrms()`. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | `UTM_ORIGIN_E` / `UTM_ORIGIN_N` are UTM **km** (before: m); a personal setting in metres must be converted. A value that looks like metres stops with an error (`fem.KmUnitError`). Needs `femtic.py` of the same date. Tested on synthetic data only: same model coordinates as before for the same origin. AI-generated; review before production use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | `FIGSIZE` is in cm (before: inch); the default `(20.32, 17.78)` is the former `(8, 7)`. Multiply personal values by 2.54. AI-generated; review before use. |
