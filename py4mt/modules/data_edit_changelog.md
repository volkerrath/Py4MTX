# data_edit -- changelog

Change history of `data_edit.py` and its readme `data_edit_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`data_edit_readme.md`)

### Tests

- `test_data_edit.py` (97 checks, synthetic files: a FEMTIC file with MT, dummy VTF and PT blocks and an id
  table; a ModEM file with impedance, vertical-field and rho/phase blocks, and one with a block of unknown
  layout): sites by ID, name and wildcard; frequency by value, tolerance, period unit and band; emptied
  stations and blocks; dummy partners (also when another station refers to the dummy); components; dangling
  H-IDs; counts lines; unchanged input; plain-ASCII reports.
- `test_data_edit_dummy.py` (1587 checks): the output of "add" equals that of
  `femtic_add_dummy_vtf.py` (loaded as a module) in 512 combinations of layout (owner / E-type column),
  blocks present (VTF, HTF, APP_RES_AND_PHS), `site_type`, `dummy_reuse`, `dummy_renumber`,
  `dummy_improve_all`; column detection; preamble / tail / `D` exponents; layout read back with
  `femtic.read_observe_dat`; add then remove with the owner column dropped gives the original file; real VTF
  stations are kept by "remove"; combination with deletions (both orders of effect, no-op warning);
  default output names; error cases.

Not run on real data.
