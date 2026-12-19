# dimens -- changelog

Change history of `dimens.py` and its readme `dimens_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`dimens_readme.md`)

### Verification (2026-11-28)

Commands, run from the top folder of the unpacked zip:

    PYTHONPATH=py4mt/modules PY4MTX_ROOT=<repo> python -m pytest tests/test_dimens.py
    PYTHONPATH=py4mt/modules python tests/check_against_fortran.py <dir with the .f files>

`<repo>` is a py4mtx checkout (for load_edi and the sample data; the tests that
need it are skipped without it).

- Tests: 192 passed. Synthetic tensors, small EDI files written by the tests,
  the sample collections of py4mt (phase tensor compared with
  `data_proc.compute_pt`, after conjugation of exp(-iwt) data).
- Cross-check: line ranges of the original source, translated mechanically to
  Python (lines 751 and 1400 corrected first), compared with the module in compat
  mode using identical random deviates. 24000 tensors, all ten codes present, no
  class mismatch; invariants, resistivity and their errors agree to 7e-16; phase,
  distortion angles and the compared angle errors to 3e-8 and strikes to 1.3e-6
  (single-precision pi in the source); 40000 band class cases without mismatch;
  15628 band averages to 1.6e-15.
- The WAL results equal those of the previous version in both modes (6871
  entries), except the band errors of the default mode, which now include the
  scatter.
- Not done: no Fortran compiler was available, so the compiled program was never
  run and no WALDIM output was compared; the phase tensor and skews were not
  compared with another program (formulas checked against the literature and
  `compute_pt`).

### Changelog

- 2026-11-28  Claude Sonnet 5.5 (Anthropic): initial Python port of the
  WALDIM 1.2 classification, with optional period/frequency bands.
- 2026-11-28  Claude Sonnet 5.5 (Anthropic): (b) EDI reading through py4mt
  load_edi; corrected rules are the default (waldim_compat=False); apparent
  resistivity, phase, strike, twist, shear, errors and band averages;
  write_results(); source errors corrected; driver script mt_dimens.py.
- 2026-11-28  Claude Sonnet 5.5 (Anthropic): (c) site_parameters() and
  save_site_npz(), one npz file per site.
- 2026-11-28  Claude Sonnet 5.5 (Anthropic): (d) renamed to dimens.py; phase
  tensor, skews, phase tensor class and time convention; reason codes; threshold
  test; optional bootstrap; band errors with scatter; .npz input;
  summarise_band(), survey_summary(), write_summary(); script
  mt_dimensionality.py replaces mt_dimens.py; dimensionality maps in
  femtic_plot_sitemap.py. AI-generated; review before production use.
- 2026-11-28  Claude Sonnet 5.5 (Anthropic): readme completed (requirements,
  function reference, parameter meanings, summary arrays, messages) and
  reordered; no change of the module.

## From the module docstring (`dimens.py`)

```text
Changelog
---------
2026-11-28  Claude Sonnet 5.5 (Anthropic): initial Python port of the
            WALDIM 1.2 classification, with optional period/frequency bands.
2026-11-28  Claude Sonnet 5.5 (Anthropic): (b) EDI reading through py4mt
            data_proc.load_edi with explicit options (edi_options,
            missing_error_percent, use_filename_as_station, default True);
            corrected rules are now the default (waldim_compat=False); added
            apparent resistivity, phase, strike, twist and shear with errors,
            their band averages, and write_results(); corrected the source
            errors listed above; standard-deviation errors holding the EDI
            empty value are now recognised as missing.
2026-11-28  Claude Sonnet 5.5 (Anthropic): (c) added site_parameters() and
            save_site_npz(); results record waldim_compat.
2026-11-28  Claude Sonnet 5.5 (Anthropic): (d) module renamed from waldim.py
            to dimens.py; added the phase tensor, Swift and Bahr skews, phase
            tensor classes (ft_convention), reason codes and flags, classes at
            other thresholds (stability_thresholds), an optional bootstrap
            (n_bootstrap), band errors that include the scatter, the input of
            .npz collections and station files, summarise_band(),
            survey_summary() and write_summary(); save_site_npz() compares
            file names without case.
```
