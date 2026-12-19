# viz -- changelog

Change history of `viz.py` and its readme `viz_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`viz_readme.md`)

### Changelog

#### Changelog (2026-11-20) — phase wraps in `plot_rhophas` (Claude Sonnet 5.5 (Anthropic), AI-generated, review before use)
- New opt-in keys `phase_wrap_mode`, `phase_wrap_style`, `phase_wrap_range`, `phase_wrap_curves` of `**pltargs` (see `plot_rhophas`); default `"off"`, so existing figures are unchanged. Needs `data_viz.py` of the same date (`mark_phase_wraps`).
- Tests: `scripts/general/test_phase_wrap_plotters.py`.

#### Changelog (2026-10-11) — FEMTIC I/O alignment
- `plot_sparsity_pattern`: the sparse-matrix check is now `ensembles.check_sparse_matrix` (the function lives in `ensembles.py`; the former `femtic.check_sparse_matrix` call raised `AttributeError`).

#### Changelog (2026-07-17) — scipy.sparse: matrix → array API
- Migrated from legacy `scipy.sparse` matrix classes to the array-equivalent
  API in `plot_sparsity_pattern`: `coo_matrix` → `coo_array`; removed a
  redundant, now-unused duplicate import line that still referenced the
  legacy `csr_matrix`/`csc_matrix`/`coo_matrix` names.

Author: Volker Rath (DIAS)
scipy.sparse matrix → array migration by Claude Sonnet 5 (Anthropic) on 2026-07-17.

## From the module docstring (`viz.py`)

```text
Modified: 2026-07-17 by Claude Sonnet 5 (Anthropic) — migrated from legacy
    scipy.sparse matrix classes to the array-equivalent API in
    plot_sparsity_pattern: coo_matrix -> coo_array; removed a redundant,
    now-unused duplicate import line that still referenced the legacy
    csr_matrix/csc_matrix/coo_matrix names.
Modified: 2026-11-20 by Claude Sonnet 5.5 (Anthropic), AI-generated, review
    before use -- plot_rhophas: phase curves that leave the +-180 deg window
    can be interrupted at the wrap and the two points joined by a separate
    line (dotted by default); opt-in through the new keys phase_wrap_mode,
    phase_wrap_style, phase_wrap_range, phase_wrap_curves of **pltargs
    (default: off, as before). Uses data_viz.mark_phase_wraps.
```
