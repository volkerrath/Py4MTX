# jac_proc -- changelog

Change history of `jac_proc.py` and its readme `jac_proc_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`jac_proc_readme.md`)

### Changelog

#### Changelog (2026-07-17) — scipy.sparse: matrix → array API
- Migrated from legacy `scipy.sparse` matrix classes to the array-equivalent
  API: `scs.csr_matrix` → `scs.csr_array` in `calc_sensitivity`; `scs.diags()`
  (legacy `dia_matrix`) → `scs.diags_array()` in `normalize_jac` and
  `print_stats`.
- In `print_stats`, the diagonal-masking step
  `mjac = jac*scs.diags(jacmask,0)` relied on legacy sparse-matrix semantics
  where `ndarray * spmatrix` silently performs matrix multiplication; since
  sparse arrays use elementwise semantics for `*`, this is now written
  explicitly as `jac @ scs.diags_array(jacmask, offsets=0)` to preserve the
  original column-masking behaviour.

Author: Volker Rath (DIAS)
scipy.sparse matrix → array migration by Claude Sonnet 5 (Anthropic) on 2026-07-17.

## From the module docstring (`jac_proc.py`)

```text
Modified: 2026-07-17 by Claude Sonnet 5 (Anthropic) — migrated from legacy
    scipy.sparse matrix classes to the array-equivalent API: scs.csr_matrix
    -> scs.csr_array in calc_sensitivity; scs.diags() (legacy dia_matrix)
    -> scs.diags_array() in normalize_jac and print_stats. In print_stats,
    the diagonal-masking step ``mjac = jac*scs.diags(jacmask,0)`` relied on
    legacy sparse-matrix semantics where ndarray * spmatrix silently
    performs matrix multiplication; since sparse arrays use elementwise
    semantics for *, this is now written explicitly as
    ``jac @ scs.diags_array(jacmask, offsets=0)`` to preserve the original
    column-masking behaviour.
```
