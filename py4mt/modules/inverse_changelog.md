# inverse -- changelog

Change history of `inverse.py` and its readme `inverse_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`inverse_readme.md`)

### Changelog

#### Changelog (2026-07-30) — calc_rms: SRMS replaced by SMAPE, `nscale` added
- `calc_rms` gained an `nscale` parameter (`>0` uses `nd - 1` in the NRMS
  denominator, matching sample-variance convention; `0`, the default,
  uses `nd`).
- The second returned metric is now SMAPE (`100 * sum(|resid| / (|dobs|
  + |dcalc|)) / nd`), replacing the previous SRMS calculation, whose
  numerator/denominator handling had a regression causing it to return
  a per-datum array instead of a scalar. Fixed by the user (vrath).

#### Changelog (2026-07-17) — scipy.sparse: matrix → array API
- Migrated from legacy `scipy.sparse` matrix classes to the array-equivalent
  API: `sp.spmatrix` type hints replaced with `sp.sparray` (`splitbreg`,
  `msqrt_sparse`, `isspd`); `sp.identity()` → `sp.eye_array()` and
  `sp.csc_matrix()` → `sp.csc_array()` in `msqrt_sparse`; `sp.diags()`
  (legacy `dia_matrix`) → `sp.diags_array()` in `msqrt_sparse`. No
  functional change — all sparse operations already used `@` for matrix
  products.

Author: Volker Rath (DIAS)
Original numerical utilities created with GPT-5 Thinking on 2025-12-21 (UTC).
1-D inversion helpers created with GPT-5 Thinking on 2026-02-13 (UTC).
Cleaned up and merged by Claude (Anthropic, Opus 4.6) on 2026-03-02.
Part C migrated from util.py by Claude Sonnet 4.6 (Anthropic) on 2026-05-25.
scipy.sparse matrix → array migration by Claude Sonnet 5 (Anthropic) on 2026-07-17.

## From the module docstring (`inverse.py`)

```text
Changelog
---------
2026-05-25  Migrated from util.py by Claude Sonnet 4.6 (Anthropic):
    Moved KL divergence, L-curve corner estimation, N-D DCT wrappers,
    fractional derivatives, and residual-norm helpers here from util.py,
    where they were misplaced among general-purpose utilities.
    Added scipy.fftpack import (dct, idct) required by dctn/idctn.
    Deprecation shims left in util.py for backwards compatibility.

2026-03-02  Cleanup and merge by Claude (Anthropic, Opus 4.6):
    Numerical utilities (formerly standalone inverse.py):
    - Fixed calc_covar_simple "naive" method: loop body was accumulating the
      full matrix product Xc.T @ Yc on every iteration instead of the per-row
      outer product np.outer(Xc[i], Yc[i]).
    - Fixed splitbreg rhs computation: a ternary expression
      ``rhs = JTy + mu * (...) if D_is_sparse else (...)`` bound the whole
      assignment to the conditional, and both branches were identical.
      Replaced with a single unconditional expression.
    - Fixed calc_covar_nice exponentiation: ``CorrXY ** expo1`` can produce
      NaN for negative correlations with non-integer intermediate exponents.
      Changed to ``np.abs(CorrXY) ** expo1`` (and expo2), consistent with
      the existing expo2_candidates loop.
    - Removed redundant sparse/dense conditionals in splitbreg (JTJ_mv,
      DTD_mv, JTy, Dx, rhs): both branches were identical because the @
      operator already dispatches correctly for sparse and dense operands.

    1-D inversion (formerly inv1d.py):
    - Fixed normalize_model: strict rejection of legacy keys ("rop",
      "ustr_deg", etc.) made the documented legacy handler unreachable dead
      code.  The docstring promised legacy support.  Replaced the hard
      rejection with a FutureWarning deprecation so the legacy path works
      again as documented.
    - Fixed _extract_site_data: returned (dd, False) for the wrapped-dict
      case; changed to (dd, True) to match the documented semantics.
    - Fixed _pack_Z_obs: second branch ``elif Ze.shape == Z.real.shape``
      was identical to the first branch ``Ze.shape == Z.shape`` (.real does
      not change shape), making it unreachable dead code.  Removed.
    - Fixed invert_site: phase tensor was computed twice from the same Zcal
      per iteration (once as Pcal for residuals, once as P0 for the
      Jacobian).  Merged into a single P0 computation.
    - Extracted repeated inline ``comp_map`` dict to module-level constant
      ``_COMP_MAP``.

    Merge:
    - Consolidated imports; organized into thematic sections.
    - Fixed PEP 8 spacing throughout.

Modified: 2026-07-17 by Claude Sonnet 5 (Anthropic) — migrated from legacy
    scipy.sparse matrix classes to the array-equivalent API: updated
    sp.spmatrix type hints to sp.sparray (splitbreg, msqrt_sparse, isspd);
    replaced sp.identity() with sp.eye_array() and sp.csc_matrix() with
    sp.csc_array() in msqrt_sparse; replaced sp.diags() (legacy dia_matrix)
    with sp.diags_array() in msqrt_sparse. No functional change — all
    sparse operations already used @ for matrix products.
```
