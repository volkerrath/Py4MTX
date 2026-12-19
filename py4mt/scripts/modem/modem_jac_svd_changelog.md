# modem_jac_svd -- changelog

Change history of `modem_jac_svd.py` and its readme `modem_jac_svd_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_jac_svd_readme.md`)

### Changelog

| Date | Author | Change |
|---|---|---|
| 2026-07-17 | Claude Sonnet 5 (Anthropic) | `scipy.sparse`: migrated from legacy matrix to array-equivalent API — `scs.diags(S[:])` → `scs.diags_array(S[:])` when reconstructing `D = U @ S @ Vt`. No functional change; already combined via `@`. |

## From the module docstring (`modem_jac_svd.py`)

```text
Provenance:
    2026-07-17  Claude Sonnet 5 (Anthropic)
                        scipy.sparse: migrated from legacy matrix to
                        array-equivalent API — scs.diags(S[:]) →
                        scs.diags_array(S[:]) when reconstructing D = U @ S
                        @ Vt. No functional change; already combined via
                        the @ operator.
```
