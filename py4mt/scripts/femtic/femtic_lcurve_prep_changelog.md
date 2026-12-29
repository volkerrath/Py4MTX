# femtic_lcurve_prep -- changelog

Change history of `femtic_lcurve_prep.py` and its readme `femtic_lcurve_prep_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-29  Claude Sonnet 5.6 (Anthropic)

`locate_control_weights` follows FEMTIC-DABIC: beta is the value of `WEIGHT_OF_DISTORTION`;
the original FEMTIC layout (beta after alpha) is kept as a comment. The earlier version of this day would
have overwritten the second value of `TRADE_OFF_PARAMETER` (target RMS in DABIC).
New `DIST_WEIGHT_LIST` (None, sequence or "func") and dummy `dist_weight(alpha)`: alpha x beta grid or
beta tied to alpha; directories `lc_<alpha>_b<beta>`. control.dat editing moved to `femtic.set_control_weights`.
Default None: behaviour as before.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_lcurve_prep_readme.md`)

### Provenance table (readme)

| Date | Author | Description |
|------|--------|-------------|
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Created. AI-generated; review before production use. |
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Renamed from `femtic_lcurve.py` to `lcurve_prep.py`; no code change. |
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Renamed again, `lcurve_prep.py` to `femtic_lcurve_prep.py` (same naming as `femtic_lcurve_plot.py`); no code change. |
| 2026-11-17 | Claude Sonnet 5.5 (Anthropic) | Readme only: workflow table extended by `femtic_lcurve_post.py`; no code change. |

## From the module docstring (`femtic_lcurve_prep.py`)

```text
Provenance:
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Created (date generated: 2026-11-17).  Author: Claude,
                Anthropic.  Modelled on femtic_rto_prep.py (header, USER
                SECTION, COPY_LIST / LINK_LIST via ens.put_files,
                RELATIVE_LINKS, utl.write_param_summary).
                AI-generated code; review before production use.
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Renamed from femtic_lcurve.py to lcurve_prep.py (no code
                change; the parameter summary is now lcurve_prep_summary.md).
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Renamed again, lcurve_prep.py to femtic_lcurve_prep.py (same
                naming as femtic_lcurve_plot.py); the parameter summary is
                now femtic_lcurve_prep_summary.md.  No code change.
```
