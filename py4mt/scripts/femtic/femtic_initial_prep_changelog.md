# femtic_initial_prep -- changelog

Change history of `femtic_initial_prep.py` and its readme `femtic_initial_prep_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-29  Claude Sonnet 5.6 (Anthropic)

`locate_control_weights` follows FEMTIC-DABIC: beta is the value of `WEIGHT_OF_DISTORTION`;
the original FEMTIC layout (beta after alpha) is kept as a comment. The earlier version of this day would
have overwritten the second value of `TRADE_OFF_PARAMETER` (target RMS in DABIC).
New `DIST_WEIGHT_LIST` and dummy `dist_weight(alpha)`; directories `ini_<rho>_b<beta>`; control.dat is then
copied and edited instead of linked. Default None: behaviour as before.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_initial_prep_readme.md`)

### Provenance table (readme)

| Date | Author | Description |
|------|--------|-------------|
| 2026-11-23 | Claude Sonnet 5.5 (Anthropic) | Created as `femtic_initial.py`, renamed to `femtic_initial_prep.py` the same day. Modelled on `femtic_lcurve_prep.py`; model written with `fem.insert_model`. AI-generated; review before production use. |

## From the module docstring (`femtic_initial_prep.py`)

```text
Provenance:
    2026-11-23  Claude Sonnet 5.5 (Anthropic)
                Created as femtic_initial.py, renamed to femtic_initial_prep.py
                the same day on request (date generated: 2026-11-23).
                Author: Claude, Anthropic.  Modelled on femtic_lcurve_prep.py
                (header, USER SECTION, COPY_LIST / LINK_LIST via
                ens.put_files, RELATIVE_LINKS, SKIP_FINISHED / CNV_FILE,
                template checksum, utl.write_param_summary); the model is
                written with fem.insert_model (as MOD_ITER0_HOMOGENEOUS in
                femtic_rto_prep.py).
                AI-generated code; review before production use.
```
