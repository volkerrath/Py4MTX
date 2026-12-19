# modem_nss -- changelog

Change history of `modem_nss.py` and its readme `modem_nss_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`modem_nss_readme.md`)

### Provenance table (readme)

| Date | Author | Change |
|------|--------|--------|
| 2026-07-19 | vrath / Claude Sonnet 5 (Anthropic) | Created. Generalises `femtic_nss.py` to ModEM's structured rectilinear grid. Jacobian I/O modelled on `modem_jac_svd.py`. GST perturbation (step 4) uses the new mesh-agnostic `ensembles.generate_gst_perturbation_modem`, added to `ensembles.py` on the same date, instead of FEMTIC's directory-based `generate_gst_model_ensemble`. Nullspace-shuttle mathematics unchanged from `femtic_nss.py`. Several I/O-layer assumptions (Jacobian scaling, column indexing, U-vs-Vt after transposed rSVD) are flagged inline and in "Assumptions to verify" above pending confirmation against `jac_proc.py`. |

## From the module docstring (`modem_nss.py`)

```text
Provenance
----------
    2026-07-19  vrath / Claude Sonnet 5 (Anthropic)
                Created, generalising femtic_nss.py to ModEM's structured
                rectilinear grid. Jacobian I/O modelled on
                modem_jac_svd.py (jac_proc.rsvd, scs.load_npz archive
                layout). Step-4 GST perturbation now calls
                ensembles.generate_gst_perturbation_modem, the new
                mesh-agnostic perturbation machine added to ensembles.py
                on the same date, instead of FEMTIC's directory-based
                generate_gst_model_ensemble. Nullspace-shuttle maths
                (steps 2 core / 5) unchanged from femtic_nss.py.
                *** ASSUMPTIONS requiring verification against jac_proc.py
                and modem.py are flagged inline with "ASSUMPTION:" — see
                also modem_nss_readme.md, section "Assumptions to verify". ***
```
