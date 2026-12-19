# femtic_ens_eof.py

Empirical Orthogonal Function (EOF) analysis of a FEMTIC model ensemble.

## Provenance

| Field | Value |
|-------|-------|
| Script | `femtic_ens_eof.py` |
| Author | vrath |
| Part of | **py4mt** — Python for Magnetotellurics |
| Inversion code | FEMTIC |
| README generated | 2 March 2026 by Claude (Anthropic), from cleaned source |

Created 2025 (vrath).
Change history: [femtic_ens_eof_changelog.md](femtic_ens_eof_changelog.md)

## Purpose

Collects converged FEMTIC inversion results into an ensemble matrix,
computes EOFs via SVD (demeaned), and generates reconstructed model
samples from truncated or individual EOF modes. This provides a
data-driven decomposition of the ensemble variability.

## Inputs

| Item | Description |
|------|-------------|
| `ENSEMBLE_DIR` | Root directory containing inversion sub-directories. |
| `ENSEMBLE_NAME` | Prefix pattern for directory matching (e.g. `ann_`). |
| `MIN_RMS` | Maximum acceptable nRMS for inclusion. |
| `CNV_FILE` | Name of the convergence file in each run directory: one name or a list of candidate names (default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`; the first one that exists is used). |
| `MESH_FILE` | Relative path to the FEMTIC mesh file within each run directory. |

Each run directory must contain the convergence file (`CNV_FILE`, default `femtic.cnv` or `FEMTIC-DABIC.cnv`), `mesh.dat`, and the final
`resistivity_block_iter<N>.dat`.

## Outputs

| File | Contents |
|------|----------|
| `<ENSEMBLE_FILE>.npz` | Raw ensemble matrix, mesh nodes and connectivity. |
| `<ENSEMBLE_EOF>.npz` | EOFs, principal components, weights, fractional variance, mean model, ensemble, and mesh. |
| `<ENSEMBLE_EOF>_trunc<N>.npz` | Truncated EOF reconstruction using modes 0…N (or individual mode N if `GET_COMPONENTS=True`). |

## Configuration

- `GET_COMPONENTS` — if `True`, store each EOF mode individually (`_comp`); if `False`, store cumulative truncations (`_trunc`).
- `MIN_RMS` — convergence threshold.
- `ENSEMBLE_FILE`, `ENSEMBLE_EOF` — base names for output files.

## Dependencies

`numpy`, py4mt modules: `femtic`, `util`, `ensembles`, `version`.
