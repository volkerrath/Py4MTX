# femtic_ens_compare.py

Side-by-side comparison of 1 to 4 FEMTIC ensembles from the results `.npz`
files of `femtic_ens_post.py`.

Author: Claude (Claude Sonnet 5.6, Anthropic). Generated 2026-12-24.
AI-generated code -- review before production use.

## Figures

| file                     | rows      | columns   |
|--------------------------|-----------|-----------|
| `<OUT_NAME>_<stat>.*`    | slices    | ensembles |
| `<OUT_NAME>_boreholes.*` | boreholes | ensembles |

One slice figure per entry of `SLICE_WHAT`, with one colour bar. The borehole
figure has a common resistivity range, depth axis and heat-map scale.

## Settings

- `ENSEMBLES`: `label`, `file`, optional `template`, optional `prefix`
- `MESH`, `SITE_DAT`, `OUT_DIR`: the preset paths are placeholders
- `SLICES`: same syntax as `MOD_SLICES` of `femtic_ens_plot_slices.py`
- `BOREHOLES`: same syntax as `MOD_BH` of `femtic_ens_plot_bh.py`
- `ALPHA_SOURCE`: hard blanking of each column by its own values

## Run

    export PY4MTX_ROOT=... 
    python femtic_ens_compare.py

## Limits

- All ensembles must share one mesh and model frame (not checked). The free
  regions may differ.
- A statistic missing in one ensemble is skipped for all.
- No overlay of ensembles in one borehole panel, no difference panels.
- Also written to `OUT_DIR`: one block file per statistic and ensemble, one
  borehole `.npz` per ensemble, and the parameter summary.
