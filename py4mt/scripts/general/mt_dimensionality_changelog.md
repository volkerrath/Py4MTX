# mt_dimensionality -- changelog

Change history of `mt_dimensionality.py` and its readme `mt_dimensionality_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`mt_dimensionality_readme.md`)

### Test run

The four files of `py4mt/data/edi/orig`, default settings (2026-11-28), number of
frequencies:

| site | used | WAL: undetermined, 1D, 2D, other | phase tensor: 1D, 2D, 3D |
|---|---|---|---|
| BONN_22_synth_proc | 26 | 6, 4, 0, 16 | 17, 9, 0 |
| DELTA_20 | 14 | 4, 4, 2, 4 | 14, 0, 0 |
| Metronix | 26 (2 removed) | 18, 0, 0, 8 | 0, 13, 13 |
| Phoenix2025 | 104 | 6, 17, 5, 76 | 34, 23, 47 |

Phoenix2025.edi has no impedance errors that `load_edi` returns here; 5 percent
were assumed. The runs used a stand-in for `util.py`, because `h5py` and
`pyproj` were not installed where this was written.

### Changelog

- 2026-11-28  Claude Sonnet 5.5 (Anthropic): initial version; replaces
  mt_dimens.py. AI-generated; review before production use.
- 2026-11-28  Claude Sonnet 5.5 (Anthropic): (b) readme completed (requirements,
  examples, screen report, columns, class codes, messages, references); script
  text on percentage errors corrected. AI-generated; review before production
  use.

## From the module docstring (`mt_dimensionality.py`)

```text
Changelog
---------
2026-11-28  Claude Sonnet 5.5 (Anthropic): initial version. Replaces the
            driver mt_dimens.py: EDI files and .npz collections, phase tensor
            classes, skews, survey summary in .txt, .csv and .npz.
2026-11-28  Claude Sonnet 5.5 (Anthropic): (b) corrected the description of
            the percentage errors in the summary head (they refer to
            max(|Re|, |Im|) of each element, not to |Z|).
```
