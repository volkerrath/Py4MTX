# femtic_plot_sitemap_strike.py

Geoelectric strike without mtpy: site maps, rose diagrams and a catalogue of the sites.
Needs `modules/sitemap.py` (site map split of 2026-12-25) and `modules/dimens.py`.

## Usage

    python femtic_plot_sitemap_strike.py
    python femtic_plot_sitemap_strike.py -i last

Set `WORK_DIR`, `RUN_PATHS` and `DIM_SOURCE` in the CONFIG block. `DIM_SOURCE = "results"`
takes the observed data of the results file; a directory of EDI files or a `.npz`
collection can be named instead (station names must match `site.dat`).

## Methods

| Method | Strike | Ambiguity |
|--------|--------|-----------|
| `pt` | phase tensor azimuth alpha - beta; 1-D frequencies left out (`STRIKE_MIN_ELLIPTICITY`), 3-D optionally (`STRIKE_MAX_BETA`) | 90 deg |
| `invariant` | WAL strike of `dimens`, where its class defines one | 90 deg |
| `tipper` | normal to the real induction vector, at least `STRIKE_MIN_TIPPER` long | none |

## Differences from mt_plot_strikes.py

- Input is FEMTIC results (or EDI / `.npz`); no MTCollection is built.
- Bars on the maps per period band replace the plain station map.
- Bands are those of `BANDS` (default: decades).
- The numbers will not be identical to mtpy: other invariant strike and selection rules.

## Provenance

AI-generated code. Author: Claude (Anthropic), Claude Sonnet 5.6, 2026-12-25.
Review before production use.

## Site labels with the FEMTIC site id

    python femtic_plot_sitemap_strike.py --label-type id

See "Site label type" in `modules/sitemap_readme.md`.

## Changelog

2026-12-25  Claude Sonnet 5.6 (Anthropic): created.
- 2026-12-31  Claude Sonnet 5.6 (Anthropic): `SITE_LABEL_TYPE`, `OWNER_ELEMENT`, `--label-type`.
