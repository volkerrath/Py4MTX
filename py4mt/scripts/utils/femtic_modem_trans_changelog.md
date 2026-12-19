# femtic_modem_trans -- changelog

Change history of `femtic_modem_trans.py` and its readme `femtic_modem_trans_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_modem_trans_readme.md`)

### Tests (synthetic, 2026-10-04)

- constant model reproduced exactly in both directions;
- aligned tets/cells round trip: max relative error 5e-15;
- air template cells preserved; partial overlap keeps template values;
- UTM conversion checked against the numerically integrated meridian arc
  (central meridian) and the Snyder series off the meridian (< 1e-5 m);
- georef: `box`, `calibration` and `manual` placements run end to end; box
  and calibration reproduce a hand-set `reference` + offsets run exactly;
- full file-I/O run through real `modem.py`/`femtic.py` (numba, netCDF4 and
  ensembles stubbed): region values converge to an independent fine-voxel
  reference as `OVERSAMPLE` grows.

### Tests of the data step (synthetic, 2026-10-07)

- FEMTIC -> ModEM -> FEMTIC round trip (MT, VTF, PT; 3 sites, 5 frequencies,
  georef/manual): frequencies, data (rtol 1e-5), positions (< 0.01 m) agree;
  errors equal max(Re, Im) of the originals as expected;
- same round trip with exp(+i omega t) and `Ohm` units;
- `[mV/km]/[nT]` output checked against the closed form Z/(mu0*1e3);
- site lat/lon checked against an independent inverse-UTM of the expected
  UTM position; frame shift checked for centre/reference modes;
- Off_Diagonal_Impedance: dropped without / filled with `MISSING_ERR`.

### Changelog

- 2026-10-04  Claude Sonnet 5.5 (Anthropic): created script and readme.
- 2026-10-05  Claude Sonnet 5.5 (Anthropic): added `COORD_MODE = "georef"`
  (FEMTIC origin from site.dat box / observe.dat calibration / manual;
  ModEM origin from data-file lat/lon + X/Y / manual; built-in UTM).
- 2026-10-07  Claude Sonnet 5.5 (Anthropic): renamed `modem_femtic_interp.py`
  to `femtic_modem_trans.py` (readme likewise). No functional change.
- 2026-10-07  Claude Sonnet 5.5 (Anthropic): optional observed-data
  transformation (`TRANSFORM_DATA`): ModEM data reader and writer, FEMTIC
  observe.dat <-> ModEM data file in both directions (MT, VTF, PT), unit/FT
  conversion, frame shift and georeferenced site lat/lon, `utm_to_latlon`;
  `run()` now runs `_run_model()` and/or `_run_data()`.
- 2026-11-29  Claude Sonnet 5.5 (Anthropic): calibration sites: `"latlon"`
  coords are now `[lat, lon]` (before: `[lon, lat]`), new `"lonlat"` =
  `[lon, lat]`; a position that does not fit the UTM zone is refused.
  **Breaking** for existing `"latlon"` entries. Not run on real data.
  AI-generated; review before production use.

## From the module docstring (`femtic_modem_trans.py`)

```text
Changelog
---------
2026-10-04  Claude Sonnet 5.5 (Anthropic): created.
2026-10-05  Claude Sonnet 5.5 (Anthropic): added COORD_MODE="georef":
            FEMTIC origin from site.dat bounding box / observe.dat
            calibration sites, ModEM origin from the data file lat/lon
            and X/Y; built-in UTM conversion (latlon_to_utm).
2026-10-07  Claude Sonnet 5.5 (Anthropic): renamed modem_femtic_interp.py
            -> femtic_modem_trans.py (and the readme accordingly); the
            module name no longer implies model interpolation only, since
            data transformation is to be added. No functional change.
2026-10-07  Claude Sonnet 5.5 (Anthropic): optional observed-data
            transformation (TRANSFORM_DATA): read_modem_data,
            write_modem_data, read/write_femtic_observe, _run_data,
            utm_to_latlon; run() split into _run_model() / _run_data().
2026-11-29  Claude Sonnet 5.5 (Anthropic): calibration sites: "latlon"
            coords are now [lat, lon] (before: [lon, lat]), new "lonlat"
            = [lon, lat]; check against exchanged lat / lon
            (_calib_latlon). BREAKING for "latlon" entries. Not run on
            real data. AI-generated; review before production use.
```
