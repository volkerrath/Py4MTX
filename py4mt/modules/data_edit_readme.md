# data_edit.py

Delete sites, frequencies and data types from an existing FEMTIC `observe.dat` or ModEM data file; add or remove the dummy VTF stations of a FEMTIC `observe.dat`.

## Provenance

| Field | Value |
|-------|-------|
| Module | `data_edit.py` |
| Author | Claude Sonnet 5.5 (Anthropic), for Volker Rath (DIAS) |
| Generated | 2026-12-02 |
| Part of | **py4mt** -- Python for Magnetotellurics |
| Notice | AI-generated; review and test before production use |

## Purpose

The module reads a finished data file, removes what is given in lists and writes the reduced
file under a new name.  The input file is never changed, and a call with an output name equal
to the input stops with an error.  It is the engine of the `EDIT_DATA` stage of
`mt_data_processor.py`, but can be used on its own:

```python
import data_edit

rep = data_edit.filter_data_file(
    "observe.dat",                      # or a ModEM .dat file; the format is detected
    "observe_sub.dat",                  # None: observe_reduced.dat next to the input
    drop_sites=[12, 17, "AB*"],         # station IDs / names (FEMTIC), site codes (ModEM)
    drop_freq=[0.0125, 0.01],           # Hz
    drop_freq_bands=[(100.0, 1000.0)],  # Hz, limits included
    drop_types=["ZXX", "ZYY"],          # see "Data types"
)
```

The report (also printed with `verbose=True`, the default) lists what was removed, and names every
entry of the lists that matched nothing (`NOT FOUND`), so a typo does not go unnoticed.

## Functions

| Function | Purpose |
|----------|---------|
| `filter_data_file(path_in, path_out=None, *, fmt="auto", dummy_vtf=None, **kw)` | both formats; `fmt` = `"auto"`, `"femtic"`, `"modem"` (an explicit format that does not fit the content is an error); `dummy_vtf` = `None`, `"add"`, `"remove"` (FEMTIC) |
| `filter_femtic_observe(path_in, path_out, **kw)` | FEMTIC `observe.dat` |
| `filter_modem_data(path_in, path_out, **kw)` | ModEM data file |
| `edit_femtic_dummy_vtf(path_in, path_out, *, op, **kw)` | add / remove the dummy VTF stations of a FEMTIC file |
| `format_report(report)` | plain-ASCII summary of a report |
| `detect_format(path)`, `default_output_path(path_in)` | helpers |

## Keywords

| Keyword | Default | Meaning |
|---------|---------|---------|
| `drop_sites` | `()` | sites to delete; names may contain `* ? [..]`, case does not matter |
| `drop_freq` | `()` | frequencies [Hz] (periods [s] with `freq_unit="s"`) |
| `drop_freq_bands` | `()` | bands `(low, high)`, same unit, limits included |
| `freq_unit` | `"Hz"` | `"Hz"` or `"s"`, for `drop_freq` and `drop_freq_bands` |
| `freq_rtol` | `1e-3` | a frequency matches if the relative difference is `<= freq_rtol` (band limits get the same slack) |
| `drop_types` | `()` | data types, see below |
| `verbose` | `True` | print the report |
| *FEMTIC only:* `id_map` | `"auto"` | id <-> name table, see below |
| `drop_dummy_partners` | `True` | a removed station takes its dummy VTF station with it |
| `drop_empty_sites` | `True` | a station without frequencies left is removed |
| `invalid_se` | `-1.0` | error written for removed impedance components (must be `< 0`) |
| `read_kwargs` | `None` | keywords for `femtic.read_observe_dat` (`site_header_layout`, `owner_column`, `elec_column`) |

At least one of `drop_sites`, `drop_freq`, `drop_freq_bands`, `drop_types` must be non-empty, or `dummy_vtf` must be given (FEMTIC).

## FEMTIC `observe.dat`

- **Sites.**  The first column of a station line is the station ID, an integer, so
  `drop_sites=[12, 17]` selects by ID.  Names need the id <-> name table that
  `femtic.edi_list_to_observe_dat` writes (`observe_ids.csv`, columns `id,name,...`):
  `id_map="auto"` uses `<name>_ids.csv` next to the input if it exists; or give a path or a
  dict `{id: name}`.  An integer entry is always an ID.  A station of the legacy layout
  `name x y z` is selected by its name.
- **Dummy VTF stations.**  The dummy station of an MT station (the station with its H-ID and no
  data) is removed with it, unless another station still refers to it.  A station that has lost
  all its frequencies is removed (`drop_empty_sites`), with its dummy.
- **Frequencies.**  The rows are removed at every station; the count line of the station is
  rewritten.  Dummy stations (no data) are not touched.
- **Data types.**  `"MT"`, `"VTF"`, `"PT"` remove the block (the stations of the block count as
  removed).  A FEMTIC data row holds all components of a frequency, so a component cannot be
  cut out: for `"ZXX"`, `"ZXY"`, `"ZYX"`, `"ZYY"` (MT block) the errors of the component, real
  and imaginary part, are set to `invalid_se`; FEMTIC does not use data with a negative error
  (manual).  Components of the VTF / PT blocks are not supported (the column order is not
  fixed in the module); an entry like that is reported as `NOT FOUND`.
- **IDs are not renumbered**, so the id table and earlier results stay valid.  Removing a block
  or a dummy station that other stations use as their H-ID leaves those H-IDs dangling; the
  report warns (new cases only) -- check `OWNER_ELEMENT` in `control.dat`.
- Kept data rows are rewritten by `femtic.write_observe_dat` (scientific notation, 8 decimals;
  values unchanged); station lines, preamble and the `END` line are copied.
  Block header counts are updated.

## Dummy VTF stations (FEMTIC)

`dummy_vtf="add"` / `"remove"` (or `edit_femtic_dummy_vtf(..., op=...)`).  With the manual's recipe
(slides 55-58) the electric and the magnetic field of an MT station are interpolated in different
elements: every MT station gets a dummy VTF station (no data) at its place, its H-ID points to it,
and the two have different owner types.  Needs `OWNER_ELEMENT -1` in `control.dat`.  Done **after** the
deletions of the same call; the default output name is `<name>_dummyVTF<ext>` (add) or
`<name>_nodummy<ext>` (remove) if no deletion list is given, else `<name>_reduced<ext>`.

**add** is the engine of `scripts/femtic/femtic_add_dummy_vtf.py` (which stays as it is), ported into this
module; for the same input and settings it writes the same file (compared in 512 cases of the test).
Per MT / `APP_RES_AND_PHS` station:

- a VTF / HTF station already at the place of the MT station (`dummy_match_tol_km` in X and Y, H-ID =
  own ID) is used instead of a dummy (`dummy_reuse`); with `dummy_renumber` it gets the ID MT ID +
  `dummy_id_offset` and the H-IDs of other stations that pointed to its old ID are updated;
- otherwise a dummy VTF station with the ID MT ID + `dummy_id_offset`, the same X, Y, `0` frequencies and its
  own ID as H-ID is appended to the VTF block (a block is created if there is none);
- the owner types follow `site_type`: `"land"` MT 0 / H 1, `"seafloor"` MT 1 / H 0.  Existing VTF / HTF stations
  get the H type (`dummy_improve_all`: all of them, else only the used ones) if the input has no owner column;
  PT stations get `default_owner` then;
- an ID that is already in use is an error (change `dummy_id_offset`); an MT station whose H-ID differs from
  its own ID is left as it is (warning).

**remove** deletes the VTF / HTF stations that have no data and sets the H-ID of the stations that used them
back to their own ID.  Stations with data are not touched, so an MT station that uses a real VTF station keeps
pointing to it.  `owner_column="keep"` (default) leaves the file in the `OWNER_ELEMENT -1` layout;
`"drop"` removes the owner column, which needs one owner type for all stations (an error otherwise); the
report gives the value for `OWNER_ELEMENT` in `control.dat`.  An emptied VTF / HTF block is removed.

Both work on the text of the file: numbers are copied as they are (no reformatting, Fortran `D` exponents
survive), lines before the first block and after `END` are kept, and files with `APP_RES_AND_PHS` and `HTF`
blocks work (which `femtic.read_observe_dat` does not read: **combined with a deletion list such a file is
refused by that reader**).  The columns of the input (owner column, E-type column) are detected from the
first station line of each block (`has_owner`, `has_elec` override; a 5-token MT line is read as owner,
unless the VTF block has no owner column).  With `verify=True` the output is read again and compared
with the input.  A step that changes nothing (everything already done / no dummy station) is an error, except
after deletions, where it is a warning.  The report ends with the `control.dat` setting.

| Keyword | Default | Meaning |
|---------|---------|---------|
| `site_type` | `"land"` | add: owner types, see above |
| `dummy_id_offset` | `1000` | add: dummy ID = MT ID + offset |
| `dummy_reuse` | `True` | add: use a VTF / HTF station that is already at the MT station |
| `dummy_match_tol_km` | `1e-3` | add: "same place" tolerance [km] |
| `dummy_renumber` | `True` | add: a used station gets the ID MT ID + offset |
| `dummy_improve_all` | `True` | add: all VTF / HTF stations get the H-field owner type |
| `default_owner` | `0` | owner type of stations that are not set, if the input has no owner column |
| `owner_column` | `"keep"` | remove: `"keep"` or `"drop"` |
| `has_owner`, `has_elec` | `None` | layout of the input; None = detect |
| `verify` | `True` | compare the output with the input |

## ModEM data file

- The file is processed as text: lines that stay are copied unchanged (blank lines are not kept).
  A data line is read as `period site lat lon X Y Z component ...`; complex (11 columns) and
  real-valued (10 columns) lines are handled alike.
- **Sites** are the site codes of the data lines.  **Frequencies**: the period in column 1 is
  converted to a frequency.
- **Data types.**  A DataType label of a block (`Full_Impedance`, `Off_Diagonal_Impedance`,
  `Full_Vertical_Components`, `Off_Diagonal_Rho_Phase`, `Phase_Tensor`, `Full_Interstation_TF`;
  case and `_` do not matter) removes the block with its header lines.  A component code
  (`ZXX`, `ZXY`, `ZYX`, `ZYY`, `TX`, `TY`, `RHOXY`, `PHSXY`, ... , case does not matter) removes
  those lines.  A block that has no line left loses its header.
- The `nPeriods nSites` line (last `>` header line) of every block is recomputed from the lines
  that stay.
- `Full_Interstation_TF`: the line layout is not known to this module.  Only frequencies and the
  block type are applied to such a block, its count line is not updated, and a warning says so.
- One reason is counted per removed line (site, then frequency, then component; whole blocks
  first).

## Tests

- `test_data_edit.py` (97 checks, synthetic files: a FEMTIC file with MT, dummy VTF and PT blocks and an id
  table; a ModEM file with impedance, vertical-field and rho/phase blocks, and one with a block of unknown
  layout): sites by ID, name and wildcard; frequency by value, tolerance, period unit and band; emptied
  stations and blocks; dummy partners (also when another station refers to the dummy); components; dangling
  H-IDs; counts lines; unchanged input; plain-ASCII reports.
- `test_data_edit_dummy.py` (1587 checks): the output of "add" equals that of
  `femtic_add_dummy_vtf.py` (loaded as a module) in 512 combinations of layout (owner / E-type column),
  blocks present (VTF, HTF, APP_RES_AND_PHS), `site_type`, `dummy_reuse`, `dummy_renumber`,
  `dummy_improve_all`; column detection; preamble / tail / `D` exponents; layout read back with
  `femtic.read_observe_dat`; add then remove with the owner column dropped gives the original file; real VTF
  stations are kept by "remove"; combination with deletions (both orders of effect, no-op warning);
  default output names; error cases.

Not run on real data.

## Dependencies

`numpy`; for FEMTIC deletions `femtic` (imported when needed: `read_observe_dat`,
`write_observe_dat`); the dummy VTF operations need nothing but the standard library and `numpy`.  Nothing else of `modem.py` is used: its `write_data` writes the header
counts as they were read and always three trailing numbers per line, which does not fit a
reduced file.
