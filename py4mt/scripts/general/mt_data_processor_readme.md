# mt_data_processor.py

Batch MT station processing script.

## Provenance

| Field | Value |
|-------|-------|
| Script | `mt_data_processor.py` |
| Author | Volker Rath (DIAS), with ChatGPT (GPT-5 Thinking), 2026-02-13 |
| Part of | **py4mt** — Python for Magnetotellurics |
| README generated | 3 March 2026 by Claude (Anthropic), from cleaned source |

Change history: [mt_data_processor_changelog.md](mt_data_processor_changelog.md)

## Purpose

Reads all `.edi` files from an input directory, runs the processing stages
listed in `WORKFLOW` (interpolate, smooth, decimate, rotate, derived quantities,
set errors, apparent resistivity/phase, D+ test), then exports each station in
one or more formats. A collection NPZ containing all stations is saved at the end.
**Only the stages in `WORKFLOW` are run**; with `WORKFLOW = None` (or `[]`) nothing
is done to the data, they are only read and written.

## Workflow

1. **Read** all `.edi` files from `DATA_DIR_IN` via `data_proc.load_edi()`
   (with `MANUFACTURER = "auto"` the FT convention is detected per station and a
   summary table is printed), apply the FT correction.
2. **Frequency grid** (stage `"interpolate"`): one preset grid for the survey,
   `data_proc.common_freq_grid()`; the report names the stations that get only
   part of it.
3. **Stages** (`WORKFLOW`, **per stage over all stations**, see "Processing sequence"
   below), in the order of the list and only those in the list: e.g. interpolate onto the
   part of the grid that the station's band covers (first, so that everything below
   lives on these frequencies), phase tensor and invariants (`"derived"`), errors
   (`"set_errors"`), rotation, rho/phi (`"rhophas"`), D+/rho+ test (`"dplus"`).  A
   station without any grid frequency is skipped with a warning.  With
   `WORKFLOW = None` or `[]` this step does nothing.
4. **Coverage report** (stage `"interpolate"`): stations per frequency, and
   `<COLL_NAME>_freq_coverage.csv` (0 = no data, 1 = data, 2 = extrapolated).
5. **Export** each station in one or more formats (EDI, NPZ, HDF, MAT), and, with
   the token `observe`, one FEMTIC `observe.dat` for all stations.
6. **Save** a collection NPZ containing all stations.
7. **Edit a data file** (`EDIT_DATA = True`): delete sites, frequencies or data types from a
   FEMTIC `observe.dat` or a ModEM data file, add or remove the dummy VTF stations of a
   FEMTIC file (see below).  With `EDIT_ONLY = True` this is
   the only thing the script does; no EDI files are read.

## Configuration constants

| Constant | Default | Description |
|----------|---------|-------------|
| `WORK_DIR` | *(set per project)* | Root working directory |
| `EDI_DIR` | `WORK_DIR + "/orig/"` | Input EDI directory |
| `DATA_DIR` | `WORK_DIR + "/proc/"` | Output directory (created if missing) |
| `OUT_FILES` | `"edi, npz, hdf, mat"` | Comma-separated output formats: `edi`, `npz`, `hdf`, `mat`, `ncd`, and `observe` (one FEMTIC `observe.dat` for all stations, see below) |
| `NAME_STR` | `"_proc"` | Suffix appended to output filenames |
| `COLL_NAME` | `"ANN_DJ_aniso"` | Name for the collection NPZ |
| `FREQ_ORDER` | `"inc"` | Frequency order passed to `load_edi()`: `"inc"`, `"dec"`, or `"keep"`; the common grid follows it |
| `MANUFACTURER` | `"metronix"` | `"metronix"`, `"phoenix"`, `"delta"`, or `"auto"` (detect e-iwt / e+iwt from the data; see below) |

### Settings and switches

What is done to the data is decided by `WORKFLOW` alone (see "Processing sequence"); since
2026-12-21 there are no on/off switches for the stages (`INTERPOLATE`, `SET_ERRORS`, `ROTATE`,
`RHOPHAS`, `DPLUS` are gone; a leftover line with one of them in a copy of the script does
nothing).  The constants that remain are settings of a stage, or concern the output:

| Constant | Default | Description |
|----------|---------|-------------|
| `PHAS_TENS` | `True` | Stage `"derived"`: compute phase tensor via `compute_pt()` |
| `INVARS` | `True` | Stage `"derived"`: compute Zdet, Zssq, and Zavg invariants |
| `ANGLE` | `0.0` | Stage `"rotate"`: default of its angle [degrees]; `DEC_DEG` = `True` |
| `ADD_NOISE`, `err_pars` | see below | Stage `"set_errors"` |
| `interp_pars` | see below | Stage `"interpolate"` |
| `smooth_pars`, `decim_pars` | see below | Stages `"smooth"`, `"decimate"` |
| `ESTIMATE_ERRORS` | `False` | Estimate errors from data (work in progress; `True` stops the script, there is no stage for it) |
| `PLOT` | `False` | Generate per-station diagnostic plots |
| `STAT_FILE` | `True` | Use EDI filename (not station header) for output names |

### Error configuration (stage `"set_errors"`)

```python
ADD_NOISE = False   # perturb data by N(0, σ); only valid with mode="fix"
err_pars = {
    "Z_rel":        [0.1, 0.1, 0.1, 0.1],  # relative Z errors [xx, xy, yx, yy]
    "Z_rel_mode":   "ij",                    # "ij" or "ij*ii"
    "T_abs":        [0.03, 0.03],            # absolute tipper errors [Tx, Ty]
    "PT_abs":       [0.1, 0.1, 0.1, 0.1],   # absolute PT errors [xx, xy, yx, yy]
    "mode":         "fix",                   # or "floor"
    "add_noise":    ADD_NOISE,
    "random_state": rng,                     # module-level Generator; seed for reproducibility
}
```

Passed as `set_errors(data_dict, **err_pars)`, with `mode="fix"` or `mode="floor"` taken from
`err_pars` (or from the parameters of the stage: `("set_errors", {"mode": "floor"})`); the stage
may appear twice in the list, e.g. a `"fix"` and then a `"floor"` pass.

When `ADD_NOISE = True`, each data array is perturbed by independent Gaussian
noise drawn from N(0, σ), where σ is the fixed error level computed for that
component.  For the complex arrays Z and T the noise is split equally between
real and imaginary parts (each N(0, σ/√2)); for the real-valued phase tensor P
a single draw from N(0, σ) is used.  The unperturbed originals are preserved in
the dict as `Z_orig`, `T_orig`, and `P_orig` (only for components that were
actually perturbed).  Noise perturbation is only permitted with `mode="fix"` and
raises a `ValueError` if combined with `mode="floor"`.

### FT convention (`MANUFACTURER`)

`"metronix"` / `"delta"` are e-iwt, `"phoenix"` is e+iwt (Im Z, Im T negated on
loading).  Use `MANUFACTURER = "auto"` for EDIs of an unknown writer (many
processing codes do not put their name into the file):

```python
MANUFACTURER = "auto"
FT_AUTO_FALLBACK = "metronix"          # used if the detection is inconclusive
FT_DETECT_PARS = {"margin_deg": 5.0, "min_votes": 6, "decisive": 0.75}
```

The convention is decided from the data (sign of the phase quadrant of Zdet,
Zxy, Zyx; see `data_proc.detect_ft_convention`), an explicit `exp(+-iwt)` tag in
the EDI is used when the data are inconclusive, and the data win when the two
disagree.  A table (station, detected convention, share of the votes, number of
votes, source) is printed; check the lines marked as fallback.  After loading,
all data are e-iwt: keep `ftc_pars["from_convention"] = "e-iwt"`, otherwise
the data are flipped twice.  The stages run on these e-iwt data; the convention of what is **written** is a separate
setting, `OUTPUT_CONVENTION` (next section).

### Output convention (`OUTPUT_CONVENTION`)

The phase of `Z = |Z| exp(i phi)` depends on the convention: for an ordinary Earth `xy` is in the first quadrant and `yx` in the
third (1-D: +45 / -135 deg) in e+iwt, and `xy` in the fourth, `yx` in the second (-45 / +135 deg) in e-iwt.  Because the stages run
in e-iwt, everything written came out in e-iwt, so an EDI that was Q1 / Q3 at the input was Q4 / Q2 at the output.  This has
nothing to do with the rotation: `rotate_data` keeps the convention and the quadrants (0, 11, 30, 45, 90 degrees were tested on
`ANNE.edi`; the phases are the same at 0 degrees).  `OUTPUT_CONVENTION` sets the convention of the output files and plots:

| Value | Output |
|-------|--------|
| `"e+iwt"` (default) | `Z`, `T` and the invariants conjugated, phase tensor `P` and phase `phi` with the sign changed: xy in the first, yx in the third quadrant, as in a standard EDI.  `>INFO` of the EDI says `exp(+iwt)` |
| `"e-iwt"` | as in the loop (xy in Q4, yx in Q2); `>INFO` says `exp(-iwt)` |
| `None` | whatever the loop has (`ftc_pars["to_convention"]`); no conversion.  The output of before 2026-12-21 |

- It applies to the EDI, NPZ, HDF, MAT and NCD files, the collection NPZ and the plots, not to `observe.dat`: that is written from
  the data of the loop, which must be e-iwt (the warning for e+iwt data stays).
- What is converted (`data_proc.convert_ft_convention`): `Z`, `T`, `Zdet`, `Zavg` (and the `*_orig` copies) are conjugated; the
  phase tensor `P` (`P_orig`) and `phi` change sign (the phase tensor is `inv(Re Z) Im Z`, so it is minus itself in the other
  convention: it is positive for ordinary data in e+iwt, negative in e-iwt).  `rho`, `Zssq` and all error arrays are the same in both.
- With the default, `WORKFLOW = None` gives back the `Z` of an e+iwt (Phoenix-style) input file, as read.  For an input that
  is e-iwt (Metronix) the default conjugates it; set `OUTPUT_CONVENTION = None` to write it as it is.
- Readers of the collection NPZ that take phases from `Zdet` or `Zavg` (`mt_get_averages.py`, `YLIM_PHASE = (0, 90)`) now find them
  in the first quadrant.  This needs the `data_proc.py` of 2026-12-21 or later (`convert_ft_convention`).

### Interpolation (stage `"interpolate"`)

All inversions are parallelised per frequency, so the stations are put on **one
preset grid**, and each station is written on the part of it that its own band
covers:

```python
interp_pars = {
    "freq_per_dec":   6,          # points per decade; None if n_freq is used
    "n_freq":         None,       # exactly this many frequencies; None if freq_per_dec is used
    "freq_range":     "survey",   # "survey", "common", or (fmin, fmax) in Hz
    "anchor":         1.0,        # Hz, f = anchor * 10**(k/freq_per_dec), k integer (not used with n_freq)
    "interp_method":  "gcvspline",   # currently ignored by interpolate_data
    "extrap_decades": 0.0,        # 1/x: extrapolate up to 1/x decade outside a station's band
}
```

- Two ways to define the grid; set **one** of `freq_per_dec` / `n_freq` and the
  other to `None` (both set, or neither, stops the script with a message):
  - `freq_per_dec` points per decade on absolute decades (the decades 0.1, 1, 10,
    ... are always grid points); the number of frequencies depends on the band.
  - `n_freq = N` **exactly N frequencies**, equally spaced in log f, with **both
    limits of the band as grid points** (`data_proc.make_freq_grid_n`); `anchor`
    is not used.  E.g. `n_freq = 25` with `freq_range = (0.01, 100.)` gives 25
    frequencies from 0.01 to 100 Hz (0.21 decade apart).  With `"survey"` or
    `"common"` the limits are the extreme frequencies found in the data
    (e.g. 0.00173 Hz), not rounded values; give `(fmin, fmax)` if you want round
    limits.  N counts the grid, not what a station gets: a station whose band is
    shorter than the limits gets only the grid points inside its band (every
    station gets exactly N if its band covers the limits, e.g. always with
    `"common"`).
- `freq_range = "survey"` (default) spans the band of the whole survey, so no
  station limits the grid; `"common"` is only the band that all stations cover; a
  tuple presets the band explicitly.
- A station gets exactly those grid frequencies that lie in its own band.  Nothing
  is made up outside the band, except for grid frequencies within
  `extrap_decades` of it (`1.0/6.0` = one grid step at 6 per decade; `0.0` = none).
  Those are **extrapolated** (straight line in log f from the value and slope at
  the band edge, errors keep their edge value) and flagged in
  `data_dict["extrapolated"]`; the script reports their number and the observe
  export notes them.
- `"newfreqs"` (explicit array [Hz]) may be given instead; it is used as it is.
- Stations with the same band have identical frequencies; every frequency of
  every station is a member of the grid.  The script prints the stations that get
  only part of the grid, the number of stations per frequency, and writes
  `<COLL_NAME>_freq_coverage.csv`.
- The interpolation runs **first**: phase tensor, invariants, errors and rho/phi
  are computed on the new frequencies.  Error arrays are interpolated linearly in
  log f (the spline gave negative variances).

### Processing sequence (`WORKFLOW`), smoothing and decimation

**Only the stages in `WORKFLOW` are run** (since 2026-12-21).  `WORKFLOW = None` (or `[]`) means that nothing is done: the data
are read and written (`OUT_FILES`, `PLOT`, the `observe` export, the collection NPZ) as they are; the script says so
(`Processing sequence: none`).  With a **list** the stages run in
that order, each one over all stations before the next one starts (so a survey-wide grid is known to a later
`decimate`).  The old fixed-order mode (switches `INTERPOLATE`, `SET_ERRORS`, `ROTATE`) and the stages that were always run at
the end (rho/phi, D+ test) are gone; to get what the former `WORKFLOW = None` did, use
`["interpolate", "derived", "set_errors", "rhophas"]` (with `"dplus"` added for the former `DPLUS = True`).  An entry is `"name"` or
`("name", {parameters})`; the parameters replace the defaults of the stage **key by key** (a key that is not given keeps its
default; the keys are the lower-case keywords of the function behind the stage), and a stage may appear several times.
In the script the `WORKFLOW` block is the first item of the configuration section (since 2026-12-21); the defaults it refers to
(`interp_pars`, `smooth_pars`, `decim_pars`, `err_pars`, `ANGLE`) are defined further down.

| stage | defaults from | does |
|---|---|---|
| `"interpolate"` | `interp_pars` | survey grid, `interp_method` `gcvspline` / `pchip` / `gcv_full`; `freq_per_dec`, `n_freq` or `newfreqs` in the parameters replaces all grid keys of the defaults |
| `"smooth"` | `smooth_pars` | `smooth_data`: `method` `"gcv"` or `"savgol"`, `gcv_alpha`, `z_normalise`, `window_decades`, `polyorder` |
| `"decimate"` | `decim_pars` | `decimate_data`: `step` (every n-th frequency of the grid) or `freqs` |
| `"rotate"` | `ANGLE` | `rotate_data`: key `angle` [degrees] (default `ANGLE`), e.g. `("rotate", {"angle": 30.0})` |
| `"derived"` | `PHAS_TENS`, `INVARS` | phase tensor, invariants (`Zdet`, `Zssq`, `Zavg`); without this stage there are no `P`, `Zdet`, `Zssq`, `Zavg` in the output, and the collection NPZ cannot be used by `mt_get_averages.py` (it skips such stations) |
| `"set_errors"` | `err_pars` | `set_errors` |
| `"rhophas"` | - | apparent resistivity and phase with errors (`rho`, `phi`, `rho_err`, `phi_err`, `compute_rhophas`) of the `Z` it sees |
| `"dplus"` | - | D+/rho+ test (`compute_rhoplus`) of Zxy, Zyx, and of Zdet if `"derived"` ran before; prints the violation counts, stores the result in `data_dict["dplus"]`, adds the D+ panel to the plots |

Neither `"rhophas"` nor `"dplus"` is run unless it is in the list; the list in the script as delivered is
`[("smooth", {"method": "gcv"}), "interpolate", "derived"]`.  Put `"rhophas"` and `"dplus"` after all stages that change `Z` (after `"set_errors"` if the new errors are to be in them).  The EDI
files written by `save_edi` carry RHO/PHASE value blocks computed from `Z` in any case, whether `"rhophas"` is in the list or not
(they are not an error-carrying product of the stage); the `RHO*.VAR` / `PHASE*.VAR` blocks are written only after the stage, and the
phase-tensor blocks only after `"derived"`.  The stage decides whether `rho`/`phi` and their errors are stored in the NPZ/HDF/MAT
files and the collection.  The plots compute rho/phase from `Z` themselves, so they do not need the stage.

**Suggested sequence** (smoothing noisy data, then a coarse grid):

```python
smooth_pars = {"method": "gcv", "gcv_alpha": 1.0, "z_normalise": True}
WORKFLOW = [("smooth", {"method": "gcv"}),        # on the measured frequencies
            "interpolate",                         # interp_pars, e.g. pchip, n_freq 24
            "derived",
            "set_errors"]
```

The spline smoother accepts irregular frequencies, so no interpolation is needed before it, and a
smoothed curve is then resampled with `pchip` (which has no smoothing of its own).  Savitzky-Golay needs equally
spaced log f, hence the dense grid first:

```python
WORKFLOW = [("interpolate", {"freq_per_dec": 20, "n_freq": None, "extrap_decades": 0.0}),
            ("smooth", {"method": "savgol", "window_decades": 0.7}),
            ("decimate", {"step": 5}),             # 20 per decade -> 4 per decade
            "derived", "set_errors"]
```

Rules, checked before any station is processed (an error stops with a message):

- `derived`, `rhophas` and `dplus` must come after `interpolate`, `smooth` and `decimate`, and `rhophas` and `dplus` also after `rotate`
  (they belong to the data of that moment; an error stops the script).  `derived` is **not** added automatically any more.  Put it
  before `set_errors` if `PT_abs` is to be applied, and `rhophas` / `dplus` after `set_errors` (a warning otherwise); a `dplus`
  without an earlier `derived` has no Zdet test (a note says so).
- `decimate` without `freqs` needs an earlier `interpolate`.
- Unknown stage names, `smooth` / `interp_method` names and a `WORKFLOW` that is neither `None` nor a list stop the script.  An
  empty list is allowed (nothing is done).  An input directory without EDI files stops the script (message of `get_edi_list`).
- A station that cannot be smoothed (fewer than 5 frequencies, or no equal spacing for `savgol`) is kept unsmoothed with a
  warning; if no station can be smoothed, the script stops.
- The errors are not changed by `smooth` or `decimate`; `extrapolated` flags set by an earlier `interpolate` are kept by a later one.
- The smoothing report lists, per station, the largest change of Z in units of the standard deviation and of T in absolute value.

### Rotation (stage `"rotate"` of `WORKFLOW`)

```python
ANGLE = 0.0
DEC_DEG = True
```

The stage `"rotate"` runs where it stands in the list, and `ANGLE` is only the default of its angle (there is no `ROTATE`
switch any more).  `("rotate", {"angle": 30.0})` replaces it for that stage; the key is lower case as in `rotate_data`
(`"ANGLE"` as a key stops the script with a `TypeError`).  A `WORKFLOW` without a `"rotate"` entry does not rotate, whatever
`ANGLE` is.

`rotate_data` rotates `Z`, `T`, `P` and propagates their error arrays (first order, components taken as uncorrelated; see
`data_proc_readme.md`, "Rotation"); the invariants `Zdet`, `Zssq`, `Zavg` are rotation invariants and are not touched.  Where
`"rotate"` stands relative to `"set_errors"` matters for the errors: before it, the errors are set on the rotated `Z` (relative to
the rotated components); after it, the errors set on the unrotated `Z` are propagated.  Use **one** `"rotate"`
stage with the total angle: two rotations give the same data, but not the same errors.  This needs the `data_proc.py` of
2026-12-21 or later; older versions rotated the error arrays like tensors, which gave wrong and even negative errors.

## Output formats

For each station, the script can write: EDI (classical table-style),
NPZ (NumPy compressed archive), HDF (HDF5), MAT (MATLAB `.mat`), and
NCD (NetCDF, if added to `OUT_FILES`).

All save functions are called with the `**data_dict` splatting convention
(`save_xxx(**data_dict, path="...")`), where `path` is keyword-only.

After all stations are processed, a single collection NPZ is written via
`save_list_of_dicts_npz()`.

All of these, and the plots, are written in the convention `OUTPUT_CONVENTION` (see "Output convention").

### FEMTIC `observe.dat` (token `observe` in `OUT_FILES`)

One `observe.dat` for all stations (`femtic.edi_list_to_observe_dat`), plus
`observe_ids.csv` (station, ID, H-ID):

```python
OUT_FILES = "edi, npz, observe"
OBSERVE_FILE = DATA_DIR_OUT + "observe.dat"
SITE_DAT = DATA_DIR_IN + "site.dat"     # name,lat,lon,elev,sitenum,easting,northing
OBS_ORIGIN_METHOD = "box"               # "box", "average", or None + OBS_ORIGIN_E/N
OBS_UTM_ZONE_OVERRIDE = None
OBS_DUMMY_VTF = True                    # add dummy VTF stations (OWNER_ELEMENT -1)
OBS_SITE_TYPE = "land"                  # "land" or "seafloor"
OBS_DUMMY_ID_OFFSET = 1000              # raised to a power of ten > number of stations
OBS_INVALID = "drop"                    # "drop" or "mark": how invalid data are written
OBS_INVALID_SE = -1.0                   # error written for a marked component (must be < 0)
```

- Positions are model-local E/N [m] (x = easting, y = northing, as in
  `fem.utm_to_model`) from `site.dat`, matched to the EDI file names
  (case-insensitive).  The origin must be the origin of the mesh the file is used
  with.
- With `OBS_DUMMY_VTF` every MT station gets `H-ID = ID + offset` and a dummy VTF
  station (0 frequencies) at the same place; set `OWNER_ELEMENT -1` in
  `control.dat`.  Land: MT owner 0, VTF owner 1.
- Each station is written with its frequencies of the grid (ascending; `observe.dat`
  keeps a frequency list per station), converted to SI (Ohm).  Warnings are printed for missing positions, e+iwt storage, and zero or
  non-finite errors.
- The name is `observe.dat`, as FEMTIC reads it.
- **Invalid data.**  FEMTIC has no marker value: a datum (each of the 8 real numbers
  Re/Im Zxx..Zyy per frequency) is used only if its error is `> 0`, and a negative
  error means "not used" (manual).  `OBS_INVALID = "drop"` leaves out every frequency
  with a non-finite value or error (as before); `"mark"` keeps the frequency and
  writes only the bad component with `OBS_INVALID_SE` (value 0.0 if it was not
  finite), so the valid components of that frequency are kept.  Components with an
  error `<= 0` (e.g. both diagonals zeroed because they were invalid at all
  frequencies) are marked in `"mark"` and written as 0 in `"drop"`; FEMTIC does not
  use them either way.  A frequency with nothing usable is always left out.  The script
  prints the counts per station.  Invalid values reach this stage only with
  `DROP_INVALID = False`, which must not be combined with the stage `"interpolate"`
  (the 1e32 markers would go into the spline; the script warns).
- **Zeros in the SE columns.**  The writer takes the square root of a variance only after clamping it at 0, so a
  **negative variance** (or standard deviation) in `Z_err` is written as `SE = 0` (`"mark"`: `OBS_INVALID_SE`).  FEMTIC does
  not use a component whose SE is not `> 0`, so those data are lost.  A negative variance is not a property of the data: it
  comes from a step before the output.  Known cause: `rotate_data` of `data_proc.py` before 2026-12-21 rotated the error arrays
  like a tensor (`R V R^T`), which gives negative variances for a rotation of a few degrees (test on `ANNE.edi`, rotation 11 deg:
  16 of 116 variances negative, all in Zyx and Zyy, written as 16 zero-SE pairs); with the current `data_proc.py` none are
  negative.  Besides the zeros, a negative variance gives NaN (`1.0E32`) in `rho_err`, `phi_err` and the phase-tensor errors.
  The script prints a **WARNING** with the number of negative values before the file is written (a `NOTE` for exact zeros, which
  come from components that were invalid at all frequencies).  Check `Z_err` in the NPZ (`(Z_err < 0).sum()`), and rotate with
  the current `data_proc.py`.

### Invalid data in the written EDIs

`save_edi` writes every NaN, +-inf or |value| >= 1e32 as `1.000000E+32`
(`EMPTY=1.0E32` in the header).  With `DROP_INVALID = True` (default) a frequency
with an invalid value in an otherwise valid component (or in T or the variances)
is dropped on loading, so no marker reaches the output; a component that is
invalid at all frequencies (e.g. both diagonals) is set to 0 on loading and is
written as `0.0` with variance `0.0`, not as 1e32.  With `DROP_INVALID = False`
the markers are kept, and the phase tensor of those rows is NaN (written as 1e32).

### Editing a data file: deleting sites / frequencies / data types, dummy VTF stations (`EDIT_DATA`)

Reads an existing FEMTIC `observe.dat` or ModEM data file, deletes what is listed (and, for FEMTIC, adds or removes
the dummy VTF stations) and writes the result under a new name; the input file is never changed.  `EDIT_DATA = False` (default):
nothing happens.  The work is done by `data_edit.py` (see `data_edit_readme.md`).

```python
EDIT_DATA = True
EDIT_ONLY = True                 # True: only this stage, no EDI files needed
                                 # False: runs after the EDI processing; EDIT_FILE_IN = None
                                 #        then means the observe.dat written there
EDIT_FILE_IN = "observe.dat"     # relative paths: to WORK_DIR
EDIT_FILE_OUT = None             # None: observe_reduced.dat next to the input
EDIT_FORMAT = "auto"             # "auto" (from the content), "femtic", "modem"
EDIT_DROP_SITES = [12, 17, "AB*"]
EDIT_DROP_FREQ = [0.0125, 0.01]  # Hz (EDIT_FREQ_UNIT = "s": periods)
EDIT_DROP_BANDS = [(100.0, 1000.0)]
EDIT_FREQ_UNIT = "Hz"
EDIT_FREQ_RTOL = 1.0e-3          # relative tolerance of the frequency match
EDIT_DROP_TYPES = ["ZXX", "ZYY"]
EDIT_ID_MAP = "auto"             # FEMTIC: observe_ids.csv next to the input, None, or a path
EDIT_DROP_PARTNERS = True        # FEMTIC: a removed station takes its dummy VTF station
EDIT_DROP_EMPTY = True           # FEMTIC: a station without frequencies left is removed
EDIT_INVALID_SE = -1.0           # FEMTIC: error of a removed impedance component (< 0)
EDIT_DUMMY_VTF = None            # FEMTIC: None, "add" or "remove" (after the deletions)
EDIT_SITE_TYPE = "land"          # add: "land" (MT owner 0, H owner 1) or "seafloor" (1, 0)
EDIT_DUMMY_ID_OFFSET = 1000      # add: dummy ID = MT ID + offset (must be free)
EDIT_DUMMY_REUSE = True          # add: a VTF / HTF station at the MT station is used, no dummy
EDIT_DUMMY_RENUMBER = True       # add: a used station gets the ID MT ID + offset
EDIT_DUMMY_IMPROVE_ALL = True    # add: all VTF / HTF stations get the H-field owner type
EDIT_DUMMY_MATCH_TOL_KM = 1.0e-3 # add: "same place" tolerance [km]
EDIT_OWNER_COLUMN = "keep"       # remove: "keep" (OWNER_ELEMENT -1) or "drop" the owner column
EDIT_HAS_OWNER = None            # layout of the input (owner / E-type column); None = detect
EDIT_HAS_ELEC = None
```

| What | FEMTIC `observe.dat` | ModEM data file |
|------|----------------------|-----------------|
| sites | station IDs (integers); names with `EDIT_ID_MAP`; `* ? [..]` allowed | site codes of the data lines; `* ? [..]` allowed |
| frequencies | rows of every station | lines with that period |
| data types | `"MT"`, `"VTF"`, `"PT"`: block removed; `"ZXX"`, `"ZXY"`, `"ZYX"`, `"ZYY"`: error of the component set to `EDIT_INVALID_SE` (rows have a fixed layout, FEMTIC does not use data with a negative error) | DataType of a block (`"Full_Vertical_Components"`, `"Phase_Tensor"`, ...): block removed; component code (`"ZXX"`, `"TY"`, ...): those lines removed |

- Case does not matter.  The report lists what was removed and every entry that matched
  nothing (`NOT FOUND`).
- FEMTIC: station IDs are not renumbered, so `observe_ids.csv` stays valid.  Removing an MT
  station removes its dummy VTF station too (unless another station uses it as H-ID); removing
  the VTF block leaves the H-IDs of the MT stations dangling, which the report warns about.
- ModEM: lines that stay are copied unchanged; the `nPeriods nSites` line of each block is updated.
- **Dummy VTF stations** (`EDIT_DUMMY_VTF`, FEMTIC only; manual slides 55-58, `OWNER_ELEMENT -1` in
  `control.dat`).  `"add"`: every MT station gets a dummy VTF station (no data) at its place, ID = MT ID +
  `EDIT_DUMMY_ID_OFFSET`, and its H-ID set to it; a VTF / HTF station that is already there is used instead
  (`EDIT_DUMMY_REUSE`).  The owner types follow `EDIT_SITE_TYPE`.  This is what
  `scripts/femtic/femtic_add_dummy_vtf.py` does (same output for the same input and settings).
  `"remove"`: the VTF / HTF stations without data are deleted, and the H-IDs that pointed to them are the
  station's own ID again; `EDIT_OWNER_COLUMN = "drop"` also removes the owner column (the report gives the
  value for `OWNER_ELEMENT`).  Station lines are read for the layout (owner / E-type column), numbers are
  copied as text, the output is read again and compared with the input.  With a deletion list given too,
  the deletions are done first.  The output name is `<name>_dummyVTF<ext>` / `<name>_nodummy<ext>` when
  only this is requested.  (`OBS_DUMMY_VTF` in the `observe` block makes them while the file is written from the EDIs.)
- The script stops with a message if nothing is to be done, the input is missing, the output
  would overwrite the input, or nothing would be left.

## Diagnostic plots (when `PLOT = True`)

A 3×2 subplot figure is generated per station (4×2 when the stage `"dplus"` is in `WORKFLOW`) showing:

| Row | Left | Right |
|-----|------|-------|
| 1 | ρ_a (xy, yx) | Phase (xy, yx) |
| 2 | ρ_a (xx, yy) | Phase (xx, yy) |
| 3 *(stage `"dplus"` only)* | D+/rho+ test (xy, yx) | *(hidden)* |
| 3 (or 4) | Tipper | Phase tensor |

`nrows` is computed as `3 + (1 if RUN_DPLUS else 0)` (`RUN_DPLUS` is true if `"dplus"` is in the list) so the figure height scales
automatically.  Per-panel `ylim` overrides are passed as `**{**PLTARGS, "ylim": (...)}` —
the shared `PLTARGS` dict is never mutated between calls.

Phase wrap-around: where a phase curve leaves the +-180 deg window
and re-enters on the other side, the solid line and the error band are
interrupted and the jump is drawn as a dotted connection instead of a long
vertical streak.  Configuration (inside the `if PLOT:` block, passed to the
two `add_phase` calls only, not through `PLTARGS`):

| Constant | Default | Description |
|----------|---------|-------------|
| `PHASE_WRAP_MODE` | `"direct"` | `"direct"` = one line from point to point; `"short"` = two short stubs through the window edge; `"off"` = solid line through the jump (old) |
| `PHASE_WRAP_STYLE` | `{"linestyle": ":"}` | dict of Line2D keywords of the connection, e.g. `{"linestyle": (0, (1, 3)), "alpha": 0.5, "color": "0.4"}`; `False` = no connection |

See `data_viz_readme.md` for the details.

Markers on the data points (inside the `if PLOT:` block; since 2026-12-21):

| Constant | Default | Description |
|----------|---------|-------------|
| `PLOT_MARKERS` | `{"rho": "o", "phase": "o", "tipper": None, "pt": None}` | a Matplotlib marker symbol (`"o"`, `"."`, `"s"`, `"^"`, `"x"`, ...) for all panels, or a dict per panel type (`"rho"`, `"phase"`, `"tipper"`, `"pt"`).  `None` or a missing key: no markers on that panel (lines only); for `"tipper"` and `"pt"` it keeps their own symbols, one per component.  One symbol for all panels replaces those too.  The D+ panel follows `"rho"` |
| `PLOT_MARKER_KW` | `{"markersize": 3}` | further Line2D keywords of the markers, for all panels, e.g. `{"markersize": 5, "markeredgewidth": 0.5, "markerfacecolor": "none"}` |

An unknown panel name or a symbol Matplotlib does not know stops the script before anything is read.  The phases in the plots are
in `OUTPUT_CONVENTION`.

Figure title: `FIGURE_TITLE` (default `"auto"` = `<station><NAME_STR with " | " for "_">` as before; `None`, `False`, `""` = none; text with `{station}`, `{name_str}`, `{key}` (= the station); dict `{"<station>": spec, "default": spec}`). It is read inside the `if PLOT:` block and resolved by `util.resolve_title` (needs the `util.py` of the same date).

Empty axes are removed. Plots are saved in all formats listed in `PLOT_FORMAT`
(default: PDF at 600 DPI).

## Dependencies

`numpy`, `matplotlib`; py4mt: `data_proc` (`load_edi`, `compute_rhoplus`, …), `data_viz` (`add_rhoplus`, …), `util`, `version`.  With `EDIT_DATA`: `data_edit` (and `femtic` for FEMTIC files; both imported only then).
