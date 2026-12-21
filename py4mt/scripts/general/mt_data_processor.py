#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-process MT station EDI files.

Reads EDI files, runs the processing stages listed in WORKFLOW, in that order
(interpolate / smooth / decimate / rotate / set errors / derived quantities /
apparent resistivity and phase / D+ test), then exports in multiple formats (EDI,
NPZ, HDF, MAT and, optionally, one FEMTIC observe.dat for all stations).
Only the stages in WORKFLOW are run; with WORKFLOW = None the data are read and
written as they are.
A collection NPZ file with all stations is saved at the end.
The data are processed in the convention exp(-iwt); the files and plots are written in
OUTPUT_CONVENTION (default exp(+iwt): phases of xy in the first, of yx in the third quadrant).

@author:    Volker Rath (DIAS)
@project:   py4mt — Python for Magnetotellurics
@created:   2026-02-13 with the help of ChatGPT (GPT-5 Thinking)
@modified:  2026-12-21
AI-assisted code (Claude, Anthropic; dates in the changelog): review before use in production.
Changelog: mt_data_processor_changelog.md
"""

import os
import sys
from pathlib import Path
import inspect

import numpy as np
import matplotlib.pyplot as plt

PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import util as utl
from data_viz import add_phase, add_rho, add_rhoplus, add_tipper, add_pt
from data_proc import (
    get_edi_list,
    load_edi, save_edi, save_ncd, save_hdf, save_npz, save_mat,
    save_list_of_dicts_npz, dataframe_from_edi,
    interpolate_data, common_freq_grid, set_errors, estimate_errors, rotate_data,
    smooth_data, decimate_data, check_smooth_method,
    compute_pt, compute_zdet, compute_zssq, compute_zavg, compute_rhophas, compute_rhoplus,
    check_interp_method,
    correct_ft_convention, convert_ft_convention,
)

from version import versionstrg

rng = np.random.default_rng()
nan = np.nan
version, _ = versionstrg()
fname = inspect.getfile(inspect.currentframe())
titstrng = utl.print_title(version=version, fname=fname, out=False)
print(titstrng + "\n\n")

def _figsize(size_cm) -> tuple:
    """Figure size (width, height) given in cm, in the inches Matplotlib uses."""
    return tuple(round(float(v) / 2.54, 6) for v in size_cm)


def _panel_kwargs(pltargs: dict, ylims: dict, period, panel: str) -> dict:
    """Keywords for one station panel: *pltargs* with its limits filled in.

    xlim: ``pltargs["xlim"]``; None (or a None end) = full decades around the
    periods of the station.  ylim: ``pltargs["ylim"]`` if set (all panels),
    else ``ylims[panel]``.
    """
    per = np.asarray(period, dtype=float)
    auto = (10.0 ** np.floor(np.log10(per.min())),
            10.0 ** np.ceil(np.log10(per.max())))
    xlim = pltargs.get("xlim") or (None, None)
    xlim = tuple(a if v is None else v for v, a in zip(xlim, auto))
    ylim = pltargs.get("ylim")
    return {**pltargs, "xlim": xlim,
            "ylim": ylims.get(panel) if ylim is None else ylim}


_PLOT_PANELS = ("rho", "phase", "tipper", "pt")


def _marker_symbol(markers, panel):
    """Marker symbol of a plot panel from PLOT_MARKERS (None = none given)."""
    sym = markers.get(panel) if isinstance(markers, dict) else markers
    return None if sym is None or sym is False or sym == "" else sym


def _marker_kwargs(markers, marker_kw: dict, panel: str) -> dict:
    """Marker keywords of one plot panel: PLOT_MARKER_KW and, if a symbol is given, ``marker``."""
    out = dict(marker_kw or {})
    sym = _marker_symbol(markers, panel)
    if sym is not None:
        out["marker"] = sym
    return out


# =============================================================================
#  Configuration

# --- Processing stages: WORKFLOW -----------------------------------------------
# WORKFLOW alone decides what is done to the data: a stage runs if it is in the
# list, in the order of the list, and not otherwise (there are no switches for them).
# None : nothing is done; the data are read and written (OUT_FILES, PLOT, OBSERVE)
#        as they are.  An empty list [] means the same.
# list : the stages run in this order.  An entry is "name" or
#        ("name", {parameters}); the parameters replace the defaults of the stage
#        (interp_pars, smooth_pars, decim_pars, err_pars, ANGLE; all defined further
#        down), key by key: a key that is not given keeps its default.  The keys are
#        the keywords of the function behind the stage, in lower case.  A stage may
#        appear more than once, each time with its own parameters.
#   "interpolate"  survey-wide grid (interp_pars); giving freq_per_dec,
#                  n_freq or newfreqs in the parameters replaces ALL grid keys of the
#                  defaults
#   "smooth"       smooth_pars
#   "decimate"     decim_pars
#   "rotate"       ANGLE [degrees]; the key in the parameters is "angle" (lower case),
#                  e.g. ("rotate", {"angle": 30.0}).  Rotates Z, T, P and propagates their
#                  errors (first order, components taken as uncorrelated).  Before
#                  "set_errors" the errors are set on the rotated Z; after it, the errors
#                  set on the unrotated Z are propagated.  Use ONE "rotate" stage with the
#                  total angle (two steps do not give the errors of one).
#   "derived"      PT and invariants (PHAS_TENS, INVARS); put it after interpolate,
#                  smooth and decimate (the quantities belong to the data it sees).  Put
#                  it before "set_errors" if PT_abs is to be applied (it needs the phase
#                  tensor).  Without it there are no P, Zdet, Zssq, Zavg in the output
#                  (the collection NPZ read by mt_get_averages.py needs them).
#   "set_errors"   err_pars
#   "rhophas"      apparent resistivity and phase with errors (rho, phi, rho_err, phi_err)
#                  of the Z it sees; put it after all stages that change Z, and after
#                  "set_errors" to have the new errors in it
#   "dplus"        D+/rho+ test (Parker 1980; "dplus" in Cordell's mtcode) of Zxy and Zyx,
#                  and of Zdet if "derived" ran before it; adds the D+ panel to the plots;
#                  same position rule as "rhophas"
# Examples:
#   smooth on the measured frequencies, then resample to the grid of interp_pars:
#       WORKFLOW = [("smooth", {"method": "gcv"}), "interpolate", "derived", "set_errors"]
#   filter on a dense equally spaced grid, then decimate to 4 per decade:
#       WORKFLOW = [("interpolate", {"freq_per_dec": 20, "n_freq": None, "extrap_decades": 0.0}),
#                   ("smooth", {"method": "savgol", "window_decades": 0.7}),
#                   ("decimate", {"step": 5}),
#                   "derived", "set_errors"]
#   rotate by 30 degrees on the measured frequencies, then the grid, then the errors:
#       WORKFLOW = [("rotate", {"angle": 30.0}), "interpolate", "derived", "set_errors"]
#   what the former WORKFLOW = None did (interpolate, derived, errors; rho/phase at the end):
#       WORKFLOW = ["interpolate", "derived", "set_errors", "rhophas"]
#   nothing done, the data are read and written as they are:
# WORKFLOW = None
# WORKFLOW = [("smooth", {"method": "gcv",}),
#             "interpolate",
#             "derived"]

WORKFLOW = [("rotate", {"angle": 11.5,}),
            "set_errors",
            "derived"]

# WORK_DIR = PY4MTX_ROOT + "py4mt/data/edi/"
# WORK_DIR = "/home/vrath/Py4MTX/py4mt/data/rto/ubinas/edi/"
# WORK_DIR = "/home/vrath/MT_Data/waldim/edi_synth_iso/"
###WORK_DIR = "/home/vrath/MT_Data/Peru/Tacna/NEW/edis_26b/"
# WORK_DIR = "/home/vrath/MT_Data/TEST/edis_exp_interp/"
# WORK_DIR = "/home/vrath/ACTIVE/mt_processor/2022_25/"
# WORK_DIR = "/home/vrath/ACTIVE/mt_processor/edi_files/"
WORK_DIR = "/media/vrath/LargeBack/Ensembles/krafla2027/edi/test/"
if not os.path.isdir(WORK_DIR):
   sys.exit(" File: %s does not exist! EXit." % WORK_DIR)


DATA_DIR_IN = WORK_DIR
DATA_DIR_OUT = WORK_DIR + "/proc/"

NAME_STR = ""
COLL_NAME = "Test"

# Tokens (comma separated): edi, npz, hdf, mat, ncd, observe
#   "observe" = one FEMTIC observe.dat for all stations (see the OBSERVE block)
OUT_FILES = "edi, npz, observe"
STAT_FILE = True
STAT_UPPER = True


DROP_INVALID = True
FREQ_ORDER = "dec"   # "inc", "dec", or "keep"

MANUFACTURER = "auto"   # "metronix", "phoenix", "delta", or "auto"
                             # Controls FT sign-convention correction at load time.
                             # Phoenix (e+iwt) -> Im(Z) and Im(T) are negated so all
                             # data in the loop are in the standard e-iwt convention.
                             # "auto": the convention is detected for every station
                             # from the data itself (sign of the phase quadrant of
                             # Zdet, Zxy, Zyx; an explicit exp(+-iwt) tag in the EDI
                             # is used if the data are inconclusive) - for EDIs
                             # whose writer is unknown. A summary table is printed.
if MANUFACTURER.lower() == "auto":
    FT_AUTO_FALLBACK = "metronix"   # assumed if the detection is inconclusive
                                    # ("metronix"/"delta" = e-iwt, "phoenix" = e+iwt)
    FT_DETECT_PARS = {
        "margin_deg": 5.0,    # ignore phases this close to a quadrant boundary
        "min_votes":  6,      # minimum number of votes
        "decisive":   0.75,   # share of the votes the winner needs
    }

FT_CORRECTION = True
if FT_CORRECTION:
    # NOTE: load_edi has already converted Phoenix data (and "auto" results)
    # to e-iwt, so the stored data are e-iwt after loading.  Keep
    # from_convention = "e-iwt" unless you loaded with manufacturer "metronix" /
    # "delta" AND know that the files are e+iwt; with MANUFACTURER = "phoenix"
    # (or "auto") and from_convention = "e+iwt" the data would be flipped twice.
    # from_convention: FT convention of the data in the loop after loading.
    #   "e-iwt" — standard / Metronix / DELTA (no correction applied)
    #   "e+iwt" - Phoenix MTU convention, data NOT yet converted
    # to_convention: target convention stored in data_dict and written to output EDI.
    #   Almost always "e-iwt" (standard).  Set "e+iwt" only if the downstream
    #   inversion code expects Phoenix convention.
    ftc_pars = {
        "from_convention": "e-iwt",
        "to_convention":   "e-iwt",
    }

# FT convention of everything that is WRITTEN: the EDI, NPZ, HDF, MAT and NCD files, the collection
# NPZ and the plots.  The stages run on the data as they are in the loop (exp(-iwt), see above).
#   "e+iwt"  Z, T and the invariants are conjugated, the phase tensor P and the phase phi change
#            sign: the phase of xy is in the first and that of yx in the third quadrant for
#            ordinary data (xy +45, yx -135 deg for a 1-D earth), as in a standard EDI file.
#            An EDI written like this says so in its >INFO line (exp(+iwt)).
#   "e-iwt"  as in the loop: xy in the fourth, yx in the second quadrant (-45 / +135 deg).
#   None     whatever the loop has (ftc_pars["to_convention"]); no conversion.
# The rotation does not change the quadrants (rotate_data keeps the convention); this setting does.
# observe.dat is NOT affected: it is written from the data of the loop, which must be e-iwt.
OUTPUT_CONVENTION = "e+iwt"
if OUTPUT_CONVENTION is not None and str(OUTPUT_CONVENTION).strip().lower() not in ("e+iwt", "e-iwt"):
    sys.exit(" OUTPUT_CONVENTION must be 'e+iwt', 'e-iwt' or None, got %r! Exit." % (OUTPUT_CONVENTION,))


# Quantities of the stage "derived" (see WORKFLOW); the stages "rhophas" and "dplus"
# have no settings
PHAS_TENS = True
INVARS = True

ANGLE = 0.0      # degrees; default of the angle of the stage "rotate"

DEC_DEG = True

# Settings of the stage "set_errors" (see WORKFLOW)
# Passed as **err_pars to set_errors(data_dict, mode=..., **err_pars)
# Z_rel    : [xx, xy, yx, yy] relative levels
# Z_rel_mode: "ij"  → σ_ij = Z_rel_ij * |Z_ij(ω)|
#             "ij*ii" → σ_ij = Z_rel_ij * sqrt(|Z_ii|*|Z_ij|) off-diag
# T_abs    : [Tx, Ty] absolute (constant) tipper error
# PT_abs   : [xx, xy, yx, yy] absolute (constant) phase-tensor error
# add_noise: if True, perturb data by N(0, σ) — only valid with mode='fix'
ADD_NOISE = False
err_pars = {
    "Z_rel":      [0.25, 0.1, 0.1, 0.25],
    "Z_rel_mode": "ij",          # "ij" or "ij*ii"
    "T_abs":      [0.02, 0.02],
    "PT_abs":     [0.1, 0.1, 0.1, 0.1],
    "mode":       "fix",         # "floor"
    "add_noise":  ADD_NOISE,
    "random_state": rng,         # module-level Generator; set seed for reproducibility
}

# Settings of the stage "interpolate" (see WORKFLOW)
# ONE preset frequency grid for the whole survey (inversions are parallelised
# per frequency).  Two ways to define it - set ONE of them, the other None:
#   freq_per_dec = x   x points per decade on absolute decades,
#                      f = anchor * 10**(k / x), k integer; the number of
#                      frequencies depends on the band (data_proc.make_freq_grid)
#   n_freq = N         exactly N frequencies, equally spaced in log f, with
#                      BOTH limits of the band as grid points (anchor is not
#                      used; data_proc.make_freq_grid_n).  The band is the one
#                      given by freq_range below, e.g. (0.01, 100.) with
#                      n_freq = 25 gives 25 frequencies from 0.01 to 100 Hz.
# EVERY station is written on the part of this grid that its own band covers
# (no frequency is made up outside the band, except within extrap_decades);
# stations with the same band get the same frequencies, and every frequency
# of every station is a member of the grid.
#   freq_range = "survey"        band of the whole survey (lowest minimum to
#                                highest maximum): no station limits the grid
#              = "common"        only the band that ALL stations cover
#              = (fmin, fmax)    explicit band [Hz]
# With n_freq the limits are the first and last frequency, so with "survey"
# the grid starts at the lowest and ends at the highest frequency of any
# station (not rounded to nice values); give (fmin, fmax) for round limits.
# Alternatively give "newfreqs" (explicit array [Hz]); it is used as it is.
# The order of the grid follows FREQ_ORDER ("dec" -> descending).
#   extrap_decades: grid frequencies at most this far OUTSIDE a station's band
#       are extrapolated (straight line in log f from the value and slope at
#       the band edge; errors keep their edge value; flagged in
#       data_dict["extrapolated"]).  Give 1/x for "less than 1/x of a decade",
#       e.g. 1.0/6.0 = one grid step at 6 per decade; 0.0 = no extrapolation.
interp_pars = {
    "freq_per_dec":   None,           # points per decade (None if n_freq is used)
    "n_freq":         24,   #20,        # exactly this many frequencies (None if freq_per_dec is used)
    "freq_range":     "survey",
    "anchor":         1.0,         # Hz; a grid point (..., 0.1, 1, 10, ...); not used with n_freq
    # "gcvspline" smoothing spline, lambda by SciPy's GCV search (can flatten
    #             noisy components to a straight line)
    # "pchip"     interpolation through the data, no smoothing
    # "gcv_full"  smoothing spline, GCV minimum searched over 1e-7 ... 1e6
    "interp_method":  "pchip",
    "extrap_decades": 0.1,
}

# --- Smoothing and decimation (stages "smooth" and "decimate", see WORKFLOW) --
# Z, T (and P) are smoothed along frequency; the frequencies and the errors stay.
#   method "gcv"     cubic smoothing spline in log f, lambda from the GCV minimum
#                    (searched over 1e-7 ... 1e6) separately for every real part;
#                    works on any spacing.  Z is divided by a smooth envelope
#                    sqrt(|Zxy*Zyx|) first (z_normalise), because Z spans orders of
#                    magnitude and one lambda cannot suit both ends.
#          "savgol"  Savitzky-Golay filter with a fixed window; needs frequencies
#                    equally spaced in log f (stage "interpolate" before it).
#   gcv_alpha        "gcv": 1.0 = plain GCV; ~1.4 (modified GCV) smooths more and
#                    removes narrow real features of a sparse sounding
#   window_decades   "savgol": full window [decades of frequency]
#   polyorder        "savgol": order of the local polynomial
smooth_pars = {
    "method":         "gcv",
    "gcv_alpha":      1.0,
    "z_normalise":    True,
    "window_decades": 0.7,
    "polyorder":      2,
}
# Decimation: keep every step-th frequency of the survey grid (the grid of the
# last "interpolate" stage; all stations keep the same frequencies), or "freqs"
# (array [Hz], used instead of step).  No interpolation: the values are those of
# the stage before.  Smooth first, or the points in between are simply lost.
decim_pars = {
    "step":  2,
    "freqs": None,
    "rtol":  1.0e-3,
}


ESTIMATE_ERRORS = False
if ESTIMATE_ERRORS:
    sys.exit("Work in progress! Exit")
    SPREAD = 2.0  # *std-dev
    ERR_METHOD = ["gcvspline", SPREAD]

# --- FEMTIC observe.dat (token "observe" in OUT_FILES) -----------------------
OBSERVE = "observe" in OUT_FILES.lower()
if OBSERVE:
    OBSERVE_FILE = DATA_DIR_OUT + "observe.dat"
    # Positions: site.dat (CSV of mt_make_sitelist.py: name,lat,lon,elev,sitenum,
    # easting,northing). Names are matched with the EDI file names (case-insensitive).
    SITE_DAT = DATA_DIR_IN + "site.dat"
    # Model origin (UTM): "box" = middle of the bounding box of the sites in
    # site.dat (the canonical choice), "average" = mean, None = OBS_ORIGIN_E/N.
    # It MUST be the origin of the mesh the observe.dat will be used with.
    OBS_ORIGIN_METHOD = "box"
    OBS_ORIGIN_E = None            # UTM easting of the model origin [m]  (if method None)
    OBS_ORIGIN_N = None            # UTM northing of the model origin [m] (if method None)
    OBS_UTM_ZONE_OVERRIDE = None
    # Dummy VTF stations (FEMTIC manual slides 55-58; control.dat: OWNER_ELEMENT -1):
    # every MT station gets H-ID = ID + offset, and a dummy VTF station (0 frequencies)
    # at the same place carries the owner element of the magnetic field.
    OBS_DUMMY_VTF = True
    OBS_SITE_TYPE = "land"         # "land" or "seafloor" (decides the owner types)
    OBS_DUMMY_ID_OFFSET = 1000     # raised to the next power of ten if < number of sites
    # Invalid data (a non-finite value or error in a component of the impedance).
    # FEMTIC has no marker value: a datum is used only if its error is > 0
    # (manual: "If SE is negative, the corresponding component is not used").
    #   "drop" : a frequency with a non-finite value/error is left out of the file
    #            (errors that are exactly 0 are written as 0 and are not used either)
    #   "mark" : the bad component stays in the file with the error OBS_INVALID_SE
    #            (value 0.0 if it was not finite), so that the valid components of
    #            that frequency are kept; components with an error <= 0 are marked too
    #   NOTE: invalid values only reach this stage with DROP_INVALID = False (otherwise the
    #   periods are removed when the EDI is read); components that were invalid at all
    #   frequencies (zeroed on reading, error 0) are handled in both cases.
    OBS_INVALID = "drop"
    OBS_INVALID_SE = -1.0          # must be negative

# --- Delete sites / frequencies / data types from an existing data file ------
# Reads a FEMTIC observe.dat or a ModEM data file, deletes what is listed below
# and writes the reduced file under a new name; the input is never changed
# (module data_edit.py, see data_edit_readme.md).
EDIT_DATA = False
if EDIT_DATA:
    # True : only this stage, no EDI files are read (or needed)
    # False: the stage runs after the EDI processing; EDIT_FILE_IN = None then means
    #        the observe.dat written above (token "observe" in OUT_FILES)
    EDIT_ONLY = True
    EDIT_FILE_IN = None            # observe.dat / ModEM .dat (relative: to WORK_DIR)
    EDIT_FILE_OUT = None           # None: <name>_reduced<ext> next to the input
    EDIT_FORMAT = "auto"           # "auto" (from the content), "femtic" or "modem"
    # Sites. ModEM: site codes of the data lines. FEMTIC: station IDs (integers) and,
    # with EDIT_ID_MAP, site names. Names may contain * ? [..]; case does not matter.
    EDIT_DROP_SITES = []           # e.g. [12, 17, "AB*"]
    # Frequencies [Hz] (EDIT_FREQ_UNIT = "s": periods [s]) and bands (low, high),
    # limits included; a frequency matches within the relative tolerance
    EDIT_DROP_FREQ = []            # e.g. [0.01, 0.0125]
    EDIT_DROP_BANDS = []           # e.g. [(100.0, 1000.0)]
    EDIT_FREQ_UNIT = "Hz"
    EDIT_FREQ_RTOL = 1.0e-3
    # Data types.
    #   ModEM : DataType of a block ("Full_Vertical_Components", "Phase_Tensor", ...):
    #           the block goes; component codes ("ZXX", "ZYY", "TX", ...): those lines go
    #   FEMTIC: "MT", "VTF", "PT": the block goes; "ZXX", "ZXY", "ZYX", "ZYY": the rows
    #           have a fixed layout, so the error of the component is set to
    #           EDIT_INVALID_SE (< 0), which FEMTIC does not use
    EDIT_DROP_TYPES = []           # e.g. ["VTF"] or ["ZXX", "ZYY"]
    # FEMTIC only
    EDIT_ID_MAP = "auto"           # id <-> name table (CSV id,name,...): "auto" = <name>_ids.csv
                                   # next to the input if it exists, None = no names, or a path
    EDIT_DROP_PARTNERS = True      # a removed station takes its dummy VTF station with it
    EDIT_DROP_EMPTY = True         # a station without frequencies left is removed
    EDIT_INVALID_SE = -1.0
    # Dummy VTF stations (FEMTIC only; manual slides 55-58; control.dat: OWNER_ELEMENT -1),
    # done after the deletions above.  The output name is <name>_dummyVTF<ext> (add) or
    # <name>_nodummy<ext> (remove) if no deletion is given and EDIT_FILE_OUT is None.
    #   None    : leave the dummy stations as they are
    #   "add"   : every MT station gets a dummy VTF station at its place (ID = MT ID +
    #             EDIT_DUMMY_ID_OFFSET, 0 frequencies) and its H-ID set to it, as
    #             femtic_add_dummy_vtf.py does; set OWNER_ELEMENT -1 in control.dat
    #   "remove": delete the dummy stations (VTF / HTF stations without data); the H-ID of
    #             an MT station that used one is its own ID again
    EDIT_DUMMY_VTF = None
    EDIT_SITE_TYPE = "land"        # add: "land" (MT owner 0, H owner 1) or "seafloor" (1, 0)
    EDIT_DUMMY_ID_OFFSET = 1000    # add: dummy ID = MT ID + offset (must be free)
    EDIT_DUMMY_REUSE = True        # add: a VTF / HTF station at the MT station is used, no dummy
    EDIT_DUMMY_RENUMBER = True     # add: a used station gets the ID MT ID + offset
    EDIT_DUMMY_IMPROVE_ALL = True  # add: all VTF / HTF stations get the H-field owner type
    EDIT_DUMMY_MATCH_TOL_KM = 1.0e-3   # add: "same place" = |dX|, |dY| <= this [km]
    EDIT_OWNER_COLUMN = "keep"     # remove: "keep" (OWNER_ELEMENT -1) or "drop" the owner column
    EDIT_HAS_OWNER = None          # layout of the input: owner column? None = detect
    EDIT_HAS_ELEC = None           # layout of the input: E-type column? None = detect


def run_edit_stage():
    """Stage EDIT_DATA: delete sites / frequencies / data types from a data file."""
    import data_edit

    src = EDIT_FILE_IN
    if src is None:
        if "OBSERVE_FILE" in globals() and not EDIT_ONLY:
            src = OBSERVE_FILE
        else:
            sys.exit(" EDIT_DATA: give EDIT_FILE_IN! Exit.")
    src = str(src)
    if not os.path.isabs(src):
        src = os.path.join(WORK_DIR, src)
    if not os.path.isfile(src):
        sys.exit(" EDIT_DATA: file %s not found! Exit." % src)
    dst = EDIT_FILE_OUT
    if dst is not None and not os.path.isabs(str(dst)):
        dst = os.path.join(WORK_DIR, str(dst))

    kw = dict(
        drop_sites=EDIT_DROP_SITES, drop_freq=EDIT_DROP_FREQ,
        drop_freq_bands=EDIT_DROP_BANDS, drop_types=EDIT_DROP_TYPES,
        freq_unit=EDIT_FREQ_UNIT, freq_rtol=EDIT_FREQ_RTOL, verbose=True,
    )
    _fmt = str(EDIT_FORMAT).lower()
    if _fmt == "auto":
        try:
            _fmt = data_edit.detect_format(src)
        except ValueError as e:
            sys.exit(" EDIT_DATA: %s Exit." % e)
    if _fmt == "femtic":
        # the deletion keywords only matter if something is to be deleted
        _lists = EDIT_DROP_SITES or EDIT_DROP_FREQ or EDIT_DROP_BANDS or EDIT_DROP_TYPES
        if _lists or EDIT_DUMMY_VTF is None:
            kw.update(id_map=EDIT_ID_MAP, drop_dummy_partners=EDIT_DROP_PARTNERS,
                      drop_empty_sites=EDIT_DROP_EMPTY, invalid_se=EDIT_INVALID_SE)
        if EDIT_DUMMY_VTF is not None:
            kw.update(
                dummy_vtf=EDIT_DUMMY_VTF, site_type=EDIT_SITE_TYPE,
                dummy_id_offset=EDIT_DUMMY_ID_OFFSET, dummy_reuse=EDIT_DUMMY_REUSE,
                dummy_renumber=EDIT_DUMMY_RENUMBER, dummy_improve_all=EDIT_DUMMY_IMPROVE_ALL,
                dummy_match_tol_km=EDIT_DUMMY_MATCH_TOL_KM, owner_column=EDIT_OWNER_COLUMN,
                has_owner=EDIT_HAS_OWNER, has_elec=EDIT_HAS_ELEC)
            if not _lists:     # only the dummy stations: the deletion keywords do not apply
                for _k in ("freq_unit", "freq_rtol"):
                    kw.pop(_k, None)
    elif EDIT_DUMMY_VTF is not None:
        kw["dummy_vtf"] = EDIT_DUMMY_VTF          # data_edit stops: only FEMTIC files have them
    try:
        data_edit.filter_data_file(src, dst, fmt=_fmt, **kw)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        sys.exit(" EDIT_DATA: %s Exit." % e)


if EDIT_DATA and EDIT_ONLY:
    run_edit_stage()
    sys.exit(0)

PLOT = True
if PLOT:
    PLOT_DIR = WORK_DIR +"/plots/"
    # Figure title: "auto" = "<station><NAME_STR with | for _>" (as before);
    # None, False or "" = no title; a string with the placeholders {station},
    # {name_str} (other braces are used as they stand); or a dict
    # {"<station>": spec, "default": spec}
    FIGURE_TITLE = "auto"
    # Figure size [cm]: (width, height) for three rows of panels, and the
    # height added for each further row (the D+ panel, stage "dplus")
    FIG_SIZE = (20.32, 35.56)
    FIG_ROW_HEIGHT = 10.16
    PLTARGS = {
        "show_errors": True,
        "xlim": (1.e-3, 1.e4),  # period limits (s), all panels; None = auto
                                # (full decades around the station's periods)
        "ylim": None,       # y limits for ALL panels; None = PLOT_YLIM
    }
    # y limits per panel type, used while PLTARGS["ylim"] is None; None = auto
    PLOT_YLIM = {
        "rho":    (1.e-4, 1.e+4),   # apparent resistivity (Ohm m)
        "phase":  (-180., 180.),    # phase (deg)
        "tipper": (-1., 1.),
        "pt":     (-1., 1.),        # phase tensor
    }
    # Markers on the data points.  PLOT_MARKERS: one Matplotlib marker symbol for all
    # panels ("o", ".", "s", "^", "x", ...), or a dict per panel type
    # {"rho": ..., "phase": ..., "tipper": ..., "pt": ...}.  None (or a missing key) = no
    # markers on that panel, the curves are lines only; for "tipper" and "pt" it keeps
    # the symbols those panels have of their own (one for each component).  A single
    # symbol for all panels replaces those symbols too.  The D+ panel (stage "dplus") follows
    # "rho".  PLOT_MARKER_KW: further Line2D keywords of the markers, for all panels,
    # e.g. {"markersize": 5, "markeredgewidth": 0.5, "markerfacecolor": "none"}.
    PLOT_MARKERS = {"rho": "o", "phase": "o", "tipper": None, "pt": None}
    PLOT_MARKER_KW = {"markersize": 3}
    if isinstance(PLOT_MARKERS, dict) and set(PLOT_MARKERS) - set(_PLOT_PANELS):
        sys.exit(" PLOT_MARKERS: unknown panel %s (use %s)! Exit."
                 % (sorted(set(PLOT_MARKERS) - set(_PLOT_PANELS)), ", ".join(_PLOT_PANELS)))
    from matplotlib.markers import MarkerStyle as _MarkerStyle
    for _pn in _PLOT_PANELS:
        _sym = _marker_symbol(PLOT_MARKERS, _pn)
        if _sym is not None:
            try:
                _MarkerStyle(_sym)
            except (ValueError, TypeError):
                sys.exit(" PLOT_MARKERS: %r (panel %s) is not a Matplotlib marker! Exit." % (_sym, _pn))
    if PLOT_MARKER_KW is None:
        PLOT_MARKER_KW = {}
    # Phase panels: where a phase curve leaves the +-180 deg window and
    # re-enters on the other side, the solid line is interrupted and the jump
    # is drawn in PHASE_WRAP_STYLE instead (only for these two; they are
    # passed to add_phase alone, not through PLTARGS, which also goes to add_rho).
    #   PHASE_WRAP_MODE  "direct" one line from point to point
    #                    "short"  two short stubs through the window edge
    #                    "off"    solid line through the jump (old behaviour)
    PHASE_WRAP_MODE = "direct"
    #   PHASE_WRAP_STYLE dict of matplotlib Line2D keywords, on top of the
    #                    defaults (dotted, colour/width of the curve), e.g.
    #                    {"linestyle": (0, (1, 3)), "alpha": 0.5, "color": "0.4"};
    #                    False = no connection at all
    PHASE_WRAP_STYLE = {"linestyle": ":"}
    PLOT_FORMAT = [".pdf"]

    if not os.path.isdir(PLOT_DIR):
        print(" File: %s does not exist, but will be created" % PLOT_DIR)
        os.mkdir(PLOT_DIR)
if not os.path.isdir(DATA_DIR_OUT):
    print(" File: %s does not exist, but will be created" % DATA_DIR_OUT)
    os.mkdir(DATA_DIR_OUT)


edi_files = get_edi_list(DATA_DIR_IN, sort=True, fullpath=True)
ns = np.size(edi_files)

# =============================================================================
#  Stage 1: load all stations (FT convention is settled here)
# =============================================================================
loaded = []
for edi in edi_files:
    print("\n\nFound edi file: ", edi)

    _load_kw = {}
    if MANUFACTURER.lower() == "auto":
        _load_kw = dict(auto_fallback=FT_AUTO_FALLBACK, ft_detect_pars=FT_DETECT_PARS)

    data_dict = load_edi(
        edi,
        drop_invalid_periods=DROP_INVALID,
        freq_order=FREQ_ORDER,
        manufacturer=MANUFACTURER,
        **_load_kw,
    )

    if FT_CORRECTION:
        correct_ft_convention(data_dict, **ftc_pars)

    loaded.append((edi, data_dict))

if MANUFACTURER.lower() == "auto":
    print("\n" + "=" * 78)
    print(" FT convention detected per station (data are converted to e-iwt)")
    print("-" * 78)
    print(" %-20s %-10s %9s %7s  %-18s" % ("station", "detected", "fraction", "votes", "source"))
    _cnt = {}
    for _edi, _d in loaded:
        _det = _d.get("ft_detected", "?")
        _cnt[_det] = _cnt.get(_det, 0) + 1
        print(" %-20s %-10s %9.2f %7d  %-18s" % (
            Path(_edi).stem[:20], _det, _d.get("ft_detect_fraction", np.nan),
            _d.get("ft_detect_nvotes", 0), _d.get("ft_detect_source", "")))
    print("-" * 78)
    print(" summary: " + ", ".join("%s: %d" % (k, v) for k, v in sorted(_cnt.items())))
    if len(_cnt) > 1:
        print(" NOTE: the stations differ in convention (mixed processing?), "
              "each one was converted on its own.")
    print("=" * 78 + "\n")

# =============================================================================
#  Stage 2: processing sequence
# =============================================================================
_STAGES = ("interpolate", "smooth", "decimate", "rotate", "derived", "set_errors",
           "rhophas", "dplus")


def _stage_sequence():
    """[(name, parameters)] in the order the stages run; [] = no processing."""
    if WORKFLOW is None:
        return []
    if not isinstance(WORKFLOW, (list, tuple)):
        sys.exit(" WORKFLOW must be None or a list of stages! Exit.")
    seq = []
    for item in WORKFLOW:
        if isinstance(item, str):
            name, par = item, {}
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
            name, par = item
        else:
            sys.exit(" WORKFLOW: an entry is 'name' or ('name', {parameters}), got %r! Exit." % (item,))
        name = str(name).strip().lower()
        if name not in _STAGES:
            sys.exit(" WORKFLOW: unknown stage %r; use one of: %s! Exit." % (name, ", ".join(_STAGES)))
        seq.append((name, dict(par)))
    return seq


def _check_sequence(seq):
    """Stop on an order that cannot work, warn about one that does something unexpected."""
    names = [n for n, _ in seq]
    # What a stage computes belongs to the data it sees: nothing may change them after it.
    for _q, _bad in (("derived", ("interpolate", "smooth", "decimate")),
                     ("rhophas", ("interpolate", "smooth", "decimate", "rotate")),
                     ("dplus",   ("interpolate", "smooth", "decimate", "rotate"))):
        if _q in names:
            _last = max(i for i, n in enumerate(names) if n == _q)
            _later = [n for n in names[_last + 1:] if n in _bad]
            if _later:
                sys.exit(" WORKFLOW: stage '%s' is followed by '%s'; its result would no longer "
                         "match the data. Put '%s' after '%s'! Exit." % (_q, _later[0], _q, _later[0]))
    for i, (n, par) in enumerate(seq):
        # Wrong method names stop here, not after the first stages have run.
        try:
            if n == "smooth":
                check_smooth_method({**smooth_pars, **par}.get("method", "gcv"))
            elif n == "interpolate":
                check_interp_method({**interp_pars, **par}.get("interp_method", "gcvspline"))
        except ValueError as _err:
            sys.exit(" WORKFLOW: stage '%s': %s Exit." % (n, _err))
        if n == "decimate":
            _explicit = par.get("freqs") is not None or (
                "step" not in par and decim_pars.get("freqs") is not None)
            if not _explicit and "interpolate" not in names[:i]:
                sys.exit(" WORKFLOW: 'decimate' without freqs needs the grid of an earlier "
                         "'interpolate' stage! Exit.")
        if n == "set_errors" and "derived" in names[i:] and PHAS_TENS:
            if {**err_pars, **par}.get("PT_abs") is not None:
                print(" WARNING: 'set_errors' comes before 'derived': the phase tensor does not "
                      "exist yet, so PT_abs is not applied (its errors come from compute_pt). "
                      "Put 'derived' first to apply PT_abs.")
        if n in ("rhophas", "dplus") and "set_errors" in names[i + 1:]:
            print(" WARNING: '%s' comes before 'set_errors': it uses the errors of before. Put "
                  "'%s' after 'set_errors' to use the new errors." % (n, n))
        if n == "dplus" and "derived" not in names[:i]:
            print(" NOTE: 'dplus' without an earlier 'derived': Zxy and Zyx are tested, Zdet is not.")


def _carry_extrapolated(old, new, rtol=1.0e-3):
    """Keep the flag of frequencies that an EARLIER stage extrapolated.

    interpolate_data flags what lies outside the band of its own input; the
    extrapolated points of a previous stage are data for it.
    """
    ex = old.get("extrapolated")
    if ex is None:
        return
    ex = np.asarray(ex, dtype=bool)
    if not ex.any() or ex.all():
        return
    _f = np.log10(np.asarray(old["freq"], dtype=float)[~ex])
    _dl = np.log10(1.0 + float(rtol))
    _n = np.log10(np.asarray(new["freq"], dtype=float))
    new["extrapolated"] = (np.asarray(new["extrapolated"], dtype=bool)
                           | (_n < _f.min() - _dl) | (_n > _f.max() + _dl))


def _derive(data_dict):
    """PT and invariants of the current Z (PHAS_TENS, INVARS)."""
    Z = data_dict["Z"]
    Zerr = data_dict["Z_err"]
    if PHAS_TENS:
        P, Perr = compute_pt(Z, Zerr)
        data_dict["P"] = P
        data_dict["P_err"] = Perr

    if INVARS:
        Zdet, Zdeterr = compute_zdet(Z, Zerr)
        data_dict["Zdet"] = Zdet
        data_dict["Zdet_err"] = Zdeterr
        Zssq, Zssqerr = compute_zssq(Z, Zerr)
        data_dict["Zssq"] = Zssq
        data_dict["Zssq_err"] = Zssqerr
        Zavg, Zavgerr = compute_zavg(Z, Zerr)
        data_dict["Zavg"] = Zavg
        data_dict["Zavg_err"] = Zavgerr
    return data_dict


def _rhophas(data_dict):
    """Apparent resistivity and phase, with errors, of the current Z (stage "rhophas")."""
    if data_dict.get("freq") is None or data_dict.get("Z") is None:
        return data_dict
    _ek = str(data_dict.get("err_kind", "var")).strip().lower()
    _ek = "std" if _ek.startswith("std") else "var"
    rho, phi, rho_err, phi_err = compute_rhophas(
        freq=np.asarray(data_dict["freq"]),
        Z=np.asarray(data_dict["Z"]),
        Z_err=(
            np.asarray(data_dict["Z_err"])
            if data_dict.get("Z_err") is not None
            else None
        ),
        err_kind=_ek,
        err_method="analytic",
    )
    data_dict["rho"] = rho
    data_dict["phi"] = phi
    if rho_err is not None:
        data_dict["rho_err"] = rho_err
    if phi_err is not None:
        data_dict["phi_err"] = phi_err
    return data_dict


def _dplus(data_dict, name=""):
    """D+/rho+ test on Zxy, Zyx and, if available, Zdet of the current arrays (stage "dplus")."""
    _freq = np.asarray(data_dict["freq"])
    _Z = np.asarray(data_dict["Z"])
    _Zerr = data_dict.get("Z_err")
    # compute_rhoplus wants standard deviations, not variances
    if _Zerr is not None and str(data_dict.get("err_kind", "var")
                                 ).strip().lower().startswith("var"):
        _Zerr = np.sqrt(_Zerr)
    _res = {}
    for _comp, _zi, _zj in [("xy", 0, 1), ("yx", 1, 0)]:
        _ze = _Zerr[:, _zi, _zj] if _Zerr is not None else None
        _rho_plus, _rho_a, _ok = compute_rhoplus(_freq, _Z[:, _zi, _zj], _ze)
        _res[_comp] = {"rho_plus": _rho_plus, "rho_a": _rho_a, "pass": _ok}
        print(" %-24s D+ %s: %d/%d violations"
              % (name[:24], _comp.upper(), int((~_ok).sum()), len(_ok)))
    if data_dict.get("Zdet") is not None:
        # Zdet_err comes from compute_zdet (stage "derived"): a variance
        _ze = data_dict.get("Zdet_err")
        _ze = None if _ze is None else np.sqrt(_ze)
        _rho_plus, _rho_a, _ok = compute_rhoplus(_freq, data_dict["Zdet"], _ze)
        _res["det"] = {"rho_plus": _rho_plus, "rho_a": _rho_a, "pass": _ok}
        print(" %-24s D+ DET: %d/%d violations" % (name[:24], int((~_ok).sum()), len(_ok)))
    data_dict["dplus"] = _res
    return data_dict


def _smooth_report(old, new):
    """Largest change of Z (in standard deviations) and of T by the smoothing."""
    _txt = []
    _ze = old.get("Z_err")
    if _ze is not None:
        _sig = np.asarray(_ze, dtype=float)
        if str(old.get("err_kind", "var")).strip().lower().startswith("var"):
            _sig = np.sqrt(np.abs(_sig))
        _dz = np.abs(np.asarray(new["Z"]) - np.asarray(old["Z"]))
        _ok = _sig > 0.0
        if _ok.any():
            _txt.append("max |dZ| = %.2f sigma" % float(np.max(_dz[_ok] / _sig[_ok])))
    if old.get("T") is not None:
        _txt.append("max |dT| = %.3f" % float(np.max(np.abs(np.asarray(new["T"]) - np.asarray(old["T"])))))
    return ", ".join(_txt)


SEQ = _stage_sequence()
_check_sequence(SEQ)
RUN_DPLUS = any(_n == "dplus" for _n, _ in SEQ)      # D+ panel in the plots
print("\n" + "=" * 78)
if SEQ:
    print(" Processing sequence (WORKFLOW):")
    for _k, (_n, _p) in enumerate(SEQ, 1):
        print("   %d  %-12s %s" % (_k, _n, ", ".join("%s=%s" % kv for kv in _p.items())))
else:
    print(" Processing sequence: none (WORKFLOW = %r): the data are read and written as they are."
          % (WORKFLOW,))
print("=" * 78)

work = list(loaded)          # [(path, station dict)] after the stages so far
grid = None                  # survey grid of the last "interpolate" / "decimate" stage
skipped = []                 # stations without a frequency of the grid
unsmoothed = []              # stations the smoothing could not handle
_win = None                  # smoothing window (savgol) of the last "smooth" stage
for _k, (_name, _par) in enumerate(SEQ, 1):
    print("\n" + "-" * 78)
    print(" Stage %d of %d: %s" % (_k, len(SEQ), _name))
    print("-" * 78)

    if _name == "interpolate":
        # ONE preset grid for the whole survey; see interp_pars for the settings
        if not DROP_INVALID:
            print("\n WARNING: interpolation with DROP_INVALID = False: invalid values (1e32 "
                  "markers) would go into the spline and spread to their neighbours. Use "
                  "DROP_INVALID = True.")
        _ip = dict(interp_pars)
        if any(_g in _par for _g in ("freq_per_dec", "n_freq", "newfreqs")):
            for _g in ("freq_per_dec", "n_freq", "newfreqs"):
                _ip.pop(_g, None)
        _ip.update(_par)
        _fpd = _ip.pop("freq_per_dec", None)
        _nfreq = _ip.pop("n_freq", None)
        _range = _ip.pop("freq_range", "survey")
        _anchor = _ip.pop("anchor", 1.0)
        _extrap = float(_ip.get("extrap_decades", 0.0) or 0.0)
        # checked here: a ValueError inside the station loop only skips the station
        _ip["interp_method"] = check_interp_method(_ip.get("interp_method", "gcvspline"))
        print("\n Interpolation method: %s" % _ip["interp_method"])
        if _ip.get("newfreqs") is None:
            _ip.pop("newfreqs", None)
            if _fpd is None and _nfreq is None:
                sys.exit(" Stage 'interpolate' needs freq_per_dec, n_freq or newfreqs in interp_pars! Exit.")
            if _fpd is not None and _nfreq is not None:
                sys.exit(" Stage 'interpolate': give freq_per_dec OR n_freq in interp_pars, not both "
                         "(set the other to None)! Exit.")
            print("\n One preset frequency grid for all %d stations:" % len(work))
            _ip["newfreqs"] = common_freq_grid(
                [_d for _, _d in work], _fpd, n_freq=_nfreq, freq_range=_range, anchor=_anchor,
                order=FREQ_ORDER if FREQ_ORDER in ("inc", "dec") else "inc",
                extrap_decades=_extrap,
                names=[Path(_e).stem for _e, _ in work], verbose=True)
        grid = np.asarray(_ip["newfreqs"], dtype=float)
        _new = []
        for _edi, _d in work:
            try:
                _o = interpolate_data(_d, **_ip)
            except ValueError as _err:
                print(" WARNING: %s skipped, no grid frequency in its band: %s"
                      % (Path(_edi).stem, _err))
                skipped.append(Path(_edi).stem)
                continue
            _carry_extrapolated(_d, _o)
            _nx = int(np.sum(_o["extrapolated"]))
            print(" %-24s %d of %d grid frequencies in its band%s"
                  % (Path(_edi).stem[:24], _o["freq"].size, grid.size,
                     " (%d extrapolated)" % _nx if _nx else ""))
            _new.append((_edi, _o))
        work = _new

    elif _name == "smooth":
        _sp = {**smooth_pars, **_par}
        _sp["method"] = check_smooth_method(_sp.get("method", "gcv"))
        print("\n Smoothing method: %s%s" % (
            _sp["method"],
            " (gcv_alpha %g, Z normalised: %s)" % (_sp.get("gcv_alpha", 1.0), _sp.get("z_normalise", True))
            if _sp["method"] == "gcv" else
            " (window %g decades, polynomial order %d)" % (_sp.get("window_decades", 0.7),
                                                            _sp.get("polyorder", 2))))
        _win = _sp.get("window_decades", 0.7) if _sp["method"] == "savgol" else None
        _new, _nfail, _why = [], 0, ""
        for _edi, _d in work:
            try:
                _o = smooth_data(_d, **_sp)
                print(" %-24s %s" % (Path(_edi).stem[:24], _smooth_report(_d, _o)))
            except ValueError as _err:
                _nfail += 1
                _why = _why or str(_err)
                print(" WARNING: %s NOT smoothed: %s" % (Path(_edi).stem, _err))
                unsmoothed.append(Path(_edi).stem)
                _o = _d
            _new.append((_edi, _o))
        if work and _nfail == len(work):
            sys.exit(" smooth: no station could be smoothed: %s Exit." % _why)
        work = _new

    elif _name == "decimate":
        _dp = {**decim_pars, **_par}
        _fr = _dp.get("freqs")
        if _fr is None:
            _st = int(_dp.get("step", 2))
            _fr = grid[::_st]
            print("\n Every %d-th frequency of the survey grid (%d of %d)" % (_st, _fr.size, grid.size))
        _fr = np.asarray(_fr, dtype=float)
        _new = []
        for _edi, _d in work:
            _n0 = _d["freq"].size
            try:
                _o = decimate_data(_d, freqs=_fr, rtol=float(_dp.get("rtol", 1.0e-3)))
            except ValueError as _err:
                print(" WARNING: %s skipped: %s" % (Path(_edi).stem, _err))
                skipped.append(Path(_edi).stem)
                continue
            print(" %-24s %d of %d frequencies kept" % (Path(_edi).stem[:24], _o["freq"].size, _n0))
            _new.append((_edi, _o))
        work = _new
        grid = _fr
        if _fr.size > 1:
            _gap = float(np.median(np.abs(np.diff(np.log10(_fr)))))
            if _win is not None and _win < _gap:
                print(" NOTE: the smoothing window (%g decades) is narrower than the new spacing "
                      "(%.2f decades): data between the kept frequencies are not averaged." % (_win, _gap))
            elif not any(n == "smooth" for n, _ in SEQ[:_k - 1]):
                print(" NOTE: decimation without a smoothing stage before it.")

    elif _name == "rotate":
        _rp = {"angle": ANGLE, **_par}
        work = [(_e, rotate_data(_d, **_rp)) for _e, _d in work]
        print(" rotated by %g degrees" % _rp["angle"])

    elif _name == "derived":
        work = [(_e, _derive(_d)) for _e, _d in work]

    elif _name == "estimate_errors":
        work = [(_e, estimate_errors(data_dict=_d, method=ERR_METHOD)) for _e, _d in work]

    elif _name == "set_errors":
        _ep = {**err_pars, **_par}
        work = [(_e, set_errors(_d, **_ep)) for _e, _d in work]
        print(" errors set (mode %s)%s" % (_ep.get("mode", "fix"),
                                          ", noise added" if _ep.get("add_noise") else ""))

    elif _name == "rhophas":
        work = [(_e, _rhophas(_d)) for _e, _d in work]
        print(" apparent resistivity and phase computed for %d stations" % len(work))

    elif _name == "dplus":
        work = [(_e, _dplus(_d, Path(_e).stem)) for _e, _d in work]

    if not work:
        sys.exit(" No station left after stage '%s'! Exit." % _name)

if unsmoothed:
    print("\n WARNING: %d station(s) were NOT smoothed: %s"
          % (len(unsmoothed), ", ".join(unsmoothed[:10])))

# =============================================================================
#  Stage 3: output (files, plots)
# =============================================================================
all_data = []     # the data of the loop (exp(-iwt)): coverage table, observe.dat
all_out = []      # the same in OUTPUT_CONVENTION: collection NPZ
all_stems = []
for edi, data_dict in work:
    print("\n\nProcessing edi file: ", edi)

    station = data_dict["station"]


    all_data.append(data_dict)
    all_stems.append(Path(edi).stem)

    statname = station
    if STAT_FILE:
        nam, ext = os.path.splitext(os.path.basename(edi))
        statname = nam

    if STAT_UPPER:
        statname =  statname.upper()
        data_dict["station"] = statname

    # from here on data_dict is the copy that is written and plotted (OUTPUT_CONVENTION);
    # the dictionary of the loop stays in all_data
    if OUTPUT_CONVENTION is not None:
        data_dict = convert_ft_convention(data_dict, OUTPUT_CONVENTION)
    all_out.append(data_dict)

    if "edi" in OUT_FILES.lower():
        save_edi(
            **data_dict,
            path=DATA_DIR_OUT + statname + NAME_STR + ".edi",
        )
        print("Wrote file: ", DATA_DIR_OUT + statname + NAME_STR + ".edi")

    if "ncd" in OUT_FILES.lower():
        save_ncd(
            **data_dict,
            path=DATA_DIR_OUT + statname + NAME_STR + ".ncd",
        )
        print("Wrote file: ", DATA_DIR_OUT + statname + NAME_STR + ".ncd")

    if "hdf" in OUT_FILES.lower():
        save_hdf(
            **data_dict,
            path=DATA_DIR_OUT + statname + NAME_STR + ".hdf",
        )
        print("Wrote file: ", DATA_DIR_OUT + statname + NAME_STR + ".hdf")

    if "mat" in OUT_FILES.lower():
        save_mat(
            **data_dict,
            path=DATA_DIR_OUT + statname + NAME_STR + ".mat",
        )
        print("Wrote file: ", DATA_DIR_OUT + statname + NAME_STR + ".mat")

    if "npz" in OUT_FILES.lower():
        save_npz(
            **data_dict,
            path=DATA_DIR_OUT + statname + NAME_STR + ".npz",
        )
        print("Wrote file: ", DATA_DIR_OUT + statname + NAME_STR + ".npz")

    if PLOT:
        nrows = 3 + (1 if RUN_DPLUS else 0)
        fig, axs = plt.subplots(nrows, 2, figsize=_figsize(
            (FIG_SIZE[0], FIG_SIZE[1] + FIG_ROW_HEIGHT * (nrows - 3))),
            sharex=True)

        _sup = utl.resolve_title(
            FIGURE_TITLE, statname, statname + NAME_STR.replace("_", " | "),
            name="FIGURE_TITLE", station=statname, name_str=NAME_STR)
        if _sup:
            fig.suptitle(_sup)

        df_rp = dataframe_from_edi(
            data_dict, include_tipper=False, include_pt=False
        )

        # limits come from PLTARGS / PLOT_YLIM (PLTARGS itself is not changed), markers from
        # PLOT_MARKERS / PLOT_MARKER_KW
        _per = 1.0 / np.asarray(data_dict["freq"], dtype=float)

        def _kw(panel):
            return {**_panel_kwargs(PLTARGS, PLOT_YLIM, _per, panel),
                    **_marker_kwargs(PLOT_MARKERS, PLOT_MARKER_KW, panel)}

        add_rho(df_rp,   comps="xy,yx", ax=axs[0, 0], **_kw("rho"))
        add_phase(df_rp, comps="xy,yx", ax=axs[0, 1], **_kw("phase"),
                  wrap_mode=PHASE_WRAP_MODE, wrap_style=PHASE_WRAP_STYLE)
        add_rho(df_rp,   comps="xx,yy", ax=axs[1, 0], **_kw("rho"))
        add_phase(df_rp, comps="xx,yy", ax=axs[1, 1], **_kw("phase"),
                  wrap_mode=PHASE_WRAP_MODE, wrap_style=PHASE_WRAP_STYLE)

        if RUN_DPLUS and data_dict.get("dplus"):
            add_rhoplus(data_dict, comps="xy,yx", ax=axs[2, 0], **_kw("rho"))
            axs[2, 1].set_visible(False)   # no second D+ panel
            _tipper_row = 3
        else:
            _tipper_row = 2

        # add_tipper and add_pt accept the raw data_dict (auto-converted internally).
        add_tipper(data_dict, ax=axs[_tipper_row, 0], **_kw("tipper"))
        add_pt(data_dict,     ax=axs[_tipper_row, 1], **_kw("pt"))

        for ax in axs.flat:
            if not ax.get_visible():
                continue
            if not ax.lines and not ax.images and not ax.collections:
                fig.delaxes(ax)

        fig.tight_layout(rect=[0, 0, 1, 0.97])

        for f in PLOT_FORMAT:
            plt.savefig(PLOT_DIR + statname + NAME_STR + f, dpi=600)

        plt.show()

save_list_of_dicts_npz(
    records=all_out,
    path=DATA_DIR_OUT + COLL_NAME + NAME_STR + "_collection.npz",
)

# --- which station sits on which frequency of the grid? ----------------------
if grid is not None and all_data:
    _g = np.asarray(grid, dtype=float)
    _cov = np.zeros((len(all_data), _g.size), dtype=int)     # 0 absent, 1 data, 2 extrapolated
    for _i, _d in enumerate(all_data):
        _idx = np.array([int(np.argmin(np.abs(np.log10(_g) - np.log10(f))))
                         for f in np.asarray(_d["freq"], dtype=float)], dtype=int)
        if not np.allclose(_g[_idx], np.asarray(_d["freq"], dtype=float), rtol=1.0e-9, atol=0.0):
            print(" WARNING: %s has frequencies that are not on the grid!" % all_stems[_i])
        _cov[_i, _idx] = np.where(np.asarray(_d["extrapolated"], dtype=bool), 2, 1)
    _nsite = (_cov > 0).sum(axis=0)
    _nfull = int(np.sum((_cov > 0).all(axis=1)))
    print("\n Grid: %d frequencies (%.4g - %.4g Hz); %d of %d stations are on all of them."
          % (_g.size, _g.min(), _g.max(), _nfull, len(all_data)))
    if _nsite.min() < len(all_data):
        print(" Stations per frequency: %d (at %.4g Hz) to %d.  Frequencies with fewer than "
              "all stations:" % (_nsite.min(), _g[int(np.argmin(_nsite))], _nsite.max()))
        _short = _nsite < len(all_data)
        _k = 0
        while _k < _g.size:
            if _short[_k]:
                _m = _k
                while _m + 1 < _g.size and _short[_m + 1]:
                    _m += 1
                print("   %.4g - %.4g Hz (%d points): %d to %d stations"
                      % (min(_g[_k], _g[_m]), max(_g[_k], _g[_m]), _m - _k + 1,
                         _nsite[_k:_m + 1].min(), _nsite[_k:_m + 1].max()))
                _k = _m + 1
            else:
                _k += 1
    _nxt = int((_cov == 2).sum())
    if _nxt:
        print(" %d extrapolated values (data_dict['extrapolated']); their errors are the edge "
              "values, inflate them if needed." % _nxt)
    if skipped:
        print(" WARNING: %d station(s) have no frequency of the grid and were skipped: %s"
              % (len(skipped), ", ".join(skipped[:10])))
    _covfile = DATA_DIR_OUT + COLL_NAME + NAME_STR + "_freq_coverage.csv"
    with open(_covfile, "w") as _fh:
        _fh.write("# 0 = no data, 1 = data, 2 = extrapolated; columns: grid frequencies [Hz]\n")
        _fh.write("station," + ",".join("%.6g" % v for v in _g) + "\n")
        for _i, _st in enumerate(all_stems):
            _fh.write(_st + "," + ",".join(str(int(v)) for v in _cov[_i]) + "\n")
    print(" Wrote coverage table: %s" % _covfile)

# =============================================================================
#  FEMTIC observe.dat (one file, all stations; optional dummy VTF stations)
# =============================================================================
if OBSERVE:
    import femtic as fem

    if not os.path.isfile(SITE_DAT):
        sys.exit(" observe.dat: site list %s not found (mt_make_sitelist.py)! Exit." % SITE_DAT)
    if OBS_ORIGIN_METHOD is None and (OBS_ORIGIN_E is None or OBS_ORIGIN_N is None):
        sys.exit(" observe.dat: give OBS_ORIGIN_E/N or OBS_ORIGIN_METHOD! Exit.")

    # model-local positions [m] of all sites in site.dat: x = easting, y = northing
    # relative to the origin (fem.utm_to_model, as in the other femtic_* scripts)
    (_e0, _n0, _lat0, _lon0, _zone, _north,
     _site_xys, _) = fem.resolve_origin_and_sites(
        site_dat=SITE_DAT, origin_method=OBS_ORIGIN_METHOD,
        origin_e=OBS_ORIGIN_E, origin_n=OBS_ORIGIN_N,
        zone_override=OBS_UTM_ZONE_OVERRIDE, plot_sites=True)
    _xy = {str(n).lower(): (x, y) for n, x, y, _z in _site_xys}

    def _ascending(d):
        """Copy of a station dict with freq, Z, Z_err in ascending frequency."""
        o = np.argsort(np.asarray(d["freq"], dtype=float))
        out = dict(d)
        for k in ("freq", "Z", "Z_err"):
            if out.get(k) is not None:
                out[k] = np.asarray(out[k])[o]
        return out

    obs_list, _missing = [], []
    for d, stem in zip(all_data, all_stems):
        xy = _xy.get(stem.lower()) or _xy.get(str(d.get("station", "")).lower())
        if xy is None:
            _missing.append(stem)
            continue
        dd = _ascending(d)
        dd["station"] = stem.upper() if STAT_UPPER else stem    # same names as the output EDIs
        dd["x_m"], dd["y_m"] = float(xy[0]), float(xy[1])
        obs_list.append(dd)
    obs_list.sort(key=lambda d: str(d["station"]))

    if _missing:
        print("\n WARNING: no position in %s for %d station(s), not written to observe.dat: %s"
              % (SITE_DAT, len(_missing), ", ".join(_missing[:10]) + (" ..." if len(_missing) > 10 else "")))
    if not obs_list:
        sys.exit(" observe.dat: no station with a position! Exit.")

    # checks on what goes into the file
    if str(OBS_INVALID).lower() not in ("drop", "mark"):
        sys.exit(" OBS_INVALID must be 'drop' or 'mark'! Exit.")
    for d in obs_list:
        if str(d.get("ft_convention", "e-iwt")).lower() == "e+iwt":
            print(" WARNING: %s is stored as e+iwt; the observe.dat writer assumes e-iwt." % d["station"])
        Ze = d.get("Z_err")
        if Ze is None:
            print(" WARNING: %s has no Z errors; observe.dat gets zero errors (not used by FEMTIC)." % d["station"])
        else:
            _Ze = np.asarray(Ze)
            _nn = int(np.sum(np.isfinite(_Ze) & (_Ze < 0.0)))
            if _nn:
                # a variance (or standard deviation) below zero is not a valid error: the writer
                # clamps it to 0, and a component with an error <= 0 is not used by FEMTIC
                print(" WARNING: %s: %d of %d Z error value(s) are NEGATIVE; the writer sets them to 0, "
                      "so these components get SE = 0 ('drop') or %g ('mark') in observe.dat and are "
                      "not used.  Negative variances come from an earlier step, e.g. rotate_data of "
                      "data_proc.py before 2026-12-21 (errors rotated like a tensor); check the stages "
                      "before the output." % (d["station"], _nn, _Ze.size, OBS_INVALID_SE))
            if str(OBS_INVALID).lower() == "drop":
                _nz = int(np.sum(np.isfinite(_Ze) & (_Ze == 0.0)))
                if _nz:
                    print(" NOTE: %s: %d Z error value(s) are 0 (e.g. a component that is invalid at all "
                          "frequencies); written as 0, FEMTIC does not use these data." % (d["station"], _nz))

    _nxo = sum(int(np.sum(d.get("extrapolated", 0))) for d in obs_list)
    if _nxo:
        print(" NOTE: %d extrapolated value(s) are written to observe.dat like measured data."
              % _nxo)

    _off = int(OBS_DUMMY_ID_OFFSET)
    if OBS_DUMMY_VTF and _off < len(obs_list):
        _off = int(10 ** np.ceil(np.log10(len(obs_list) + 1)))
        print(" dummy ID offset raised to %d (more sites than OBS_DUMMY_ID_OFFSET)" % _off)

    _written = fem.edi_list_to_observe_dat(
        obs_list, OBSERVE_FILE,
        dummy_vtf=OBS_DUMMY_VTF, site_type=OBS_SITE_TYPE, dummy_id_offset=_off,
        id_map_file=OBSERVE_FILE.replace(".dat", "_ids.csv"),
        invalid=OBS_INVALID, invalid_se=OBS_INVALID_SE)

    _bad = [r for r in _written if r["n_dropped"] or r["n_marked"]]
    if _bad:
        print("\n Invalid data (OBS_INVALID = '%s'):" % str(OBS_INVALID).lower())
        for r in _bad:
            print("   %-20s %d frequencies left out, %d values written with error %g"
                  % (r["name"], r["n_dropped"], r["n_marked"], OBS_INVALID_SE))
    _skipped_obs = len(obs_list) - len(_written)
    if _skipped_obs:
        print(" WARNING: %d station(s) without any usable frequency are not in observe.dat."
              % _skipped_obs)

    print("\n Wrote FEMTIC observation file: %s" % OBSERVE_FILE)
    print("   %d MT stations%s; id <-> name table: %s"
          % (len(_written), " + %d dummy VTF stations" % len(_written) if OBS_DUMMY_VTF else "",
             OBSERVE_FILE.replace(".dat", "_ids.csv")))
    print("   model origin (UTM zone %s%s): E = %.1f m, N = %.1f m"
          % (_zone, "N" if _north else "S", _e0, _n0))
    if OBS_DUMMY_VTF:
        print("   set  OWNER_ELEMENT  -1  in control.dat (site type: %s)" % OBS_SITE_TYPE)

# =============================================================================
#  Delete sites / frequencies / data types from a data file (EDIT_DATA, EDIT_ONLY = False)
# =============================================================================
if EDIT_DATA:
    run_edit_stage()
