#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_ens_post.py — Ensemble postprocessing for FEMTIC

Collects all converged members of a FEMTIC ensemble (RTO, GST, or any
directory-based ensemble), computes summary statistics (mean, variance,
median, MAD, percentiles, inter-quantile spreads, the spread of the iter0
models and its ratio to the converged one, bootstrap variance, the
difference to the prior model),
optional ensemble sensitivity measures (per-member cumulative sensitivity,
SimRC) and the empirical covariance, and writes

  - the results ``.npz`` (``ENSEMBLE_RESULTS``): everything the plotting
    scripts need -- ensemble matrix, statistics, member list, best member,
    perturbed models, initial models and the reference model
    (``ENS_MODEL_SOURCE = "both"``, ``["all"]``, ...), and the nRMS table of
    all scanned members;
  - the nRMS table as CSV (``NRMS_CSV``);
  - the parameter summary ``femtic_ens_post_summary.md`` with the directory
    scan report.

Optionally (ENS_SUBSAMPLE_N) only N members drawn at random from the
accepted ones are used, e.g. to see how the statistics depend on the ensemble
size or to get a quick preview; everything (statistics, sensitivity, SimRC,
covariance, bootstrap, "best" member, .npz) then refers to the N drawn members
and the output names get a suffix, so the full results are not overwritten.

This script only COMPUTES.  It draws nothing.  The figures are made from the
results ``.npz`` by two plot scripts (each has its own user section) and by
one method of the quality-control script:

  femtic_ens_plot_slices.py  best-member and statistics slice panels
  femtic_ens_plot_bh.py      borehole profiles and heat maps
  femtic_data_misfit.py      method "nrms": nRMS histogram of all members
                             (the same script does the data-level checks)

so that styling, slices, vertical exaggeration, the reference model etc. can
be iterated in seconds without rescanning the member directories.  (The
former ``PLOT_ONLY`` mode of this script is gone: it is what these scripts
do.)  These are the "ens" scripts (quality control and ensemble summary
plots); plots of single models are the "mod" scripts, femtic_mod_plot_slice.py
and femtic_mod_plot_bh.py, which also take lists / globs of member directories.

References
----------
Bardsley, J. M.; Solonen, A.; Haario, H. & Laine, M.
    Randomize-Then-Optimize: a Method for Sampling from Posterior
    Distributions in Nonlinear Inverse Problems.
    SIAM J. Sci. Comp., 2014, 36, A1895-A1910.

Blatter, D.; Morzfeld, M.; Key, K. & Constable, S.
    Uncertainty quantification for regularized inversion of electromagnetic
    geophysical data. Part I: Motivation and Theory.
    Geophysical Journal International, doi:10.1093/gji/ggac241, 2022.

Blatter, D.; Morzfeld, M.; Key, K. & Constable, S.
    Uncertainty quantification for regularized inversion of electromagnetic
    geophysical data – Part II: application in 1-D and 2-D problems.
    Geophysical Journal International, doi:10.1093/gji/ggac242, 2022.

Suzuki, K.; Assessing inversion uncertainty from initial-model variability in
    3-D magnetotelluric inversion: Application to a geothermal field
    Journal of Applied Geophysics, 251, 106320
    doi:10.1016/j.jappgeo.2026.106320, 2026

Christiansen, A. V. & Auken, E.
    A global measure for depth of investigation.
    Geophysics, 2012, 77, WB171-WB177, doi:10.1190/geo2011-0393.1

Bobe, C.; Keller, J. & Van De Vijver, E.
    Sensitivity and depth of investigation from Monte Carlo ensemble
    statistics.
    Geophysical Prospecting, 2021, doi:10.1111/1365-2478.13068

@author: vrath
AI-assisted code (Claude, Anthropic; dates in the changelog): review before use in production.
Changelog: femtic_ens_post_changelog.md
"""


from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np

import sklearn.covariance
import scipy.sparse as scs

PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import femtic as fem
import util as utl
from version import versionstrg


rng = np.random.default_rng()
nan = np.nan

version, _ = versionstrg()
titstrng = utl.print_title(version=version, fname=__file__, out=False)
print(titstrng + "\n\n")

# ===========================================================================
# USER SECTION -- all user-set parameters below are UPPERCASE
# ===========================================================================
# ---------------------------------------------------------------------------
# Ensemble input
# ---------------------------------------------------------------------------
# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/ensemble_gst_0_reset-err/"
# ENSEMBLE_NAME = "annecy_gst_"
# #: Prefix used for .npz output keys and default file/figure names.
# #: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
# ENSEMBLE_PREFIX = "annecy_gst_0"

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/krafla2026/krafla_fine/krafla_ens_fine/"
# ENSEMBLE_DIR =  r"/media/vrath/LargeBack/Ensembles/krafla2026/krafla_ens/"
# ENSEMBLE_NAME = "krafla_rto_"
# #: Prefix used for .npz output keys and default file/figure names.
# #: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
# ENSEMBLE_PREFIX = "krafla_rto_ref"

ENSEMBLE_DIR =  r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_dual/"
ENSEMBLE_NAME = "ann_rto_dual"
#: Prefix used for .npz output keys and default file/figure names.
#: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
ENSEMBLE_PREFIX = "ann_rto_dual"

# ENSEMBLE_DIR =  r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_hom/"
# ENSEMBLE_NAME = "ann_rto_hom"
# #: Prefix used for .npz output keys and default file/figure names.
# #: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
# ENSEMBLE_PREFIX = "ann_rto_hom"

# ENSEMBLE_DIR =  r"/media/vrath/LargeBack/Ensembles/sabancaya2026/saba_rto/"
# ENSEMBLE_NAME = "sab_rto_"
# #: Prefix used for .npz output keys and default file/figure names.
# #: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
# ENSEMBLE_PREFIX = "sab_rto"

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/krafla2026/krafla_fine/krafla_ens_fine_paired/"
# ENSEMBLE_NAME = "kra_rto_"
# #: Prefix of femtic_ens_post.py's ENSEMBLE_PREFIX (including the suffix it adds
# #: for ENS_MODEL_SOURCE = "perturbed" or for a random subsample). It names the
# #: results file and the figures.
# ENSEMBLE_PREFIX = "kra_rto"



#: Expected member numbers as (first, last), inclusive, e.g. (0, 255) for 256
#: members named <ENSEMBLE_NAME>0 ... <ENSEMBLE_NAME>255. Only used by the
#: "Directory numbering" part of the scan report (parameter summary): numbers
#: in this range for which no directory was found are listed. None = the
#: range found in the names themselves (cannot show a missing first or last
#: member).
ENSEMBLE_INDEX_RANGE = None

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/misti2026/ensemble_gst_0/"
# ENSEMBLE_NAME = "misti_rnd_0_"
# #: Prefix used for .npz output keys and default file/figure names.
# #: e.g. "rto" → keys rto_ens, rto_avg, …  and file RTO_results.npz.
# ENSEMBLE_PREFIX = "misti_rnd_0"

# ---------------------------------------------------------------------------
# Which model of each member enters the ensemble
# ---------------------------------------------------------------------------
#: "converged" (default) -- the member's best-fit model,
#:     resistivity_block_iter<N>.dat (N = best-nRMS iteration from femtic.cnv).
#: "perturbed" -- the member's PERTURBED REFERENCE (the RTO prior draw)
#:     instead: the file ENS_PERTURBED_FILE inside the member directory. The
#:     whole run (mean, median, percentiles, covariance, slices, boreholes,
#:     heat maps, "best" panel) then describes the prior ensemble rather than
#:     the posterior one. Which members take part is unchanged: they are still
#:     chosen from the converged inversion (NRMS_MAX, ITER_FALLBACK, a block
#:     file must exist for the best iteration), so the prior and the converged
#:     ensemble are made of the SAME members and compare like for like; raise
#:     NRMS_MAX to include every member. "best" is still the best-nRMS member
#:     of the converged inversion. The perturbed models scatter around the base
#:     (unperturbed) reference. COMPUTE_SIMRC is switched off in this mode (it correlates the
#:     models with the converged responses); the sensitivities (COMPUTE_SENS)
#:     are those of the converged inversion and stay on.
#: "both" -- the run is the converged run (ENSEMBLE_PREFIX, statistics, slices,
#:     results .npz exactly as for "converged"), and each member's perturbed
#:     reference (ENS_PERTURBED_FILE) is loaded IN ADDITION. A member lacking
#:     ENS_PERTURBED_FILE is skipped. The perturbed models are stored in the
#:     results .npz (<P>_ens_perturbed); femtic_ens_plot_bh.py then draws every
#:     borehole for both ensembles on one common colour scale. Nothing else
#:     changes (statistics, slices, covariance are those of the converged run).
#: "initial" -- the member's INITIAL (starting) model, the file
#:     ENS_INITIAL_FILE (default resistivity_block_iter0.dat) inside the
#:     member directory. Written to the .npz as <P>_ens_initial (one row per
#:     member, same order as <P>_ens). Without "converged" the initial models
#:     are the run's ensemble (see below). A member lacking the file is
#:     skipped ("no_initial_file"). The file is the shared, unperturbed
#:     template (a symbolic link) unless the ensemble was prepared with
#:     MOD_PERTURB_ITER0, MOD_START_FROM_PERTURBED or MOD_ITER0_HOMOGENEOUS.
#: "reference" -- the unperturbed REFERENCE model (the base of the RTO draws):
#:     ONE model for the whole ensemble, read from ENS_REFERENCE_FILE (None =
#:     PRIOR_DIFF_FILE) and written to the .npz as <P>_reference. It is an
#:     add-on to at least one of the others. A file that cannot be read or
#:     has another model structure is reported and left out; the run goes on.
#: "all" -- "converged", "perturbed", "initial" and "reference".
#:
#: ENS_MODEL_SOURCE is one of the strings above ("both" = "converged" +
#: "perturbed", as before) or a LIST of them, in any order, e.g.
#:     ENS_MODEL_SOURCE = ["all"]
#:     ENS_MODEL_SOURCE = ["perturbed", "converged"]      # same as "both"
#:     ENS_MODEL_SOURCE = ["converged", "initial", "reference"]
#: Which models are the run's ENSEMBLE (<P>_ens: statistics, slices, boreholes,
#: covariance, "best" panel) is the first of "converged", "perturbed",
#: "initial" that is in the list; the other ones are stored next to it
#: (<P>_ens_perturbed, <P>_ens_initial, <P>_reference), row for row, and change
#: nothing else. Only a run whose ensemble is not the converged one gets a
#: suffix on ENSEMBLE_PREFIX (ENS_PERTURBED_SUFFIX / ENS_INITIAL_SUFFIX) and has
#: COMPUTE_SIMRC switched off. <P>_stored_models lists what the file holds.
ENS_MODEL_SOURCE = "all"  # str or list of "converged" | "perturbed" | "initial" | "reference" | "both" | "all"

#: File of the perturbed reference inside each member directory.
#: femtic_rto_prep.py writes the RTO draw to "referencemodel.dat" (a real
#: file per member). "resistivity_block_iter0.dat" holds the perturbed model
#: only if the ensemble was prepared with MOD_START_FROM_PERTURBED = True; else
#: it is a symbolic link to the shared, unperturbed template. A link, or a
#: set of identical members, is reported as a warning.
ENS_PERTURBED_FILE = "referencemodel.dat"

#: Appended to ENSEMBLE_PREFIX when the run's ensemble is the perturbed models
#: (ENS_MODEL_SOURCE = "perturbed", no "converged"), so that the
#: results .npz, nRMS table, figures and .npz keys of the two ensembles never
#: overwrite each other. Set the same ENS_MODEL_SOURCE in the plotting
#: scripts (they read it from the .npz and need no setting, but the file name
#: ENSEMBLE_RESULTS must match).
ENS_PERTURBED_SUFFIX = "_perturbed"

#: File of the INITIAL (starting) model inside each member directory
#: (ENS_MODEL_SOURCE with "initial"). femtic_rto_prep.py's MOD_ITER0_FILE.
ENS_INITIAL_FILE = "resistivity_block_iter0.dat"

#: Appended to ENSEMBLE_PREFIX when the run's ensemble is the initial models
#: (ENS_MODEL_SOURCE = "initial", or "initial" with "perturbed" but without
#: "converged"), like ENS_PERTURBED_SUFFIX.
ENS_INITIAL_SUFFIX = "_initial"

#: Block file of the unperturbed REFERENCE model (ENS_MODEL_SOURCE with
#: "reference"). None = PRIOR_DIFF_FILE, i.e. <ENSEMBLE_DIR>/templates/
#: referencemodel.dat, the base of the RTO draws. It must have the members'
#: mesh and free regions.
ENS_REFERENCE_FILE = None

#: The model kinds ENS_MODEL_SOURCE can name; "both" and "all" are shortcuts.
_ENS_KINDS = ("converged", "perturbed", "initial", "reference")


def _parse_model_sources(value):
    """Normalise ENS_MODEL_SOURCE: a string or a list of strings.

    Returns ``(sources, primary)``: ``sources`` = the kinds to load, a tuple in
    the order of _ENS_KINDS; ``primary`` = the kind whose models are the run's
    ensemble (<P>_ens): the first of "converged", "perturbed", "initial" that
    is in ``sources``. "both" = "converged" + "perturbed", "all" = every kind;
    case and blanks do not matter. Raises ValueError for an unknown name, an
    empty list, or "reference" without any ensemble to go with it.
    """
    items = [value] if isinstance(value, str) else None
    if items is None:
        try:
            items = list(value)
        except TypeError:
            items = [value]
    if not items:
        raise ValueError(
            "ENS_MODEL_SOURCE is empty: name at least one of "
            f"{list(_ENS_KINDS)}, or use 'both' / 'all'."
        )
    chosen = set()
    for item in items:
        if not isinstance(item, str):
            raise ValueError(
                f"ENS_MODEL_SOURCE={value!r}: every entry must be a string, "
                f"got {item!r}."
            )
        key = item.strip().lower()
        if key == "both":
            chosen.update(("converged", "perturbed"))
        elif key == "all":
            chosen.update(_ENS_KINDS)
        elif key in _ENS_KINDS:
            chosen.add(key)
        else:
            raise ValueError(
                f"ENS_MODEL_SOURCE={value!r}: unknown entry {item!r}; use "
                f"{list(_ENS_KINDS)}, 'both' or 'all' (a string or a list)."
            )
    sources = tuple(k for k in _ENS_KINDS if k in chosen)
    for primary in ("converged", "perturbed", "initial"):
        if primary in sources:
            return sources, primary
    raise ValueError(
        f"ENS_MODEL_SOURCE={value!r}: 'reference' is a single model and needs "
        f"an ensemble next to it; add 'converged', 'perturbed' or 'initial' "
        f"(or use 'all')."
    )


ENS_SOURCES, _ENS_SRC = _parse_model_sources(ENS_MODEL_SOURCE)
if (
    not ENS_PERTURBED_FILE
    or os.path.basename(ENS_PERTURBED_FILE) != ENS_PERTURBED_FILE
):
    raise ValueError(
        f"ENS_PERTURBED_FILE={ENS_PERTURBED_FILE!r}: give a file name inside the "
        f"member directory, without a path."
    )
if "initial" in ENS_SOURCES and (
    not ENS_INITIAL_FILE or os.path.basename(ENS_INITIAL_FILE) != ENS_INITIAL_FILE
):
    raise ValueError(
        f"ENS_INITIAL_FILE={ENS_INITIAL_FILE!r}: give a file name inside the "
        f"member directory, without a path."
    )
#: _ENS_SRC = which model the rows of the run's ensemble are ("converged",
#: "perturbed" or "initial"). The plotting scripts read the same information
#: from the .npz (<P>_model_source). The other kinds of ENS_SOURCES are stored
#: next to it: _LOAD_* = the file is read of every member, _EXTRA_* = it is
#: stored as its own matrix (<P>_ens_perturbed, <P>_ens_initial).
_LOAD_PERT = "perturbed" in ENS_SOURCES
_LOAD_INIT = "initial" in ENS_SOURCES
_LOAD_REF = "reference" in ENS_SOURCES
_EXTRA_PERT = _LOAD_PERT and _ENS_SRC != "perturbed"
_EXTRA_INIT = _LOAD_INIT and _ENS_SRC != "initial"
if _ENS_SRC == "perturbed":
    ENSEMBLE_PREFIX = ENSEMBLE_PREFIX + ENS_PERTURBED_SUFFIX
elif _ENS_SRC == "initial":
    ENSEMBLE_PREFIX = ENSEMBLE_PREFIX + ENS_INITIAL_SUFFIX

#: Name of the FEMTIC convergence file inside each ensemble member
#: directory. A single name or a list of candidates (first existing wins),
#: e.g. CNV_FILE = ["femtic.cnv", "femtic_run2.cnv"].
CNV_FILE = ["femtic.cnv", "FEMTIC-DABIC.cnv"]

#: Maximum normalised RMS accepted from the convergence file (CNV_FILE).
NRMS_MAX =2.0

#: A member's model is taken from its best-nRMS iteration N
#: (resistivity_block_iter<N>.dat). If that file does not exist (FEMTIC wrote
#: no block file for that iteration), True = use the best iteration that does
#: have a block file instead -- in practice usually N-1: the iteration > 0
#: with the lowest nRMS among those with a file (ties: the lower iteration),
#: and NRMS_MAX is then applied to ITS nRMS. The member enters with that
#: iteration's nRMS and model (also for its sensitivity file), is reported in
#: the log, and has status "accepted_fallback" in NRMS_CSV. If no such
#: iteration exists or its nRMS exceeds NRMS_MAX, the member is skipped as
#: "no_model_file". False = skip it without looking for another iteration.
ITER_FALLBACK = True


# ---------------------------------------------------------------------------
# Random subsample of the ensemble
# ---------------------------------------------------------------------------
#: None (default) = use all accepted members. An integer N = draw N members at
#: random, without replacement, from the ACCEPTED members (those that passed
#: NRMS_MAX / ITER_FALLBACK and have a model file, see above) and compute
#: everything from these N only: statistics, sensitivity, SimRC, covariance,
#: bootstrap, the "best" member (= best nRMS within the draw) and the results
#: .npz. The scan still reads all accepted members once; switch off
#: COMPUTE_SENS / COMPUTE_SIMRC for a fast run. N >= number of accepted
#: members: all are used. The rows drawn are stored in the .npz
#: (<P>_subsample_idx, indices into the accepted members in scan order), so a
#: draw with ENS_SUBSAMPLE_SEED = None can be reproduced afterwards.
ENS_SUBSAMPLE_N = 100

# if ENS_SUBSAMPLE_N is None:
#     ENS_SUBSAMPLE_N = 999
    
#: Appended to ENSEMBLE_PREFIX when a draw is made (ENS_SUBSAMPLE_N not None),
#: so that the .npz, nRMS table and keys of the subsample never overwrite
#: those of the full ensemble. May contain {n} (= ENS_SUBSAMPLE_N) and {seed}
#: (= ENS_SUBSAMPLE_SEED), e.g. "_sub{n}_s{seed}".
ENS_SUBSAMPLE_SUFFIX = "_sub{n}a"
#: Seed of the draw. None = fresh OS entropy (a different draw each run); an
#: int = reproducible draw.
ENS_SUBSAMPLE_SEED = None



if ENS_SUBSAMPLE_N is not None:
    if int(ENS_SUBSAMPLE_N) != ENS_SUBSAMPLE_N or ENS_SUBSAMPLE_N < 1:
        raise ValueError(
            f"ENS_SUBSAMPLE_N={ENS_SUBSAMPLE_N!r}: use None or an integer >= 1."
        )
    ENS_SUBSAMPLE_N = int(ENS_SUBSAMPLE_N)
    ENSEMBLE_PREFIX = ENSEMBLE_PREFIX + ENS_SUBSAMPLE_SUFFIX.format(
        n=ENS_SUBSAMPLE_N, seed=ENS_SUBSAMPLE_SEED
    )

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
#: Percentile levels. Default: 2-σ / 1-σ normal-equivalent.
PERCENTILES = [2.3, 15.9, 50.0, 84.1, 97.7]

#: Percentile-pair differences to compute as extra spread statistics, e.g.
#: (15.9, 84.1) -> the 1-sigma-equivalent interquantile range
#: |P84.1 - P15.9|ᵢ per free parameter (an outlier-robust alternative to
#: VAR/MAD). (2.3, 97.7) similarly gives the 2-sigma-equivalent range.
#: Each value in a pair must also appear in PERCENTILES. Stored in the
#: .npz as f"{P}_qdiff_<lo>_<hi>" and available for the statistics panels of
#: femtic_ens_plot_slices.py (MOD_STATS_WHAT) under the same key.
QDIFF_PAIRS = [(15.9, 84.1), (2.3, 97.7)]

#: Spread of the iter0 models, and its ratio to the converged ones. The
#: iter0 models are the members' perturbed references (ENS_PERTURBED_FILE:
#: the RTO prior draw), the converged ones are <P>_ens (iterX = the best-nRMS
#: iteration of each member). For every QDIFF_PAIRS entry two keys are stored:
#:   <P>_qdiff0_<lo>_<hi>  |P_hi - P_lo| of the iter0 models, log10(Ohm.m)
#:   <P>_qratio_<lo>_<hi>  <P>_qdiff_<lo>_<hi> / <P>_qdiff0_<lo>_<hi>
#: A ratio < 1 means that the data narrowed the ensemble at that block, ~1
#: that the prior is what is left. Needs "converged" and "perturbed" in
#: ENS_MODEL_SOURCE (the iter0 and the converged models of the same
#: members, e.g. "both"); otherwise a message
#: and no keys, never an error. If ENS_PERTURBED_FILE is a symbolic link or
#: the members are identical, the iter0 spread is zero and the ratio NaN.
COMPUTE_QDIFF_ITER0 = True

#: The ratio is NaN where the iter0 spread is not larger than this
#: [log10(Ohm.m)] (no division by zero or by rounding noise).
QRATIO_MIN_ITER0 = 1.0e-6

# ---------------------------------------------------------------------------
# Difference to the prior model
# ---------------------------------------------------------------------------
#: Store <P>_diff_prior = model(ens) - model(prior): per free parameter, in
#: log10(Ohm.m), SIGNED (> 0: the ensemble is more resistive than the prior;
#: the size alone is abs() of it, taken in the plotting script, which offers
#: it as "abs_diff_prior"). Also stored: <P>_prior (the prior model, log10)
#: and <P>_diff_prior_info (the choices below, as text). A prior that cannot
#: be used gives a message and no keys, never an error.
COMPUTE_PRIOR_DIFF = True

#: model(ens): the "mean" (default) or the "median" of the models of this run
#: (the converged models, or the perturbed / initial ones when ENS_MODEL_SOURCE
#: has no "converged").
PRIOR_DIFF_STAT = "median"

#: model(prior):
#:   "reference" -- the unperturbed prior (reference) model: the block file
#:       PRIOR_DIFF_FILE, the base of the RTO draws. It must have the mesh
#:       and free regions of the members, else a message and no difference.
#:   "perturbed" -- the same statistic (PRIOR_DIFF_STAT) of the members'
#:       perturbed references ENS_PERTURBED_FILE: the prior ENSEMBLE of the
#:       same members. Needs "converged" and "perturbed" in ENS_MODEL_SOURCE; it differs from the
#:       reference by the sampling noise of the draws.
#:   "auto" (default) -- "reference" if PRIOR_DIFF_FILE can be used, else
#:       "perturbed" if the run has the perturbed models, else no difference.
#: What was used is printed and stored in <P>_diff_prior_info.
PRIOR_DIFF_SOURCE = "auto"
#: Block file of the unperturbed prior model ("reference" / "auto").
PRIOR_DIFF_FILE = os.path.join(ENSEMBLE_DIR, "templates", "referencemodel.dat")

if PRIOR_DIFF_STAT not in ("mean", "median"):
    raise ValueError(
        f"PRIOR_DIFF_STAT={PRIOR_DIFF_STAT!r}: use 'mean' or 'median'."
    )
if PRIOR_DIFF_SOURCE not in ("auto", "reference", "perturbed"):
    raise ValueError(
        f"PRIOR_DIFF_SOURCE={PRIOR_DIFF_SOURCE!r}: use 'auto', 'reference' "
        f"or 'perturbed'."
    )

# ---------------------------------------------------------------------------
# Sensitivity statistics
# ---------------------------------------------------------------------------
# Low ensemble spread (small VAR/ERR/MAD above) can mean either that the
# data genuinely constrain a cell, or that regularisation collapsed a
# null-space cell regardless of the data -- the two are indistinguishable
# from spread alone. This section adds two independent, ensemble-level
# sensitivity diagnostics to disambiguate them:
#
#   (1) SENS_*   -- per-member linearised cumulative sensitivity
#                   (Christiansen & Auken, 2012, Geophysics 77, WB171,
#                   doi:10.1190/geo2011-0393.1), read from each accepted
#                   member's results_iter<numit>.h5 via
#                   fem.read_h5_sensitivity() -- FEMTIC writes this
#                   precomputed, at /model/sensitivity/{raw,volume_normalised},
#                   whenever sensitivity was computed for that iteration, so
#                   no Jacobian assembly is needed here -- then aggregated
#                   (mean, median, min, max, std) across the ensemble instead
#                   of trusting a single member's linearisation.
#   (2) SIMRC_*  -- ensemble-native "SimRC" sensitivity (Bobe, Keller &
#                   Van De Vijver, 2021, Geophysical Prospecting,
#                   doi:10.1111/1365-2478.13068): regression-coefficient
#                   and correlation between the model ensemble
#                   (ens_matrix, already collected above) and a forward-
#                   response ensemble read from /data/data (cal_re/cal_im)
#                   of the same results_iter<numit>.h5. Needs no Jacobian, and
#                   -- being built from the finite ensemble spread rather
#                   than an infinitesimal derivative -- remains valid
#                   even where the problem is locally nonlinear.
#
# Either block can be disabled independently; each degrades gracefully
# (printed warning, keys omitted from the .npz) if its required files are
# missing for some or all members.

# --- (1) Per-member Jacobian-based cumulative sensitivity -------------------
#: Set False to skip entirely (no results_iterX.h5 files available yet).
COMPUTE_SENS = True

#: Per-member HDF5 file, relative to each ensemble-member run directory,
#: with "{numit}" substituted by that member's best (accepted) iteration
#: number -- i.e. the same iteration whose resistivity block was used to
#: build ens_matrix above.
#:
#: This is FEMTIC's current (settled 2026-09-13) merged output file --
#: model + data + distortion as sibling /model, /data, /distortion groups
#: in one HDF5 file per iteration, replacing the older separate
#: model_iterX.h5/data_iterX.h5 pair. Older ensemble runs predating this
#: change are not supported by this script; rerun those inversions with a
#: current FEMTIC build if their sensitivity is needed here.
SENS_H5_PATTERN = "results_iter{numit}.h5"

#: See fem.read_h5_sensitivity() for the full lookup rules. group=None
#: tries the file root, then falls back to "model/sensitivity"
#: automatically -- FEMTIC's real location for these datasets in
#: results_iterX.h5 -- so no group override is normally needed.
SENS_H5_GROUP = None

#: Which of FEMTIC's two precomputed per-block sensitivity datasets to read,
#: aggregate and store:
#:   "raw"                -- sum|J[:,block]| across all data rows (Ohm.m
#:                            units follow the model parameterisation)
#:   "volume_normalised"  -- the above divided by block volume (m^-3),
#:                            i.e. sensitivity density
#:                            ("volume_normalized" is accepted as well)
#:   "both"               -- both of them, each normalised and stored as
#:                            described below
#: The dataset names are passed on as fem.read_h5_sensitivity()'s
#: cumsens_key.
#:
#: Key names in the .npz: with a single kind the keys are the plain
#: <P>_sens_<stat> (e.g. <P>_sens_mean, <P>_sens_cv). With "both" every key
#: carries a suffix naming its kind, so that the two sets cannot be
#: confused:
#:   "_cum"  raw (cumulative sum|J|):   <P>_sens_mean_cum, <P>_sens_cv_cum
#:   "_vn"   volume_normalised:         <P>_sens_mean_vn,  <P>_sens_cv_vn
#: (The same suffixes are the panel names of femtic_ens_plot_slices.py:
#: "sens_mean_vn", ...). Which kinds a file holds is recorded in
#: <P>_sensitivity_kinds / <P>_sensitivity_key_suffixes.
#: With "both" a member counts only if BOTH datasets can be read and
#: mapped to the free parameters, so that the two sets rest on the same
#: members.
SENS_KIND = "both"
_SENS_KIND_SPELLING = {"volume_normalized": "volume_normalised"}
_sens_kind = _SENS_KIND_SPELLING.get(SENS_KIND, SENS_KIND)
assert _sens_kind in (
    "both",
    "raw",
    "volume_normalised",
), (
    f"SENS_KIND must be 'both', 'raw' or 'volume_normalised', "
    f"got {SENS_KIND!r}"
)
#: HDF5 dataset names (kinds) read for every member, in this order.
_SENS_KINDS = (
    ("raw", "volume_normalised") if _sens_kind == "both" else (_sens_kind,)
)
#: Key suffix per kind; used only if more than one kind is stored.
_SENS_KIND_SUFFIX = {"raw": "_cum", "volume_normalised": "_vn"}

#: Also store the volume of every free block (m^3) as <P>_cell_volume, in
#: the order of <P>_ens. FEMTIC does not write block volumes; they are
#: summed from the mesh inside the first usable member's results_iter<N>.h5
#: (fem.read_h5_block_volumes(); the mesh is the same for all members, like
#: the region table already assumed here). Needs COMPUTE_SENS (it takes the
#: file and the block-to-free mapping from the sensitivity read); a file
#: without sensitivity or mesh is reported and the key is omitted. With both
#: sensitivity datasets in the file, the mesh volumes are checked against
#: raw / volume_normalised (printed).
SENS_STORE_VOLUMES = True

#: FEMTIC's per-block sensitivity in results_iterX.h5 (whichever SENS_KIND
#: dataset is used) is NOT normalised to anything -- confirmed against an
#: actual results_iterX.h5 (raw min/max did not peak at 1); the raw kind is
#: in the units of sum|J| and ranges far above 1, the volume-normalised one
#: is a density per m^3. Per kind, the statistics across the ensemble are
#: therefore taken of the sensitivity as it is (members equally weighted;
#: a member with a larger absolute sensitivity counts more, as in a plain
#: ensemble mean), and
#:
#:   mean, median, min, max, std   each is divided by ITS OWN max over the
#:                                 free blocks, right before it is stored,
#:                                 and stored as log10 -- so every one of
#:                                 them peaks at exactly 0 (value 1);
#:   cv = std / mean               a ratio, stored as it is (linear).
#:
#: What was divided out is stored too: <P>_sensitivity_native_range
#: (n_kinds, 5, 2) = native [min, max] of mean / median / min / max / std
#: over the free blocks (names in <P>_sensitivity_range_stats; rows follow
#: <P>_sensitivity_kinds), so the native value of a stored key is
#: 10**key * max. Because every statistic has its own divisor, comparing two
#: of them (e.g. max against mean) needs the stored ranges.
#:
#: Older files have two such normalisations side by side, "_na" (each
#: member divided by its own max, then aggregated) and "_an" (aggregated,
#: then divided by the max of the mean) plus "mean_raw" in native units;
#: those were dropped on 2026-11-15 (c). The "_an" keys correspond to the
#: keys below, except that they shared ONE divisor (the max of the mean),
#: which let max_an and std_an exceed 1.

#: Jacobian/error dataset names, used only if SENS_KIND's dataset is not
#: found in results_iter{numit}.h5 (e.g. sensitivity was disabled for that
#: iteration in control.dat). These never resolve against results_iterX.h5
#: in practice (the raw Jacobian only exists in the separate, fixed-name
#: jacobian.h5 -- which holds an arbitrary, possibly different iteration,
#: and is deliberately NOT consulted here): a missing SENS_KIND dataset
#: therefore falls straight through to "not found", and that member is
#: skipped for sensitivity with a printed warning -- see the COMPUTE_SENS
#: loop below. Left in place only because fem.read_h5_sensitivity() always
#: takes these arguments; do not point them at jacobian.h5.
SENS_JACOBIAN_KEY = "jacobian"
SENS_ERROR_KEY = "data_errors"  # None to disable error-weighting

#: The sensitivity statistics (sens_mean/_median/_min/_max/_std) and the
#: SimRC sums (simrc_coef/_corr) are strictly positive and span many
#: decades, so they are converted to log10 right after normalisation -- in
#: memory, in the .npz, in the plotted block files, and in MOD_ALPHA_SOURCE
#: expressions of femtic_ens_plot_slices.py (e.g. "sens_median > -3." means
#: "median sensitivity above 1e-3 of its own maximum"). Values <= 0 (e.g. a
#: cell with exactly zero sensitivity) become NaN. sens_cv is a ratio and
#: stays linear.

# --- (2) Ensemble-native SimRC sensitivity ----------------------------------
#: Set False to skip entirely.
#: The forward responses are read from the same per-member
#: results_iter{numit}.h5 as the sensitivity (SENS_H5_PATTERN, best-nRMS
#: iteration), group /data/data: calculated values cal_re/cal_im, with
#: re_err/im_err for weighting. One data column per real part, plus one per
#: imaginary part for complex datatypes (MT, HTF, VTF, NMT, NMT2); the
#: imaginary part of real-valued datatypes (APP_RES_AND_PHS, PT,
#: NMT2_APP_RES_AND_PHS) is dropped, as are columns with error <= 0. The
#: data composition (datatype, site, frequency, component) must match the
#: first member's; members with missing calculated values (NaN) are skipped.
COMPUTE_SIMRC = True

#: Divide every data column by its error (from the first usable member),
#: making the regression coefficients dimensionless so that |coef| sums
#: over mixed datatypes (impedance, tipper, rho/phase) are meaningful.
#: The correlation measure (simrc_corr) is unaffected by this scaling.
SIMRC_ERR_WEIGHT = True

#: Number of data columns processed per chunk when accumulating the
#: (n_data, n_free) cross-covariance between the data and model
#: ensembles -- bounds peak memory to O(SIMRC_CHUNK * n_free) instead of
#: forming the full cross-covariance matrix at once.
SIMRC_CHUNK = 200

if _ENS_SRC != "converged" and COMPUTE_SIMRC:
    print(
        f"ENS_MODEL_SOURCE = {list(ENS_SOURCES)}: the ensemble is made of the "
        f"{_ENS_SRC} models; COMPUTE_SIMRC switched off (it would correlate "
        f"them with the converged responses)."
    )
    COMPUTE_SIMRC = False

# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------
#: Set False to skip covariance estimation entirely.  Mean/var/median/MAD/
#: percentiles are unaffected — only the *_cov* /
#: *_cov_eigval* / *_cov_eigvec* keys are omitted from the .npz output.
#: Skipping is worthwhile whenever the covariance itself isn't needed
#: downstream (e.g. plain ensemble statistics runs), since it is by far
#: the most expensive step for large meshes.
COMPUTE_COV = True

#: "full"     — dense empirical covariance (n_free x n_free) via
#:              sklearn.covariance.empirical_covariance.  Cost
#:              O(n_free^2 * n_members) time, O(n_free^2) memory — fine
#:              for a few thousand free parameters, prohibitive beyond
#:              that (e.g. n_free=1e5 -> 80 GB just to store it).
#: "low_rank" — thin SVD of the centred ensemble matrix instead.  Since
#:              the empirical covariance of n_members samples has rank
#:              <= n_members-1, this is an *exact* factorisation (not an
#:              approximation) whenever n_members << n_free, which is the
#:              usual case here.  Cost drops to
#:              O(n_members^2 * n_free) time and O(n_members * n_free)
#:              memory — orders of magnitude cheaper.  Stores
#:              f"{P}_cov_eigval" (r,) and f"{P}_cov_eigvec" (n_free, r)
#:              with r = n_members instead of a dense f"{P}_cov"; the
#:              full covariance can be reconstructed exactly as
#:              eigvec @ diag(eigval) @ eigvec.T.  Same spirit as the
#:              randomized-SVD-on-R approach used for low-rank prior
#:              sampling in ensembles.py.
COV_METHOD = "low_rank"

#: Sparsify the dense covariance (COV_METHOD="full" only). Ignored for
#: "low_rank", which is already a compact factorisation.
SPARSIFY = True
SPARSE_THRESH = 1.0e-8  # relative threshold for zeroing small entries

# ---------------------------------------------------------------------------
# Bootstrap variance estimation (optional, alternative to the plug-in VAR)
# ---------------------------------------------------------------------------
#: Direct/plug-in variance (np.var(ens_matrix, axis=0, ddof=1)) uses each
#: member exactly once. When N_members is small (order 30-100, typical for
#: RTO/GST ensembles), that single estimate can be noisy. Setting
#: BOOTSTRAP_VAR=True adds an alternative: resample the N_members members
#: with replacement BOOTSTRAP_N times, compute the plug-in variance of each
#: resample, and report the mean across resamples (a smoothed, generally
#: more stable estimate) together with its own bootstrap standard error --
#: i.e. how noisy the variance estimate itself is. This does not replace
#: VAR; both are computed and saved side by side.
BOOTSTRAP_VAR = True
BOOTSTRAP_N = 500  # number of bootstrap resamples
BOOTSTRAP_SEED = None  # None = fresh OS entropy; int = reproducible

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
#: Directory for ALL outputs: the results .npz and the nRMS table. The plotting
#: scripts (femtic_ens_plot_*.py) read the .npz from here and write their
#: figures here by default. Created if missing. Absolute path, or build it from
#: ENSEMBLE_DIR (default: <ENSEMBLE_DIR>/results/).

RESULTS_DIR = os.path.join(ENSEMBLE_DIR, "results") + os.sep

ENSEMBLE_RESULTS = RESULTS_DIR + (ENSEMBLE_PREFIX  #.upper() 
                                  + "_results" 
                                  + ".npz")

#: Per-member best nRMS table (CSV): member, best iteration, nRMS, status
#: ("accepted", "accepted_fallback" (see ITER_FALLBACK), "accepted_not_drawn"
#: (accepted but not in the random draw, see ENS_SUBSAMPLE_N), "rejected_nrms_max",
#: "no_model_file", and with "perturbed" / "initial" in ENS_MODEL_SOURCE also
#: "no_perturbed_file" / "no_initial_file"). Always written; the same table is stored in the
#: results .npz (<P>_nrms_table) for femtic_data_misfit.py (method "nrms").
NRMS_CSV = RESULTS_DIR + ENSEMBLE_PREFIX + "_nrms.csv"

# ---------------------------------------------------------------------------
# Block-file reading
# ---------------------------------------------------------------------------
#: Ocean flag handed to the resistivity-block reader (must match the inversion
#: setup); None = automatic.
MOD_OCEAN = None

# ---------------------------------------------------------------------------
# Verbose output
# ---------------------------------------------------------------------------
OUT = True


# ===========================================================================
# Helpers
# ===========================================================================


def _bootstrap_variance(
    ens_matrix: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    out: bool = True,
):
    """Bootstrap estimate of per-free-parameter variance across members.

    Resamples the N_members ensemble members with replacement ``n_boot``
    times; each replicate's variance is computed the same way as the
    plug-in estimator (``np.var(replicate, axis=0)``, ddof=0, matching
    ``ens_var`` elsewhere in this script). The bootstrap variance estimate
    is the mean of these ``n_boot`` replicate variances -- generally a
    smoother, more stable estimate than the single plug-in value when
    N_members is small (order 30-100, typical for RTO/GST ensembles).

    Memory use is O(n_free), independent of n_boot: running sums are
    accumulated one bootstrap replicate at a time rather than storing the
    full (n_boot, n_free) array of replicate variances (which would be
    prohibitively large for big meshes, e.g. n_boot=500 x n_free=1e5 x
    8 bytes = 400 MB, worse for larger meshes).

    Parameters
    ----------
    ens_matrix : ndarray, shape (n_members, n_free)
        Stacked ensemble in log10(rho).
    n_boot : int
        Number of bootstrap resamples.
    rng : numpy.random.Generator
        Random generator driving the resampling (pass a seeded one via
        BOOTSTRAP_SEED for reproducibility).
    out : bool
        Print progress every ~10% of resamples.

    Returns
    -------
    var_boot : ndarray, shape (n_free,)
        Mean plug-in variance across the n_boot bootstrap replicates.
    var_boot_se : ndarray, shape (n_free,)
        Bootstrap standard error of var_boot itself (spread of the
        replicate variances around their mean) -- a diagnostic of how
        noisy the variance estimate is, not a spread statistic of the
        model directly.
    """
    n_members, n_free = ens_matrix.shape
    sum_v = np.zeros(n_free)
    sum_v2 = np.zeros(n_free)
    _report_every = max(n_boot // 10, 1)
    for _b in range(n_boot):
        _idx = rng.integers(0, n_members, size=n_members)
        _v = np.var(ens_matrix[_idx], axis=0)  # ddof=0, matches ens_var
        sum_v += _v
        sum_v2 += _v * _v
        if out and ((_b + 1) % _report_every == 0 or _b == n_boot - 1):
            print(f"  bootstrap {_b + 1}/{n_boot}")
    var_boot = sum_v / n_boot
    var_boot_se = np.sqrt(np.maximum(sum_v2 / n_boot - var_boot**2, 0.0))
    return var_boot, var_boot_se


def _iter0_spread_ratio(
    qdiff_x: dict,
    ens_0: np.ndarray,
    pairs,
    min_spread: float = 1.0e-6,
):
    """Spread of the iter0 models and its ratio to the converged spread.

    For every pair (lo, hi) of ``pairs`` whose converged spread
    ``qdiff_<lo>_<hi>`` is in ``qdiff_x`` (pairs that were skipped because
    their levels are not in PERCENTILES are skipped here too):

    * ``qdiff0_<lo>_<hi>`` = |P_hi - P_lo| of the rows of ``ens_0``, the same
      percentile estimate (``numpy.percentile`` over the members, linear
      interpolation) as the converged one, so both are comparable;
    * ``qratio_<lo>_<hi>`` = ``qdiff_x[qdiff_<lo>_<hi>] / qdiff0``, NaN where
      ``qdiff0 <= min_spread`` or one of the two is not finite.

    Parameters
    ----------
    qdiff_x : dict
        ``ens_qdiff`` of the converged ensemble: key -> (n_free,) array.
    ens_0 : ndarray, shape (n_members, n_free)
        iter0 models of the same members, log10(rho).
    pairs : sequence of (lo, hi)
        QDIFF_PAIRS.
    min_spread : float
        Smallest iter0 spread that is divided by.

    Returns
    -------
    qdiff0, qratio : dict
        key ("qdiff0_15_9_84_1", "qratio_15_9_84_1", ...) -> (n_free,) array.
    """
    ens_0 = np.asarray(ens_0, dtype=float)
    qdiff0, qratio = {}, {}
    for lo, hi in pairs:
        sfx = f"{lo:g}_{hi:g}".replace(".", "_")
        kx = f"qdiff_{sfx}"
        if kx not in qdiff_x:
            continue
        p_lo, p_hi = np.percentile(ens_0, [lo, hi], axis=0)
        d0 = np.abs(p_hi - p_lo)
        dx = np.asarray(qdiff_x[kx], dtype=float)
        if dx.shape != d0.shape:
            raise ValueError(
                f"{kx} has {dx.shape[0]} free parameters, the iter0 models "
                f"{d0.shape[0]}"
            )
        ok = np.isfinite(d0) & np.isfinite(dx) & (d0 > min_spread)
        ratio = np.full(d0.shape, np.nan)
        ratio[ok] = dx[ok] / d0[ok]
        qdiff0[f"qdiff0_{sfx}"] = d0
        qratio[f"qratio_{sfx}"] = ratio
    return qdiff0, qratio


def _log10_pos(x):
    """log10 of a strictly positive array; values <= 0 or non-finite -> NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x) & (x > 0.0)
    out[ok] = np.log10(x[ok])
    return out


def _sens_block_order(sens_h5, n):
    """Region index of each sensitivity entry, from /model/blocks["blockID"].

    Returns None when blockID is simply 0..n-1 (or cannot be read), else
    the blockID array to scatter by. Read once (same mesh for all members).
    """
    try:
        import h5py

        with h5py.File(sens_h5, "r") as h5:
            ids = np.asarray(h5["model/blocks"]["blockID"][()], dtype=int)
    except Exception as e:  # schema/h5py issues: warn only
        print(
            f"    COMPUTE_SENS: could not read model/blocks/blockID "
            f"({type(e).__name__}: {e}) — assuming block order == region order."
        )
        return None
    if ids.shape[0] != n:
        print(
            f"    COMPUTE_SENS: blockID length {ids.shape[0]} != {n} — "
            f"assuming block order == region order."
        )
        return None
    if np.array_equal(ids, np.arange(n)):
        print(
            f"    COMPUTE_SENS: blockID == 0..{n-1} — block order == region order (verified)."
        )
        return None
    if np.array_equal(np.sort(ids), np.arange(n)):
        print(
            f"    COMPUTE_SENS: blockID is a permutation of 0..{n-1} — reordering."
        )
        return ids
    print(
        f"    COMPUTE_SENS: blockID not a permutation of 0..{n-1} "
        f"(min {ids.min()}, max {ids.max()}) — assuming block order == region order."
    )
    return None


_SENS_MAP = {}  # cached once: nreg, free_idx, chosen mapping (see below)


def _sens_to_free(sens_vec, block_file, sens_h5=None):
    """Reduce a FEMTIC sensitivity vector to the free-parameter vector.

    FEMTIC writes /model/sensitivity/* with one entry per resistivity
    block (region), including fixed ones (air, ocean, flagged blocks),
    while read_model() returns free regions only. Region layout and flags
    are identical across the ensemble, so they are read once (from the
    first member's block file) and the mapping is chosen by length:
        len == n_free   -> used as is
        len == nreg     -> sens[free_idx]        (all regions, incl. air)
        len == nreg - 1 -> sens[free_idx - 1]    (all regions except air)
    If ``sens_h5`` is given, /model/blocks["blockID"] is checked once; a
    permuted order is undone before mapping (identity: nothing to do).
    Returns None if no mapping fits.
    """
    if not _SENS_MAP:
        st = fem._read_resistivity_block_struct(
            block_file, ocean=MOD_OCEAN, out=False
        )
        _SENS_MAP["nreg"] = int(st["nreg"])
        _SENS_MAP["free_idx"] = np.asarray(st["free_idx"], dtype=int)
    nreg, free_idx = _SENS_MAP["nreg"], _SENS_MAP["free_idx"]
    n = sens_vec.shape[0]
    if sens_h5 is not None and "order" not in _SENS_MAP:
        _SENS_MAP["order"] = _sens_block_order(sens_h5, n)
    _order = _SENS_MAP.get("order")
    if _order is not None and _order.shape[0] == n:
        _tmp = np.empty_like(sens_vec)
        _tmp[_order] = sens_vec  # entry k belongs to region blockID[k]
        sens_vec = _tmp
    if n == free_idx.size:
        how, out_vec = "free only", sens_vec
    elif n == nreg:
        how, out_vec = "all regions -> free_idx", sens_vec[free_idx]
    elif n == nreg - 1:
        how, out_vec = "all but air -> free_idx-1", sens_vec[free_idx - 1]
    else:
        return None
    if _SENS_MAP.get("how") != how:
        _SENS_MAP["how"] = how
        print(
            f"    COMPUTE_SENS: sensitivity length {n}, nreg={nreg}, "
            f"n_free={free_idx.size} -> mapping '{how}'."
        )
    return out_vec


#: FEMTIC datatype codes whose values are real (cal_im == 0 by design).
_REAL_DATATYPES = {1, 4, 7}  # APP_RES_AND_PHS, PT, NMT2_APP_RES_AND_PHS


def _simrc_columns(rows):
    """Calculated-data vector, composition key and errors from /data/data.

    Returns (d_cal, manifest, d_err): real parts for all rows, then
    imaginary parts for complex datatypes; columns with error <= 0 or
    non-finite error are dropped. ``manifest`` is a bytes key over
    (datatype, site_id, freq, component) plus the column selection, used
    to check that all members share the same data layout.
    """
    if rows.size == 0:
        raise ValueError("no data rows in /data/data")
    if "cal_re" not in rows.dtype.names:
        raise KeyError("no cal_re/cal_im in /data/data (pre-2026-09-13 file)")
    dt = np.asarray(rows["datatype"], dtype=int)
    re_err = np.asarray(rows["re_err"], dtype=float)
    im_err = np.asarray(rows["im_err"], dtype=float)
    keep_re = np.isfinite(re_err) & (re_err > 0.0)
    keep_im = (
        ~np.isin(dt, list(_REAL_DATATYPES))
        & np.isfinite(im_err)
        & (im_err > 0.0)
    )
    d_cal = np.concatenate(
        [
            np.asarray(rows["cal_re"], dtype=float)[keep_re],
            np.asarray(rows["cal_im"], dtype=float)[keep_im],
        ]
    )
    d_err = np.concatenate([re_err[keep_re], im_err[keep_im]])
    key = np.rec.fromarrays(
        [
            dt,
            np.asarray(rows["site_id"], dtype=int),
            np.round(np.asarray(rows["freq"], dtype=float), 10),
            np.asarray(rows["component"], dtype=int),
        ]
    )
    manifest = key.tobytes() + keep_re.tobytes() + keep_im.tobytes()
    return d_cal, manifest, d_err



# ===========================================================================
# Main
# ===========================================================================

#: "perturbed" in ENS_MODEL_SOURCE next to another ensemble (e.g. "both"): the
#: members' perturbed models, one row per row of ens_matrix (None otherwise).
pert_matrix = None
#: The same for "initial": the members' initial models (ENS_INITIAL_FILE).
init_matrix = None

dir_list = utl.get_filelist(
    searchstr=[ENSEMBLE_NAME + "*"],
    searchpath=ENSEMBLE_DIR,
    fullpath=True,
)
#: EVERY glob match as (name, is_directory), for the match totals and the
#: numbering check of the directory scan report (the filter below drops the
#: non-directories).
scan_matches = [
    (os.path.basename(os.path.normpath(d)), os.path.isdir(d)) for d in dir_list
]
dir_list = [d for d in dir_list if os.path.isdir(d)]
print(f"Found {len(dir_list)} sub-directory/ies matching '{ENSEMBLE_NAME}'.")

model_list = []  # list of [block_file, n_iter, nRMS]
nrms_table = []  # (member, best_iter, nRMS, status) for NRMS_CSV / histogram
#: For the "Directory scan report" appended to the parameter summary at the
#: end of the run: why each non-accepted directory is not in the ensemble
#: (dict(label, reason, detail)), and which accepted members needed
#: ITER_FALLBACK. Unlike nrms_table (-> NRMS_CSV, histogram), this also
#: covers directories without a usable convergence file.
scan_not_accepted = []
scan_fallback = []
pert_links = []  # "perturbed" loaded: members whose ENS_PERTURBED_FILE is a symlink
init_links = []  # "initial" loaded: members whose ENS_INITIAL_FILE is a symlink
model_count = 0
ens_matrix = None  # will become (n_members, n_free) float64

#: kind ("raw" / "volume_normalised", see SENS_KIND) -> (n_sens_members,
#: n_free) float64; empty until the first member has been read. All kinds
#: always have the same rows (same members, same order).
sens_matrices = {}
sens_count = 0  # accepted members whose results_iterX.h5 was found
#: Row indices into ens_matrix of the members that contributed a row to
#: every matrix of sens_matrices (needed by the random subsample, like
#: simrc_keep_idx).
sens_keep_idx = []
cell_volume = None  # (n_free,) block volumes in m^3 (SENS_STORE_VOLUMES)
vol_fail = []  # (member dir, reason) for members tried for the volumes
sens_missing_any = False
sens_fail = []  # (member dir, reason) for skipped members

ens_data_matrix = None  # will become (n_simrc_members, n_data) float64
simrc_count = 0  # accepted members whose result files were found
simrc_missing_any = False
simrc_fail = []  # (member dir, reason) for skipped members
simrc_manifest = None  # bytes key of the first member's data composition
simrc_err = None  # first member's per-column errors (SIMRC_ERR_WEIGHT)
#: Row indices into ens_matrix (i.e. which accepted members, in append
#: order) that also contributed a row to ens_data_matrix -- needed so the
#: model/data cross-covariance below pairs up the *same* members, since
#: COMPUTE_SIMRC can drop members that COMPUTE_SENS did not (and vice
#: versa).
simrc_keep_idx = []

for d in dir_list:
    print(f"\n  Inversion run: {d}")
    _lbl = os.path.basename(os.path.normpath(d))  # scan report label
    _fb_rec = None  # set if accepted via ITER_FALLBACK (scan report)
    cnv_file = fem.find_cnv_file(d, CNV_FILE)
    if cnv_file is None:
        _names = fem.cnv_names(CNV_FILE)
        print(f"    none of {', '.join(_names)} found — skipped.")
        scan_not_accepted.append(dict(
            label=_lbl, reason="no_cnv_file",
            detail="none of " + ", ".join(map(str, _names)) + " found"))
        continue

    # Column positions are read from this file's own header row via
    # fem.read_cnv() -- robust to FEMTIC version and to whether distortion
    # parameters (the Beta/Distortion columns) are present, which shift
    # RMS's column position independently of version (e.g. a 4.3 run WITH
    # distortion has RMS at the same column as a typical 5.x run, not at
    # the plain-4.3 position). A version-string switch conflated the two
    # and silently misread nRMS for 4.3-with-distortion runs. Fixed
    # 2026-09-02 -- see femtic_readme.md's read_cnv() entry.
    cnv_file = str(cnv_file)
    try:
        _cnv = fem.read_cnv(cnv_file)
    except (ValueError, OSError) as e:
        print(f"    {e} — skipped.")
        scan_not_accepted.append(dict(
            label=_lbl, reason="cnv_unreadable",
            detail=f"{os.path.basename(cnv_file)}: no header row naming an "
                   f"Iter and an RMS column"))
        continue

    # Scan *every* convergence-history row — not just the last — to find
    # the iteration with the smallest nRMS. The last iteration is not
    # necessarily the best: FEMTIC does not guarantee monotonic nRMS
    # reduction, and a run may drift upward again after its actual best
    # iteration.
    numit = None
    nrms = None
    iter0_nrms = None  # tracked separately only to power the warning below
    _cands = []  # (iteration, nRMS) of every eligible (iter > 0) row
    for _row in _cnv["rows"]:
        _it, _nrms = int(_row["Iter"]), _row["RMS"]
        if _it == 0:
            # iter0 (prior/starting model) is not eligible as "best
            # iteration" — it precedes any inversion step.
            iter0_nrms = _nrms
            continue
        _cands.append((_it, _nrms))
        if nrms is None or _nrms < nrms:
            numit, nrms = _it, _nrms
            # ties: keep the first (lowest-iteration) occurrence of the
            # minimum, so a strict "<" (not "<=") comparison is correct
            # here — later equal values are simply not adopted.

    if numit is None:
        print(
            f"    no eligible (iter>0) convergence rows found in "
            f"{cnv_file} — skipped."
        )
        scan_not_accepted.append(dict(
            label=_lbl, reason="cnv_no_iterations",
            detail=f"{os.path.basename(cnv_file)}: "
                   + ("no iteration > 0" if _cnv["rows"] else "no data rows")))
        continue

    if iter0_nrms is not None and iter0_nrms <= nrms:
        print(
            f"    WARNING: iter0 nRMS={iter0_nrms:.4f} is <= the best "
            f"eligible iter>0 nRMS={nrms:.4f} (iter={numit}) — the "
            f"inversion did not improve on the starting model, but "
            f"iter0 is excluded from selection by design."
        )

    if nrms > NRMS_MAX:
        print(
            f"    best nRMS={nrms:.4f} (iter={numit}) > "
            f"NRMS_MAX={NRMS_MAX} — skipped."
        )
        nrms_table.append(
            (os.path.basename(os.path.normpath(d)), numit, nrms, "rejected_nrms_max")
        )
        scan_not_accepted.append(dict(
            label=_lbl, reason="rejected_nrms",
            detail=f"best nRMS {nrms:.4f} (iter {numit}) > NRMS_MAX {NRMS_MAX}"))
        continue

    mod_file = os.path.join(d, f"resistivity_block_iter{numit}.dat")
    _status = "accepted"
    #: why no fallback model was found (scan report); only used if the
    #: member ends up as "no_model_file"
    _fb_note = ("ITER_FALLBACK is False" if not ITER_FALLBACK
                else "no other iteration > 0 has a block file")
    if not os.path.isfile(mod_file) and ITER_FALLBACK:
        # best iteration has no block file: take the best iteration that
        # has one (usually N-1); NRMS_MAX applies to ITS nRMS.
        _avail = [
            (_n2, _i2)
            for _i2, _n2 in _cands
            if os.path.isfile(
                os.path.join(d, f"resistivity_block_iter{_i2}.dat")
            )
        ]
        if _avail:
            _n2, _i2 = min(_avail)  # lowest nRMS, ties -> lowest iteration
            if _n2 <= NRMS_MAX:
                print(
                    f"    resistivity_block_iter{numit}.dat not found - "
                    f"using iter{_i2} (nRMS={_n2:.4f}, best available; "
                    f"iter{numit} had {nrms:.4f}) instead."
                )
                _fb_rec = dict(label=_lbl, best_iter=numit, best_nrms=nrms,
                               used_iter=_i2, used_nrms=_n2)
                numit, nrms, _status = _i2, _n2, "accepted_fallback"
                mod_file = os.path.join(
                    d, f"resistivity_block_iter{numit}.dat"
                )
            else:
                print(
                    f"    best available iteration iter{_i2} has "
                    f"nRMS={_n2:.4f} > NRMS_MAX={NRMS_MAX}."
                )
                _fb_note = (f"best available iteration iter{_i2} has "
                            f"nRMS={_n2:.4f} > NRMS_MAX={NRMS_MAX}")
    if not os.path.isfile(mod_file):
        print(f"    {mod_file} not found — skipped.")
        nrms_table.append(
            (os.path.basename(os.path.normpath(d)), numit, nrms, "no_model_file")
        )
        scan_not_accepted.append(dict(
            label=_lbl, reason="no_model_file",
            detail=f"{os.path.basename(mod_file)} not found "
                   f"(best nRMS {nrms:.4f}); {_fb_note}"))
        continue

    # Model that enters the ensemble: the converged one (default), the
    # member's perturbed reference or its initial model (_ENS_SRC, see
    # ENS_MODEL_SOURCE). mod_file (the converged block file) keeps selecting
    # the member and serves the sensitivity mapping below in every case.
    ens_file = mod_file
    pert_file = init_file = None
    _lacking = None  # (status, file name) of the first missing member file
    if _LOAD_PERT:
        pert_file = os.path.join(d, ENS_PERTURBED_FILE)
        if not os.path.isfile(pert_file):
            _lacking = ("no_perturbed_file", pert_file, ENS_PERTURBED_FILE)
    if _lacking is None and _LOAD_INIT:
        init_file = os.path.join(d, ENS_INITIAL_FILE)
        if not os.path.isfile(init_file):
            _lacking = ("no_initial_file", init_file, ENS_INITIAL_FILE)
    if _lacking is not None:
        print(f"    {_lacking[1]} not found - skipped.")
        nrms_table.append(
            (os.path.basename(os.path.normpath(d)), numit, nrms, _lacking[0])
        )
        scan_not_accepted.append(dict(
            label=_lbl, reason=_lacking[0],
            detail=f"{_lacking[2]} not found (member otherwise "
                   f"accepted: iter {numit}, nRMS {nrms:.4f})"))
        continue
    if pert_file is not None and os.path.islink(pert_file):
        pert_links.append(d)
    if init_file is not None and os.path.islink(init_file):
        init_links.append(d)
    if _ENS_SRC == "perturbed":
        ens_file = pert_file
    elif _ENS_SRC == "initial":
        ens_file = init_file

    nrms_table.append(
        (os.path.basename(os.path.normpath(d)), numit, nrms, _status)
    )
    print(f"    iter={numit}  nRMS={nrms:.4f}  {ens_file}")
    model_list.append([ens_file, numit, nrms])
    if _fb_rec is not None:
        scan_fallback.append(_fb_rec)

    log_m = fem.read_model(model_file=ens_file, model_trans="log10", out=OUT)

    if ens_matrix is None:
        ens_matrix = log_m[np.newaxis, :]  # (1, n_free)
    else:
        ens_matrix = np.vstack((ens_matrix, log_m))  # (k, n_free)

    if _EXTRA_PERT:
        # the perturbed model of the same member, row for row
        log_p = fem.read_model(
            model_file=pert_file, model_trans="log10", out=OUT
        )
        if log_p.shape != log_m.shape:
            sys.exit(
                f"ENS_MODEL_SOURCE {list(ENS_SOURCES)}: {pert_file} has "
                f"{log_p.shape[0]} free parameters but {ens_file} has "
                f"{log_m.shape[0]} - not the same model structure."
            )
        if pert_matrix is None:
            pert_matrix = log_p[np.newaxis, :]
        else:
            pert_matrix = np.vstack((pert_matrix, log_p))

    if _EXTRA_INIT:
        # the initial model of the same member, row for row
        log_i = fem.read_model(
            model_file=init_file, model_trans="log10", out=OUT
        )
        if log_i.shape != log_m.shape:
            sys.exit(
                f"ENS_MODEL_SOURCE {list(ENS_SOURCES)}: {init_file} has "
                f"{log_i.shape[0]} free parameters but {ens_file} has "
                f"{log_m.shape[0]} - not the same model structure."
            )
        if init_matrix is None:
            init_matrix = log_i[np.newaxis, :]
        else:
            init_matrix = np.vstack((init_matrix, log_i))

    model_count += 1

    # --- (1) Per-member cumulative sensitivity (optional) -------------
    if COMPUTE_SENS:
        sens_h5 = os.path.join(d, SENS_H5_PATTERN.format(numit=numit))
        sens_vecs = {}  # kind -> vector in the block order of the file
        try:
            for _kind in _SENS_KINDS:
                sens_vecs[_kind] = fem.read_h5_sensitivity(
                    sens_h5,
                    group=SENS_H5_GROUP,
                    cumsens_key=_kind,
                    jacobian_key=SENS_JACOBIAN_KEY,
                    error_key=SENS_ERROR_KEY,
                    normalize=False,
                    out=OUT,
                )
        except (FileNotFoundError, KeyError) as e:
            # No fallback to jacobian.h5 by design (see SENS_JACOBIAN_KEY
            # comment above) -- a missing SENS_KIND dataset at this
            # member's numit just means sensitivity wasn't computed for
            # that iteration; skip this member for sensitivity and move on.
            # With SENS_KIND = "both" a member needs both datasets.
            print(f"    COMPUTE_SENS: {e} — member skipped for sensitivity.")
            sens_missing_any = True
            sens_fail.append((d, f"{type(e).__name__}: {e}"))
        else:
            sens_free = {
                _kind: _sens_to_free(_v, mod_file, sens_h5)
                for _kind, _v in sens_vecs.items()
            }
            _bad = [
                _kind
                for _kind, _v in sens_free.items()
                if _v is None or _v.shape[0] != log_m.shape[0]
            ]
            if _bad:
                _n_raw = sens_vecs[_bad[0]].shape[0]
                print(
                    f"    COMPUTE_SENS: {sens_h5} gives {_n_raw} "
                    f"values; no mapping to {log_m.shape[0]} free "
                    f"parameters (nreg={_SENS_MAP.get('nreg')}) — member "
                    f"skipped for sensitivity."
                )
                sens_missing_any = True
                sens_fail.append(
                    (
                        d,
                        f"size {_n_raw} vs n_free "
                        f"{log_m.shape[0]}, nreg "
                        f"{_SENS_MAP.get('nreg')}",
                    )
                )
            else:
                for _kind in _SENS_KINDS:
                    if _kind not in sens_matrices:
                        sens_matrices[_kind] = sens_free[_kind][np.newaxis, :]
                    else:
                        sens_matrices[_kind] = np.vstack(
                            (sens_matrices[_kind], sens_free[_kind])
                        )
                sens_count += 1
                sens_keep_idx.append(
                    model_count - 1
                )  # row just appended to ens_matrix

                # Cell volumes: once, from the first member that has a
                # usable mesh in its results file (same mesh for all).
                if SENS_STORE_VOLUMES and cell_volume is None:
                    try:
                        _bv = fem.read_h5_block_volumes(sens_h5, out=OUT)
                    except (FileNotFoundError, KeyError, ValueError, OSError) as e:
                        print(
                            f"    COMPUTE_SENS: cell volumes not read from "
                            f"{sens_h5}: {type(e).__name__}: {e}"
                        )
                        vol_fail.append((d, f"{type(e).__name__}: {e}"))
                    else:
                        _vf = _sens_to_free(_bv["volume"], mod_file, sens_h5)
                        if _vf is None or _vf.shape[0] != log_m.shape[0]:
                            print(
                                f"    COMPUTE_SENS: {_bv['volume'].shape[0]} "
                                f"block volumes from {sens_h5} cannot be "
                                f"mapped to {log_m.shape[0]} free parameters "
                                f"(nreg={_SENS_MAP.get('nreg')}) -- not used."
                            )
                            vol_fail.append(
                                (d, f"size {_bv['volume'].shape[0]} vs n_free "
                                    f"{log_m.shape[0]}")
                            )
                        else:
                            cell_volume = _vf
                            print(
                                f"    COMPUTE_SENS: cell volumes of "
                                f"{cell_volume.size} free blocks taken from "
                                f"{os.path.basename(sens_h5)} of "
                                f"{os.path.basename(os.path.normpath(d))}."
                            )

    # --- (2) Per-member forward response for SimRC (optional) ---------
    if COMPUTE_SIMRC:
        _res_h5 = os.path.join(d, SENS_H5_PATTERN.format(numit=numit))
        try:
            _rd = fem.read_results_data(_res_h5, out=OUT)
            d_cal, manifest, d_err = _simrc_columns(_rd["rows"])
        except (FileNotFoundError, KeyError, ValueError, OSError) as e:
            print(f"    COMPUTE_SIMRC: {e} — member skipped for SimRC.")
            simrc_missing_any = True
            simrc_fail.append((d, f"{type(e).__name__}: {e}"))
        else:
            if simrc_manifest is None:
                simrc_manifest = manifest
                simrc_err = d_err
            if manifest != simrc_manifest:
                print(
                    f"    COMPUTE_SIMRC: {_res_h5} data composition differs "
                    f"from the first member's — member skipped for SimRC."
                )
                simrc_missing_any = True
                simrc_fail.append(
                    (d, "data composition differs from first member")
                )
            elif not np.all(np.isfinite(d_cal)):
                _nbad = int(np.sum(~np.isfinite(d_cal)))
                print(
                    f"    COMPUTE_SIMRC: {_nbad} missing calculated value(s) "
                    f"in {_res_h5} — member skipped for SimRC."
                )
                simrc_missing_any = True
                simrc_fail.append((d, f"{_nbad} missing calculated values"))
            else:
                if SIMRC_ERR_WEIGHT:
                    d_cal = d_cal / simrc_err
                if ens_data_matrix is None:
                    ens_data_matrix = d_cal[np.newaxis, :]
                else:
                    ens_data_matrix = np.vstack((ens_data_matrix, d_cal))
                simrc_keep_idx.append(
                    model_count - 1
                )  # row just appended to ens_matrix
                simrc_count += 1

print(f"\nConverged members: {model_count}")

# --- (1b) Random subsample of the accepted members (optional) -------------
#: Number of accepted members before the draw (scan report, .npz).
n_accepted_all = model_count
subsample_idx = None  # rows of the accepted members that were drawn (sorted)
if ENS_SUBSAMPLE_N is not None and model_count > 0:
    if ENS_SUBSAMPLE_N >= model_count:
        print()
        print(
            f"ENS_SUBSAMPLE_N = {ENS_SUBSAMPLE_N} >= {model_count} accepted "
            f"members: nothing to draw, all members are used."
        )
    else:
        _sub_rng = np.random.default_rng(ENS_SUBSAMPLE_SEED)
        subsample_idx = np.sort(
            _sub_rng.choice(model_count, size=ENS_SUBSAMPLE_N, replace=False)
        )
        _pos = {int(r): k for k, r in enumerate(subsample_idx)}  # old -> new row
        model_list = [model_list[i] for i in subsample_idx]
        ens_matrix = ens_matrix[subsample_idx]
        if pert_matrix is not None:
            pert_matrix = pert_matrix[subsample_idx]
        if init_matrix is not None:
            init_matrix = init_matrix[subsample_idx]
        # sensitivity / SimRC rows belong to accepted members; keep those drawn
        if sens_matrices:
            _k = [j for j, r in enumerate(sens_keep_idx) if r in _pos]
            sens_matrices = (
                {_kind: _m[_k] for _kind, _m in sens_matrices.items()}
                if _k
                else {}
            )
            sens_keep_idx = [_pos[sens_keep_idx[j]] for j in _k]
            sens_count = len(_k)
        # (cell_volume belongs to the mesh, not to a member: unaffected)
        if ens_data_matrix is not None:
            _k = [j for j, r in enumerate(simrc_keep_idx) if r in _pos]
            ens_data_matrix = ens_data_matrix[_k] if _k else None
            simrc_keep_idx = [_pos[simrc_keep_idx[j]] for j in _k]
            simrc_count = len(_k)
        model_count = len(subsample_idx)
        # failure lists and the nRMS table: only the drawn members stay
        # "accepted"; the others are marked, the rejected ones are untouched
        _drawn = {os.path.basename(os.path.dirname(m[0])) for m in model_list}
        _drawn_dirs = {os.path.normpath(os.path.dirname(m[0])) for m in model_list}
        sens_fail = [f for f in sens_fail if os.path.normpath(f[0]) in _drawn_dirs]
        simrc_fail = [f for f in simrc_fail if os.path.normpath(f[0]) in _drawn_dirs]
        sens_missing_any = bool(sens_fail)
        simrc_missing_any = bool(simrc_fail)
        nrms_table = [
            (r[0], r[1], r[2], "accepted_not_drawn")
            if (r[3].startswith("accepted") and r[0] not in _drawn)
            else r
            for r in nrms_table
        ]
        _seed_txt = "fresh entropy" if ENS_SUBSAMPLE_SEED is None else ENS_SUBSAMPLE_SEED
        print()
        print(
            f"ENS_SUBSAMPLE_N = {ENS_SUBSAMPLE_N}: drew {model_count} of "
            f"{n_accepted_all} accepted members at random (seed={_seed_txt})."
        )

n_members = model_count


def _report_skips(tag, flag, count, fails, nmax=5):
    """One-block summary of why per-member sensitivity/SimRC reads failed."""
    if not flag:
        print(f"  {tag}: disabled.")
        return
    print(f"  {tag}: usable for {count}/{n_members} accepted members.")
    for _d, _why in fails[:nmax]:
        print(f"    skipped {os.path.basename(os.path.normpath(_d))}: {_why}")
    if len(fails) > nmax:
        print(f"    ... and {len(fails) - nmax} more.")


_report_skips("COMPUTE_SENS", COMPUTE_SENS, sens_count, sens_fail)
if COMPUTE_SENS and SENS_STORE_VOLUMES:
    if cell_volume is not None:
        print(
            f"  COMPUTE_SENS: cell volumes of {cell_volume.size} free blocks "
            f"will be stored (total {cell_volume.sum():.6e} m^3)."
        )
    else:
        print(
            "  COMPUTE_SENS: cell volumes not available -- "
            "<P>_cell_volume will not be written."
        )
        for _d, _why in vol_fail[:5]:
            print(f"    {os.path.basename(os.path.normpath(_d))}: {_why}")
        if not vol_fail:
            print("    (no member with a usable sensitivity file to take them from)")
_report_skips("COMPUTE_SIMRC", COMPUTE_SIMRC, simrc_count, simrc_fail)

if n_members == 0:
    sys.exit("No converged members found. Nothing to do.")

if len(ENS_SOURCES) > 1 or _ENS_SRC != "converged":
    # What the run holds, and are the "perturbed" / "initial" models really
    # perturbed?
    _src_file = {
        "converged": "resistivity_block_iter<N>.dat",
        "perturbed": ENS_PERTURBED_FILE,
        "initial": ENS_INITIAL_FILE,
    }
    _stored = [k for k in ENS_SOURCES if k != _ENS_SRC]
    print(
        f"\n  ENS_MODEL_SOURCE = {list(ENS_SOURCES)}: the ensemble is the "
        f"{n_members} {_ENS_SRC} model(s) ({_src_file[_ENS_SRC]})"
        + (
            f"; stored next to them: {', '.join(_stored)} (statistics, "
            f"slices and covariance are those of the {_ENS_SRC} models)."
            if _stored else
            (" - the converged models are not used." if _ENS_SRC != "converged"
             else ".")
        )
    )
    for _kind, _mat, _links in (
        ("perturbed",
         ens_matrix if _ENS_SRC == "perturbed" else pert_matrix, pert_links),
        ("initial",
         ens_matrix if _ENS_SRC == "initial" else init_matrix, init_links),
    ):
        if _mat is None:
            continue
        _fn = _src_file[_kind]
        if _links and _kind == "perturbed":
            print(
                f"  WARNING: {_fn} is a symbolic link in "
                f"{len(_links)} of {n_members} member(s) (e.g. "
                f"{os.path.basename(os.path.normpath(_links[0]))}) - a "
                f"link points to the shared template, i.e. an UNPERTURBED model. "
                f"femtic_rto_prep.py writes the draw to referencemodel.dat; "
                f"resistivity_block_iter0.dat holds it only with "
                f"MOD_START_FROM_PERTURBED = True."
            )
        elif _links:
            print(
                f"  NOTE: {_fn} is a symbolic link in {len(_links)} of "
                f"{n_members} member(s) (e.g. "
                f"{os.path.basename(os.path.normpath(_links[0]))}) - the "
                f"shared, unperturbed starting model of the inversion. Only "
                f"MOD_PERTURB_ITER0, MOD_START_FROM_PERTURBED or "
                f"MOD_ITER0_HOMOGENEOUS in femtic_rto_prep.py give every "
                f"member its own file."
            )
        if n_members > 1 and not np.any(np.ptp(_mat, axis=0) > 0.0):
            print(
                f"  {'WARNING' if _kind == 'perturbed' else 'NOTE'}: all "
                f"{n_members} members of {_fn} are identical - the {_kind} "
                f"models are not perturbed (zero spread)."
            )

# ens_matrix shape: (n_members, n_free)
# axis=0 → reduce over members  (correct for all aggregate statistics)
# axis=1 → reduce over free parameters (was the bug in the original script)

# --- (2) Summary statistics -----------------------------------------------
P = ENSEMBLE_PREFIX
ne = ens_matrix.shape

ens_avg = np.mean(ens_matrix, axis=0)  # (n_free,)
ens_var = np.var(ens_matrix, axis=0)  # (n_free,)
ens_err = np.sqrt(ens_var)  # (n_free,) -- std, comparable to MAD/QDIFF
ens_med = np.median(ens_matrix, axis=0)  # (n_free,)
ens_mad = np.median(
    np.abs(ens_matrix - ens_med[np.newaxis, :]), axis=0
)  # (n_free,)
ens_prc = np.percentile(ens_matrix, PERCENTILES, axis=0)  # (n_prc, n_free)

# --- Percentile-pair differences (robust spread, e.g. 1-sigma-equivalent IQR) ---
ens_qdiff = {}  # key -> (n_free,) array
for _lo, _hi in QDIFF_PAIRS:
    if _lo not in PERCENTILES or _hi not in PERCENTILES:
        print(
            f"  QDIFF_PAIRS: ({_lo}, {_hi}) not both in PERCENTILES — skipped."
        )
        continue
    _ilo = PERCENTILES.index(_lo)
    _ihi = PERCENTILES.index(_hi)
    _qkey = f"qdiff_{_lo:g}_{_hi:g}".replace(".", "_")
    ens_qdiff[_qkey] = np.abs(ens_prc[_ihi] - ens_prc[_ilo])  # (n_free,)

# --- Bootstrap variance estimate (optional alternative to the plug-in VAR) ---
ens_var_boot = None
ens_err_boot = None
ens_var_boot_se = None
if BOOTSTRAP_VAR:
    print(
        f"\nBootstrap variance estimation: {BOOTSTRAP_N} resamples "
        f"(seed={BOOTSTRAP_SEED if BOOTSTRAP_SEED is not None else '(fresh entropy)'}) …"
    )
    _boot_rng = np.random.default_rng(BOOTSTRAP_SEED)
    ens_var_boot, ens_var_boot_se = _bootstrap_variance(
        ens_matrix,
        BOOTSTRAP_N,
        _boot_rng,
        out=OUT,
    )
    ens_err_boot = np.sqrt(ens_var_boot)

print(f"\nStatistics (over {n_members} members, {ne[1]} free parameters):")
print(f"  mean   log10(ρ): [{ens_avg.min():.3f}, {ens_avg.max():.3f}]")
print(f"  var    log10(ρ): [{ens_var.min():.4f}, {ens_var.max():.4f}]")
print(
    f"  err    log10(ρ): [{ens_err.min():.4f}, {ens_err.max():.4f}]  (= sqrt(var))"
)
print(f"  median log10(ρ): [{ens_med.min():.3f}, {ens_med.max():.3f}]")
print(f"  MAD    log10(ρ): [{ens_mad.min():.4f}, {ens_mad.max():.4f}]")
for _qkey, _qval in ens_qdiff.items():
    print(f"  {_qkey}: [{_qval.min():.4f}, {_qval.max():.4f}]")
if BOOTSTRAP_VAR:
    print(
        f"  var_boot  log10(ρ): [{ens_var_boot.min():.4f}, {ens_var_boot.max():.4f}]"
    )
    print(
        f"  err_boot  log10(ρ): [{ens_err_boot.min():.4f}, {ens_err_boot.max():.4f}]  (= sqrt(var_boot))"
    )
    print(
        f"  var_boot_se       : [{ens_var_boot_se.min():.4f}, {ens_var_boot_se.max():.4f}]  "
        f"(bootstrap SE of var_boot itself)"
    )

# --- (2a0) The reference model ("reference" in ENS_MODEL_SOURCE) -------------
# <P>_reference = the unperturbed reference model (the base of the RTO draws),
# log10(rho), ONE vector in the block order of <P>_ens. It never stops the
# run: a file that cannot be used is reported and left out of the .npz.
ref_vec = None  # (n_free,) log10(rho)
ref_file_used = None  # block file it was read from
if _LOAD_REF:
    _ref_path = ENS_REFERENCE_FILE if ENS_REFERENCE_FILE else PRIOR_DIFF_FILE
    _ref_why = None
    if not _ref_path:
        _ref_why = "neither ENS_REFERENCE_FILE nor PRIOR_DIFF_FILE is set"
    elif not os.path.isfile(_ref_path):
        _ref_why = f"{_ref_path} not found"
    else:
        try:
            _ref_vec = fem.read_model(
                model_file=_ref_path, model_trans="log10", out=False
            )
        except Exception as _exc:  # unreadable / other structure
            _ref_why = f"cannot read {_ref_path} ({_exc})"
        else:
            if np.shape(_ref_vec) != (ens_matrix.shape[1],):
                _ref_why = (
                    f"{_ref_path} has {np.size(_ref_vec)} free parameters, "
                    f"the ensemble {ens_matrix.shape[1]} - not the same model "
                    f"structure"
                )
            else:
                ref_vec = np.asarray(_ref_vec, dtype=float)
                ref_file_used = str(_ref_path)
    if ref_vec is None:
        print(
            f"\nENS_MODEL_SOURCE 'reference': {_ref_why}. {ENSEMBLE_PREFIX}_"
            f"reference is not written."
        )
    else:
        print(
            f"\nReference model {ref_file_used}: {ref_vec.size} free "
            f"parameters, log10(rho) [{np.nanmin(ref_vec):.3f}, "
            f"{np.nanmax(ref_vec):.3f}]"
        )

# --- (2a) Difference to the prior model -------------------------------------
# <P>_diff_prior = model(ens) - model(prior), log10(rho), signed. model(ens)
# is the PRIOR_DIFF_STAT of this run's ensemble; model(prior) the reference
# model file or the same statistic of the perturbed references (see
# PRIOR_DIFF_SOURCE).
ens_prior = None  # (n_free,) log10(rho) of the prior model
ens_diff_prior = None  # (n_free,) model(ens) - model(prior), log10(rho)
prior_diff_info = None  # [stat, source kind, text] -> .npz
if COMPUTE_PRIOR_DIFF:
    _m_ens = ens_avg if PRIOR_DIFF_STAT == "mean" else ens_med
    _stat_fn = np.mean if PRIOR_DIFF_STAT == "mean" else np.median
    _why = []  # why a source was not usable
    _p_kind = _p_text = None
    if PRIOR_DIFF_SOURCE in ("auto", "reference"):
        if not PRIOR_DIFF_FILE:
            _why.append("reference: PRIOR_DIFF_FILE is not set")
        elif not os.path.isfile(PRIOR_DIFF_FILE):
            _why.append(f"reference: {PRIOR_DIFF_FILE} not found")
        else:
            try:
                _p_vec = fem.read_model(
                    model_file=PRIOR_DIFF_FILE, model_trans="log10", out=False
                )
            except Exception as _exc:  # unreadable / other structure
                _why.append(
                    f"reference: cannot read {PRIOR_DIFF_FILE} ({_exc})"
                )
            else:
                if _p_vec.shape != _m_ens.shape:
                    _why.append(
                        f"reference: {PRIOR_DIFF_FILE} has {_p_vec.shape[0]} "
                        f"free parameters, the ensemble {_m_ens.shape[0]} - "
                        f"not the same model structure"
                    )
                else:
                    ens_prior = np.asarray(_p_vec, dtype=float)
                    _p_kind = "reference"
                    _p_text = f"reference model {PRIOR_DIFF_FILE}"
    if ens_prior is None and PRIOR_DIFF_SOURCE in ("auto", "perturbed"):
        if pert_matrix is not None and _ENS_SRC == "converged":
            ens_prior = _stat_fn(pert_matrix, axis=0)
            _p_kind = "perturbed"
            _p_text = (
                f"{PRIOR_DIFF_STAT} of the perturbed references "
                f"({ENS_PERTURBED_FILE}) of the same members"
            )
        else:
            _why.append(
                "perturbed: needs 'converged' and 'perturbed' in "
                "ENS_MODEL_SOURCE (the perturbed models of the members next "
                "to the converged ensemble)"
            )
    if ens_prior is None:
        print(
            f"\nCOMPUTE_PRIOR_DIFF: no prior model (PRIOR_DIFF_SOURCE = "
            f"'{PRIOR_DIFF_SOURCE}') - {'; '.join(_why)}. "
            f"{P}_diff_prior is not written."
        )
    else:
        ens_diff_prior = _m_ens - ens_prior
        prior_diff_info = [PRIOR_DIFF_STAT, _p_kind, _p_text]
        print(
            f"\nDifference to the prior: {PRIOR_DIFF_STAT}(ens) - {_p_text}"
            f"\n  diff_prior log10(rho): [{np.nanmin(ens_diff_prior):.3f}, "
            f"{np.nanmax(ens_diff_prior):.3f}]  mean |diff| "
            f"{np.nanmean(np.abs(ens_diff_prior)):.3f}  (positive = the "
            f"ensemble is more resistive than the prior)"
        )
        if not np.all(np.isfinite(ens_diff_prior)):
            print(
                f"  WARNING: {int(np.sum(~np.isfinite(ens_diff_prior)))} "
                f"non-finite value(s) in diff_prior."
            )
        if _why:  # "auto": the reference was not usable, the fallback was
            print(f"  (not used: {'; '.join(_why)})")

# --- (2a2) Spread of the iter0 models and the ratio iterX / iter0 -----------
# <P>_qdiff0_<lo>_<hi>: |P_hi - P_lo| of the members' perturbed references
# (iter0, the prior draw); <P>_qratio_<lo>_<hi> = <P>_qdiff_<lo>_<hi> / that,
# iterX = the best-nRMS iteration of each member (the rows of <P>_ens).
ens_qdiff0 = {}  # key -> (n_free,) array
ens_qratio = {}  # key -> (n_free,) array
qratio_info = None  # text -> .npz
if COMPUTE_QDIFF_ITER0:
    if _ENS_SRC != "converged" or pert_matrix is None:
        print(
            f"\nCOMPUTE_QDIFF_ITER0: needs 'converged' and 'perturbed' in "
            f"ENS_MODEL_SOURCE (the iter0 and the converged models of the "
            f"same members); it is {list(ENS_SOURCES)}. {P}_qdiff0_* and "
            f"{P}_qratio_* are not written."
        )
    elif not ens_qdiff:
        print(
            f"\nCOMPUTE_QDIFF_ITER0: no QDIFF_PAIRS entry could be used - "
            f"{P}_qdiff0_* and {P}_qratio_* are not written."
        )
    else:
        ens_qdiff0, ens_qratio = _iter0_spread_ratio(
            ens_qdiff, pert_matrix, QDIFF_PAIRS, QRATIO_MIN_ITER0
        )
        qratio_info = (
            f"qratio = qdiff(iterX) / qdiff(iter0): iterX = the best-nRMS "
            f"iteration of each member (resistivity_block_iter<N>.dat, the "
            f"rows of {P}_ens), iter0 = {ENS_PERTURBED_FILE} of the same "
            f"members; |P_hi - P_lo| in log10(Ohm.m); NaN where the iter0 "
            f"spread <= {QRATIO_MIN_ITER0:g}"
        )
        print(
            f"\nSpread of the iter0 models ({ENS_PERTURBED_FILE}) and the "
            f"ratio iterX / iter0 ({n_members} members):"
        )
        for _k0, _v0 in ens_qdiff0.items():
            _kr = "qratio" + _k0[len("qdiff0"):]
            _r = ens_qratio[_kr]
            _fin = np.isfinite(_r)
            print(
                f"  {_k0}: [{np.nanmin(_v0):.4f}, {np.nanmax(_v0):.4f}]"
                if np.any(np.isfinite(_v0)) else f"  {_k0}: no finite value"
            )
            if np.any(_fin):
                print(
                    f"  {_kr}: median {np.median(_r[_fin]):.3f}, "
                    f"{100.0 * np.mean(_r[_fin] < 1.0):.1f} % of the "
                    f"{int(_fin.sum())} blocks below 1 (narrowed by the "
                    f"data), {int((~_fin).sum())} NaN"
                )
            else:
                print(
                    f"  {_kr}: all NaN (iter0 spread <= {QRATIO_MIN_ITER0:g}"
                    f" - symbolic link or identical members?)"
                )

# --- (2b) Sensitivity statistics: (1) per-member Jacobian aggregation ------
# The ensemble statistics are taken of the sensitivity as FEMTIC wrote it
# (per kind, in its native units) and each one is divided by its own max
# right before it is stored -- see SENS_KIND's comment above. The native
# [min, max] of every statistic is stored next to it.
_SENS_STATS = ("mean", "median", "min", "max", "std")
#: key -> log10 array of the statistic divided by its own max, e.g.
#: sens["mean"], sens["median"] (cv linear: sens["cv"]);
#: with SENS_KIND = "both" every key carries its kind suffix, e.g.
#: sens["mean_vn"], sens["cv_cum"];
#: empty when COMPUTE_SENS is off or found no usable files.
sens = {}
#: kind -> (len(_SENS_STATS), 2) native [min, max] over the free blocks of
#: each statistic (the max is what the stored key was divided by).
sens_ranges = {}
if COMPUTE_SENS:
    if not sens_matrices or sens_count == 0:
        print(
            "\n  COMPUTE_SENS: no results_iterX.h5 sensitivity files found — skipped."
        )
    else:
        if sens_missing_any or sens_count != n_members:
            print(
                f"\n  COMPUTE_SENS: sensitivity available for {sens_count}/"
                f"{n_members} accepted members — aggregating over those only."
            )

        def _aggregate(M):
            """mean/median/min/max/std/cv across members (rows), linear."""
            agg = {
                "mean": np.mean(M, axis=0),
                "median": np.median(M, axis=0),
                "min": np.min(M, axis=0),
                "max": np.max(M, axis=0),
                "std": (
                    np.std(M, axis=0, ddof=1)
                    if M.shape[0] > 1
                    else np.zeros(M.shape[1])
                ),
            }
            with np.errstate(divide="ignore", invalid="ignore"):
                cv = agg["std"] / agg["mean"]
            cv[~np.isfinite(cv)] = 0.0
            agg["cv"] = cv
            return agg

        def _sens_keys(M):
            """Statistics of ONE sensitivity kind: (keys, native_range).

            M is the (n_members, n_free) matrix of that kind, in native
            units. keys: mean, median, min, max, std -- each the ensemble
            statistic divided by its OWN max over the free blocks, as log10
            (max = 0); cv -- std / mean, a ratio, stored as it is. Plain
            names; the kind suffix of SENS_KIND = "both" is added by the
            caller. native_range: (len(_SENS_STATS), 2) native [min, max] of
            each statistic over the blocks where it is positive and finite
            (NaN if there is none, e.g. the std of one member); the max is
            the divisor, so the native value of a stored key is
            10**key * native_range[stat, 1].
            """
            _agg = _aggregate(M)  # native units
            keys = {}
            _rng = np.full((len(_SENS_STATS), 2), np.nan)
            for _i, _st in enumerate(_SENS_STATS):
                _a = _agg[_st]
                _ok = np.isfinite(_a) & (_a > 0.0)
                if _ok.any():
                    _rng[_i] = (_a[_ok].min(), _a[_ok].max())
                    # the max-normalisation, right before storing
                    keys[_st] = _log10_pos(_a / _rng[_i, 1])
                else:
                    keys[_st] = _log10_pos(_a)  # all NaN
            keys["cv"] = _agg["cv"]
            return keys, _rng

        # One kind: plain key names (as always). Several kinds: every key
        # gets the suffix of its kind (_cum / _vn), see SENS_KIND.
        _multi = len(_SENS_KINDS) > 1
        for _kind in _SENS_KINDS:
            _sfx = _SENS_KIND_SUFFIX[_kind] if _multi else ""
            _keys, sens_ranges[_kind] = _sens_keys(sens_matrices[_kind])
            for _k, _v in _keys.items():
                sens[f"{_k}{_sfx}"] = _v

            print(
                f"\n  Sensitivity (Jacobian, {sens_count} members, SENS_KIND="
                f"'{SENS_KIND}', kind '{_kind}'"
                + (f", key suffix '{_sfx}'" if _multi else "")
                + "): each statistic as log10 of itself / its own max;"
                + " native [min, max] over the free blocks:"
            )
            for _i, _st in enumerate(_SENS_STATS):
                _key = f"{_st}{_sfx}"
                print(
                    f"    sens_{_key:<11s}: log10 [{np.nanmin(sens[_key]):7.3f}, "
                    f"{np.nanmax(sens[_key]):6.3f}]   native "
                    f"[{sens_ranges[_kind][_i, 0]:.4e}, "
                    f"{sens_ranges[_kind][_i, 1]:.4e}]  "
                    f"({int(np.sum(~np.isfinite(sens[_key])))} non-positive -> NaN)"
                )
            print(
                f"    sens_cv{_sfx} (std / mean, linear): "
                f"[{sens['cv' + _sfx].min():.3f}, {sens['cv' + _sfx].max():.3f}]"
            )

# --- (2c) Sensitivity statistics: (2) ensemble-native SimRC ----------------
simrc_coef = simrc_corr = None  # log10 after computation
if COMPUTE_SIMRC:
    if ens_data_matrix is None or simrc_count == 0:
        print(
            "\n  COMPUTE_SIMRC: no member with usable calculated data in "
            "results_iterX.h5 — skipped (see skip summary above)."
        )
    else:
        if simrc_missing_any or simrc_count != n_members:
            print(
                f"\n  COMPUTE_SIMRC: forward response available for "
                f"{simrc_count}/{n_members} accepted members — SimRC "
                f"computed over that matched subset only."
            )
        # Model side must use exactly the members that also contributed a
        # forward-response row -- COMPUTE_SENS can drop
        # different members, so ens_matrix and ens_data_matrix need not
        # otherwise line up row-for-row.
        _Msub = ens_matrix[simrc_keep_idx, :]  # (simrc_count, n_free)
        _Mc = _Msub - np.mean(_Msub, axis=0, keepdims=True)
        _var_m = (
            np.var(_Msub, axis=0, ddof=1)
            if simrc_count > 1
            else np.ones(_Msub.shape[1])
        )
        _std_m = np.sqrt(_var_m)

        _Dc = ens_data_matrix - np.mean(ens_data_matrix, axis=0, keepdims=True)
        _std_d = (
            np.std(ens_data_matrix, axis=0, ddof=1)
            if simrc_count > 1
            else np.ones(ens_data_matrix.shape[1])
        )

        n_free_ = _Mc.shape[1]
        n_data_ = _Dc.shape[1]
        simrc_coef = np.zeros(n_free_)  # cumulative |regression coefficient|
        simrc_corr = np.zeros(n_free_)  # cumulative |correlation|
        _denom = max(simrc_count - 1, 1)

        print(
            f"\n  SimRC (ensemble-native sensitivity, {simrc_count} "
            f"members, {n_data_} data, chunk={SIMRC_CHUNK}) …"
        )
        # Chunked over data columns so the (n_data, n_free) cross-covariance
        # is never formed in full -- peak memory O(SIMRC_CHUNK * n_free).
        for lo in range(0, n_data_, SIMRC_CHUNK):
            hi = min(lo + SIMRC_CHUNK, n_data_)
            _cov_block = (_Dc[:, lo:hi].T @ _Mc) / _denom  # (chunk, n_free_)
            with np.errstate(divide="ignore", invalid="ignore"):
                _coef_block = _cov_block / _var_m[np.newaxis, :]
                _corr_block = _cov_block / (
                    _std_d[lo:hi, np.newaxis] * _std_m[np.newaxis, :]
                )
            _coef_block[~np.isfinite(_coef_block)] = 0.0
            _corr_block[~np.isfinite(_corr_block)] = 0.0
            simrc_coef += np.sum(np.abs(_coef_block), axis=0)
            simrc_corr += np.sum(np.abs(_corr_block), axis=0)

        simrc_coef = _log10_pos(simrc_coef)
        simrc_corr = _log10_pos(simrc_corr)
        print(
            f"    log10 cumulative |regression coeff.|: "
            f"[{np.nanmin(simrc_coef):.3f}, {np.nanmax(simrc_coef):.3f}]"
        )
        print(
            f"    log10 cumulative |correlation|      : "
            f"[{np.nanmin(simrc_corr):.3f}, {np.nanmax(simrc_corr):.3f}]"
        )

# --- (3) Empirical covariance (optional) -----------------------------------
ens_cov = None
ens_covs = None
ens_cov_eigval = None
ens_cov_eigvec = None

if COMPUTE_COV:
    if COV_METHOD == "low_rank":
        print("\nComputing low-rank covariance factorisation (thin SVD) …")
        _Xc = ens_matrix - ens_avg[np.newaxis, :]  # (m, n_free), centred
        _m = _Xc.shape[0]
        # Thin SVD of the (m, n_free) centred ensemble: cost O(m^2 * n_free),
        # memory O(m * n_free) — never forms the n_free x n_free covariance.
        # C = Xc^T Xc / (m-1) = Vt.T @ diag(S^2/(m-1)) @ Vt, exactly (rank <= m-1).
        _U, _S, _Vt = np.linalg.svd(_Xc, full_matrices=False)
        ens_cov_eigval = (_S**2) / max(_m - 1, 1)  # (r,)  r = min(m, n_free)
        ens_cov_eigvec = _Vt.T  # (n_free, r)
        print(
            f"  rank r={ens_cov_eigval.size}  "
            f"eigval range=[{ens_cov_eigval.min():.3e}, {ens_cov_eigval.max():.3e}]"
        )
        print(
            "  Full covariance can be reconstructed exactly as "
            "eigvec @ diag(eigval) @ eigvec.T"
        )
    else:
        print("\nComputing empirical covariance …")
        ens_cov = sklearn.covariance.empirical_covariance(ens_matrix)

        if SPARSIFY:
            tmp = ens_cov.copy()
            tmp[np.abs(tmp) / np.amax(np.abs(tmp)) <= SPARSE_THRESH] = 0.0
            ens_covs = scs.csr_array(tmp)
            nnz = ens_covs.nnz
            total = ens_cov.size
            print(
                f"  Sparse covariance: {nnz}/{total} non-zeros "
                f"({100.0*nnz/total:.2f}%), threshold={SPARSE_THRESH:.1e}"
            )
else:
    print("\nCOMPUTE_COV=False — skipping covariance estimation.")

# --- (4) Save .npz --------------------------------------------------------
ens_dict = {
    f"{P}_model_list": model_list,
    f"{P}_ens": ens_matrix,
    f"{P}_avg": ens_avg,
    f"{P}_var": ens_var,
    f"{P}_err": ens_err,
    f"{P}_med": ens_med,
    f"{P}_mad": ens_mad,
    f"{P}_prc": ens_prc,
    f"{P}_prc_levels": np.asarray(PERCENTILES),
}
for _qkey, _qval in ens_qdiff.items():
    ens_dict[f"{P}_{_qkey}"] = _qval
for _qkey, _qval in {**ens_qdiff0, **ens_qratio}.items():
    ens_dict[f"{P}_{_qkey}"] = _qval  # iter0 spread, ratio iterX / iter0
if qratio_info is not None:
    ens_dict[f"{P}_qratio_info"] = np.array(qratio_info, dtype=str)
# best-nRMS member (same row as the "best" panel / QC figure)
_bi = min(range(len(model_list)), key=lambda i: model_list[i][2])
ens_dict[f"{P}_best"] = ens_matrix[_bi]  # log10(rho), free blocks
ens_dict[f"{P}_best_member"] = os.path.basename(os.path.dirname(model_list[_bi][0]))
ens_dict[f"{P}_best_file"] = str(model_list[_bi][0])
ens_dict[f"{P}_best_iter"] = int(model_list[_bi][1])
ens_dict[f"{P}_best_nrms"] = float(model_list[_bi][2])
# which model of each member the rows of <P>_ens are (see ENS_MODEL_SOURCE)
# ("both" = the converged run: <P>_ens is converged, the perturbed models
# are <P>_ens_perturbed, same member order)
ens_dict[f"{P}_model_source"] = str(_ENS_SRC)
ens_dict[f"{P}_model_file_name"] = (
    str(ENS_PERTURBED_FILE) if _ENS_SRC == "perturbed"
    else str(ENS_INITIAL_FILE) if _ENS_SRC == "initial"
    else "resistivity_block_iter<N>.dat"
)
# the kinds of model the file holds: "converged" / "perturbed" / "initial" =
# one row per member (<P>_ens, <P>_ens_perturbed, <P>_ens_initial, the same
# member order); "reference" = one vector (<P>_reference)
_stored_models = [_ENS_SRC]
if pert_matrix is not None:
    ens_dict[f"{P}_ens_perturbed"] = pert_matrix  # log10(rho), free blocks
    ens_dict[f"{P}_perturbed_file_name"] = str(ENS_PERTURBED_FILE)
    _stored_models.append("perturbed")
if init_matrix is not None:
    ens_dict[f"{P}_ens_initial"] = init_matrix  # log10(rho), free blocks
    ens_dict[f"{P}_initial_file_name"] = str(ENS_INITIAL_FILE)
    _stored_models.append("initial")
if ref_vec is not None:
    ens_dict[f"{P}_reference"] = ref_vec  # log10(rho), free blocks
    ens_dict[f"{P}_reference_file_name"] = str(ref_file_used)
    _stored_models.append("reference")
ens_dict[f"{P}_stored_models"] = np.array(_stored_models, dtype=str)
if ens_diff_prior is not None:
    # model(ens) - model(prior), log10(rho), signed; <P>_prior = model(prior)
    ens_dict[f"{P}_diff_prior"] = ens_diff_prior
    ens_dict[f"{P}_prior"] = ens_prior
    # [PRIOR_DIFF_STAT, "reference" | "perturbed", text]
    ens_dict[f"{P}_diff_prior_info"] = np.array(prior_diff_info, dtype=str)
if BOOTSTRAP_VAR:
    ens_dict[f"{P}_var_boot"] = ens_var_boot
    ens_dict[f"{P}_err_boot"] = ens_err_boot
    ens_dict[f"{P}_var_boot_se"] = ens_var_boot_se
for _k, _v in sens.items():  # log10 (cv_* linear)
    ens_dict[f"{P}_sens_{_k}"] = _v
if sens:
    # Which sensitivity kinds the <P>_sens_* keys hold, and the key suffix of
    # each ("" = plain names, single kind). NOT named <P>_sens_*: the results
    # reader takes every <P>_sens_* key for a float array.
    ens_dict[f"{P}_sensitivity_kinds"] = np.array(_SENS_KINDS, dtype=str)
    ens_dict[f"{P}_sensitivity_key_suffixes"] = np.array(
        [_SENS_KIND_SUFFIX[_kind] if len(_SENS_KINDS) > 1 else ""
         for _kind in _SENS_KINDS],
        dtype=str,
    )
    # Native ranges behind the max-normalised <P>_sens_* keys (rows follow
    # <P>_sensitivity_kinds; not named <P>_sens_*, for the same reason as
    # above): (n_kinds, 5, 2) native [min, max] over the free blocks of the
    # ensemble mean / median / min / max / std; native value of a stored key
    # = 10**key * max.
    if sens_ranges:
        ens_dict[f"{P}_sensitivity_native_range"] = np.array(
            [sens_ranges[_kind] for _kind in _SENS_KINDS if _kind in sens_ranges],
            dtype=float,
        )
        ens_dict[f"{P}_sensitivity_range_stats"] = np.array(
            _SENS_STATS, dtype=str
        )
if cell_volume is not None:  # m^3, same order as <P>_ens
    ens_dict[f"{P}_cell_volume"] = cell_volume
if simrc_coef is not None:  # log10
    ens_dict[f"{P}_simrc_coef"] = simrc_coef
    ens_dict[f"{P}_simrc_corr"] = simrc_corr
if ens_cov is not None:
    ens_dict[f"{P}_cov"] = ens_cov
if ens_cov_eigval is not None:
    ens_dict[f"{P}_cov_eigval"] = ens_cov_eigval
    ens_dict[f"{P}_cov_eigvec"] = ens_cov_eigvec

if subsample_idx is not None:
    # which of the accepted members (scan order) form this ensemble
    ens_dict[f"{P}_subsample_idx"] = np.asarray(subsample_idx, dtype=int)
    ens_dict[f"{P}_subsample_n_accepted"] = int(n_accepted_all)
    ens_dict[f"{P}_subsample_seed"] = (
        -1 if ENS_SUBSAMPLE_SEED is None else int(ENS_SUBSAMPLE_SEED)
    )

# nRMS table of ALL scanned members (accepted and rejected): read by
# femtic_data_misfit.py (method "nrms"), so the histogram needs no CSV. String array of
# shape (n, 4): member, best_iter, nrms, status.
ens_dict[f"{P}_nrms_table"] = np.array(
    [[str(r[0]), str(int(r[1])), f"{float(r[2]):.6f}", str(r[3])]
     for r in nrms_table],
    dtype=str,
).reshape(-1, 4)
ens_dict[f"{P}_nrms_max"] = float(NRMS_MAX)

os.makedirs(RESULTS_DIR, exist_ok=True)
np.savez_compressed(ENSEMBLE_RESULTS, **ens_dict)
print(f"\nResults saved → {ENSEMBLE_RESULTS}")
if OUT:
    fem.print_results_contents(ENSEMBLE_RESULTS, prefix=P)

# --- (4b) nRMS table (CSV) ------------------------------------------------
# The histogram is made by femtic_data_misfit.py (method "nrms") from the .npz.
fem.write_nrms_table(NRMS_CSV, nrms_table)
print(f"nRMS table saved -> {NRMS_CSV}  ({len(nrms_table)} members)")

print("\nfemtic_ens_post.py complete.")


# ---------------------------------------------------------------------------
# Parameter summary
# ---------------------------------------------------------------------------
_summary_path = utl.write_param_summary(__file__, out_dir=RESULTS_DIR)

# Directory scan report: why directories are not in the ensemble. Appended to
# the summary just written. Lowercase names so that nothing here shows up as a
# "user-set parameter".
_scan_md = fem.build_scan_report(
    not_accepted  = scan_not_accepted,
    fallback      = scan_fallback,
    matches       = scan_matches,
    n_scanned     = len(dir_list),
    n_accepted    = n_accepted_all,
    ensemble_dir  = ENSEMBLE_DIR,
    ensemble_name = ENSEMBLE_NAME,
    nrms_max      = NRMS_MAX,
    index_range   = ENSEMBLE_INDEX_RANGE,
)
fem.append_scan_report(_scan_md, _summary_path, __file__)

# The contents of the results .npz written above (key, shape, type, meaning).
fem.append_results_contents(ENSEMBLE_RESULTS, _summary_path, __file__, prefix=P)
