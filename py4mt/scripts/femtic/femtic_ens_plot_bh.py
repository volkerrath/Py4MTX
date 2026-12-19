#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_ens_plot_bh.py -- Borehole profiles of a FEMTIC ensemble

Reads the results .npz written by femtic_ens_post.py and draws resistivity-
depth profiles at vertical "boreholes" (MOD_BH): the ensemble statistics
(mean / median / percentiles / sigma pairs), all members ("ensemble" lines), a
density heat map of the members ("heatmap"), the best member and an optional
reference model. If femtic_ens_post.py ran with ENS_MODEL_SOURCE = "both", the
perturbed models of the same members are drawn next to the converged ones on
one common colour scale.

Nothing is recomputed: the element search is done once per borehole on the
mesh (MOD_MESH), the values are looked up in the stored ensemble. Needed on
disk besides the .npz: the mesh and one resistivity block file for the region
structure (by default the best member's own file recorded in the .npz;
TEMPLATE_BLOCK replaces it).

Outputs (MOD_BH_FILE, extension-less): the figures (one per MOD_BH_PER_FIG
boreholes), the profiles as .npz (MOD_BH_NPZ; "_perturbed.npz" for the
perturbed models) and, if MOD_BH_HEAT_SCALE_FILE is set, the heat-map colour
scale as JSON.

Companion scripts: femtic_ens_post.py (calculation), femtic_ens_plot_slices.py
(slice figures), femtic_data_misfit.py (quality control; method "nrms" = nRMS
histogram). Plots of single models: femtic_mod_plot_bh.py.

Provenance
----------
Author      : Claude (Claude Sonnet 5.5, Anthropic)
Generated   : 2026-11-08
Origin      : the borehole block (MOD_BH) of femtic_ens_post.py, section 9 and
              its _bh_* helpers. The sampling now lives in femtic.py
              (sample_boreholes, BoreholeMesh, heat_scale_*), the drawing in
              femtic_viz.py (plan_borehole_figures, draw_borehole_figures,
              plot_boreholes); this script holds the settings and the glue.
Changes     : the profile bottom defaults to MOD_ZLIM (below) and no longer to
              the region of interest derived from the sites in the old
              combined script; entries that need another depth set "z_bot".
AI-generated code -- review before production use.

2026-11-09  Claude Sonnet 5.5 (Anthropic)
              New MOD_TITLE: figure title of the borehole figures ("auto" = as
              before, None / False / "" = no title, a string with the
              placeholders {prefix} and {dir}). The panel titles (borehole name
              and position) are not affected. Needs the femtic_viz.py of the
              same date (BoreholeFigureOptions.suptitle = None: no title). With
              the default the figures are unchanged. AI-generated; review before
              production use.

2026-11-10  Claude Sonnet 5.5 (Anthropic)
              MOD_MESH_SWAP_XY now defaults to True (was None): mesh.dat
              holds x = northing, y = easting, the borehole positions are in
              the geographic frame (x = easting, y = northing); without the
              swap the mesh is transposed relative to them and the logs are
              taken in the wrong tetrahedra. The comment is corrected. None =
              leave femtic's default (no swap), False = force no swap.
              AI-generated; review before production use.

2026-11-11  Claude Sonnet 5.5 (Anthropic)
              Title and colour bar settings in the form of all plot scripts.
              MOD_TITLE now also takes a dict ({"default": spec}; the figure
              has one title, so only "default" matters) and is resolved by
              fviz.resolve_title(); same results as before for "auto", None /
              False / "" and strings. New MOD_PANEL_TITLES (True = borehole
              name and position above every panel, as before; False = none)
              and the heat-map colour bar settings MOD_BH_HEAT_CBAR_LOCATION
              (None = at the right as before; "right", "left", "top",
              "bottom"), MOD_BH_HEAT_CBAR_SHRINK (default 0.6 as before) and
              MOD_BH_HEAT_CBAR_THICKNESS [cm]. Needs the femtic_viz.py of the
              same date (new BoreholeFigureOptions fields). With the defaults
              the figures are unchanged. AI-generated; review before
              production use.

2026-11-11b Claude Sonnet 5.5 (Anthropic)
              New settings ENS_MODEL_SOURCE ("auto" | "converged" | "perturbed" |
              "both") and ENS_PERTURBED_SUFFIX (both were only mentioned in
              comments and are now defined; the suffix was fixed as
              "_perturbed"). "auto" (default) is the behaviour so far: the
              results file decides. "converged" leaves the perturbed models of
              a "both" file out; "perturbed" draws them alone (statistics
              recomputed from them, outputs named MOD_BH_FILE +
              ENS_PERTURBED_SUFFIX, figure title tagged); "both" requires a
              "both" file. The choice is made by fem.select_ensemble_source()
              (femtic.py of the same date); a file that cannot give it stops
              the script with a message. AI-generated; review before
              production use.

2026-11-22  Claude Sonnet 5.5 (Anthropic)
              The contents of the results .npz that was read
              (ENSEMBLE_RESULTS: every key with shape, type and meaning) are
              printed after reading (if OUT) and appended to
              femtic_ens_plot_bh_summary.md (fem.print_results_contents(),
              fem.append_results_contents(), femtic.py of the same date).
              Nothing else changes.
              AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N and (value, 'utm') borehole positions. Needs femtic.py of
              the same date. Tested on synthetic files only. AI-generated;
              review before production use.

2026-12-02  Claude Sonnet 5.5 (Anthropic)
              New "what" item "isolines": the density of the ensemble drawn
              as contour lines -- an alternative to the colour image
              ("heatmap") and to the member curves ("ensemble"), or on top of
              the image. It uses the same per-depth histogram, so MOD_BH_HEAT_BINS,
              "heat_bins", the colour scale (MOD_BH_HEAT_NORM / _SCALE / _VMIN /
              _VMAX, the scale file) and the .npz arrays heat_<name> are shared.
              New settings MOD_BH_ISO_LEVELS (number of levels or the levels;
              entry key "iso_levels"), MOD_BH_ISO_CMAP (lines coloured by
              level, with the colour bar, or None = black), MOD_BH_ISO_SMOOTH
              (entry key "iso_smooth"), MOD_BH_ISO_LABELS, MOD_BH_ISO_LABEL_FMT;
              line style: MOD_BH_STYLE["isolines"] (contour() keywords). Needs
              femtic.py and femtic_viz.py of the same date. Without "isolines"
              in "what" the results are unchanged. Tested on synthetic data
              only. AI-generated; review before production use.

2026-12-02b Claude Sonnet 5.5 (Anthropic)
              The density plot as a log(pdf) colour image (after a figure of
              the user): MOD_BH_HEAT_NORM = "pdf" (fraction per unit log10 rho,
              independent of the bin width), MOD_BH_HEAT_FLOOR (empty bins in
              the lowest colour, log scale), MOD_BH_HEAT_CBAR_LOG10 (colour bar
              ticks -2.5 ... 0 and the label "log(pdf)"), MOD_BH_X_LOG10
              (resistivity axis labelled 0, 1, 2 ... = log10 rho) and the
              optional MOD_BH_DEPTH_SCALE = "log" (depth below the top on a log
              axis; log-spaced profiles with the entry keys "per_decade" and
              "z_first"). The default line styles are now black (median) and
              red (sigma pairs), as in that figure: MOD_BH_STYLE "med",
              "sigma1", "sigma2" CHANGED -- set the old values (crimson, navy
              dashed, steelblue dotted) to get the earlier colours. Everything
              else keeps its default, so figures with "avg" / "percentiles" /
              "ensemble" / "heatmap" are unchanged. Needs femtic.py and
              femtic_viz.py of the same date. Tested on synthetic data only.
              AI-generated; review before production use.

2026-12-02c Claude Sonnet 5.5 (Anthropic)
              Settings of the user's copy set to the log(pdf) density figure
              (viridis colours, log10 resistivity axis, log depth axis in m,
              black median, red sigma pair). "iso_smooth" in the "what" list of
              the Epagny1998 entry and as the MOD_BH_STYLE key was a slip for
              "heatmap" ("iso_smooth" is only the smoothing key of an entry;
              as a "what" item it is unknown and skipped, so no density was
              drawn): corrected, also in the commented example. MOD_BH_HEAT_VMIN
              = 10**-2.5 and MOD_BH_HEAT_FLOOR = True give the dark background of
              the example; MOD_BH_HEAT_FLOOR = False gives a white background.
              No code changed. AI-generated; review before production use.

2026-12-02d Claude Sonnet 5.5 (Anthropic)
              New MOD_BH_HEAT_WHITE_BG: empty bins and bins below the lower
              end of the colour scale (MOD_BH_HEAT_VMIN) are left blank, so the
              white axes background shows -- on ANY colour scale. Before, a
              linear / sqrt scale (MOD_BH_HEAT_SCALE) drew empty bins in the
              lowest colour and MOD_BH_HEAT_FLOOR had no effect there; on every
              scale bins below VMIN were drawn in the lowest colour (the
              comment of MOD_BH_HEAT_VMIN said they were left out, and an
              earlier comment of MOD_BH_HEAT_FLOOR said a larger VMIN blanks
              more of the sparse tails: both wrong, corrected). Default False =
              figures unchanged. Needs femtic_viz.py of the same date. Tested
              on synthetic data only.
              The user's copy: linear colour scale and colour bar, linear
              depth axis with regular sampling (entry key "dz" instead of
              "per_decade" / "z_first"), MOD_BH_HEAT_CBAR_LOG10 = False,
              MOD_BH_HEAT_WHITE_BG = True.
              AI-generated; review before production use.

2026-12-02e Claude Sonnet 5.5 (Anthropic)
              New colour-scale norm MOD_BH_HEAT_NORM = "count": the number of
              ensemble members per bin (the fraction times the number of
              members, whole numbers; colour bar "members per bin", integer
              ticks on a linear / sqrt scale). Absolute counts are not
              comparable between ensembles of different size -- use "fraction"
              or "pdf" for that. MOD_BH_HEAT_VMIN / _VMAX and the isolines
              levels are then numbers of members. The .npz still holds the
              fractions. The other norms and all defaults are unchanged.
              Needs femtic.py and femtic_viz.py of the same date. Tested on
              synthetic data only.
              AI-generated; review before production use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Radius average / median around a borehole: new settings
              MOD_BH_RADIUS (km, None = off), MOD_BH_RADIUS_STAT,
              MOD_BH_RADIUS_POINTS, MOD_BH_RADIUS_MIN_FRAC, entry keys
              "radius" / "radius_stat", "what" items "rad_avg" / "rad_med",
              MOD_BH_STYLE keys of the same names. The disc statistic is taken
              member by member, then averaged ("avg") or the median taken
              ("med") over the members. The .npz gets rad_avg_<name>,
              rad_med_<name>, ensemble_rad_*_<name> (per member) and
              rad_n_<name>. Without a radius figures and results are
              unchanged. Needs femtic.py and femtic_viz.py of the same date.
              Tested on synthetic data only.
              AI-generated; review before production use.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import femtic as fem
import femtic_viz as fviz
import util as utl
from version import versionstrg

version, _ = versionstrg()
titstrng = utl.print_title(version=version, fname=__file__, out=False)
print(titstrng + "\n\n")

# ===========================================================================
# USER SECTION -- all user-set parameters below are UPPERCASE
# ===========================================================================
# ---------------------------------------------------------------------------
# Input: results of femtic_ens_post.py
# ---------------------------------------------------------------------------
#: Ensemble directory (templates/mesh.dat, templates/site.dat etc. are looked
#: up here by default).
ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_orig-err/"
#: Prefix of femtic_ens_post.py's ENSEMBLE_PREFIX (including the suffix it adds
#: for ENS_MODEL_SOURCE = "perturbed" or for a random subsample). It names the
#: results file and the figures.
ENSEMBLE_PREFIX = "annecy_rto_orig-err"

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/krafla2026/krafla_fine/krafla_ens_fine_paired/"
# #: Prefix of femtic_ens_post.py's ENSEMBLE_PREFIX (including the suffix it adds
# #: for ENS_MODEL_SOURCE = "perturbed" or for a random subsample). It names the
# #: results file and the figures.
# ENSEMBLE_PREFIX = "kra_rto"


#: Where femtic_ens_post.py wrote its results; the figures go here too.
RESULTS_DIR = os.path.join(ENSEMBLE_DIR, "results") + os.sep

#: The results .npz (same name rule as femtic_ens_post.py).
ENSEMBLE_RESULTS = RESULTS_DIR + ENSEMBLE_PREFIX + "_results.npz"

#: Key prefix inside the .npz. None = detect (the file's only ensemble).
NPZ_PREFIX = None

#: Template block file for the region structure (None = the best member's
#: block file recorded in the .npz). Set it when the member directories are
#: gone or the results were moved: any resistivity block file of this ensemble
#: (same mesh, same free regions) will do.
TEMPLATE_BLOCK = None

# ---------------------------------------------------------------------------
# Mesh (required for any slice plot)
# ---------------------------------------------------------------------------
MOD_MESH = ENSEMBLE_DIR + "templates/mesh.dat"

#: Swap of the first two node-coordinate columns when reading MOD_MESH
#: (femtic.read_femtic_mesh, which is used by every plot and by the borehole
#: block). FEMTIC stores mesh.dat nodes as x = northing, y = easting, z down;
#: the plotting code (femtic_viz, sites from site.dat, slice positions) works
#: in a geographic frame (x = easting, y = northing). True (default) swaps the
#: two columns on read, which gives that frame: maps, curtains and sites line
#: up and strikes come out with the right bearing. False draws the model
#: transposed (a N30E structure appears as N60E); use it only for meshes that
#: were already written as x = easting, y = northing. None = leave femtic's
#: module default (False) untouched.
MOD_MESH_SWAP_XY = True
if MOD_MESH_SWAP_XY is not None:
    fem.MESH_SWAP_XY = bool(MOD_MESH_SWAP_XY)

# --- Ocean / air handling (must match the inversion setup) ----------------
MOD_OCEAN = None
MOD_AIR_RHO = 1.0e9  # Ω·m  (region 0)
MOD_OCEAN_RHO = 0.25  # Ω·m  (region 1 when treated as ocean)

# ---------------------------------------------------------------------------
# Figure output format
# ---------------------------------------------------------------------------
#: One or more file extensions. Every QC / MOD_STATS figure is saved once
#: per entry (slice geometry resolved once and reused; the figure itself
#: is still rebuilt per format, since plot_model_slices doesn't expose a
#: way to re-save an already-built figure), so e.g. ["pdf", "jpg"] writes
#: both a vector version for print and a raster preview in one run. A bare
#: string ("pdf") also works and is treated as a single-entry list.
#: MOD_QC_FILE / MOD_STATS_DIR filenames below are built without an
#: extension; _plot_slice() appends each MOD_PLOT_FORMAT entry in turn.
#: Supported values (Matplotlib Agg-backend savefig formats):
#:   "pdf"  -- vector, multi-page-safe, default; best for print/publication
#:   "svg"  -- vector, editable in Illustrator/Inkscape
#:   "eps"  -- vector, legacy PostScript (no transparency support)
#:   "png"  -- raster, lossless, transparency-capable; good for slides/web
#:   "jpg" / "jpeg" -- raster, lossy, no transparency; small file size
#:   "tif" / "tiff"  -- raster, lossless, common in publication workflows
#:   "webp" -- raster, modern lossy/lossless web format
#: Raster formats (png/jpg/tif/webp) are rendered at MOD_DPI; vector
#: formats (pdf/svg/eps) are resolution-independent and MOD_DPI is ignored
#: except for any embedded raster elements (e.g. rasterized markers).
MOD_PLOT_FORMAT = ["pdf",] # "jpg"]

#: Normalised to a list regardless of whether a bare string or a list was
#: set above.
_MOD_PLOT_FORMATS = (
    [MOD_PLOT_FORMAT]
    if isinstance(MOD_PLOT_FORMAT, str)
    else list(MOD_PLOT_FORMAT)
)

# --- Geographic / UTM origin of the mesh centre ----------------------------
#: Set to None when MOD_ORIGIN_METHOD will estimate the origin from MOD_SITE_DAT.
MOD_UTM_ORIGIN_LAT = None  # decimal degrees, positive = North
MOD_UTM_ORIGIN_LON = None  # decimal degrees, positive = East
MOD_UTM_ORIGIN_E = None  # UTM easting  [km]
MOD_UTM_ORIGIN_N = None  # UTM northing [km]
MOD_UTM_ZONE_OVERRIDE = None  # override auto-derived zone; None = auto

#: "box"     → midpoint of UTM bounding box of all sites in MOD_SITE_DAT.
#: "average" → arithmetic mean of UTM coordinates in MOD_SITE_DAT.
#: None      → use the hard-coded literals above.
MOD_ORIGIN_METHOD = "box"

# --- Display coordinate system ---------------------------------------------
#: "model"  — axis ticks in model-local coordinates (default)
#: "utm"    — axis ticks in absolute UTM coordinates
#: "latlon" — axis ticks in decimal degrees
MOD_DISPLAY_COORDS = "latlon"

# --- Site overlay ------------------------------------------------------------
#: Primary source: mt_make_sitelist.py CSV (name,lat,lon,elev,sitenum,E,N).
#: Set to None to fall back to observe.dat / MOD_SITE_NUMBER.
MOD_SITE_DAT = ENSEMBLE_DIR + "templates/site.dat"

# --- Reference model (optional) -----------------------------------------------
#: A reference model to compare the ensemble with: a resistivity block file
#: (resistivity_block_iterX.dat) on the SAME mesh as MOD_MESH -- e.g. a
#: deterministic inversion, the prior/starting model or a published model.
#: Its region structure may differ from the members'. None = no reference
#: (everything below is then ignored). A missing file, or one with another
#: element count than MOD_MESH, switches the reference off with a message.
# MOD_REF_FILE = None  # e.g. ENSEMBLE_DIR + "reference/resistivity_block_iter20.dat"
MOD_REF_FILE =ENSEMBLE_DIR + "/templates/referencemodel.dat" 
#: Boreholes: add the reference profile as a dashed line "reference model"
#: to every MOD_BH panel. A MOD_BH entry can switch it off with ref=False, or
#: list "ref" in its "what" to force it on and to set its drawing position.
#: Style: MOD_BH_STYLE["ref"].
MOD_REF_BH = True
#: Legend entry of the reference line (drawn in every panel); None = none.
MOD_REF_LABEL = "reference model"

# ---------------------------------------------------------------------------
# Figure parameters (same names and meaning as in femtic_ens_plot_slices.py)
# ---------------------------------------------------------------------------
#: Default bottom of a profile ("z_bot" of a MOD_BH entry), [zmin, zmax] km,
#: only zmax is used. None = 20 km.
MOD_ZLIM = None

#: [log10_min, log10_max] Ohm.m: resistivity range of the profile panels and of
#: the heat-map bins unless MOD_BH_XLIM / an entry's "xlim" says otherwise;
#: None = from the data.
MOD_CLIM = [.0, 4.0]

MOD_DPI = 400  # figure DPI
MOD_DEPTH_KM = False  # depth axis in km (False: m)
#: Axis annotation font sizes and the figure title size.
MOD_TICK_FONTSIZE = 16
MOD_LABEL_FONTSIZE = 16
MOD_TITLE_FONTSIZE = MOD_LABEL_FONTSIZE + 10
#: Figure title (above all panels).
#:   "auto"            as before: "<ensemble directory name>  <ENSEMBLE_PREFIX>"
#:   None, False or "" no figure title.
#:   a string          used as given; {prefix} = ENSEMBLE_PREFIX, {dir} = name
#:                     of ENSEMBLE_DIR. Text with other braces is used as it
#:                     stands.
#: When the figure shows the converged and the perturbed models together, the
#: tag "(converged | perturbed reference)" is still appended to a title (not to
#: "no title"). The panel titles (borehole name, position) are not affected by
#: MOD_TITLE; MOD_PANEL_TITLES below switches them off. A dict
#: {"default": spec} is accepted too (one figure title, so only "default").
MOD_TITLE = None #"auto"
#: Panel titles (borehole name and position): True = as before, False = none.
MOD_PANEL_TITLES = True

#: Name of the perturbed reference file inside each member directory (only
#: written into the header of the perturbed-profile file; the results file
#: stores the name too, and that one wins).
ENS_PERTURBED_FILE = "referencemodel.dat"

#: Which models of the results file are drawn:
#:   "auto" (default) -- whatever the file holds, as before: the converged
#:       models; the perturbed models of a file written by femtic_ens_post.py
#:       with ENS_MODEL_SOURCE = "perturbed"; and, for a file written with
#:       "both", the converged and the perturbed models of the same members
#:       next to each other.
#:   "converged" -- the converged models only (the perturbed models of a "both"
#:       file are left out).
#:   "perturbed" -- the perturbed models only (the RTO prior draws). From a
#:       "both" file they are drawn alone, with mean, median and percentiles
#:       computed from them; the outputs then get ENS_PERTURBED_SUFFIX
#:       appended to MOD_BH_FILE, so that they do not overwrite those of the
#:       converged models. Sensitivity, bootstrap and SimRC statistics of the
#:       file belong to the converged models and are not available then.
#:   "both" -- converged and perturbed together; the file must have been
#:       written with ENS_MODEL_SOURCE = "both".
#: A choice that the file cannot give stops the script with a message.
ENS_MODEL_SOURCE = "auto"  # "auto" | "converged" | "perturbed" | "both"

#: Suffix of the files of the perturbed models: <MOD_BH_FILE><suffix>.npz (the
#: profiles of the perturbed models next to a converged one), the figure of the
#: perturbed models with MOD_BH_HEAT_FIGURE = "separate", and every output when
#: ENS_MODEL_SOURCE = "perturbed" is taken from a "both" file. Keep it equal to
#: ENS_PERTURBED_SUFFIX of femtic_ens_post.py (which adds it to ENSEMBLE_PREFIX
#: of a "perturbed" run).
ENS_PERTURBED_SUFFIX = "_perturbed"

# ---------------------------------------------------------------------------
# Radius average / median around a borehole (optional)
# ---------------------------------------------------------------------------
#: Radius (km) of a horizontal disc around every borehole; at each depth level
#: the resistivity over that disc is drawn next to the borehole profile.
#: None or 0 = off (figures as before). A MOD_BH entry's "radius" wins.
MOD_BH_RADIUS = 1.          # e.g. 1.0
#: ["avg"] (mean of log10 rho = geometric mean), ["med"] or both. An entry's
#: "radius_stat" wins; "rad_avg" / "rad_med" listed in "what" win over both.
#: Members: the disc statistic is taken for every member first; "avg" is then
#: the mean and "med" the median over the members.
MOD_BH_RADIUS_STAT = ["avg", "med"]
#: Points spread evenly by area over the disc. More = smoother and slower.
MOD_BH_RADIUS_POINTS = 500
#: A depth level is left blank unless at least this fraction of the points is
#: in the ground (inside the mesh and not air), e.g. above the valleys.
MOD_BH_RADIUS_MIN_FRAC = 0.25

# --- Borehole profiles (optional) --------------------------------------------
#: 1-D resistivity-depth profiles through the ensemble at vertical "boreholes".
#: One panel per entry, all panels in one figure (MOD_BH_FILE). An empty list
#: ([]) switches the block off. Entries are dicts, in the same spirit as
#: MOD_SLICES (plain horizontal positions are model-local km, depths km):
#:
#:   "name"  : str    -- panel title / key in the .npz file         (required)
#:   "x","y" : horizontal position. Plain float = model-local km (origin =
#:             mesh centre); (value, "utm") = UTM km in the mesh zone;
#:             (value, "latlon") = decimal degrees (x = longitude,
#:             y = latitude). x and y must carry the same tag. (required,
#:             unless "sites" is given)
#:   "sites" : instead of "x"/"y": "all" (every site in MOD_SITE_DAT) or a
#:             list of site names. The entry is then a template: it is
#:             expanded to one borehole per site, named after the site, with
#:             all other keys ("z_top", "z_bot", "dz", "what", "alpha",
#:             "xlim", "style") applied to each. Needs MOD_SITE_DAT.
#:   "n_random", "seed" : with "sites": use only N sites drawn at random
#:             (without replacement) from the selected ones; "seed" = int
#:             makes the draw reproducible, None (default) draws afresh
#:             every run. The chosen names are printed.
#:   "z_top" : float km (z-down, model datum) or "surface" = top of the first
#:             non-air element at (x, y) (sea level offshore). Default "surface".
#:   "z_bot" : float km, bottom of the profile. Default: MOD_ZLIM[1] if set,
#:             else 20 km.
#:   "dz"    : float km, sampling interval. Default 0.05 (50 m).
#:   "what"  : list of what to draw (order = drawing order). Any of
#:               "avg"          ensemble mean of log10(rho) (geometric mean)
#:               "med"          ensemble median
#:               "percentiles"  one line per level in PERCENTILES
#:               "p50", "p15_9" ... single percentile(s), keys as in
#:                              MOD_STATS_WHAT
#:               "sigma1"       the 1-sigma quantile pair, P15.87 and P84.13 of
#:                              the members (log10 rho), two lines
#:               "sigma2"       the 2-sigma pair, P2.28 and P97.72
#:               "ensemble"     every accepted member, thin lines drawn with
#:                              opacity "alpha"
#:               "best"         the best-nRMS member
#:               "heatmap"      density heat map of the ensemble: at every
#:                              depth level the members' log10(rho) are
#:                              histogrammed (MOD_BH_HEAT_BINS bins across
#:                              the panel's resistivity range) and shown as
#:                              a colour image behind all other items; one
#:                              colour bar per figure. See MOD_BH_HEAT_*.
#:                              Combine freely with "ensemble" (lines on
#:                              top of it), "med", "sigma1", ... Put it
#:                              anywhere in "what" -- it is always drawn at
#:                              the bottom.
#:               "isolines"     the same density as isolines instead of the
#:                              colour image: contour lines at the levels
#:                              MOD_BH_ISO_LEVELS (entry key "iso_levels") in
#:                              the units of the heat map (fraction of the
#:                              members per bin). Same histogram, bins and
#:                              colour scale as "heatmap" (MOD_BH_HEAT_*), so
#:                              equal levels mean equal fractions. Lines are
#:                              coloured by level with a colour bar
#:                              (MOD_BH_ISO_CMAP) unless the same panel also
#:                              has a "heatmap" (then black). An alternative
#:                              to "heatmap" and to "ensemble"; it may also
#:                              be combined with either. Drawn in the order
#:                              of "what", above the image.
#:               "ref"          the reference model (MOD_REF_FILE); added
#:                              automatically (drawn last, on top) when
#:                              MOD_REF_BH is True; list it here to choose its
#:                              position, or to force it on when MOD_REF_BH is
#:                              False
#:             Default ["avg", "percentiles"].
#:   "ref"   : False = no reference line in this panel although MOD_REF_BH is
#:             True. Default True.
#:   "alpha" : opacity of the "ensemble" lines, 0..1. Default MOD_BH_ALPHA.
#:   "xlim"  : [rho_min, rho_max] in Ohm.m for this panel (default MOD_BH_XLIM).
#:   "heat_bins" : bins of the "heatmap" (and "isolines") for this entry: an
#:             int (number of equal bins in log10(rho) across the panel's
#:             xlim) or an increasing list of log10(rho) bin edges. Default
#:             MOD_BH_HEAT_BINS.
#:   "iso_levels", "iso_smooth" : the levels / smoothing of the "isolines" of
#:             this entry. Default MOD_BH_ISO_LEVELS / MOD_BH_ISO_SMOOTH.
#:   "per_decade", "z_first" : log-spaced sampling for a logarithmic depth axis
#:             (MOD_BH_DEPTH_SCALE = "log"): per_decade 0= int levels per decade
#:             of depth below "z_top", starting z_first km below it (default
#:             0.0001 = 0.1 m) down to "z_bot". Replaces the fixed "dz" for
#:             this entry (dz is then only the scan step of z_top="surface").
#:   "radius" : km, horizontal disc around the borehole for the statistics
#:             over an area (default MOD_BH_RADIUS; None or 0 = off).
#:   "radius_stat" : "avg", "med" or both (default MOD_BH_RADIUS_STAT).
#:   "style" : dict of per-entry style overrides, keyed like MOD_BH_STYLE.
#: Air and out-of-mesh levels are left as gaps.
MOD_BH = [
    # dict(
    #     name="model centre",
    #     x=0.0,
    #     y=0.0,  # km, model-local
    #     z_top="surface",
    #     z_bot=4.0,
    #     dz=0.05,  # km
    #     what=["ensemble", "med", "sigma1". "sigma2",],  # ensemble first = underneath
    #     alpha=0.3,
    # ),
    # dict(sites="all", n_random=6, seed=1,   # 6 random sites, reproducible
    #      z_bot=5.0, what=["ensemble", "med", "sigma1"], alpha=0.05),
    #     what=["ensemble", "med", "sigma1". "sigma2",],  # ensemble first = underneath
    #     alpha=0.3,
    # dict(sites="all", z_top="surface", z_bot=4.0, dz=0.05,   # one panel per site
    #          what=["heatmap", "med", "sigma1", "sigma2",],  # ensemble first = underneath
    #          alpha=0.4, xlim=[1., 10000.],),
    # dict(sites="all", z_top="surface", z_bot=4.0, dz=0.05,   # density as isolines
    #          what=["isolines", "med", "sigma1"], xlim=[1., 10000.],
    #          iso_levels=[0.05, 0.1, 0.2, 0.4]),
    # dict(sites=["SITE01", "SITE07"], z_bot=5.0, what=["med", "best"]),
    # dict(name="SV-108",
    #      x=(6.053423 , "latlon"), y=(45.92574, "latlon"),
    #      z_top="surface", z_bot=2., dz=0.05,
    #      what=["heatmap", "med", "sigma1", "sigma2", ],
    #      alpha=0.4, xlim=[1., 10000.],), 
    # dict(name="SV-109",
    #      x=(6.05340119, "latlon"), y=(45.940467, "latlon"),
    #      z_top="surface", z_bot=2., dz=0.05,
    #      what=["heatmap", "med", "sigma1", "sigma2", ],
    #      alpha=0.4, xlim=[1., 10000.],),
    # dict(name="Epagny1996 r=0.5 km",       # with mean and median within 1 km
    #      x=(6.0883, "latlon"), y=(45.9383, "latlon"), z_bot=5.0, dz=0.05, 
    #      what=["heatmap","med","sigma1"], radius=0.5, xlim=[1, 10000.]),
    dict(name="SV 108 r=0.5 km",       # with mean and median within 1 km
      x=(6.053423 , "latlon"), y=(45.92574, "latlon"), z_bot=2.0, dz=0.05, 
     what=["heatmap","med","sigma1"], radius=0.5, xlim=[1, 10000.]),
    dict(name="SV 109 r=0.5 km",       # with mean and median within 1 km
      x=(6.05340119, "latlon"), y=(45.940467, "latlon"), z_bot=2.0, dz=0.05, 
     what=["heatmap","med","sigma1"], radius=0.5, xlim=[1, 10000.]),

    # dict(name="Epagny1996",
    #      x=(6.0883, "latlon"), y=(45.9383, "latlon"),
    #      z_top="surface", z_bot=3.0,
    #      dz=0.05,   # km: regular depth sampling (linear depth axis)
    #      what=["heatmap", "med", "sigma1"],   # add "sigma2" for the 2-sigma pair
    #      alpha=0.4, xlim=[10., 10000.],),
    # dict(name="IDDP1 well",
    #      x=(-16.76452, "latlon"), y=(65.71588, "latlon"),
    #      z_top="surface", z_bot=10.0,
    #      dz=0.05,   # km: regular depth sampling (linear depth axis)
    #      what=["heatmap", "med", "sigma1"],   # add "sigma2" for the 2-sigma pair
    #      alpha=0.4, xlim=[0.1, 10000.],),


]

#: Output path (no extension) of the borehole figure; one file per
#: MOD_PLOT_FORMAT entry is written.
MOD_BH_FILE = RESULTS_DIR + ENSEMBLE_PREFIX + "_boreholes_SV10X_mean0.5km"
#: Export the sampled profiles (depth, statistics, all members) to an .npz
#: next to MOD_BH_FILE (<MOD_BH_FILE>.npz). False = skip.
MOD_BH_NPZ = True
#: Default opacity of the "ensemble" lines (per-entry "alpha" overrides).
MOD_BH_ALPHA = 0.15
#: x-axis (resistivity) range in Ohm.m, log scale. None = 10**MOD_CLIM
#: (shared with the slice figures); if MOD_CLIM is None too, auto.
MOD_BH_XLIM = None
#: Panel size [width, height] in cm and number of panel columns
#: (None = up to 4 columns). MOD_BH_PER_FIG = maximum panels per figure
#: (None = all in one); further figures get a _01, _02, ... suffix. Useful
#: with "sites".
MOD_BH_PANEL_SIZE = [16.0, 20.0]
MOD_BH_NCOLS = 1
MOD_BH_PER_FIG = 10
#: True = all panels use one common depth range (union of the entries'
#: ranges), so profiles can be compared by eye.
MOD_BH_SHARE_DEPTH = True
#: Matplotlib legend location per panel; None = no legend.
MOD_BH_LEGEND_LOC = "best"
#: Heat map ("heatmap" in a MOD_BH entry's "what", and the "isolines", which
#: contour the same histogram): number of bins in
#: log10(rho) across the panel's resistivity range (the entry's "xlim", else
#: MOD_BH_XLIM, else 10**MOD_CLIM; if all are None, the range of the
#: members' values at that borehole). May also be a list of log10(rho) bin
#: edges. Members outside the range are not shown (e.g. ocean cells at
#: 0.25 Ohm.m with xlim [1, 1e4]); the fractions still refer to all valid
#: members, so such a level sums to less than 1. A per-entry "heat_bins"
#: overrides this.
MOD_BH_HEAT_BINS = 50
#: Colour scale of the heat map, one scale (and one colour bar) per figure:
#:   "fraction" : fraction of the valid members falling into a bin (a depth
#:                level sums to 1 if all members are inside the range) --
#:                comparable between depths, boreholes and ensembles of
#:                different size.
#:   "row_max"  : every depth level scaled to its own maximum (1 = most
#:                populated bin) -- shows the shape of the distribution
#:                even where it is broad (small fractions).
#:   "pdf"      : probability density per unit log10(rho): the fraction divided
#:                by the bin width in log10(rho). Independent of the bin width
#:                (comparable between "heat_bins" settings) and integrates to 1
#:                over a depth level whose members are all inside the range; the
#:                natural unit for "log(pdf)" plots (MOD_BH_HEAT_SCALE = "log").
#:   "count"    : number of members per bin (fraction times the number of
#:                members). Natural for a small ensemble; with a log scale the
#:                scale starts at 1 member. Not comparable between ensembles of
#:                different size.
#: The .npz always holds the fractions; "row_max", "pdf" and "count" are
#: display options only.
MOD_BH_HEAT_NORM = "count"
#: Colormap of the heat map (any Matplotlib name; light = few members). A
#: single-hue light-to-dark map ("Greys", "Blues", "Purples", ...) keeps the
#: lines on top readable. MOD_BH_STYLE["heatmap"] or an entry's
#: style=dict(heatmap=dict(cmap=...)) overrides it; the colour bar uses the
#: cmap of the first panel that draws a heat map.
MOD_BH_HEAT_CMAP = "plasma_r"
#: Shape of the colour scale between MOD_BH_HEAT_VMIN and MOD_BH_HEAT_VMAX:
#:   "linear" : colour proportional to the value (default; unchanged output)
#:   "sqrt"   : square-root scale -- lifts the low densities, keeps the
#:              peaks distinguishable
#:   "log"    : logarithmic scale, over the decades between VMIN and VMAX
#:              (default VMIN = smallest non-zero value of the figure, i.e.
#:              one member); empty bins (0) are left blank (see also
#:              MOD_BH_HEAT_WHITE_BG; "linear" / "sqrt" colour them).
MOD_BH_HEAT_SCALE = "linear"
#: Lower end of the colour scale. None = 0 ("linear" / "sqrt"); the smallest
#: non-zero value of the figure ("log"; a log scale needs a value > 0). A
#: number sets it explicitly, e.g. 0.02 to blank out bins holding less than
#: 2 % of the members; values below it get the lowest colour (an arrow on the
#: colour bar) -- they are NOT left out, unless MOD_BH_HEAT_WHITE_BG = True
#: (then they stay blank, as do the empty bins).
MOD_BH_HEAT_VMIN = None 
# 10.0 ** -2.5   # colour bar from log(pdf) = -2.5; None = smallest value
#: Upper end of the colour scale (in the units of MOD_BH_HEAT_NORM, e.g. a
#: number of members with "count"; "row_max" is always 1).
#: None = for "linear" / "sqrt" the 99th percentile of the non-zero fractions
#: of all panels of the figure, so that a few levels in which every member has
#: the same value (the ocean, fixed regions: fraction 1) do not wash out the
#: rest (the colour bar then ends in an arrow); for "log" the maximum. A
#: number sets it explicitly (1.0 = the full range).
MOD_BH_HEAT_VMAX = None
#: Draw the colour bar of the heat map (one per figure).
MOD_BH_HEAT_CBAR = True
#: Side of the heat-map colour bar: None or "panel" = at the right of the
#: panels (as before); "right", "left", "top", "bottom" = at that side of the
#: panel grid (horizontal bar for "top" / "bottom").
MOD_BH_HEAT_CBAR_LOCATION = "bottom"
#: Length of the colour bar as a fraction of the side of the panel grid.
MOD_BH_HEAT_CBAR_SHRINK = 0.80
#: Thickness of the colour bar in cm; None = automatic (as before).
MOD_BH_HEAT_CBAR_THICKNESS = None
#: Log colour scale only (MOD_BH_HEAT_SCALE = "log"): empty bins (density 0)
#: take the lowest colour of the scale instead of staying blank, so the
#: whole panel is filled (air / outside the mesh stays blank).
#: True  = dark background: empty bins (and bins below MOD_BH_HEAT_VMIN) in the
#:         lowest colour of the scale.
#: False = empty bins blank (white); bins below MOD_BH_HEAT_VMIN still get the
#:         lowest colour.
#: No effect on a "linear" / "sqrt" scale, which always colours the empty
#: bins; ignored with MOD_BH_HEAT_WHITE_BG = True.
MOD_BH_HEAT_FLOOR = False
#: White background, on ANY colour scale (linear, sqrt, log): empty bins
#: (density 0) and bins below the lower end of the colour scale
#: (MOD_BH_HEAT_VMIN) are left blank, so the white axes background shows
#: instead of the lowest colour of the colormap. Takes precedence over
#: MOD_BH_HEAT_FLOOR. With MOD_BH_HEAT_VMIN = None only the empty bins are
#: blank (the scale starts at 0 for "linear" / "sqrt", at the smallest non-zero
#: value for "log"); set a VMIN to blank the sparse tails as well, e.g.
#: MOD_BH_HEAT_VMIN = 0.01 (norm "pdf": a density of 0.01 per unit log10 rho;
#: norm "count": MOD_BH_HEAT_VMIN = 2 blanks bins with fewer than 2 members).
MOD_BH_HEAT_WHITE_BG = True
#: Log colour scale only: label the colour bar with log10 of the values (ticks
#: -2.5, -2, ... 0 instead of 0.01, 0.1, 1; label "log(pdf)" with
#: MOD_BH_HEAT_NORM = "pdf"). The colours do not change, only the labels.
MOD_BH_HEAT_CBAR_LOG10 = False
#: Resistivity axis labelled in log10 units: 0, 1, 2 ... for 1, 10, 100 Ohm.m,
#: label "log10 resistivity (Ohm.m)" (the axis itself stays logarithmic, so
#: MOD_BH_XLIM, "xlim" and the markers remain in Ohm.m).
MOD_BH_X_LOG10 = True
#: Depth axis: "linear" (default) = depth in the model datum as before; "log" =
#: depth BELOW THE TOP of each profile on a logarithmic axis (the level at the
#: top itself cannot be shown; marker depths become depths below the top). Use
#: it with log-spaced profiles: the entry keys "per_decade" / "z_first".
MOD_BH_DEPTH_SCALE = "linear"
#: A log(pdf) density plot in viridis with red / black lines, e.g.:
#:   MOD_BH_HEAT_NORM = "pdf";  MOD_BH_HEAT_SCALE = "log"
#:   MOD_BH_HEAT_CMAP = "viridis";  MOD_BH_HEAT_FLOOR = True
#:   MOD_BH_HEAT_CBAR_LOG10 = True;  MOD_BH_X_LOG10 = True
#:   MOD_BH_HEAT_BINS = 60;  MOD_BH_NCOLS = 1;  what=["heatmap", "med", "sigma1"]
#: (add MOD_BH_DEPTH_SCALE = "log" with "per_decade" = 10, MOD_DEPTH_KM = False
#: for depth in metres on a log axis; MOD_BH_HEAT_WHITE_BG = True for a white
#: background instead of the lowest colour, with any MOD_BH_HEAT_SCALE).

# --- Isolines of the density ("isolines" in "what") --------------------------
#: The isolines contour the heat map's histogram (MOD_BH_HEAT_BINS bins per
#: depth level; values = MOD_BH_HEAT_NORM units, scale = MOD_BH_HEAT_SCALE /
#: _VMIN / _VMAX), so the levels are read in the same units as the colour bar
#: of the heat map. An entry's "iso_levels" / "iso_smooth" override these.
#: Levels: None = 5 levels equally spaced on the colour scale (rounded to two
#: significant figures; a log scale gives log-spaced levels); an int N = N such
#: levels; a list = these levels, e.g. [0.05, 0.1, 0.2, 0.4] (fraction of the
#: members per bin; with MOD_BH_HEAT_NORM = "row_max": fractions of the
#: per-depth maximum, 0..1; with "count": numbers of members, e.g.
#: [2, 5, 10]). A level above the largest density of a panel draws nothing
#: there (a note says so).
MOD_BH_ISO_LEVELS = None
#: Colormap that colours the lines by level (the colour bar of the figure then
#: shows the same scale; it is drawn if MOD_BH_HEAT_CBAR). None = black lines
#: (give the levels away with MOD_BH_ISO_LABELS). In a panel that also draws a
#: "heatmap" the lines are black unless MOD_BH_STYLE["isolines"] names a
#: "cmap" or a "color".
MOD_BH_ISO_CMAP = "plasma_r"
#: Gaussian smoothing of the density before it is contoured, in cells: a
#: number (both directions) or (depth, resistivity), e.g. (0, 1) = one bin
#: along resistivity. 0 = none. The histogram of a small ensemble is rough;
#: smoothing lowers the peaks, so levels then refer to the smoothed density.
#: The heat map and the .npz always hold the raw histogram. Needs scipy.
MOD_BH_ISO_SMOOTH = 0.5
#: Write the level on the lines, and its format.
MOD_BH_ISO_LABELS = False
MOD_BH_ISO_LABEL_FMT = "%.2g"

# --- Sharing the heat-map colour scale ---------------------------------------
#: Colours of two heat maps are only comparable if the bin edges (bin width
#: changes the fractions), the colour limits and the colormap are the same.
#:   False (default) = one colour scale per figure (as before). With
#:       ENS_MODEL_SOURCE = "both" the converged and the perturbed heat maps of a
#:       figure always share it.
#:   True = ONE scale for ALL figures of the run (every MOD_BH_PER_FIG chunk,
#:       converged and perturbed): the automatic MOD_BH_HEAT_VMAX is taken over
#:       all of them, so equal colours mean equal fractions in every panel.
MOD_BH_HEAT_SHARE_SCALE = True

#: ENS_MODEL_SOURCE = "both" only. "combined" (default) = ONE figure per chunk
#: with the converged and the perturbed panel of each borehole side by side
#: (the figure is twice as wide: 2 x MOD_BH_NCOLS columns) and ONE colour bar,
#: written to MOD_BH_FILE. "separate" = one figure per source, MOD_BH_FILE
#: (converged) and MOD_BH_FILE + ENS_PERTURBED_SUFFIX (perturbed), same scale,
#: each with its own (identical) colour bar.
MOD_BH_HEAT_FIGURE = "combined"

#: JSON file to save / reuse the colour scale across runs (a converged and a
#: perturbed run, other ensembles, femtic_ens_plot.py -- same format); None =
#: off. It holds the resolved "scale", "norm", "vmin", "vmax", "cmap" and, when
#: all panels use the same bins, the "edges" (log10 Ohm.m); a hand-written file
#: may hold only some of these keys, the rest then comes from MOD_BH_HEAT_*.
#: Values read from the file replace MOD_BH_HEAT_SCALE / _NORM / _VMIN / _VMAX /
#: _CMAP and, if "edges" is present, the bins of EVERY heat map (the entries'
#: "heat_bins" / "xlim"-derived bins); they apply to all heat maps of the run.
#: Example: RESULTS_DIR + "heat_colorscale.json"
MOD_BH_HEAT_SCALE_FILE = None
#: "write" = always (over)write the file with the scale of this run; "read" =
#: use it (stop if it is missing); "auto" (default) = read it if it exists,
#: else write it -- the same setting then serves the first run (writes) and
#: every later one (reads).
MOD_BH_HEAT_SCALE_IO = "auto"
#: Line style per drawn item, keyed "avg", "med", "best", "ensemble",
#: "percentiles" (all percentile lines), a single percentile key such as
#: "p50", or "sigma1" / "sigma2" (both lines of the pair). Any Matplotlib Line2D keyword is allowed. "percentiles" may carry
#: "cmap" instead of "color": the lines are then coloured by level from that
#: colormap. Per-entry "style" dicts override these.
MOD_BH_STYLE = {
    "avg": dict(color="black", lw=2.0, ls="-"),
    "med": dict(color="black", lw=1.2, ls="-"),
    "best": dict(color="tab:orange", lw=1.6, ls="-"),
    "ensemble": dict(color="0.5", lw=0.7, ls="-"),
    "percentiles": dict(cmap="viridis", lw=1.2, ls="--"),
    "sigma1": dict(color="red", lw=2.0, ls="-"),
    "sigma2": dict(color="red", lw=1.2, ls="--"),
    "ref": dict(color="black", lw=2.2, ls="--"),
    # statistics over the disc (MOD_BH_RADIUS): mean and median
    "rad_avg": dict(color="tab:green", lw=1.8, ls="-"),
    "rad_med": dict(color="tab:green", lw=1.8, ls="-."),
    # heat map: any pcolormesh keyword, and "cmap" to override
    # MOD_BH_HEAT_CMAP (the colour scale itself: MOD_BH_HEAT_SCALE / _VMIN /
    # _VMAX; the colour bar uses the cmap of the first panel with a heat map)
    "heatmap": dict(rasterized=True),
    # isolines: any Axes.contour keyword (lw / ls / color are accepted for
    # linewidths / linestyles / colors); "cmap" or "color" here replace
    # MOD_BH_ISO_CMAP
    # "isolines": dict(lw=1.0),
}
if MOD_BH_HEAT_NORM not in ("fraction", "row_max", "pdf", "count"):
    raise ValueError(
        f"MOD_BH_HEAT_NORM must be 'fraction', 'row_max', 'pdf' or 'count', "
        f"got {MOD_BH_HEAT_NORM!r}."
    )
if MOD_BH_DEPTH_SCALE not in ("linear", "log"):
    raise ValueError(
        f"MOD_BH_DEPTH_SCALE must be 'linear' or 'log', "
        f"got {MOD_BH_DEPTH_SCALE!r}."
    )
if MOD_BH_HEAT_SCALE not in ("linear", "sqrt", "log"):
    raise ValueError(
        f"MOD_BH_HEAT_SCALE must be 'linear', 'sqrt' or 'log', "
        f"got {MOD_BH_HEAT_SCALE!r}."
    )
if MOD_BH_HEAT_VMIN is not None and MOD_BH_HEAT_VMIN < 0:
    raise ValueError("MOD_BH_HEAT_VMIN must be >= 0 (or None).")
if MOD_BH_HEAT_SCALE == "log" and MOD_BH_HEAT_VMIN is not None:
    if MOD_BH_HEAT_VMIN <= 0:
        raise ValueError("MOD_BH_HEAT_SCALE='log' needs MOD_BH_HEAT_VMIN > 0.")
if MOD_BH_ISO_LEVELS is not None:
    try:  # a positive number of levels, or a list of positive levels
        _iso_ok = (int(MOD_BH_ISO_LEVELS) >= 1 if np.ndim(MOD_BH_ISO_LEVELS) == 0
                   else bool(np.all(np.asarray(MOD_BH_ISO_LEVELS, dtype=float) > 0)))
    except (TypeError, ValueError):
        _iso_ok = False
    if not _iso_ok:
        raise ValueError(
            f"MOD_BH_ISO_LEVELS must be None, a number of levels >= 1 or a "
            f"list of levels > 0, got {MOD_BH_ISO_LEVELS!r}."
        )
if np.any(np.asarray(MOD_BH_ISO_SMOOTH, dtype=float) < 0):
    raise ValueError(
        f"MOD_BH_ISO_SMOOTH must be >= 0 (number or (depth, rho)), "
        f"got {MOD_BH_ISO_SMOOTH!r}."
    )
if MOD_BH_HEAT_FIGURE not in ("combined", "separate"):
    raise ValueError(
        f"MOD_BH_HEAT_FIGURE must be 'combined' or 'separate', "
        f"got {MOD_BH_HEAT_FIGURE!r}."
    )
if MOD_BH_HEAT_SCALE_IO not in ("auto", "read", "write"):
    raise ValueError(
        f"MOD_BH_HEAT_SCALE_IO must be 'auto', 'read' or 'write', "
        f"got {MOD_BH_HEAT_SCALE_IO!r}."
    )
if (
    MOD_BH
    and MOD_BH_HEAT_SCALE_FILE
    and MOD_BH_HEAT_SCALE_IO == "read"
    and not os.path.isfile(MOD_BH_HEAT_SCALE_FILE)
):
    raise ValueError(
        f"MOD_BH_HEAT_SCALE_IO='read' but MOD_BH_HEAT_SCALE_FILE does not "
        f"exist: {MOD_BH_HEAT_SCALE_FILE}"
    )


#: When True (default) and this script is running inside Spyder, every
#: saved figure is also displayed inline (Spyder's Plots pane) via
#: plt.show(), in addition to being written to disk -- no change to what
#: gets saved. Has no effect outside Spyder (plain python / other IDEs
#: still save-only, matching prior behaviour); set False to disable even
#: under Spyder.
MOD_SHOW_IN_SPYDER = True

# ---------------------------------------------------------------------------
# Verbose output
# ---------------------------------------------------------------------------
OUT = True

#: Detected once at import time; utl.runtime_env() returns 'spyder' when
#: running inside Spyder's IPython console (SPYDER_KERNEL env var / spyder_
#: kernels module), 'jupyter'/'ipython-*'/'python' otherwise.
_IN_SPYDER = utl.runtime_env() == "spyder"
_SHOW_PLOTS = MOD_SHOW_IN_SPYDER and _IN_SPYDER
if _IN_SPYDER:
    print(
        f"Detected Spyder — inline figure display {'enabled' if _SHOW_PLOTS else 'disabled (MOD_SHOW_IN_SPYDER=False)'}.\n"
    )


# ===========================================================================
# Main
# ===========================================================================
if not MOD_BH:
    sys.exit("MOD_BH is empty - nothing to plot.")

# --- (1) Read the results written by femtic_ens_post.py ---------------------
try:
    res = fem.read_ensemble_results(ENSEMBLE_RESULTS, NPZ_PREFIX, out=OUT)
    res = fem.select_ensemble_source(res, ENS_MODEL_SOURCE, out=OUT)
    tpl, _from_vector = fem.resolve_results_template(
        res, TEMPLATE_BLOCK, ocean=MOD_OCEAN
    )
    struct = fem._read_resistivity_block_struct(tpl, ocean=MOD_OCEAN, out=False)
    mesh = fem.BoreholeMesh(MOD_MESH)
except (FileNotFoundError, KeyError, ValueError) as _exc:
    sys.exit(f"femtic_ens_plot_bh.py: {_exc}")
if OUT:
    fem.print_results_contents(ENSEMBLE_RESULTS, prefix=res["prefix"])

P = res["prefix"]
ens_matrix = res["ens"]
pert_matrix = res["pert"]  # perturbed models of the same members, or None
model_list = res["model_list"]  # [[block file, iteration, nRMS], ...]
_ENS_SRC = res["model_source"]  # "converged" | "perturbed"
_best_i = res["best_index"]
_best_file = res["best_file"]
_pert_name = res["perturbed_file"] or ENS_PERTURBED_FILE
# The perturbed models of a "both" file drawn alone (ENS_MODEL_SOURCE =
# "perturbed"): own file names, so that the converged figures are not
# overwritten.
_swapped = bool(res.get("source_swapped"))
_BH_FILE = MOD_BH_FILE + (ENS_PERTURBED_SUFFIX if _swapped else "")
_members = [m[0] for m in model_list]
_best_member_file = _best_file
if _swapped:
    _members = [os.path.join(os.path.dirname(f), _pert_name) for f in _members]
    _best_member_file = os.path.join(os.path.dirname(_best_file), _pert_name)
stat_map, _value_keys = fem.ensemble_stat_map(res)

# --- (2) UTM origin (needed for positions given in utm / latlon) -------------
_origin_e, _origin_n = fem.utm_km_to_m(
    MOD_UTM_ORIGIN_E, MOD_UTM_ORIGIN_N, name="MOD_UTM_ORIGIN_E / _N")
(
    utm_e,
    utm_n,
    utm_lat,
    utm_lon,
    utm_zone,
    utm_north,
    _site_xys,
    _obs_coords_only,
) = fem.resolve_origin_and_sites(
    site_dat=MOD_SITE_DAT,
    site_names=None,
    site_number=None,
    observe_file=ENSEMBLE_DIR + "templates/observe.dat",
    origin_e=_origin_e,
    origin_n=_origin_n,
    origin_lat=MOD_UTM_ORIGIN_LAT,
    origin_lon=MOD_UTM_ORIGIN_LON,
    zone_override=MOD_UTM_ZONE_OVERRIDE,
    origin_method=MOD_ORIGIN_METHOD,
    plot_sites=False,
)

# --- (3) Reference model, colour scale, borehole list ------------------------
print("\nBOREHOLES:")

# Reference model (MOD_REF_FILE): log10(rho) per element, air = NaN, ocean =
# MOD_OCEAN_RHO (as for the ensemble lines). Wanted when MOD_REF_BH is on or a
# MOD_BH entry lists "ref" in its "what".
_REF = fem.ReferenceModel(MOD_REF_FILE, ocean=MOD_OCEAN, ocean_rho=MOD_OCEAN_RHO)
_ref_el = None
if MOD_REF_BH or any("ref" in (_t.get("what") or ()) for _t in MOD_BH):
    _ref_el = _REF.element_log10(mesh.n_elem)
    if _ref_el is not None:
        print(f"  reference model for the profiles: {MOD_REF_FILE}")

# Heat-map colour scale (configuration, laid over by MOD_BH_HEAT_SCALE_FILE
# when that is read: its bin edges decide how the profiles are binned).
try:
    cs, io = fem.heat_scale_init(
        fem.heat_scale_defaults(
            scale=MOD_BH_HEAT_SCALE,
            norm=MOD_BH_HEAT_NORM,
            vmin=MOD_BH_HEAT_VMIN,
            vmax=MOD_BH_HEAT_VMAX,
            cmap=MOD_BH_HEAT_CMAP,
        ),
        MOD_BH_HEAT_SCALE_FILE,
        MOD_BH_HEAT_SCALE_IO,
        any(_k in (_t.get("what") or ())
            for _t in MOD_BH for _k in fem.BOREHOLE_DENSITY_KEYS),
        out=OUT,
    )
except (FileNotFoundError, ValueError) as _exc:
    sys.exit(f"femtic_ens_plot_bh.py: {_exc}")

# Expand "sites" templates (one borehole per site, from MOD_SITE_DAT).
specs = fem.expand_site_templates(MOD_BH, MOD_SITE_DAT, utm_e, out=OUT)

# --- (4) Sample the ensemble along the boreholes -------------------------------
try:
    smp = fem.sample_boreholes(
        specs,
        mesh=mesh,
        struct=struct,
        ens=ens_matrix,
        stat_map=stat_map,
        value_keys=_value_keys,
        best_i=_best_i,
        percentiles=res["prc_levels"],
        utm=(utm_e, utm_n, utm_zone, utm_north),
        cs=cs,
        pert=pert_matrix,
        ref_el=_ref_el,
        ref_default=MOD_REF_BH,
        ocean_rho=MOD_OCEAN_RHO,
        zlim_km=MOD_ZLIM,
        display_coords=MOD_DISPLAY_COORDS,
        heat_bins=MOD_BH_HEAT_BINS,
        xlim=fem.borehole_global_xlim(MOD_BH_XLIM, MOD_CLIM),
        radius_km=MOD_BH_RADIUS,
        radius_stat=MOD_BH_RADIUS_STAT,
        radius_points=MOD_BH_RADIUS_POINTS,
        radius_min_frac=MOD_BH_RADIUS_MIN_FRAC,
    )
except ValueError as _exc:
    sys.exit(f"femtic_ens_plot_bh.py: {_exc}")
profiles = smp["profiles"]
if not profiles:
    sys.exit("  MOD_BH: no usable borehole - nothing plotted.")

# --- (5) Figures, sources and colour scales (also writes the scale file) ------
plan = fviz.plan_borehole_figures(
    profiles,
    cs,
    io,
    per_fig=MOD_BH_PER_FIG,
    layout=MOD_BH_HEAT_FIGURE,
    share_scale=MOD_BH_HEAT_SHARE_SCALE,
    scale_file=MOD_BH_HEAT_SCALE_FILE,
    default_source=_ENS_SRC,
    ensemble=P,
    n_members=int(ens_matrix.shape[0]),
)

# --- (6) Profiles as .npz ------------------------------------------------------
os.makedirs(os.path.dirname(_BH_FILE) or ".", exist_ok=True)
if MOD_BH_NPZ:
    _bh_meta = dict(
        ensemble_prefix=P,
        ensemble_source=_ENS_SRC,
        depth_unit="m, z positive-down, model datum",
        rho_unit="Ohm.m (NaN = air / outside mesh)",
        heat_unit=(
            "heat_<name>: (n_levels, n_bins) fraction of the "
            "valid members per bin (rows sum to 1 when all "
            "members are inside the edges); "
            "heat_edges_<name>: bin edges in log10(Ohm.m)"
        ),
        ens_model_source_setting=ENS_MODEL_SOURCE,
        members=_members,
        best_member=_best_member_file,
        reference_file=(MOD_REF_FILE if _ref_el is not None else None),
        percentiles=[float(v) for v in res["prc_levels"]],
        boreholes=smp["hdr"],
        colour_scale=plan["header"],
    )
    _bh_npz = dict(smp["npz"])
    _bh_npz["header"] = np.array(json.dumps(_bh_meta, indent=2))
    np.savez_compressed(_BH_FILE + ".npz", **_bh_npz)
    print(f"  profiles saved -> {_BH_FILE}.npz")
    if smp["npz_pert"]:
        # the perturbed models of the same members, same layout
        _bh_npz_p = dict(smp["npz_pert"])
        _bh_npz_p["header"] = np.array(
            json.dumps(
                dict(
                    _bh_meta,
                    ensemble_source="perturbed",
                    members=[
                        os.path.join(os.path.dirname(m[0]), _pert_name)
                        for m in model_list
                    ],
                    best_member=os.path.join(
                        os.path.dirname(_best_file), _pert_name
                    ),
                    boreholes=smp["hdr_pert"],
                ),
                indent=2,
            )
        )
        _fp = _BH_FILE + ENS_PERTURBED_SUFFIX + ".npz"
        np.savez_compressed(_fp, **_bh_npz_p)
        print(f"  profiles saved -> {_fp}")

# --- (7) Draw ------------------------------------------------------------------
def _figure_title():
    """Figure title from MOD_TITLE: a string, or None for no title."""
    _dir = os.path.basename(os.path.normpath(ENSEMBLE_DIR))
    _auto = _dir + "  " + P + ("  (perturbed reference)" if _swapped else "")
    _t = fviz.resolve_title(MOD_TITLE, None, _auto, name="MOD_TITLE",
                            prefix=P, dir=_dir)
    return _t if _t != "" else None


_opts = fviz.BoreholeFigureOptions(
    line_style=MOD_BH_STYLE,
    alpha=MOD_BH_ALPHA,
    xlim=fem.borehole_global_xlim(MOD_BH_XLIM, MOD_CLIM),
    ncols=MOD_BH_NCOLS,
    panel_size=MOD_BH_PANEL_SIZE,
    share_depth=MOD_BH_SHARE_DEPTH,
    legend_loc=MOD_BH_LEGEND_LOC,
    heat_cbar=MOD_BH_HEAT_CBAR,
    heat_cbar_location=MOD_BH_HEAT_CBAR_LOCATION,
    heat_cbar_shrink=MOD_BH_HEAT_CBAR_SHRINK,
    heat_cbar_thickness=(MOD_BH_HEAT_CBAR_THICKNESS / 2.54
                         if MOD_BH_HEAT_CBAR_THICKNESS is not None else None),
    iso_levels=MOD_BH_ISO_LEVELS,
    iso_cmap=MOD_BH_ISO_CMAP,
    iso_smooth=MOD_BH_ISO_SMOOTH,
    iso_labels=bool(MOD_BH_ISO_LABELS),
    iso_label_fmt=MOD_BH_ISO_LABEL_FMT,
    heat_floor=bool(MOD_BH_HEAT_FLOOR),
    heat_white_bg=bool(MOD_BH_HEAT_WHITE_BG),
    heat_cbar_log10=bool(MOD_BH_HEAT_CBAR_LOG10),
    x_log10=bool(MOD_BH_X_LOG10),
    depth_scale=MOD_BH_DEPTH_SCALE,
    panel_titles=bool(MOD_PANEL_TITLES),
    depth_km=MOD_DEPTH_KM,
    tick_fontsize=MOD_TICK_FONTSIZE,
    label_fontsize=MOD_LABEL_FONTSIZE,
    title_fontsize=MOD_TITLE_FONTSIZE,
    dpi=MOD_DPI,
    formats=_MOD_PLOT_FORMATS,
    show=_SHOW_PLOTS,
    ref_label=MOD_REF_LABEL if _ref_el is not None else None,
    suptitle=_figure_title(),
    tag_sources=pert_matrix is not None,
    out=OUT,
)
fviz.draw_borehole_figures(plan, cs, _BH_FILE, _opts,
                           perturbed_suffix=ENS_PERTURBED_SUFFIX)

print("\nfemtic_ens_plot_bh.py complete.")

# ---------------------------------------------------------------------------
# Parameter summary
# ---------------------------------------------------------------------------
_summary_path = utl.write_param_summary(__file__, out_dir=ENSEMBLE_DIR)
# The contents of the results .npz that was read (key, shape, type, meaning).
fem.append_results_contents(ENSEMBLE_RESULTS, _summary_path, __file__, prefix=NPZ_PREFIX)
