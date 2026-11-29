#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tacna_plot_seis.py
=================
Matplotlib replacement for tacna_plot_gmt.py.

Produces comparable depth-slice maps of Vp, Vs, and Vp/Vs ratio for the
Tacna seismic-tomography study area using only standard Python scientific
packages (NumPy, Matplotlib, xarray, pandas, pyproj, scipy).

Reads the same pre-computed UTM-km NetCDF grids and CSV feature files
produced by tacna_precompute.py; no GMT/PyGMT installation required.

Differences from the GMT version
---------------------------------
* Topographic shading is reproduced via matplotlib LightSource hillshade.
* The bathymetry ocean-fill is a masked imshow with a single blue-grey colour.
* North arrow is drawn with matplotlib's annotate mechanism.
* Markers, label offsets, fonts, and line styles are all user parameters
  (see MARKER STYLE SETTINGS section below).
* Features outside the map region are clipped via ax.set_clip_on + the
  Axes bounding box, so no markers or labels bleed outside the plot area.

Dependencies
------------
    numpy, matplotlib, xarray, pandas, pyproj, scipy

Authors: Svetlana Byrdina (SMB) & Volker Rath (DIAS)
AI-assisted development: Claude (Anthropic), 2026-06-29.
License: GNU General Public License v3 (GPL-3.0-or-later).
AI-generated code — review before use in production.

Changes
-------
2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            COLORBAR_PAD is in cm (before: inch); the default 0.254 is
            the former 0.10. Multiply own values by 2.54.
2026-11-29  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            VSLICES coord: "latlon" now means [lat, lon], new "lonlat" =
            [lon, lat]. The profile entries here are [lon, lat] and are
            tagged "lonlat" (numbers unchanged). Own entries with
            coord="latlon" written [lon, lat] must be retagged. Needs
            tomomt.py of the same date.
            The module is now imported as "import tomomt as plotpy"
            (before: the old name plotpy).
"""

import warnings
import os
import sys

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker
from matplotlib.path import Path as MplPath
from scipy.interpolate import RegularGridInterpolator

import tomomt as plotpy

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------
# Colormap import helper (matplotlib name / GMT .cpt file / plain RGB(A)
# file) — see plotpy.load_colormap for the full docstring.
# ---------------------------------------------------------------------
load_colormap = plotpy.load_colormap
export_colormap_to_cpt = plotpy.export_colormap_to_cpt


# =====================================================================
# USER SETTINGS
# =====================================================================

# Directory to read precomputed NetCDF files from (must match OUTPUT_DIR
# in tacna_precompute_seis.py). Default "." reads from the current
# directory, matching the previous (fixed) behaviour.
NC_DIR = "../precompute/"

# Directory for saved figures (created if it doesn't exist). Default "."
# writes into the current directory, matching the previous behaviour.
PLOT_DIR = "../plots_seis/"

PLOT_WHAT    = ["vps"]           # any subset of ["vp", "vs", "vps"]
PLOT_FORMATS = [".pdf", ".jpg"]  # output formats
PLOT_DPI     = 600

# Figure sizes (cm).
# Horizontal maps: FIG_WIDTH controls the *map panel's* width only.
# FIG_HEIGHT is always derived from it and the UTM data aspect ratio —
# there is no manual height override — so 1 km in easting always renders
# as exactly the same length as 1 km in northing, guaranteed by
# construction (see create_map_figure()), not merely by an aspect setting
# a colorbar could throw off.
FIG_WIDTH = 10.0   # cm — map panel width; a colorbar (if shown) adds its
                    # own extra width/height beyond this, never competing
                    # with the map for space.

# Vertical sections: height derived from (depth_range * VE / profile_len)
# scaled to VSLICE_WIDTH_CM if None.
# VSLICE_WIDTH_CM  = 14.0
# VSLICE_HEIGHT_CM = None  # None → derived from VE and profile length
VSLICE_WIDTH_CM  = None
VSLICE_HEIGHT_CM =10.  # 

DEPTH_INDEX = [5, 9, 13]

# Seismicity depth windows (km), one pair per entry in DEPTH_INDEX.
# Set both to None to show all seismicity on every slice.
ZMIN_SEISM  = [-7, 1,  9]
ZMAX_SEISM  = [ 1, 9, 30]

if not (len(ZMIN_SEISM) == len(ZMAX_SEISM) == len(DEPTH_INDEX)):
    sys.exit(
        f"ZMIN_SEISM ({len(ZMIN_SEISM)}), ZMAX_SEISM ({len(ZMAX_SEISM)}), "
        f"and DEPTH_INDEX ({len(DEPTH_INDEX)}) must all be the same "
        f"length — one seismicity depth-window pair per depth slice. Pad "
        f"the shorter list(s) with None (= show all seismicity) for any "
        f"slice that doesn't need a filter."
    )

# Colour-scale limits
CMIN_VS,  CMAX_VS  = 2400, 4000
CMIN_VP,  CMAX_VP  = 4500, 6500
CMIN_VPS, CMAX_VPS = 1.7,  2.1

# Velocity overlay transparency (0 = opaque, 1 = invisible)
ALPHA_VELOCITY = 0.50

# --- Isolines (contours) on top of the velocity images ---
# Applies to both the depth-slice maps and the vertical sections below.
# Independent on/off switches so e.g. maps can carry isolines while
# sections stay clean, or vice versa.
ISO_LINES_MAP    = False   # depth-slice map images (vp, vs, vps)
ISO_LINES_VSLICE = False   # vertical-section images (vp, vs, vps)

# Contour levels. Since Vp (m/s), Vs (m/s), and Vp/Vs sit on very
# different numeric scales, each of these may be given EITHER:
#   "auto"                        -> applied to every field: ISO_AUTO_N
#                                    evenly spaced levels spanning the
#                                    finite data range of each panel
#   [v1, v2, ...]                  -> applied to every field, as-is
#   {"vp": ..., "vs": ..., "vps": ...} -> per-field spec (each value
#                                    itself "auto" or an explicit list);
#                                    fields not present default to "auto"
ISO_LEVELS_MAP    = "auto"
ISO_LEVELS_VSLICE = "auto"
ISO_AUTO_N = 6   # number of levels when a spec resolves to "auto"

# Line style for the isolines themselves
ISO_STYLE = dict(colors="black", linewidths=0.6, linestyles="solid", zorder=7)

# Inline value labels along each contour line
ISO_LABEL          = True
ISO_LABEL_FMT      = "%.1f"
ISO_LABEL_FONTSIZE = 6

# Colourmap names: matplotlib built-in name, OR a path to a colourmap file
# to import (.cpt = GMT colour palette table, .txt/.csv = plain RGB(A)
# list) — useful to reproduce the exact original palette for comparison
# against GMT-produced figures, e.g.:
#   CMAP_VP = "../cpt/viridisr_vp.cpt"
CMAP_VS  = "viridis_r"   # stand-in for viridisr_vs.cpt
CMAP_VP  = "viridis_r"   # stand-in for viridisr_vp.cpt
# CMAP_VPS = "hot_r"       # stand-in for hotr_vps.cpt
CMAP_VPS = "../colormaps/hotr_vps.cpt"       # stand-in for hotr_vps.cpt
CMAP_VS  = load_colormap(CMAP_VS)
CMAP_VP  = load_colormap(CMAP_VP)
CMAP_VPS = load_colormap(CMAP_VPS)

# Export the resolved colourmaps above (each over its own CMIN/CMAX) to GMT
# .cpt files — reverse of the import above. Useful to get an exact GMT
# equivalent of whatever colourmap/range is actually used for this run
# (a matplotlib built-in, or something already imported from a file).
EXPORT_CPT = False
EXPORT_CPT_NSTEPS = 32
EXPORT_CPT_PATHS = {
    "vs":  "seis_vs_cmap.cpt",
    "vp":  "seis_vp_cmap.cpt",
    "vps": "seis_vps_cmap.cpt",
}
if EXPORT_CPT:
    export_colormap_to_cpt(CMAP_VS,  CMIN_VS,  CMAX_VS,
                           EXPORT_CPT_PATHS["vs"],  EXPORT_CPT_NSTEPS)
    export_colormap_to_cpt(CMAP_VP,  CMIN_VP,  CMAX_VP,
                           EXPORT_CPT_PATHS["vp"],  EXPORT_CPT_NSTEPS)
    export_colormap_to_cpt(CMAP_VPS, CMIN_VPS, CMAX_VPS,
                           EXPORT_CPT_PATHS["vps"], EXPORT_CPT_NSTEPS)

# Profile lines (lon/lat endpoint pairs)

PROFILE_CD_LON = [-70.034, -69.670]
PROFILE_CD_LAT = [-17.267, -17.695]
PROFILE_2_LON  = [-69.580, -70.48]
PROFILE_2_LAT  = [-17.135, -18.245]

# North-arrow anchor (lon, lat) and shaft length (km)
ARROW_LON    = -73.6
ARROW_LAT    = -18.1
ARROW_LEN_KM = 4.0

# Feature CSV paths
CSV_VOLCANES      = "../features/volcanes.csv"
CSV_SEISMCAT      = "../features/catalog_welllocated_15_simple5.csv"
CSV_MT_SITES      = "../features/done/MTTacna_Sitelist.csv"
CSV_CITIES        = "../features/cities.csv"
CSV_SEISMIC_SITES = "../features/seismic_sites.csv"  # no header row; columns
                                                       # are network, station,
                                                       # lat, lon, elev_m

# Volcano rows to label (indices into volcanes.csv)
VOLC_LABEL_IDX = [5, 12, 13]

# Volcano label text: full name vs. short/abbreviated name.
# VOLC_LABEL_FULL_NAME : True  -> use VOLC_NAME_COL_FULL
#                        False -> use VOLC_NAME_COL_SHORT (default)
VOLC_LABEL_FULL_NAME = False
VOLC_NAME_COL_FULL   = "NAME"      # column used when VOLC_LABEL_FULL_NAME=True
VOLC_NAME_COL_SHORT  = "VOLCAN2"   # column used when VOLC_LABEL_FULL_NAME=False

# Pre-computed UTM-km NetCDF files (produced by tacna_precompute.py)
NC_TOPO       = "tacna_topo_utm.nc"
NC_BATH       = "tacna_bath_utm.nc"
NC_TOPO_SHADE = "tacna_topo_shade_utm.nc"  # presence noted; hillshade recomputed

# Region source: "topo" uses topo-grid extent; "data" uses velocity-subset extent
REGION_SOURCE    = "data"
REGION_MARGIN_KM = 0.0

# Explicit override of the map's displayed x/y range (UTM km), applied
# *after* REGION_SOURCE/REGION_MARGIN_KM compute the region above — crops
# (or expands) the displayed view without touching how that region is
# computed. Also feeds the feature-clipping (_in_region), the map figure's
# aspect ratio, and the lon/lat tick overlay, so all stay consistent with
# what's actually drawn. Set to None (default) to use the REGION_SOURCE
# extent unchanged. Analogous to the per-slice "xlim" in VSLICES below.
# MAP_XLIM = None   # e.g. [300.0, 420.0]  (easting,  km)
# MAP_YLIM = None   # e.g. [7960.0, 8080.0] (northing, km)
MAP_XLIM = [310.0, 455.]    # e.g. [300.0, 420.0]  (easting,  km)
MAP_YLIM = [7971.6, 8125]  # e.g. [7960.0, 8080.0] (northing, km)

# Hillshade parameters
HS_AZIMUTH  = 315   # Sun azimuth (degrees)
HS_ALTITUDE = 45    # Sun elevation (degrees)
HS_SIGMA    = 1.0   # Gaussian pre-smooth sigma (pixels); 0 = no smoothing

# Draw the topography (hillshade + colour) raster under the map. Set to
# False for a plain white basemap. Topo coordinates/elevation are still
# loaded regardless (used for REGION_SOURCE="topo" and the topo line drawn
# along vertical-section profiles), only the expensive hillshade
# computation and the raster draw itself are skipped.
SHOW_TOPO_BASEMAP = True

# Topo colour normalisation range (metres); matches grayC_dsc CPT limits
TOPO_VMIN = 1000
TOPO_VMAX = 6000

# Ocean fill colour (stand-in for oleron CPT)
OCEAN_COLOR = "#6baed6"

# =====================================================================
# MAP AXES UNITS
# Selects what the map's bottom/left tick labels show — one or the other,
# not both (the tick *positions* are simply relabelled in place; no extra
# axes are added).
# AXES_UNITS : "km"     — UTM easting/northing in km (default).
#              "latlon" — longitude/latitude in degrees.
# LATLON_NTICKS   : number of tick positions when AXES_UNITS="latlon"
# LATLON_DECIMALS : decimal places on the lon/lat tick labels
# AXES_KM_COMMA   : when AXES_UNITS="km", add a thousands comma
#                   (American style, e.g. "8,000"). False -> plain "8000".
#                   Has no effect when AXES_UNITS="latlon".
# =====================================================================
AXES_UNITS       = "km"   # "km" | "latlon"
LATLON_NTICKS    = 5
LATLON_DECIMALS  = 2
AXES_KM_COMMA    = True

# =====================================================================
# COLORBAR SETTINGS
# SHOW_COLORBAR      : False omits the colorbar entirely — the map panel
#                      itself is completely unaffected either way.
# COLORBAR_POSITION  : "right" | "left" | "bottom" | "top"
#   right / left  -> vertical bar, placed outside the map on that side
#   bottom / top  -> horizontal bar, placed outside the map on that side
# The colorbar is placed in its own explicitly-sized axes, added as EXTRA
# width (right/left) or height (bottom/top) beyond the map panel — it
# never steals space from the map, so it can never distort its scale.
# COLORBAR_SIZE      : bar length, as a fraction (0-1) of the map edge
#                      it's attached to
# COLORBAR_PAD       : gap between map and bar, in cm
# COLORBAR_ASPECT    : bar length / bar thickness (thickness is derived)
# COLORBAR_LABEL_*   : font sizes for the bar label and tick annotations
# =====================================================================
SHOW_COLORBAR       = True
COLORBAR_POSITION   = "right"    # "right" | "left" | "bottom" | "top"
COLORBAR_SIZE       = 0.85      # bar length, fraction of the map edge
COLORBAR_PAD        = 0.254     # [cm] between map axes and colorbar
COLORBAR_ASPECT     = 20        # bar length / bar thickness
COLORBAR_LABEL_SIZE = 12         # pt, label font size
COLORBAR_TICK_SIZE  = 12         # pt, tick annotation font size
COLORBAR_NTICKS     = 7      # None = matplotlib picks automatically,
                                # sized to the colorbar's actual length;
                                # set an int to force a specific count

# =====================================================================
# AXIS FONT SETTINGS
# Font sizes for the plot axes themselves (map Easting/Northing, or
# section distance/depth axis labels and their tick annotations) and the
# figure title. Separate from COLORBAR_LABEL_SIZE/COLORBAR_TICK_SIZE,
# which only affect the colorbar's own label/ticks.
# =====================================================================
AXIS_LABEL_SIZE = 12   # pt — "Easting (km)" / "Northing (km)" / "Depth (km)" etc.
AXIS_TICK_SIZE  = 12   # pt — tick annotations on both axes
AXIS_TITLE_SIZE = 12   # pt — the "Vp/Vs at ..." / "... — profile_CD" title
# Figure titles: "auto" = the titles of before; None, False or "" = none; a
# string with the placeholders {var}, {section} (vertical sections) or {var},
# {depth} (depth maps; var = Vp, Vs or Vp/Vs); other braces are used as they
# stand; or a dict {"section": spec, "map": spec, "default": spec}
FIGURE_TITLE = "auto"

# =====================================================================
# MAP FEATURE LAYERS — simple on/off switches
# Each flag controls one overlay layer on the map. SHOW_SEISMICITY and
# SHOW_MT_SITES also control the matching projection onto vertical
# sections (VSLICE_EQ_STYLE), so turning a feature off applies everywhere
# it would otherwise appear, not just on the map.
# =====================================================================
SHOW_PROFILE_LINES    = True   # static profile_CD / profile_2 lines
SHOW_VSLICE_LINES     = True   # VSLICES cross-section lines + endpoint labels
SHOW_SEISMICITY       = True
SHOW_MT_SITES         = True
SHOW_SEISMIC_SITES    = True
SHOW_VOLCANOES        = True   # inactive volcano markers + labels
SHOW_VOLCANOES_ACTIVE = True   # active volcano markers
SHOW_CITIES           = True
SHOW_NORTH_ARROW      = True

# =====================================================================
# MARKER & LABEL STYLE SETTINGS
# All sizes in points (s= for scatter uses pt²; markersize uses pt).
# Label offsets in km (map coordinates).
# =====================================================================

# --- Profile lines ---
PROFILE_CD_STYLE = dict(color="black", lw=0.4, zorder=10)
PROFILE_2_STYLE  = dict(color="gray",  lw=0.4, zorder=10)

# --- Seismicity ---
EQ_MARKER_STYLE = dict(
    marker="o",
    s=4.5,
    facecolors="white",
    edgecolors="black",
    linewidths=0.2,
    zorder=11,
)

# Inverted-triangle marker for MT sites whose *apex* — not its centroid —
# lands exactly on the site coordinate, like a map pin pointing down at the
# true position. A plain marker="v" is centred on the point instead, so the
# tip would sit visibly below the real location.
_MT_PIN_VERTS = [(0.0, 0.0), (-1.0, 1.732), (1.0, 1.732), (0.0, 0.0)]
_MT_PIN_CODES = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
MT_PIN_MARKER = MplPath(_MT_PIN_VERTS, _MT_PIN_CODES)

# --- MT sites ---
MT_MARKER_STYLE = dict(
    marker="v",
    s=10,
    facecolors="yellow",
    edgecolors="black",
    linewidths=0.7,
    zorder=12,
)

# Off (mode="none") by default — MT site names are usually too dense to
# label cleanly at map scale; switch mode to "full"/"firstN"/"lastN" to
# turn them on. rotation=90 (vertical) keeps close-together station
# names from overlapping each other horizontally.
MT_LABEL_STYLE = dict(fontsize=5, color="black", zorder=14, rotation=90,
                       offset_x=0.3, offset_y=0.3, mode="none")

# --- Seismic sites (seismometer stations, seismic_sites.csv) ---
SEISMIC_SITES_MARKER_STYLE = dict(
    marker="v",
    s=10,
    facecolors="green",
    edgecolors="black",
    linewidths=0.7,
    zorder=12,
)

# --- Inactive volcanoes ---
VOLC_INACT_MARKER_STYLE = dict(
    marker="^",
    s=10,
    facecolors="blue",
    edgecolors="black",
    linewidths=0.7,
    zorder=13,
)
# Every *_LABEL_STYLE dict below accepts a "mode" key controlling how
# much of each feature's name is shown as text (the marker itself is
# unaffected either way — this only controls the name text):
#   "full"   - the complete name (default for volcanoes/cities)
#   "none"   - no text at all, marker only (default for MT sites)
#   "firstN" - first N characters, e.g. "first3"
#   "lastN"  - last N characters, e.g. "last3"
VOLC_LABEL_STYLE = dict(
    fontsize=6, fontweight="bold", color="black", zorder=14,
    offset_x=0.3, offset_y=0.3,   # km offsets from marker centre
    mode="full",
)

# --- Active volcanoes ---
VOLC_ACT_MARKER_STYLE = dict(
    marker="^",
    s=10,
    facecolors="red",
    edgecolors="black",
    linewidths=0.7,
    zorder=13,
)

# --- Cities ---
CITY_MARKER_STYLE = dict(
    marker="s",
    s=6,
    facecolors="black",
    edgecolors="black",
    linewidths=0.2,
    zorder=13,
)
CITY_LABEL_STYLE = dict(
    fontsize=6, color="white", zorder=14,
    offset_x=0.3, offset_y=-0.3,  # km offsets from marker centre
    mode="full",
)

# --- North arrow ---
ARROW_STYLE = dict(color="dimgray", lw=2, mutation_scale=14)
ARROW_LABEL_STYLE = dict(fontsize=9, fontweight="bold", color="dimgray")

# =====================================================================
# VERTICAL SLICE SETTINGS
#
# VSLICES defines a list of arbitrary vertical cross-sections.
# Each entry is a dict with:
#
#   name    : str   — label used in title and output filename
#   p1      : [x, y] — first  endpoint, in UTM km OR lon/lat (see coord below)
#   p2      : [x, y] — second endpoint, same convention
#   coord   : "utm"     — p1/p2 are [easting_km, northing_km]
#             "lonlat"  — p1/p2 are [lon_deg, lat_deg]
#             "latlon"  — p1/p2 are [lat_deg, lon_deg]
#   zmin_km : float — top  of section (km, positive down; 0 = surface)
#   zmax_km : float — base of section (km, positive down)
#   npts    : int   — number of sample points along the profile
#   nz      : int   — number of depth levels (interpolated)
#   swath_km: float — half-width (km) for projecting seismicity onto section
#   xlim    : optional [xmin, xmax] — crop the *displayed* x-axis range
#             without recomputing anything. Units must match VSLICE_X_AXIS
#             below: UTM easting/northing (km) for "utm", or cumulative
#             distance from p1 (km) for "distance". The full profile is
#             still sampled/interpolated (npts/nz unaffected) — this only
#             narrows the plotted view, so it's cheap to iterate on for
#             fine-tuning a figure. Omit or set to None for the full
#             profile (default).
#   ylim    : optional [ytop, ybottom] — crop the *displayed* depth-axis
#             range without recomputing anything. Depth in km, positive
#             down, given top-first (ytop is the shallower/smaller value,
#             e.g. negative to include topography). Omit or set to None
#             for the default range (topo/headroom-derived top, zmax_km
#             at the bottom).
#
# Set VSLICES = [] to skip all vertical sections.
# =====================================================================
VSLICES = [
    dict(
        name    = "profile AA'",
        p1      = [-70.48, -18.245],   # lon, lat
        p2      = [-69.580, -17.135],
        coord   = "lonlat",
        # zmin_km must be negative enough to reach above sea level, or real
        # seismicity there (e.g. within a volcanic edifice — inside the
        # grey topo fill) gets silently excluded by the (zeqs >= zmin_km)
        # filter in _project_seismicity_to_profile — the catalogue used
        # here has events down to z = -5.75 km. -8.0 gives some margin.
        zmin_km = -8.0,
        zmax_km = 30.0,
        npts    = 200,
        nz      = 150,
        swath_km= 10.0,
    ),
    dict(
        name    = "profile BB'",
        p1      = [-70.034, -17.267],   # lon, lat
        p2      = [-69.670, -17.695],
        coord   = "lonlat",
        # zmin_km must be negative enough to reach above sea level, or real
        # seismicity there (e.g. within a volcanic edifice — inside the
        # grey topo fill) gets silently excluded by the (zeqs >= zmin_km)
        # filter in _project_seismicity_to_profile — the catalogue used
        # here has events down to z = -5.75 km. -8.0 gives some margin.
        zmin_km = -8.0,
        zmax_km = 30.0,
        npts    = 200,
        nz      = 150,
        swath_km= 10.0,
    ),
    # Add further profiles here, e.g.:
    # dict(name="profile_2", p1=[...], p2=[...], coord="utm", ...),
]

# Colour-scale limits for vertical slices
# (defaults to the same as the horizontal maps; override here if needed)
VSLICE_CMIN_VPS = CMIN_VPS
VSLICE_CMAX_VPS = CMAX_VPS
VSLICE_CMIN_VP  = CMIN_VP
VSLICE_CMAX_VP  = CMAX_VP
VSLICE_CMIN_VS  = CMIN_VS
VSLICE_CMAX_VS  = CMAX_VS

# Vertical exaggeration (1 = true scale)
VSLICE_VE = 3.0

# Force true equal x/y (km) scale on sections, overriding VSLICE_VE with
# 1.0 whenever True. Off by default: real profiles are typically much
# longer than they are deep, so a literal 1:1 scale usually isn't what
# you want day-to-day — VSLICE_VE stays the normal, always-available
# control for how exaggerated (or not) a section looks. This flag exists
# only for the occasional figure where true, undistorted scale actually
# matters (e.g. comparing directly against a map at the same scale).
VSLICE_EQUAL_SCALE = False

# VE-label placement on cross-section figures.
# VSLICE_VE_POS : one of "lower right", "lower left", "upper right",
#                 "upper left", or an explicit (x, y, ha, va) tuple in
#                 axes-fraction coordinates.
# VSLICE_VE_STYLE : remaining ax.text() kwargs (fontsize, color, etc.)
VSLICE_VE_POS   = "lower right"
VSLICE_VE_STYLE = dict(fontsize=7, color="black")

# Horizontal axis for vertical sections:
#   "utm"      — UTM easting or northing (km), xlim = profile endpoint coords
#   "distance" — cumulative distance from p1 (km), xlim = [0, profile_length]
VSLICE_X_AXIS = "distance"

# Seismicity marker style on cross-section (overrides EQ_MARKER_STYLE)
VSLICE_EQ_STYLE = dict(
    marker="o",
    s=4.5,
    facecolors="white",
    edgecolors="black",
    linewidths=0.2,
    zorder=11,
)

# Topographic surface line style on cross-section
VSLICE_TOPO_STYLE = dict(color="dimgray", lw=0.5, zorder=12)

# Whether to shade the band between the topographic surface and z = 0
# (sea level / top of the velocity model) — i.e. the part of the section
# that lies above the model, not itself part of the data. False (default)
# draws only the topography line (VSLICE_TOPO_STYLE) with no fill; True
# fills that band using VSLICE_TOPO_LAND_COLOR / VSLICE_TOPO_OCEAN_COLOR.
VSLICE_SHOW_TOPO_FILL = False

# Fill colours for the topography band above the section (only drawn when
# VSLICE_SHOW_TOPO_FILL is True)
VSLICE_TOPO_LAND_COLOR  = "gray"    # z > 0 (above sea level)
VSLICE_TOPO_OCEAN_COLOR = "#6baed6" # z <= 0 (below sea level)

# Extra headroom above the highest topographic point (km).
# The panel top is set to (max_elevation_km + VSLICE_TOPO_HEADROOM_KM)
# above the section zmin, so the topo fill is not flush with the axes edge.
VSLICE_TOPO_HEADROOM_KM = 1.0

# Style of the profile line drawn on the map figures
VSLICE_MAP_LINE_STYLE = dict(color="magenta", lw=0.8, ls="--", zorder=15)

# --- Free-text annotation (optional) ---
# Draws one extra line of arbitrary text on every figure this script
# produces (both depth slices and vertical sections) — e.g. a version tag,
# a processing note, or a "DRAFT" watermark. Set to None or "" to disable.
ANNOTATION_TEXT  = None                  # e.g. "Preliminary — v3 mesh"
ANNOTATION_POS   = (0.01, 0.99)          # (x, y) in axes-fraction coords
ANNOTATION_STYLE = dict(fontsize=7, color="gray", ha="left", va="top")

# =====================================================================
# END USER SETTINGS
# =====================================================================

os.makedirs(PLOT_DIR, exist_ok=True)


def ncpath(name):
    """Join a bare precomputed-NetCDF filename onto NC_DIR."""
    return os.path.join(NC_DIR, name)


def _resolve_iso_spec(spec, var):
    """ISO_LEVELS_MAP/ISO_LEVELS_VSLICE may be a single "auto"/list
    (applied to every field) or a dict keyed by field name ("vp"/"vs"/
    "vps") for per-field control, since Vp, Vs, and Vp/Vs sit on very
    different numeric scales. Fields absent from the dict default to
    "auto".
    """
    if isinstance(spec, dict):
        return spec.get(var, "auto")
    return spec


def resolve_iso_levels(data2d, levels_spec, n_auto=ISO_AUTO_N):
    """Resolve an (already per-field-resolved, via _resolve_iso_spec)
    ISO_LEVELS_* setting into an explicit list of contour levels for one
    panel.

    "auto" (or None) picks n_auto evenly spaced levels spanning the finite
    (non-NaN) data range of this particular panel — panels differ, so this
    is computed fresh each time rather than once globally. An explicit
    list/tuple is used verbatim, unchanged, so every panel of that field
    shares the same levels. Returns [] if there's no usable finite data
    or an explicit level list was empty.
    """
    if levels_spec is None or (isinstance(levels_spec, str) and levels_spec.lower() == "auto"):
        finite = data2d[np.isfinite(data2d)]
        if finite.size == 0:
            return []
        vmin, vmax = float(finite.min()), float(finite.max())
        if vmin == vmax:
            return []
        return list(np.linspace(vmin, vmax, n_auto + 2)[1:-1])
    return list(levels_spec)


def draw_iso_contours(ax, x, y, data2d, levels_spec, var, n_auto=ISO_AUTO_N):
    """Overlay isolines (contours) of data2d on ax, using ISO_STYLE/
    ISO_LABEL/ISO_LABEL_FMT/ISO_LABEL_FONTSIZE. x, y are the same 1-D
    cell-centre coordinate arrays used for the plotted raster/section.
    var is the field name ("vp"/"vs"/"vps"), used to resolve a per-field
    entry if levels_spec is a dict. No-op if there are no usable levels.
    """
    spec = _resolve_iso_spec(levels_spec, var)
    levels = resolve_iso_levels(data2d, spec, n_auto)
    if not levels:
        return None
    cs = ax.contour(x, y, data2d, levels=levels, **ISO_STYLE)
    if ISO_LABEL:
        ax.clabel(cs, fmt=ISO_LABEL_FMT, fontsize=ISO_LABEL_FONTSIZE, inline=True)
    return cs


# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Coordinate helper / hillshade — see plotpy for implementation
# ------------------------------------------------------------------
to_utm_km = plotpy.to_utm_km
compute_hillshade = plotpy.compute_hillshade


# ------------------------------------------------------------------
# Save helper
# ------------------------------------------------------------------
def save_fig(fig, stem):
    for fmt in PLOT_FORMATS:
        out = os.path.join(PLOT_DIR, stem + fmt)
        fig.savefig(out, dpi=PLOT_DPI, bbox_inches="tight")
        print(f"  Saved: {out}")


def draw_annotation(ax):
    """Draw the optional free-text annotation (ANNOTATION_TEXT), if set."""
    plotpy.draw_annotation(ax, ANNOTATION_TEXT, ANNOTATION_POS, ANNOTATION_STYLE)


def _region():
    return (xmin, xmax, ymin, ymax)


def _colorbar_settings():
    return dict(show=SHOW_COLORBAR, position=COLORBAR_POSITION,
                size=COLORBAR_SIZE, pad=COLORBAR_PAD / 2.54, aspect=COLORBAR_ASPECT,
                label_size=COLORBAR_LABEL_SIZE, tick_size=COLORBAR_TICK_SIZE,
                nticks=COLORBAR_NTICKS, title_size=AXIS_TITLE_SIZE)


_resolve_ve_pos = plotpy.resolve_ve_pos


def _in_region(xe, yn):
    """Boolean mask: True where (xe, yn) fall inside the map region."""
    return plotpy.in_region(xe, yn, _region())


def clipped_markers(ax, xe, yn, **kwargs):
    """plot()-marker restricted to points inside the map region — true
    linear markersize (points), not scatter's area-based s. See
    plotpy.clipped_markers for the full docstring."""
    plotpy.clipped_markers(ax, xe, yn, _region(), **kwargs)


# Backward-compatible alias for any old call sites still using the former
# name; clipped_markers (ax.plot-based, linear markersize) is now primary.
clipped_scatter = clipped_markers


def clipped_labels(ax, xe, yn, labels, style_dict):
    """Draw text labels for points inside the map region — see
    plotpy.clipped_labels for the full docstring."""
    plotpy.clipped_labels(ax, xe, yn, labels, style_dict, _region())


def draw_north_arrow(ax, x_km, y_km, length_km=4.0):
    """Draw a north arrow at UTM position (x_km, y_km) if inside region."""
    plotpy.draw_north_arrow(ax, x_km, y_km, _region(),
                             ARROW_STYLE, ARROW_LABEL_STYLE, length_km)


# ------------------------------------------------------------------
# Map/section figure creation — guarantees equal x/y (km) scale BY
# CONSTRUCTION; see plotpy.build_panel_figure for the full docstring.
# ------------------------------------------------------------------
def create_map_figure():
    map_w_in = FIG_WIDTH / 2.54
    map_h_in = map_w_in * (ymax - ymin) / (xmax - xmin)
    return plotpy.build_panel_figure(map_w_in, map_h_in, _colorbar_settings(),
                                      size_label="map")


def _vslice_colorbar_settings():
    """
    Same as _colorbar_settings(), but with a FIXED thickness (inches)
    computed once from whichever of VSLICE_WIDTH_CM/VSLICE_HEIGHT_CM is
    the fixed panel dimension for this run (see the fixed-dimension
    choice in plot_vertical_slice) — never from a profile's own derived
    (and therefore possibly-varying) dimension. This keeps every vertical
    section's colorbar the same thickness regardless of the profile's
    own length, without needing to know every other profile's length in
    advance.
    """
    settings = _colorbar_settings()
    ref_len_in = (VSLICE_HEIGHT_CM if VSLICE_HEIGHT_CM is not None
                  else VSLICE_WIDTH_CM) / 2.54
    settings["thickness_in"] = (COLORBAR_SIZE * ref_len_in) / COLORBAR_ASPECT
    return settings


def create_section_figure(w_in, h_in):
    return plotpy.build_panel_figure(w_in, h_in, _vslice_colorbar_settings(),
                                      size_label="section")


def _resolve_title(spec, key=None, auto="", *, name="FIGURE_TITLE", **fields):
    """Figure title from a title setting: "auto" / True -> ``auto``; None /
    False / "" -> "" (no title); a string with {placeholders} filled in from
    ``key`` ({key}) and ``fields`` (text that cannot be filled in is used as
    it stands); a dict {key: spec, "default": spec} (else "auto").
    The same as femtic_viz.resolve_title (2026-11-11)."""
    if isinstance(spec, dict):
        if key in spec:
            spec = spec[key]
        elif key is not None and str(key) in spec:
            spec = spec[str(key)]
        else:
            spec = spec.get("default", "auto")
    if spec is None or spec is False:
        return ""
    if spec is True:
        return auto
    text = str(spec)
    if text.strip() == "":
        return ""
    if text.strip().lower() == "auto":
        return auto
    try:
        return text.format(key=key, **fields)
    except (KeyError, IndexError, ValueError, AttributeError) as exc:
        print(f"  {name}: cannot fill in {text!r} ({exc!r}) - used as it "
              "stands.")
        return text


def finish_panel_colorbar(cax, mappable, label):
    """Render the colorbar into the cax returned by create_map_figure()."""
    return plotpy.finish_panel_colorbar(cax, mappable, label, _colorbar_settings())


def finish_section_colorbar(cax, mappable, label):
    """Render the colorbar into the cax returned by create_section_figure()."""
    return plotpy.finish_panel_colorbar(cax, mappable, label, _vslice_colorbar_settings())


# ------------------------------------------------------------------
# Secondary lon/lat axes  (cosmetic overlay on UTM-km plot)
# ------------------------------------------------------------------
def add_latlon_ticks(ax):
    """Replace UTM-km tick labels with lon/lat values — see
    plotpy.add_latlon_ticks for the full docstring. Controlled by
    AXES_UNITS, LATLON_NTICKS, LATLON_DECIMALS."""
    plotpy.add_latlon_ticks(ax, _region(), LATLON_NTICKS, LATLON_DECIMALS,
                             AXIS_LABEL_SIZE, AXIS_TICK_SIZE)


# ==================================================================
# Vertical slice engine
# ==================================================================

_profile_utm_km = plotpy.profile_utm_km
_profile_labels = plotpy.profile_labels
_sample_profile_points = plotpy.sample_profile_points


def compute_vertical_slice_seis(vslice, var):
    """
    Sample a seismic variable along a vertical profile.

    Reads tacna_pvelocity_subset.nc which has dims (depth, lat, lon).
    Interpolates bilinearly in (lat, lon) at each depth, then resamples
    to a regular depth grid.

    Parameters
    ----------
    vslice : dict  — one entry from VSLICES
    var    : str   — "vp", "vs", or "vps" (variable name in the dataset)

    Returns
    -------
    dist_km : 1-D array, distance along profile (km)
    depth_km: 1-D array, depth axis (km, positive down)
    section : 2-D array (nz, npts), interpolated values
    e_ends  : 1-D array [e0, e1] in UTM km (for map overlay)
    n_ends  : 1-D array [n0, n1] in UTM km
    topo_prof: 1-D array, surface elevation (m) along profile (or None)
    """
    e_ends, n_ends = _profile_utm_km(vslice)
    npts  = vslice.get("npts", 200)
    nz    = vslice.get("nz",   150)
    zmin  = vslice.get("zmin_km", 0.0)
    zmax  = vslice.get("zmax_km", 60.0)

    dist_km, e_pts, n_pts, utm_x, utm_xlabel = \
        _sample_profile_points(e_ends, n_ends, npts)

    # Convert profile points back to lat/lon for geographic-grid interpolation
    lon_pts, lat_pts = plotpy.to_geo(e_pts, n_pts)

    # Load 3-D velocity subset
    nc_var = {"vp": "data", "vs": "data", "vps": "data"}[var]
    fname  = {"vp": "tacna_vp.nc",
              "vs": "tacna_vs.nc",
              "vps": "tacna_vps.nc"}[var]
    _ds = xr.open_dataset(ncpath(fname))
    lats_grid = _ds["lat"].values
    lons_grid = _ds["lon"].values
    deps_grid = _ds["depth"].values   # km
    vals_3d   = _ds["data"].values    # (ndepth, nlat, nlon)
    _ds.close()

    # Ensure ascending lat
    if lats_grid[0] > lats_grid[-1]:
        lats_grid = lats_grid[::-1]
        vals_3d   = vals_3d[:, ::-1, :]

    # Interpolator over (lat, lon) — one per depth level is too slow;
    # build one 3-D interpolator instead
    interp = RegularGridInterpolator(
        (deps_grid, lats_grid, lons_grid), vals_3d,
        method="linear", bounds_error=False, fill_value=np.nan,
    )

    depth_km = np.linspace(zmin, zmax, nz)
    D, L, O  = np.meshgrid(depth_km, lat_pts, lon_pts, indexing="ij")
    # We want section[iz, ix] = value at depth_km[iz], profile point ix
    # Build query points: iterate depth outer, profile inner
    d_q = np.repeat(depth_km, npts)
    l_q = np.tile(lat_pts, nz)
    o_q = np.tile(lon_pts, nz)
    pts = np.column_stack([d_q, l_q, o_q])
    section = interp(pts).reshape(nz, npts)

    # Topo along profile (interpolate topo grid)
    topo_prof = None
    if topo_z is not None:
        topo_interp = RegularGridInterpolator(
            (topo_y, topo_x), topo_z,
            method="linear", bounds_error=False, fill_value=np.nan,
        )
        topo_prof = topo_interp(np.column_stack([n_pts, e_pts]))

    return dist_km, depth_km, section, e_ends, n_ends, topo_prof, utm_x, utm_xlabel


def _project_seismicity_to_profile(e_ends, n_ends, swath_km, zmin_km, zmax_km):
    """
    Return (along_km, depth_km) for catalogue events within swath_km of
    the profile line and within the section depth range [zmin_km, zmax_km].

    Catalogue z convention: positive downward (km).  Events above the surface
    (negative z) are included when zmin_km < 0.
    """
    return plotpy.project_points_to_profile(
        eq_e0, eq_n0, e_ends, n_ends, swath_km, z0=zeqs,
        zmin_km=zmin_km, zmax_km=zmax_km)


def plot_vertical_slice(dist_km, depth_km, section, e_ends, n_ends,
                        topo_prof, utm_x, utm_xlabel,
                        lbl_start, lbl_end,
                        vslice, var, cmap, cmin, cmax, cbar_label,
                        stem):
    """
    Produce and save a vertical cross-section figure.

    x-axis : UTM easting/northing (km) when VSLICE_X_AXIS="utm",
             or cumulative distance from p1 when VSLICE_X_AXIS="distance".
             xlim defaults to the two profile endpoint coordinates.

    y-axis : depth (km, positive down, increasing downward).
             ylim defaults to the topo/headroom-derived top and zmax_km.
    Endpoint labels (lbl_start, lbl_end) are annotated on the x-axis.
    """
    swath  = vslice.get("swath_km", 10.0)
    zmin_s = vslice.get("zmin_km", depth_km[0])
    zmax_s = vslice.get("zmax_km", depth_km[-1])
    ve     = 1.0 if VSLICE_EQUAL_SCALE else VSLICE_VE
    name   = vslice.get("name", "profile")

    # Choose horizontal coordinate
    if VSLICE_X_AXIS == "distance":
        x_arr    = dist_km
        x_label  = "Distance along profile (km)"
    else:
        x_arr    = utm_x
        x_label  = utm_xlabel

    # --- project seismicity ---
    eq_dist, eq_dep = _project_seismicity_to_profile(
        e_ends, n_ends, swath, zmin_s, zmax_s)
    if len(eq_dist):
        eq_x = np.interp(eq_dist, dist_km, x_arr)
    else:
        eq_x = eq_dist

    # --- figure dimensions ---
    profile_len = dist_km[-1]
    depth_range = depth_km[-1] - depth_km[0]
    # Exactly one of VSLICE_WIDTH_CM / VSLICE_HEIGHT_CM is the fixed
    # dimension; the other is derived from it via profile_len and VE.
    # Fix VSLICE_HEIGHT_CM (leave VSLICE_WIDTH_CM alone — it's ignored in
    # this case) if you want every section in a run to share the same
    # vertical extent, so they're directly comparable at a glance,
    # regardless of how long each profile is — width then varies
    # naturally with each profile's own length. Fix VSLICE_WIDTH_CM
    # (VSLICE_HEIGHT_CM = None, the default) for the reverse: every panel
    # the same width, height varying with profile length instead.
    if VSLICE_HEIGHT_CM is not None:
        h_in = VSLICE_HEIGHT_CM / 2.54
        w_in = h_in * profile_len / (depth_range * ve)
    else:
        w_in = VSLICE_WIDTH_CM / 2.54
        h_in = w_in * (depth_range * ve) / profile_len
    print(f"  Section figure size: {w_in:.2f} × {h_in:.2f} in")

    fig, ax, cax = create_section_figure(w_in, h_in)

    # VE label must sit above the data pcolormesh (zorder=5) and every
    # other section overlay (topo/profile/markers go up to zorder=20),
    # so it stays visible regardless of data_alpha.
    if ve != 1.0:
        vx, vy, vha, vva = _resolve_ve_pos(VSLICE_VE_POS)
        ax.text(vx, vy, f"VE = {ve:.1f}×",
                transform=ax.transAxes, ha=vha, va=vva,
                zorder=21, **VSLICE_VE_STYLE)

    norm = mcolors.Normalize(vmin=cmin, vmax=cmax)
    im = ax.pcolormesh(
        x_arr, depth_km, section,
        cmap=cmap, norm=norm, shading="gouraud",
        alpha=1.0 - ALPHA_VELOCITY, zorder=5,
    )
    # NOTE: previously used shading="auto" + set_rasterized(True) to fix
    # vector-format seams between cells, but rasterized artists render
    # upside-down under matplotlib's PDF/PS backends when combined with
    # ax.invert_yaxis() (used below for the depth axis) — a known
    # matplotlib bug, not something in this pipeline. Gouraud shading
    # (smooth per-vertex interpolation, no discrete cell polygons) removes
    # the seams without rasterizing anything, so the inverted axis renders
    # correctly.

    if ISO_LINES_VSLICE:
        draw_iso_contours(ax, x_arr, depth_km, section, ISO_LEVELS_VSLICE, var)

    # Topo line / optional fill.
    # surf_depth is the topographic surface expressed on the depth axis,
    # anchored to z = 0 (sea level / top of the velocity model). Previously
    # this was offset by depth_km[0] (the section's requested zmin_km)
    # instead of 0, which shifted both the line and the fill upward by
    # however far zmin_km sat above sea level — fixed here.
    y_top = depth_km[0]
    if topo_prof is not None:
        surf_depth = -topo_prof / 1e3
        y_top = surf_depth.min() - VSLICE_TOPO_HEADROOM_KM

        if VSLICE_SHOW_TOPO_FILL:
            land  = topo_prof >  0
            ocean = topo_prof <= 0

            if land.any():
                ax.fill_between(x_arr, 0.0, surf_depth,
                                where=land,
                                color=VSLICE_TOPO_LAND_COLOR, alpha=0.5,
                                zorder=6, interpolate=True)
            if ocean.any():
                ax.fill_between(x_arr, 0.0, surf_depth,
                                where=ocean,
                                color=VSLICE_TOPO_OCEAN_COLOR, alpha=0.5,
                                zorder=6, interpolate=True)
        ax.plot(x_arr, surf_depth, **VSLICE_TOPO_STYLE)

    # Seismicity
    if SHOW_SEISMICITY and len(eq_x):
        plotpy.markers(ax, eq_x, eq_dep, **VSLICE_EQ_STYLE)

    # Axes
    x0, x1 = x_arr[0], x_arr[-1]
    xlim = vslice.get("xlim", None)
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    else:
        ax.set_xlim(min(x0, x1), max(x0, x1))
    ylim = vslice.get("ylim", None)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    else:
        ax.set_ylim(y_top, depth_km[-1])
    ax.invert_yaxis()
    ax.set_xlabel(x_label, fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Depth (km)", fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(labelsize=AXIS_TICK_SIZE)

    # Endpoint labels at the top of the section (A / A', B / B', …)
    # y_top is the topmost data coordinate (smallest depth, possibly negative)
    for xpos, lbl in ((x0, lbl_start), (x1, lbl_end)):
        ax.text(xpos, y_top, lbl,
                ha="center", va="bottom",
                fontsize=AXIS_LABEL_SIZE, fontweight="bold",
                color="black",
                clip_on=False, zorder=20)

    title_var = {"vp": "Vp", "vs": "Vs", "vps": "Vp/Vs"}[var]
    _tt = _resolve_title(FIGURE_TITLE, "section", f"{title_var} — {name}",
                         name="FIGURE_TITLE", var=title_var, section=name)
    if _tt:
        ax.set_title(_tt, fontsize=AXIS_TITLE_SIZE)

    finish_section_colorbar(cax, im, cbar_label)
    draw_annotation(ax)
    save_fig(fig, stem)
    plt.show()
    plt.close(fig)


# ==================================================================
# Load static grids
# ==================================================================
print("Loading topo grid …")
_topo_da = xr.open_dataarray(ncpath(NC_TOPO))
topo_x = _topo_da["x"].values   # 1-D easting  in km
topo_y = _topo_da["y"].values   # 1-D northing in km
topo_z = _topo_da.values        # shape (ny, nx), metres
_topo_da.close()

dx_km = float(np.median(np.diff(topo_x)))
dy_km = float(np.median(np.diff(topo_y)))

if SHOW_TOPO_BASEMAP:
    print("Computing hillshade …")
    topo_hs = compute_hillshade(topo_z, dx_km, dy_km,
                                 HS_AZIMUTH, HS_ALTITUDE, HS_SIGMA)
else:
    print("Topography basemap disabled (SHOW_TOPO_BASEMAP=False) — skipping hillshade.")
    topo_hs = None

print("Loading bathymetry grid …")
_bath_da = xr.open_dataarray(ncpath(NC_BATH))
bath_x = _bath_da["x"].values
bath_y = _bath_da["y"].values
bath_z = _bath_da.values
_bath_da.close()

topo_extent = [topo_x.min(), topo_x.max(), topo_y.min(), topo_y.max()]
bath_extent = [bath_x.min(), bath_x.max(), bath_y.min(), bath_y.max()]
topo_norm   = mcolors.Normalize(vmin=TOPO_VMIN, vmax=TOPO_VMAX) if SHOW_TOPO_BASEMAP else None
CMAP_TOPO   = plt.get_cmap("gray")


# ==================================================================
# Map region
# ==================================================================
if REGION_SOURCE == "data":
    _ds = xr.open_dataset(ncpath("tacna_vp.nc"))
    _e  = _ds["utm_easting"].values  / 1e3
    _n  = _ds["utm_northing"].values / 1e3
    _ds.close()
    utm_region = [
        float(_e.min()) - REGION_MARGIN_KM,
        float(_e.max()) + REGION_MARGIN_KM,
        float(_n.min()) - REGION_MARGIN_KM,
        float(_n.max()) + REGION_MARGIN_KM,
    ]
    print(f"Region: velocity subset + {REGION_MARGIN_KM} km margin")
else:
    utm_region = [topo_x.min(), topo_x.max(), topo_y.min(), topo_y.max()]
    print("Region: topo grid extent")

xmin, xmax, ymin, ymax = utm_region

if MAP_XLIM is not None:
    xmin, xmax = MAP_XLIM
if MAP_YLIM is not None:
    ymin, ymax = MAP_YLIM
if MAP_XLIM is not None or MAP_YLIM is not None:
    print(f"UTM region overridden by MAP_XLIM/MAP_YLIM: "
          f"[{xmin}, {xmax}, {ymin}, {ymax}]")
else:
    print(f"UTM region (km): {utm_region}")


# ==================================================================
# Feature layers
# ==================================================================
volcanes   = pd.read_csv(CSV_VOLCANES)
utmv_e, utmv_n = to_utm_km(
    volcanes["LONG"][VOLC_LABEL_IDX].values,
    volcanes["LAT"][VOLC_LABEL_IDX].values,
)
_volc_name_col = VOLC_NAME_COL_FULL if VOLC_LABEL_FULL_NAME else VOLC_NAME_COL_SHORT
if _volc_name_col not in volcanes.columns:
    print(f"  WARNING: volcano name column {_volc_name_col!r} not found in "
          f"{CSV_VOLCANES} — falling back to {VOLC_NAME_COL_SHORT!r}.")
    _volc_name_col = VOLC_NAME_COL_SHORT
namev = volcanes[_volc_name_col][VOLC_LABEL_IDX].values

volc_act_e, volc_act_n = [], []
for i in range(len(volcanes)):
    if "ACT" in str(volcanes["ESTADO"][i]):
        ae, an = to_utm_km([volcanes["LONG"][i]], [volcanes["LAT"][i]])
        volc_act_e.append(ae[0])
        volc_act_n.append(an[0])

eqs    = pd.read_csv(CSV_SEISMCAT, delimiter=" ")
eq_e0, eq_n0 = to_utm_km(eqs["x"].values, eqs["y"].values)
zeqs   = eqs["z"].values

tacna  = pd.read_csv(CSV_MT_SITES, delimiter=" ")
mt_e, mt_n = to_utm_km(tacna["x"].values, tacna["y"].values)
# Site-name column isn't standardised across sitelist exports — try the
# common variants, falling back to blank labels (harmless: MT_LABEL_STYLE
# defaults to mode="none" anyway, so no text is drawn unless explicitly
# turned on) rather than raising if the file has none of them.
for _name_col in ("Site", "site", "name", "Name", "station", "Station"):
    if _name_col in tacna.columns:
        mt_names = tacna[_name_col].astype(str).tolist()
        break
else:
    mt_names = [""] * len(tacna)

seis_sites = pd.read_csv(CSV_SEISMIC_SITES, header=None,
                          names=["network", "station", "lat", "lon", "elev_m"])
seis_site_e, seis_site_n = to_utm_km(seis_sites["lon"].values, seis_sites["lat"].values)
seis_site_names = seis_sites["station"].values

cities    = pd.read_csv(CSV_CITIES)
cit_e, cit_n = to_utm_km(cities["x"].values, cities["y"].values)
name_cit  = cities["Name"].values

prof_cd_e, prof_cd_n = to_utm_km(PROFILE_CD_LON, PROFILE_CD_LAT)
prof2_e,   prof2_n   = to_utm_km(PROFILE_2_LON,  PROFILE_2_LAT)
arr_e,     arr_n     = to_utm_km([ARROW_LON], [ARROW_LAT])


# ==================================================================
# Depth coordinate
# ==================================================================
depth_coord = xr.open_dataset(ncpath("tacna_vp.nc"))["depth"]


# ==================================================================
# Basemap and feature drawing
# ==================================================================
def draw_basemap(ax):
    """Topo greyscale + hillshade + ocean fill; enforce map limits."""
    # Set limits and aspect BEFORE imshow calls.
    # adjustable="box" is the only mode compatible with shared axes created
    # later by add_latlon_ticks (twiny/twinx).  Passing aspect="auto" to
    # each imshow lets the axes-level aspect control geometry instead.
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")

    if SHOW_TOPO_BASEMAP:
        ax.imshow(
            CMAP_TOPO(topo_norm(topo_z)),
            origin="lower", extent=topo_extent,
            aspect="auto", interpolation="bilinear", zorder=1,
        )
        ax.imshow(
            topo_hs, cmap="gray", origin="lower", extent=topo_extent,
            alpha=0.45, aspect="auto", interpolation="bilinear", zorder=2,
        )
    bath_mask = np.where(bath_z <= 0, 1.0, np.nan)
    ax.imshow(
        bath_mask, origin="lower", extent=bath_extent,
        cmap=mcolors.ListedColormap([OCEAN_COLOR]),
        vmin=0, vmax=1, alpha=0.85, aspect="auto",
        interpolation="none", zorder=3,
    )
    ax.set_xlabel("Easting (km)", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Northing (km)", fontsize=AXIS_LABEL_SIZE)
    if AXES_UNITS == "km" and AXES_KM_COMMA:
        _comma_fmt = mpl.ticker.StrMethodFormatter("{x:,.0f}")
        ax.xaxis.set_major_formatter(_comma_fmt)
        ax.yaxis.set_major_formatter(_comma_fmt)
    ax.tick_params(labelsize=AXIS_TICK_SIZE)


def draw_features(ax, eq_e, eq_n):
    """Overlay all feature layers; all markers/labels clipped to map region."""

    # Profile lines — clip at axes boundary automatically via clip_on
    if SHOW_PROFILE_LINES:
        ax.plot(prof_cd_e, prof_cd_n, clip_on=True, **PROFILE_CD_STYLE)
        ax.plot(prof2_e,   prof2_n,   clip_on=True, **PROFILE_2_STYLE)

    # Vertical slice profile lines drawn on the map
    if SHOW_VSLICE_LINES:
        for vi, vs in enumerate(VSLICES):
            ve_ends, vn_ends = _profile_utm_km(vs)
            lbl_start, lbl_end = _profile_labels(vi)
            ax.plot(ve_ends, vn_ends, clip_on=True,
                    label=vs.get("name", "slice"), **VSLICE_MAP_LINE_STYLE)
            for xy, lbl in zip(zip(ve_ends, vn_ends), (lbl_start, lbl_end)):
                if _in_region(np.array([xy[0]]), np.array([xy[1]]))[0]:
                    ax.text(xy[0], xy[1], lbl, fontsize=AXIS_TICK_SIZE, fontweight="bold",
                            color=VSLICE_MAP_LINE_STYLE["color"],
                            ha="center", va="bottom", clip_on=True, zorder=16)

    # Seismicity
    if SHOW_SEISMICITY:
        clipped_markers(ax, eq_e, eq_n, label="Seismicity", **EQ_MARKER_STYLE)

    # MT sites
    if SHOW_MT_SITES:
        clipped_markers(ax, mt_e, mt_n, label="MT site", **MT_MARKER_STYLE)
        clipped_labels(ax, mt_e, mt_n, mt_names, MT_LABEL_STYLE)

    # Seismic sites (seismometer stations)
    if SHOW_SEISMIC_SITES:
        clipped_markers(ax, seis_site_e, seis_site_n, label="Seismic site",
                        **SEISMIC_SITES_MARKER_STYLE)

    # Inactive volcanoes
    if SHOW_VOLCANOES:
        clipped_markers(ax, utmv_e, utmv_n, **VOLC_INACT_MARKER_STYLE)
        clipped_labels(ax, utmv_e, utmv_n, namev, VOLC_LABEL_STYLE)

    # Active volcanoes
    if SHOW_VOLCANOES_ACTIVE and volc_act_e:
        clipped_markers(ax, volc_act_e, volc_act_n,
                        label="Active volcano", **VOLC_ACT_MARKER_STYLE)

    # Cities
    if SHOW_CITIES:
        clipped_markers(ax, cit_e, cit_n, label="City", **CITY_MARKER_STYLE)
        clipped_labels(ax, cit_e, cit_n, name_cit, CITY_LABEL_STYLE)

    # North arrow
    if SHOW_NORTH_ARROW:
        draw_north_arrow(ax, arr_e[0], arr_n[0], length_km=ARROW_LEN_KM)


# ==================================================================
# Main loop
# ==================================================================
out_list = []

for ii, d_index in enumerate(DEPTH_INDEX):

    depth_km    = int(depth_coord.item(d_index))
    depth_label = f"{depth_km} km"
    tag         = f"{depth_km}km"

    mask_eqs = (zeqs > ZMIN_SEISM[ii]) & (zeqs < ZMAX_SEISM[ii])
    eq_e = eq_e0[mask_eqs]
    eq_n = eq_n0[mask_eqs]

    vps_nc = ncpath(f"tacna_vps_utm_{tag}.nc")
    vp_nc  = ncpath(f"tacna_vp_utm_{tag}.nc")
    vs_nc  = ncpath(f"tacna_vs_utm_{tag}.nc")

    # ------------------------------------------------------------------
    # Vp/Vs
    # ------------------------------------------------------------------
    if "vps" in PLOT_WHAT:
        print(f"Plotting Vp/Vs at {depth_label} …")
        _da  = xr.open_dataarray(vps_nc)
        vx, vy = _da["x"].values, _da["y"].values
        vz = np.clip(_da.values.copy().astype(float), CMIN_VPS, CMAX_VPS)
        _da.close()
        # Mask clipped edges (replicates grdclip nan_transparent behaviour)
        vz[(vz <= CMIN_VPS) | (vz >= CMAX_VPS)] = np.nan

        fig, ax, cax = create_map_figure()
        draw_basemap(ax)

        norm = mcolors.Normalize(vmin=CMIN_VPS, vmax=CMAX_VPS)
        im = ax.imshow(
            vz, cmap=CMAP_VPS, norm=norm, origin="lower",
            extent=[vx.min(), vx.max(), vy.min(), vy.max()],
            alpha=1.0 - ALPHA_VELOCITY,
            aspect="equal", interpolation="bilinear", zorder=5,
        )
        if ISO_LINES_MAP:
            draw_iso_contours(ax, vx, vy, vz, ISO_LEVELS_MAP, "vps")
        draw_features(ax, eq_e, eq_n)
        _tt = _resolve_title(FIGURE_TITLE, "map", f"Vp/Vs at {depth_label}",
                             name="FIGURE_TITLE", var="Vp/Vs", depth=depth_label)
        if _tt:
            ax.set_title(_tt, fontsize=AXIS_TITLE_SIZE)
        finish_panel_colorbar(cax, im, "Vp/Vs")
        if AXES_UNITS == "latlon":
            add_latlon_ticks(ax)
        draw_annotation(ax)
        stem = f"vps_tomo_{tag}_tacna"
        save_fig(fig, stem)
        plt.show()
        plt.close(fig)
        out_list.append(stem)

    # ------------------------------------------------------------------
    # Vp
    # ------------------------------------------------------------------
    if "vp" in PLOT_WHAT:
        print(f"Plotting Vp at {depth_label} …")
        _da  = xr.open_dataarray(vp_nc)
        vx, vy = _da["x"].values, _da["y"].values
        vz = np.clip(_da.values.copy().astype(float), CMIN_VP, CMAX_VP)
        _da.close()

        fig, ax, cax = create_map_figure()
        draw_basemap(ax)

        norm = mcolors.Normalize(vmin=CMIN_VP, vmax=CMAX_VP)
        im = ax.imshow(
            vz, cmap=CMAP_VP, norm=norm, origin="lower",
            extent=[vx.min(), vx.max(), vy.min(), vy.max()],
            alpha=1.0 - ALPHA_VELOCITY,
            aspect="equal", interpolation="bilinear", zorder=5,
        )
        if ISO_LINES_MAP:
            draw_iso_contours(ax, vx, vy, vz, ISO_LEVELS_MAP, "vp")
        draw_features(ax, eq_e, eq_n)
        _tt = _resolve_title(FIGURE_TITLE, "map", f"Vp at {depth_label}",
                             name="FIGURE_TITLE", var="Vp", depth=depth_label)
        if _tt:
            ax.set_title(_tt, fontsize=AXIS_TITLE_SIZE)
        finish_panel_colorbar(cax, im, "Vp (m/s)")
        if AXES_UNITS == "latlon":
            add_latlon_ticks(ax)
        draw_annotation(ax)
        stem = f"vp_tomo_{tag}_tacna"
        save_fig(fig, stem)
        plt.show()
        plt.close(fig)
        out_list.append(stem)

    # ------------------------------------------------------------------
    # Vs
    # ------------------------------------------------------------------
    if "vs" in PLOT_WHAT:
        print(f"Plotting Vs at {depth_label} …")
        _da  = xr.open_dataarray(vs_nc)
        vx, vy = _da["x"].values, _da["y"].values
        vz = np.clip(_da.values.copy().astype(float), CMIN_VS, CMAX_VS)
        _da.close()

        fig, ax, cax = create_map_figure()
        draw_basemap(ax)

        norm = mcolors.Normalize(vmin=CMIN_VS, vmax=CMAX_VS)
        im = ax.imshow(
            vz, cmap=CMAP_VS, norm=norm, origin="lower",
            extent=[vx.min(), vx.max(), vy.min(), vy.max()],
            alpha=1.0 - ALPHA_VELOCITY,
            aspect="equal", interpolation="bilinear", zorder=5,
        )
        if ISO_LINES_MAP:
            draw_iso_contours(ax, vx, vy, vz, ISO_LEVELS_MAP, "vs")
        draw_features(ax, eq_e, eq_n)
        _tt = _resolve_title(FIGURE_TITLE, "map", f"Vs at {depth_label}",
                             name="FIGURE_TITLE", var="Vs", depth=depth_label)
        if _tt:
            ax.set_title(_tt, fontsize=AXIS_TITLE_SIZE)
        finish_panel_colorbar(cax, im, "Vs (m/s)")
        if AXES_UNITS == "latlon":
            add_latlon_ticks(ax)
        draw_annotation(ax)
        stem = f"vs_tomo_{tag}_tacna"
        save_fig(fig, stem)
        plt.show()
        plt.close(fig)
        out_list.append(stem)

print("\nDone. Output stems:")
for s in out_list:
    print(f"  {s}")


# ==================================================================
# Vertical slices
# ==================================================================
if VSLICES:
    print("\n=== Vertical slices ===")

    var_cfg = []
    if "vps" in PLOT_WHAT:
        var_cfg.append(("vps", CMAP_VPS, VSLICE_CMIN_VPS, VSLICE_CMAX_VPS, "Vp/Vs"))
    if "vp"  in PLOT_WHAT:
        var_cfg.append(("vp",  CMAP_VP,  VSLICE_CMIN_VP,  VSLICE_CMAX_VP,  "Vp (m/s)"))
    if "vs"  in PLOT_WHAT:
        var_cfg.append(("vs",  CMAP_VS,  VSLICE_CMIN_VS,  VSLICE_CMAX_VS,  "Vs (m/s)"))

    for vi, vslice in enumerate(VSLICES):
        name = vslice.get("name", "profile")
        print(f"  Computing section: {name} …")
        lbl_start, lbl_end = _profile_labels(vi)
        for var, cmap, cmin, cmax, cbar_label in var_cfg:
            dist_km, depth_km, section, e_ends, n_ends, topo_prof, \
                utm_x, utm_xlabel = compute_vertical_slice_seis(vslice, var)
            stem = f"{var}_section_{name}_tacna"
            plot_vertical_slice(dist_km, depth_km, section, e_ends, n_ends,
                                topo_prof, utm_x, utm_xlabel,
                                lbl_start, lbl_end,
                                vslice, var, cmap, cmin, cmax,
                                cbar_label, stem)
            out_list.append(stem)

    print("\nVertical slice stems:")
    for s in out_list:
        if "section" in s:
            print(f"  {s}")
