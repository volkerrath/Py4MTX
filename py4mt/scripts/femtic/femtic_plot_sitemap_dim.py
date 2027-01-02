#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_plot_sitemap_dim.py
==========================

Site maps of the dimensionality of the observed impedances, per band.

Dimensionality
--------------
Further SITE_MEASURES, of the impedances themselves (modules/dimens.py, which is
needed only for them), one value per site and frequency band (BANDS, BAND_AXIS,
BAND_PER_DECADE, BAND_MIN_N, with a site frequency counted as four rows;
COMPONENTS and the DATATYPES filter do not enter):

    "dim"     class of the WAL rotational invariants (WALDIM 1.2): undetermined,
              1D, 2D, 3D/2D, 3D, 3D/2Ddiag, 3D/1D2D, ANIS-HINT1, ANIS-HINT2
    "ptdim"   phase tensor class: undefined, 1D, 2D, 3D
    "ptskew"  median |beta| of the phase tensor [deg]
    "ellipt"  median ellipticity of the phase tensor
    "swift"   median Swift skew
    "bahr"    median Bahr phase-sensitive skew

DIM_SOURCE "results" (default) takes the observed impedances (data type "MT")
of the first used member and their errors as in the file (error floors
included; Ohm, converted to mV/km/nT); only frequencies with the four
components, finite values and errors > 0. A warning is given if other members
have other observed data (perturbed data of an RTO ensemble): then the values
are those of that one member, and DIM_SOURCE should name the original data: an
EDI directory, EDI files or a .npz collection, whose station names are matched
to site.dat without regard to case (positions are those of site.dat). Only
sites with data of the chosen DATATYPES in the results file are mapped.
Angles (strikes, azimuths) refer to the x axis of the data and are in the
tables only; no strike is drawn.
Maps: one figure per measure with a panel per band (DIM_PAGE "all") or one per
measure and band ("band"); classes have fixed colours (DIM_COLORS) and a colour
bar of names, the others CMAP_SPREAD linear from 0 to 10 deg (ptskew) or 0.5
(MEASURE_SCALES changes it). A panel title gives the number of sites n and the
most frequent classes or the median of the sites. Open icons: no data in the
band (a class "undetermined" is grey).
Output: <OUTPUT_BASENAME>_dimensionality.txt / .csv / .npz (all band values
per site, including strike, twist, shear and phase tensor azimuth), a section
in _summary.txt, and columns "<measure> | <band>" in _profile_sites.csv (classes
as codes). Thresholds: DIM_THRESHOLD, DIM_Q_THRESHOLD, DIM_PT_BETA_THRESHOLD,
DIM_PT_ELLIPTICITY_THRESHOLD; further keywords of
dimens.classify_dimensionality in DIM_OPTIONS.

Settings: the CONFIG block below. Functions: modules/sitemap.py.

Usage
-----
    python femtic_plot_sitemap_dim.py
    python femtic_plot_sitemap_dim.py --measures dim ptskew --dim-source edi_files/

Provenance: AI-generated code (Claude, Anthropic), 2026-12-25. Review before
production use.

Changelog
---------
2026-12-31  Claude Sonnet 5.6 (Anthropic): SITE_LABEL_TYPE and OWNER_ELEMENT
            added (label sites with the FEMTIC site id).
2026-12-25  Claude Sonnet 5.6 (Anthropic): split from femtic_plot_sitemap.py;
            reusable functions moved to modules/sitemap.py.

@author: vrath
@project: py4mt
@created: 2026-12-25
@modified: 2026-12-31
"""
from __future__ import annotations

import inspect
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Make py4mt modules importable (when run from anywhere)
# ---------------------------------------------------------------------------
PY4MTX_ROOT = os.environ.get("PY4MTX_ROOT", "")
if PY4MTX_ROOT:
    for _pth in (os.path.join(PY4MTX_ROOT, "py4mt", "modules"),
                 os.path.join(PY4MTX_ROOT, "py4mt", "scripts")):
        if os.path.isdir(_pth) and _pth not in sys.path:
            sys.path.insert(0, _pth)

import sitemap as sm  # noqa: E402
import util as utl  # noqa: E402
from version import versionstrg  # noqa: E402

version, _ = versionstrg()
fname = inspect.getfile(inspect.currentframe())
titstrng = utl.print_title(version=version, fname=fname, out=False)
print(titstrng + "\n\n")

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
# --- working directory and input ---
# Every relative path below is taken from WORK_DIR (an absolute path, or one
# that starts with ~, is used as given). None or "" = the current directory.
# WORK_DIR: Optional[str] = "./"
# RESULTS_PATH: str = "."               # run directory (searched for ITER_PATTERN) or a results file
WORK_DIR: Optional[str] = r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_orig-err/"
RESULTS_PATH: str = WORK_DIR              # run directory (searched for ITER_PATTERN) or a results file


ITERATION: Union[str, int] = "best"   # "best" (smallest nRMS), "last", or a number
ITER_PATTERN: str = "results_iter*.h5"
TEMPLATES_DIR: str = "templates"      # sub-directory of WORK_DIR with site.dat
SITE_DAT: Optional[str] = "auto"      # "auto": TEMPLATES_DIR, WORK_DIR, then ../<TEMPLATES_DIR>; or a path
SITE_MATCH: str = "auto"              # "auto", "coords" (by position) or "id" (sitenum + SITE_ID_OFFSET)
SITE_MATCH_TOL: float = 0.015         # [km] largest distance for a match by position
SITE_ID_OFFSET: int = 0               # site_id in the results file = sitenum + SITE_ID_OFFSET
DATATYPES: Optional[Sequence[str]] = None   # None = all, or e.g. ["MT", "VTF"]

# --- ensemble ---
# WORK_DIR = the root of an ensemble (member directories and templates/): if
# RESULTS_PATH holds no results file, but sub-directories do, they are the
# members. RUN_PATHS names the members explicitly. With one member only, the
# ensemble settings have no effect.
RUN_PATHS: Optional[Sequence[str]] =  ["ann*/"] # None   # run directories / results files / globs, e.g. ["kra*/"]
ENS_STAT: str = "median"              # per site over the members: "mean", "median", "min", "max",
                                      # "std" (spread) or "pNN" (percentile, e.g. "p90")
MEMBER_NRMS_MAX: Optional[float] = None   # members with a larger nRMS of the iteration are left out

# --- nRMS selections ---
BANDS: Union[str, Sequence[Any]] = "decades"    # "all", "decades", or ["all", (lo, hi), ...]
BAND_AXIS: str = "period"             # "period" [s] or "frequency" [Hz]
BAND_PER_DECADE: int = 2              # for "decades"
BAND_MIN_N: int = 10                  # bands with fewer data rows are dropped
# COMPONENTS: Sequence[str] = ["all", "Zoff", "Zdiag", "T"]
# COMPONENTS: Sequence[str] = ["all"] # ["Z", "T"] 
COMPONENTS: Sequence[str] = ["Z",]
COMPONENT_GROUPS: Dict[str, Sequence[str]] = {
    "Z": ("Zxx", "Zxy", "Zyx", "Zyy"),
    "Zoff": ("Zxy", "Zyx"),
    "Zdiag": ("Zxx", "Zyy"),
    "T": ("Tzx", "Tzy"),
    "rho": ("rhoXX", "rhoXY", "rhoYX", "rhoYY"),
    "phs": ("phsXX", "phsXY", "phsYX", "phsYY"),
    "PT": ("PTxx", "PTxy", "PTyx", "PTyy"),
}

# --- what the maps show ---
# One name or a list: "dim", "ptdim", "ptskew", "ellipt", "swift", "bahr"
SITE_MEASURES: Union[str, Sequence[str]] = "dim"

# --- dimensionality (modules/dimens.py) ---
# Further SITE_MEASURES that describe the impedances, not the fit; one value per
# site and frequency band (BANDS, BAND_AXIS, BAND_PER_DECADE, BAND_MIN_N; the
# components of COMPONENTS and the DATATYPES filter do not enter):
#   "dim"     WAL class of the band (nine classes of WALDIM 1.2, and "undetermined")
#   (the phase tensor ellipses are the measure "pt", see the next block)
#   "ptdim"   phase tensor class: 1D, 2D, 3D
#   "ptskew"  median |beta| of the phase tensor [deg]
#   "ellipt"  median ellipticity of the phase tensor
#   "swift"   median Swift skew
#   "bahr"    median Bahr phase-sensitive skew
# DIM_SOURCE: Union[str, Sequence[str]] = "results"
DIM_SOURCE: Union[str, Sequence[str]] = "/media/vrath/LargeBack/Ensembles/annecy2026/edi_files/"   
                                      # "results": the observed impedances of
                                      # the (first used) results file; else EDI directory,
                                      # EDI file or .npz collection, or a list of these
                                      # (relative to WORK_DIR; names = site names of site.dat)
DIM_PAGE: str = "band"                 # one figure per measure with a panel per band ("all"),
                                      # or one figure per measure and band ("band")
DIM_ERROR_PERCENT: Optional[float] = 5.   # percent errors per element instead of the data errors
DIM_MISSING_ERROR_PERCENT: Optional[float] = 5.0   # DIM_SOURCE files without errors; None = stop
DIM_THRESHOLD: float = 0.3           # WAL invariants I3 - I7
DIM_Q_THRESHOLD: float = 0.1         # WAL invariant Q

DIM_PT_BETA_THRESHOLD: float = 3.0    # [deg] phase tensor: |beta| above it = 3D
DIM_PT_ELLIPTICITY_THRESHOLD: float = 0.1   # phase tensor: ellipticity above it = 2D, else 1D
DIM_OPTIONS: Dict[str, Any] = {}      # further keywords of dimens.classify_dimensionality, e.g.
                                      # dict(n_realizations=200, ft_convention="e-iwt",
                                      # edi_options=dict(manufacturer="phoenix"))
DIM_COLORS: Dict[str, str] = {}       # colours of classes, e.g. {"3D": "black"}

# --- basemap: extent and coordinates ---
MAP_EXTENT_MODE: str = "sites"        # "sites" (sites + margin), "box" or "center"
MAP_MARGIN_FRAC: float = 0.15         # "sites": margin as a fraction of the extent of the sites
MAP_MARGIN_MIN_KM: float = 1.0        # "sites": but at least this [km]
MAP_BOX: Optional[Tuple[float, float, float, float]] = None   # "box": (lon_min, lon_max, lat_min, lat_max) [deg]
MAP_CENTER: Optional[Tuple[float, float]] = None              # "center": (lon, lat) [deg]
MAP_SIZE_KM: Tuple[float, float] = (50.0, 50.0)               # "center": (width, height) [km]
DISPLAY_COORDS: str = "latlon"        # "latlon" (degrees) or "km" (km from the centre of the map)
MAP_GRID: bool = False
SCALE_BAR: bool = True
SCALE_BAR_KM: Optional[float] = None  # None = a round length of about 1/5 of the width

# --- DEM ---
# The relief is the hillshade of a digital elevation model. DEM_SOURCE:
#   "copernicus30"  Copernicus DEM GLO-30 (30 m, a surface model, heights above EGM2008): the
#                   Cloud Optimized GeoTIFF tiles of the AWS open data bucket copernicus-dem-30m,
#                   downloaded into DEM_CACHE_DIR and read with rasterio
#   "copernicus90"  Copernicus DEM GLO-90 (90 m; bucket copernicus-dem-90m): large maps
#   "skadi"         AWS Terrain Tiles (Mapzen): a composite of several DEMs in .hgt tiles
#                   (no rasterio needed)
#   "tiles"         tiles of your own: DEM_URL_TEMPLATE = URL or path pattern, GeoTIFF or .hgt
#   "file"          one DEM file, DEM_FILE: GeoTIFF (rasterio), .npz (lon, lat, z) or one .hgt tile
#   "none"          no relief
# Examples for the Copernicus DEM GLO-30 (copy the lines to the settings below):
#   DEM_SOURCE = "copernicus30"                      # the default: download once into DEM_CACHE_DIR
#   DEM_CACHE_DIR = "/data/dem_cache"                # a cache shared by all runs and maps
#   DEM_STYLE = "terrain"; DEM_CMAP = "gist_earth"   # colour + shading instead of the grey hillshade
#   DEM_MAX_PIXELS = 2400                            # finer relief of a small map (default 1600)
#   DEM_DOWNLOAD = False                             # offline: only the tiles that are in DEM_CACHE_DIR,
#                                                    # e.g. Copernicus_DSM_COG_10_N65_00_W017_00_DEM.tif
#   DEM_SOURCE = "tiles"
#   DEM_URL_TEMPLATE = "/data/cop30/Copernicus_DSM_COG_10_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM.tif"   # own folder / names
#   DEM_SOURCE = "file"; DEM_FILE = "/data/krafla_cop30.tif"   # one GeoTIFF (e.g. cut out with gdal_translate)
DEM_SOURCE: str = "copernicus30"
DEM_URL_TEMPLATE: Optional[str] = None   # None = the tiles of DEM_SOURCE; else a mirror, or the pattern of "tiles":
                                         # placeholders {name} N65W017, {NS}, {lat}, {EW}, {lon}; a path (relative: to WORK_DIR) is no download
DEM_DOWNLOAD: bool = True             # False: use only the tiles in DEM_CACHE_DIR
DEM_CACHE_DIR: str = "dem_cache"      # downloaded tiles are kept here (give an absolute path to share it between runs)
DEM_FILE: Optional[str] = None        # "file": GeoTIFF (needs rasterio), .npz (lon, lat, z) or one .hgt tile
DEM_TIMEOUT: float = 60.0             # [s] per tile
DEM_MAX_TILES: int = 16               # more tiles than this are refused (too large a map)
DEM_MAX_PIXELS: int = 1600            # the DEM is thinned out to at most this many pixels per side
DEM_FILL_MISSING: Optional[float] = 0.0   # elevation of tiles the server does not have (ocean); None = no value
DEM_STRICT: bool = False              # True: a failed download stops the script (else: map without relief)
DEM_STYLE: str = "terrain"          # "hillshade" (grey) or "terrain" (colour + shading, DEM_CMAP)
DEM_CMAP: str = "gist_earth"
HILLSHADE_AZIMUTH: float = 315.0
HILLSHADE_ALTITUDE: float = 45.0
HILLSHADE_VERT_EXAG: float = 1.0
BASEMAP_CMAP: str = "Greys"           # "hillshade": colours of the shading
BASEMAP_ALPHA: float = 0.9
DEM_CREDIT: Optional[str] = None    # text at the lower right of every map: "auto", None or text

# --- an image as basemap (a geological map, an air photo, a scanned map) ---
# A georeferenced GeoTIFF (grey, palette, RGB or RGBA) is drawn instead of the shaded relief of
# the DEM, which is then not loaded (no download). Any geographic coordinate system (lon, lat; the
# EPSG:4326 of a WMS export) is used as it is, an image in a projected one (Lambert-93, UTM, ...)
# is warped to lon / lat (needs pyproj). Examples:
#   BASEMAP_IMAGE = "annecy_geol50.tif"       # relative to WORK_DIR; None = the DEM relief as before
#   BASEMAP_IMAGE_ALPHA = 0.6; BASEMAP_IMAGE_DEM = True   # the image see-through, on the shaded DEM
#   BASEMAP_IMAGE_CREDIT = "Geology: BRGM, 1:50 000 harmonised map (SCAN_H_GEOL50)"
BASEMAP_IMAGE: Optional[str] = r"/media/vrath/LargeBack/Ensembles/annecy2026/annecy_geol50.tif" #None
BASEMAP_IMAGE_ALPHA: float = 1.0      # opacity of the image (0 .. 1); below 1 the white page or the DEM shows through
BASEMAP_IMAGE_DEM: bool = False       # True: the shaded DEM (DEM_SOURCE, downloaded if need be) below the image
BASEMAP_IMAGE_MAX_PIXELS: int = 1600  # the part of the image the map needs is reduced to at most this many pixels per side
BASEMAP_IMAGE_CREDIT: Optional[str] = None   # text at the lower right of every map (after the DEM credit, if the DEM is shown)

# --- icons ---
SITE_MARKER: str = "o"
SITE_SIZE: float = 30.0               # [pt^2]
SITE_EDGECOLOR: str = "black"
SITE_LW: float = 0.8
SITE_NODATA_EDGECOLOR: str = "0.35"   # open icons: sites without data in the selection
SITE_LABELS: bool = False             # site names next to the icons (size, weight, colour: LABEL_FONTSIZE,
                                     # LABEL_FONTWEIGHT, LABEL_COLOR below, under "Fonts")
# What the labels show: "name" (site.dat), "number" (its column sitenum) or "id" (FEMTIC site
# id, as in observe.dat). SITE_LABEL_SUB / _SLICE / _CASE below act on names only.
SITE_LABEL_TYPE: str = "name"
# Only for "id": None = read control.dat; -1 (dummy VTF stations) shows the MT id only.
OWNER_ELEMENT: Optional[int] = None
# Optional parts of the names written next to the icons (the tables keep the full names):
#   SITE_LABEL_SUB    None, or (pattern, replacement) of re.sub, applied first:
#                     (r"_[0-9]+$", "") cuts a trailing "_12"; (r"^ann", "") the prefix "ann"
#   SITE_LABEL_SLICE  None, or (start, stop) as in Python, applied after SITE_LABEL_SUB:
#                     (0, -3) = without the last three characters, (2, None) = without the
#                     first two, (1, -1) = without the first and the last; None = open end
#   SITE_LABEL_CASE   None (as written in site.dat), "upper" (ANN01) or "lower" (ann01), applied last
# A label that would be empty keeps the full name; labels that are no longer unique are said once.
SITE_LABEL_SUB: Optional[Sequence[str]] = None
SITE_LABEL_SLICE: Optional[Sequence[Optional[int]]] = None
SITE_LABEL_CASE: Optional[str] ="upper"  # None
# The labels of one plot only. LABEL_BY_BLOCK = {block: {setting: value}}: the block is one of "sites", "nrms", "distortion", "waldim", "pt" (the maps of a measure of the
# block; "sites" is the map of the sites); the settings that a block may change are SITE_LABELS,
# SITE_LABEL_SUB, SITE_LABEL_SLICE, SITE_LABEL_CASE, LABEL_FONTSIZE, LABEL_FONTWEIGHT and LABEL_COLOR. What a block
# does not name is taken from the settings of the same name. Empty = every plot has the same labels.
#   LABEL_BY_BLOCK = {"sites": dict(LABEL_FONTSIZE=8, LABEL_COLOR="navy"),
#                     "nrms": dict(SITE_LABEL_SLICE=(0, -3)),
#                     "pt": dict(SITE_LABELS=False)}
LABEL_BY_BLOCK: Dict[str, Dict[str, Any]] = {
    "sites": dict(SITE_LABELS=True, LABEL_FONTSIZE=5., LABEL_COLOR="black")
    }

# --- colour scales ---
CMAP_NRMS: str = "jet"            # diverging colour map, centred on NRMS_REFERENCE
# CMAP_NRMS: str = "RdBu_r"             # diverging colour map, centred on NRMS_REFERENCE
CMAP_SPREAD: str = "YlOrRd"           # ENS_STAT = "std": sequential colour map, linear scale from 0
NRMS_REFERENCE: Optional[float] = 1.0   # target nRMS = centre colour; None = linear scale
NRMS_VMIN: Optional[float] = 0.6     # colour limits; None = from the data ("std": 0)
NRMS_VMAX: Optional[float] = 1.8
# colour scales of the other SITE_MEASURES, where they differ from the defaults:
#   {measure: dict(cmap=..., reference=..., vmin=..., vmax=...)}, any of the four keys
#   (reference = centre colour, None = linear scale; vmin / vmax None = from the data)
# defaults: r_mae, r_med, std as the nRMS settings above; q95 CMAP_NRMS about 1.96;
#   mean, skew, kurt "RdBu_r" about 0; distortion CMAP_SPREAD, linear from 0
# ENS_STAT = "std" (spread): every measure CMAP_SPREAD, linear from 0, MEASURE_SCALES unused
MEASURE_SCALES: Dict[str, Dict[str, Any]] = {}   # e.g. {"distortion": dict(vmax=0.5)}

# --- profiles and polylines ---
# Profile lines (cross-section lines) and other polylines / polygons (faults, coast
# lines, caldera rims, ...) on the maps; lists of dicts, see the readme.
#   profile: name, one of points | file | start + end | center + azimuth + length_km,
#            coords, width_km (swath), ticks_km, tick_labels, labels, label
#            start / end: (a, b) or (a, b, "A") = with the label ("marker") of that end; without
#            it labels = ("A", "A'") or, if there is none, the two halves of the name "A-A'";
#            labels=False = no text at the ends; label = entry in the legend
#   line:    label, one of file | points | segments, coords, closed, fill
#   coords:  how the number pairs are read:
#            "lonlat" (default) = (longitude, latitude), "latlon" = (latitude, longitude),
#            "utm" (easting, northing in km, zone of site.dat) or "model" (x, y in km of the
#            FEMTIC model); GeoJSON and KML are always lon, lat.
#            The two geographic names mean the same as the CRS tags of the slice scripts.
#            Only the numbers given here are km: "utm" / "model" coordinates read from a
#            text file (`file`) stay in m, as GIS programs and the results file write them
#   style:   every entry may set its own style; a key that is not given takes the setting below
#            (PROFILE_* / LINE_*):
#            both:     color, lw (or linewidth), ls (or linestyle), line_alpha, zorder, halo,
#                      halo_color, halo_width, marker, markersize (or ms)
#            profile:  end_marker, end_marker_size, fontsize, fontweight, text_color,
#                      label_offset, tick_length, tick_lw, tick_fontsize, swath_color,
#                      swath_alpha, mark_sites, ring_size, ring_lw
#            line:     alpha (opacity of the fill)
# PROFILES: Sequence[dict] = []         # e.g. [dict(name="A-A'", start=(-16.80, 65.68, "A"), end=(-16.70, 65.72, "A'"), width_km=4.0, ticks_km=5.0)]
#                                       # UTM: coords="utm", start=(405.0, 7291.8, "A"), end=(424.0, 7287.8, "A'")
#                                       # own style: color="magenta", lw=3.0, ls=":", line_alpha=0.9
PROFILES: Sequence[dict] = [
    # dict(name="A-A'", start=(405.0, 7291.8, "A"), end=(424.0, 7287.8, "A'"), coords="utm",
    #      width_km=1.0,) # ticks_km=5.0)
    # dict(
    #     name="Vuache fault",
    #     start=(6.030869, 45.962166),          # (longitude, latitude)
    #     end=(6.115936, 45.910655),
    #     coords="lonlat",
    #     labels=False,                         # no text at the two ends
    #     label="Vuache fault",                 # entry in the legend
    #     # color="magenta", lw=3.0, ls=":",    # own style (else the PROFILE_* settings)
    # ),
]

# Faults of the Annecy area, digitised from annecy_geol50.tif (BRGM 1:50 000, WMS export); lon / lat, WGS84.
# Digitised by Claude (Anthropic); AI-generated, check against the map before use. _faults_dir is the folder
# that holds the files.
#   faults_main.gmt          (2026-12-21) the Vuache fault and the two faults on the NW side of the two ranges
#                            north of Lac d'Annecy, each one continuous polyline (annecy_faults_trace.py)
#   faults_dashed.gmt        (2026-12-20) every dashed line found automatically, 55 pieces: many are broken
#                            and the minor faults are in it too
#   faults_hatched_zone.gmt  low confidence (README_faults.txt)
_faults_dir = r"/media/vrath/LargeBack/Ensembles/annecy2026/gis"
LINES: Sequence[dict] = [
    dict(label="Major faults (BRGM 1:50 000)", file=_faults_dir + "/faults_main.gmt",
         color="black", lw=1.4, ls="--", halo=False, zorder=3.5),
    # all dashed faults, broken and with the minor ones (instead of the entry above):
    # dict(label="Faults (dashed lines, BRGM 1:50 000)", file=_faults_dir + "/faults_dashed.gmt",
    #      color="black", lw=1.4, ls="--", halo=True, zorder=3.5),
    # low confidence: thin black lines inside the hatched NE block, partly hatch fragments
    # dict(label="Dark lines in hatched zones (uncertain)", file=_faults_dir + "/faults_hatched_zone.geojson",
    #      color="tab:orange", lw=0.8, zorder=3.4),
]            # e.g. [dict(label="Faults", file="gis/faults.txt", color="tab:red")]

# style of the profiles (an entry of PROFILES may override every one of these)
PROFILE_COLOR: str = "black"
PROFILE_LW: float = 1.8               # [pt]
PROFILE_LS: Any = "-"                 # "-", "--", "-.", ":" or (offset, (on, off, ...))
PROFILE_ALPHA: float = 1.0            # opacity of the line (key line_alpha)
PROFILE_ZORDER: float = 4.0           # drawing order; the sites are at 5: e.g. 5.5 = on top of them
PROFILE_HALO: bool = False            # outline under the line, the ticks and the texts
PROFILE_HALO_COLOR: str = "white"
PROFILE_HALO_WIDTH: float = 1.6       # [pt] the outline of the line is wider than the line by this
PROFILE_MARKER: Optional[str] = None  # symbol at every vertex of the profile; None = none
PROFILE_MARKER_SIZE: float = 4.0      # [pt]
PROFILE_END_MARKER: Optional[str] = None   # symbol ("o", "s", "D", "^", ...) at the two ends of every profile
                                      # (the ends of the cut part, see OVERLAY_CUT_MARGIN_KM); None = none
PROFILE_END_MARKER_SIZE: float = 6.0  # [pt]
PROFILE_FONTSIZE: float = 9.0         # [pt] end labels
PROFILE_FONTWEIGHT: str = "bold"      # end labels
PROFILE_TEXT_COLOR: Optional[str] = None   # end and distance labels; None = the colour of the line
PROFILE_LABEL_OFFSET: float = 10.0    # [pt] distance of an end label from the end
PROFILE_TICK_FONTSIZE: Optional[float] = None   # [pt] distance labels; None = PROFILE_FONTSIZE - 2
PROFILE_TICK_LENGTH: Optional[float] = None     # length of a tick as a fraction of the map width; None = 0.012
PROFILE_TICK_LW: Optional[float] = None         # [pt]; None = 0.8 x the line width, at least 0.8
PROFILE_SWATH_COLOR: Optional[str] = None       # shading of the swath (width_km); None = line colour
PROFILE_SWATH_ALPHA: float = 0.15
PROFILE_MARK_SITES: bool = False      # open circles around the sites in the swath
PROFILE_RING_SIZE: float = 1.9        # size of these circles, in units of SITE_SIZE
PROFILE_RING_LW: float = 1.0          # [pt]

# style of the lines (an entry of LINES may override every one of these)
LINE_COLOR: str = "tab:green"
LINE_LW: float = 1.2                  # [pt]
LINE_LS: Any = "-"
LINE_ALPHA: float = 1.0               # opacity of the line (key line_alpha)
LINE_ZORDER: float = 3.0              # the sites are at 5
LINE_HALO: bool = False               # outline under the lines
LINE_HALO_COLOR: str = "white"
LINE_HALO_WIDTH: float = 1.6          # [pt]
LINE_MARKER: Optional[str] = None     # symbol at every vertex; None = none
LINE_MARKER_SIZE: float = 4.0         # [pt]
LINE_FILL_ALPHA: float = 0.25         # opacity of the fill of a closed line (key alpha)

# --- markers (boreholes, warm springs, ...) ---
# Point symbols on the maps. MARKERS is a list of dicts, one dict per group of points that share one
# symbol (and one entry in the legend):
#   label    entry in the legend (no label = no entry)
#   points   [(a, b), (a, b, "name"), ...]  the positions, read as `coords` says
#   file     instead of points: a text / CSV file (a b [name] per line; # = comment) or GeoJSON (Points)
#   coords   "lonlat" (default) = (longitude, latitude), "latlon" = (latitude, longitude),
#            "utm" (easting, northing, zone of site.dat) or "model" (x, y of the FEMTIC model);
#            as for PROFILES / LINES: "utm" / "model" numbers given here are km, those of a text file m
#   style    each key may be left out: the setting MARKER_* of the same meaning is used
#            marker (symbol: "o", "s", "^", "v", "D", "*", "P", "X", ...; MARKER_SYMBOL),
#            markersize (or ms) [pt], color (fill), edgecolor, edge_lw [pt], alpha, zorder,
#            names (True / False: the names of the points next to them), fontsize, fontweight,
#            text_color (None = color), text_offset (dx, dy) [pt], halo, halo_color, halo_width
#            (outline of the names)
# MARKERS: Sequence[dict] = [
#     dict(label="Boreholes", coords="utm", marker="s", markersize=7, color="black", edgecolor="white",
#          points=[(405.2, 7291.8, "BH-1"), (410.0, 7288.1, "BH-2")]),                  # km
#     dict(label="Warm springs", coords="latlon", marker="^", markersize=9, color="orangered",
#          points=[(45.9021, 6.1234, "Source A"), (45.8750, 6.2010, "Source B")]),    # (lat, lon)
#     dict(label="Model points", coords="model", marker="*", markersize=12, color="gold",
#          points=[(12.0, -4.5)]),                                                         # x, y in km
# ]
MARKERS: Sequence[dict] = [
    # Boreholes SV 108 and SV 109 and the Epagny 1996 epicentre, positions as in femtic_ens_plot_bh.py
    # (there tagged "latlon" with x = longitude, y = latitude: these are (lon, lat) pairs, so coords="lonlat").
    dict(label="Boreholes", coords="lonlat", marker="s", markersize=7, color="black", edgecolor="white",
         points=[(6.053423, 45.92574, "SV 108"), (6.05340119, 45.940467, "SV 109")]),
    dict(label="Epagny 1996 earthquake", coords="lonlat", marker="*", markersize=14,
         color="gold", edgecolor="black", points=[(6.0883, 45.9383, "Epagny")]),
]
MARKER_SYMBOL: str = "o"            # key marker: symbol of the points
MARKER_SIZE: float = 7.0              # [pt] key markersize
MARKER_COLOR: str = "tab:red"         # fill of the symbols
MARKER_EDGECOLOR: str = "black"       # outline of the symbols (an unfilled symbol such as "x" or "+" has `color`)
MARKER_EDGE_LW: float = 0.8           # [pt] key edge_lw
MARKER_ALPHA: float = 1.0
MARKER_ZORDER: float = 5.5            # the sites are at 5, the site names at 6
MARKER_NAMES: bool = True             # write the names of the points (given as third entry / in the file) next to them
MARKER_FONTSIZE: float = 6.0          # [pt] names
MARKER_FONTWEIGHT: str = "normal"
MARKER_TEXT_COLOR: Optional[str] = None    # names; None = the colour of the symbol (the edgecolor if the fill is light)
MARKER_TEXT_OFFSET: Tuple[float, float] = (5.0, 5.0)   # [pt] (dx, dy) of a name from its point; negative = left / below
MARKER_HALO: bool = False              # outline of the names
MARKER_HALO_COLOR: str = "white"
MARKER_HALO_WIDTH: float = 2.0        # [pt]
MAP_INCLUDE_MARKERS: bool = False     # MAP_EXTENT_MODE "sites": True = the map box is made large enough for the markers;
                                      # False = markers outside the box are not shown (and named in a warning)

# --- texts (names of places, of faults, of the lake, units, ...) ---
# Texts on the maps, possibly rotated. TEXTS is a list of dicts like MARKERS: one dict = one text (at, text) or
# one group of texts that share one style (points, file); coords as for MARKERS.
#   at, text   one text:  dict(text="Lac d'Annecy", at=(6.17, 45.85), rotation=60)
#   points     several texts of one style: [(a, b, "text"), (a, b, "text", rotation), ...]
#   file       instead of points: a text / CSV file ("a b text" per line) or GeoJSON Points (the name is the text)
#   coords     "lonlat" (default), "latlon", "utm" (km), "model" (km): the position of the text (its anchor)
#   rotation   [deg] counter-clockwise as seen on the figure, about the anchor (default TEXT_ROTATION);
#              in `points` the fourth entry of a text sets its own
#   ha, va     where the anchor lies in the text: "left" / "center" / "right", "bottom" / "center" / "top" / "baseline"
#   style      fontsize (pt), fontweight, fontstyle ("normal", "italic"), color, alpha, zorder, halo, halo_color,
#              halo_width, box_color (None = no box behind the text), box_alpha: TEXT_* of the same name if not given
#   panels     see below
# TEXTS: Sequence[dict] = [
#     dict(text="Lac d'Annecy", at=(6.17, 45.85), coords="lonlat", rotation=60, fontsize=11,
#          fontstyle="italic", color="navy"),
#     dict(coords="latlon", fontsize=7, points=[(45.8992, 6.1294, "Annecy"), (45.9383, 6.0883, "Epagny", 20)]),
#     dict(text="Fault of the Vuache", at=(2.0, -3.0), coords="model", rotation=-55, halo=True, panels="first"),
# ]
TEXTS: Sequence[dict] = [
    dict(text="Montagne d'Age", at=(6.04, 45.92), coords="lonlat", rotation=70, fontsize=5,
          fontstyle="italic", color="navy"),
    dict(text="Montagne de Mandallaz", at=(6.073, 45.97), coords="lonlat", rotation=50, fontsize=5,
          fontstyle="italic", color="navy"),
    dict(text="Vuache fault", at=(6.085, 45.925), coords="lonlat", rotation=-42, fontsize=6,
      fontstyle="italic", color="navy"),
]
TEXT_FONTSIZE: float = 8.0            # [pt]
TEXT_FONTWEIGHT: str = "normal"
TEXT_FONTSTYLE: str = "normal"        # "normal", "italic", "oblique"
TEXT_COLOR: str = "black"
TEXT_ALPHA: float = 1.0
TEXT_ROTATION: float = 0.0            # [deg] counter-clockwise on the figure
TEXT_HA: str = "center"
TEXT_VA: str = "center"
TEXT_ZORDER: float = 6.6              # above the names of the sites (6) and of the markers (6.5)
TEXT_HALO: bool = True               # outline of the text
TEXT_HALO_COLOR: str = "white"
TEXT_HALO_WIDTH: float = 2.0          # [pt]
TEXT_BOX_COLOR: Optional[str] = None # "white" #None  # None = no box; a colour = a box behind the text (white makes it readable on a busy map)
TEXT_BOX_ALPHA: float = 0.1

# --- which panels get the overlays ---
# A figure of the maps of the results has several panels (one per selection); every profile, line, marker group and
# text can be restricted to some of them by its key `panels` (the setting below is used if the key is not given):
#   "all"             every panel (default)
#   "first", "last"   the first / the last panel of a figure (the legend is in the first)
#   2, -1             the panel with this number: 1 = first, -1 = last, -2 = last but one (as a list: [1, 3])
#   ["first", 3]      a list of these
# The panels of a figure are counted row by row. The map of the sites alone has one panel, so "first" is that one.
# The legend lists what is drawn in its panel (the first).
PROFILE_PANELS: Any = "all"
LINE_PANELS: Any = "all"
MARKER_PANELS: Any = "all"
TEXT_PANELS: Any = "all"

# outline of the other things on the maps: site names, scale bar and DEM credit
MAP_HALO: bool = False
MAP_HALO_COLOR: str = "white"
MAP_HALO_WIDTH: float = 1.5           # [pt] around the texts (scale bar: 1 pt more)

MAP_INCLUDE_PROFILES: bool = False    # MAP_EXTENT_MODE "sites": False = the map box does not depend on the profiles:
                                      # what goes beyond it is cut at it (OVERLAY_CUT_MARGIN_KM); True = the box is
                                      # made large enough for the profiles
OVERLAY_STRICT: bool = False          # True: a profile / line that cannot be made stops the script
OVERLAY_CUT_MARGIN_KM: Optional[float] = 1.0   # profiles and lines are cut at the map box, made smaller by this
                                      # margin [km] on every side, so that the ends of a cut profile (and its
                                      # labels) are inside the map; None = not cut (the map edge clips them)
LEGEND_LOC: Optional[str] = "upper left"   # legend (no-data icon, labelled profiles and lines); None = none

# --- fonts ---
# Sizes in pt. None = derived from TICK_FONTSIZE as noted (or matplotlib's default).
# The sizes of the profile texts are PROFILE_FONTSIZE and PROFILE_TICK_FONTSIZE above.
FONT_FAMILY: Union[None, str, Sequence[str]] = None   # None = matplotlib's; "serif", "sans-serif",
                                      # "monospace", or an installed font such as "DejaVu Serif"; a list
                                      # is a fall-back order, e.g. ["Arial", "DejaVu Sans"]
FONT_RC: Optional[Dict[str, Any]] = None   # further matplotlib rcParams for the text, e.g.
                                      # {"mathtext.fontset": "stix"} or {"font.style": "italic"}
TICK_FONTSIZE: float = 8.0            # tick labels of the maps (base of the sizes that are None)
AXIS_LABEL_FONTSIZE: Optional[float] = None    # "Longitude [deg]", ...; None = TICK_FONTSIZE
TITLE_FONTSIZE: Optional[float] = None         # figure title; None = TICK_FONTSIZE + 3
TITLE_FONTWEIGHT: str = "normal"
PANEL_TITLE_FONTSIZE: Optional[float] = None   # panel titles; None = TICK_FONTSIZE + 1
LABEL_FONTSIZE: float = 4.0           # site names: size [pt] ...
LABEL_FONTWEIGHT: str = "normal"      # ... weight ...
LABEL_COLOR: Optional[str] = None     # ... and colour (any matplotlib colour; None = matplotlib's text colour)
LEGEND_FONTSIZE: Optional[float] = None        # None = TICK_FONTSIZE - 1
CBAR_LABEL_FONTSIZE: Optional[float] = None    # colour bar title; None = matplotlib's (font.size)
CBAR_TICK_FONTSIZE: Optional[float] = None     # colour bar numbers; None = matplotlib's
SCALEBAR_FONTSIZE: Optional[float] = None      # None = TICK_FONTSIZE - 1
CREDIT_FONTSIZE: float = 5.0          # DEM credit line

# --- figures and output ---
PAGE_BY: str = "band"                 # one figure per "band" (panels: components), per "component"
                                      # (panels: bands), per "none" (one map each), or "all" (one figure)
PANEL_COLS: int = 3                   # panels per row (at most, see PANEL_COLS_ADAPT)
PANEL_COLS_ADAPT: bool = True         # True: a page has as many rows as PANEL_COLS gives, but no more columns than
                                      # it needs: 2 panels = 2 columns, 4 panels = 2 x 2 (not 3 + 1), 6 = 3 x 2
                                      # (PANEL_COLS = 4), 5 = 3 + 2; False: PANEL_COLS columns, the last row may be short
PANEL_SIZE: Tuple[float, float] = (12.2, 11.2)   # [cm] width, height of one panel (until 2026-11-26: inch)
PANEL_FIT: bool = True                # cut the figure to the maps: a map keeps its aspect ratio, so
                                      # PANEL_SIZE is where the fitting starts; the direction in which
                                      # the map does not fill its panel is cut (False: PANEL_SIZE as given)
PANEL_SHARE_AXES: bool = True         # several panels: tick labels and axis titles only on the left
                                      # column and the bottom row (False: on every panel)
TITLE: Optional[str] = "auto" #""             # "auto", None / "" (none) or text with {iter}, {nrms}, {M}, {stat}
# The title of each panel (size: PANEL_TITLE_FONTSIZE). "auto" = two lines as before: "<band> | <comp>"
# and the global value of the measure ("global nRMS = 1.18 (median, M = 3), n = 1440"). None / "" = no
# panel titles. Or a text with the fields {band}, {comp}, {head} (the first line of "auto"), {sub} (the
# second line of "auto"), {nrms}, {n}, {M}, {stat}, {measure}, {value} (the global value of the measure
# shown; {nrms} is the global nRMS), \n for a new line and format codes such as {nrms:.2f}:
#   PANEL_TITLE = "{head}"                    only the first line (the long second line is dropped)
#   PANEL_TITLE = "{band} | {comp}, {nrms:.2f}"
PANEL_TITLE: Optional[str] = "auto" #""
CBAR_LOCATION: Optional[str] = None   # None / "right", "left", "top", "bottom"
CBAR_SHRINK: float = 0.7              # length of the colour bar: fraction (0 .. 1] of the panels along it
CBAR_LENGTH: Optional[float] = None   # [cm] length of the colour bar; None = CBAR_SHRINK x the panels
CBAR_WIDTH: Optional[float] = None    # [cm] width (thickness); None = 1/20 of the length
DPI: int = 600
SHOW: bool = True                     # True: show the figures after saving them (Spyder: Plots pane or windows)
# The backend for SHOW = True. None = automatic: in IPython (Spyder, Jupyter) "inline", the Plots pane, no
# extra windows; elsewhere the backend in use if it can show figures, else the first GUI backend that loads
# (QtAgg, TkAgg, ...). Or the name of a backend: IPython's ("inline", "qt" = windows, "tk", "macosx", "gtk3",
# "gtk4", "wx") or matplotlib's ("QtAgg", "TkAgg", ...). A name that cannot be used gives a warning (then
# the automatic choice is used).
SHOW_BACKEND: Optional[str] = None
OUTPUT_DIR: str = "sitemap_dims"           # relative to WORK_DIR
OUTPUT_BASENAME: str = "femtic_sitemap"
# Name of the nRMS maps in the file name: <OUTPUT_BASENAME>_<NRMS_FILE_TAG>_<page>.<fmt>, e.g.
# femtic_sitemap_misfit_b00_all_bands.png (page b00 = the band with the number 0, see PAGE_BY). The
# other fit measures have their own name (femtic_sitemap_r_mae_b00_...). "" or None = no tag
# (femtic_sitemap_b00_all_bands.png, the names before 2026-12-19). Letters, digits and _ . - only.
NRMS_FILE_TAG: Optional[str] = "misfit"
OUTPUT_FORMATS: Sequence[str] = ["pdf"]

# ---------------------------------------------------------------------------
# End of the configuration
# ---------------------------------------------------------------------------
_SETTING_NAMES = tuple(k for k in list(globals())
                       if k.isupper() and not k.startswith("_") and k != "PY4MTX_ROOT")


def _config() -> Dict[str, Any]:
    """The settings of the CONFIG block."""
    return {k: globals()[k] for k in _SETTING_NAMES}


def settings(work_dir: Optional[str] = None, **overrides: Any) -> Dict[str, Any]:
    """The settings of this script as a dict, with `overrides` (see sitemap.settings)."""
    return sm.settings(_config(), work_dir, **{"WORKFLOW": ["waldim"], **overrides})


# ---------------------------------------------------------------------------
# Content: dimensionality
# ---------------------------------------------------------------------------
def compute(rd) -> Optional[int]:
    """Classes and values per site and band (rd.dim_sels, rd.dim_banded)."""
    cfg = rd.cfg
    dims = sm.dim_names(rd.measures)
    data = None
    if cfg["DIM_SOURCE"] == "results":
        ref = rd.kept[0]
        data = ref.get("z", {})
        rd.dim_from = "observed impedances of " + (f"member {ref['name']}" if rd.ens
                                                   else ref["res"]["path"])
        zs = ref.get("z_stats", {})
        if zs.get("n_repeated"):
            sm._say(f"WARNING: dimensionality: {zs['n_repeated']} repeated impedance rows "
                    "(several ids of one site?); the first one counts.")
        if zs.get("n_incomplete"):
            sm._say(f"dimensionality: {zs['n_incomplete']} site frequencies without four "
                    "usable impedance components left out.")
        other = [m["name"] for m in rd.kept[1:] if not sm.same_impedances(data, m.get("z", {}))]
        if other:
            sm._say(f"WARNING: dimensionality: the observed impedances of {len(other)} members "
                    f"differ from those of {ref['name']} (perturbed data?); those of "
                    f"{ref['name']} are used. DIM_SOURCE can name the original data.")
    else:
        src = cfg["DIM_SOURCE"]
        rd.dim_from = "data of " + ", ".join(
            map(str, [src] if isinstance(src, (str, os.PathLike)) else src))
    try:
        found, notes = sm.classify_sites(cfg, rd.sites, data)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"{sm._TAG} dimensionality: {exc}", file=sys.stderr)
        return 1
    for msg in notes:
        sm._say(msg)
    try:
        with sm._print_once(rd.seen):
            rd.dim_sels, rd.dim_banded = sm.dim_selections(found, rd.used, len(rd.sites), dims, cfg)
    except ValueError as exc:
        print(f"{sm._TAG} dimensionality: {exc}", file=sys.stderr)
        return 1
    if rd.dim_sels:
        sm._say(f"dimensionality: {len(rd.dim_banded)} of {rd.used.size} sites with impedances, "
                f"{rd.dim_from}.")
    else:
        sm._say("WARNING: dimensionality: no impedances at a site with data (data type MT "
                "in the results file, or DIM_SOURCE). No dimensionality map.")
    return None


def tables(rd, stem: str) -> Tuple[List[str], str, list]:
    """_dimensionality.txt / .csv / .npz, summary text, columns of the profile tables."""
    cfg = rd.cfg
    files: List[str] = []
    header = sm.run_header(rd, "femtic_plot_sitemap_dim.py: dimensionality of the sites")
    header += sm.overlay_summary(rd.ov.profiles, rd.ov.lines, rd.ov.markers, rd.ov.texts)
    text = "\n".join(header) + "\n"
    if not rd.dim_sels:
        return files, text, []
    import dimens
    about = [f"dimensionality of the sites: {rd.dim_from}",
             f"WAL thresholds {cfg['DIM_THRESHOLD']:g} (I3-I7), {cfg['DIM_Q_THRESHOLD']:g} "
             f"(Q); phase tensor thresholds |beta| {cfg['DIM_PT_BETA_THRESHOLD']:g} deg, "
             f"ellipticity {cfg['DIM_PT_ELLIPTICITY_THRESHOLD']:g}",
             f"errors: {cfg['DIM_ERROR_PERCENT']:g} percent per element (rule of dimens)"
             if cfg["DIM_ERROR_PERCENT"] is not None else "errors: those of the data",
             "angles in the .csv and .npz files refer to the x axis of the data"]
    if cfg["DIM_OPTIONS"]:
        about.append(f"DIM_OPTIONS: {cfg['DIM_OPTIONS']}")
    files += [str(q) for q in dimens.write_summary(
        rd.dim_banded, cfg["OUTPUT_DIR"], name=f"{cfg['OUTPUT_BASENAME']}_dimensionality",
        header=about)]
    text += "\n" + sm.format_dimensionality(rd.dim_sels, rd.dim_banded, header=about)
    columns = [(f"{m} | {s['band']}", s["codes"].get(m, s["site_m"][m]))
               for m in sm.dim_names(rd.measures) for s in rd.dim_sels]
    return files, text, columns


def plot(rd, emit) -> None:
    """One figure per measure (DIM_PAGE "all") or per measure and band ("band")."""
    cfg, used = rd.cfg, rd.used
    if not rd.dim_sels:
        return
    for measure in rd.measures:
        if not any(np.isfinite(s["site_m"][measure][used]).any() for s in rd.dim_sels):
            sm._say(f"{sm.measure_label(measure)}: no value at a site, no map.")
            continue
        style = sm.dim_style(measure, rd.dim_sels, used, cfg)
        pcfg = dict(cfg, CMAP_NRMS=style["cmap"], NRMS_REFERENCE=style["reference"])
        label = sm.measure_label(measure)
        auto = (f"Site {label}, observed impedances"
                if cfg["DIM_SOURCE"] == "results" else f"Site {label}")
        title = sm.content_title(rd, label, auto)
        for tag, page in sm.build_pages(rd.dim_sels, cfg["DIM_PAGE"]):
            page_sels = [dict(s, site_m={q: v[used] for q, v in s["site_m"].items()})
                         for s in page]
            fig = sm.plot_page(page_sels, norm=style["norm"], extend=style["extend"], cfg=pcfg,
                               title=title, cbar_label=label, measure=measure,
                               cbar_ticks=style["ticks"], **sm.page_kwargs(rd))
            emit(fig, f"{measure}_{tag.rstrip('_')}")


def run(cfg: Dict[str, Any]) -> int:
    """The dimensionality maps with the settings `cfg` (see settings()); return code 0, 1 or 2."""
    return sm.run_maps(cfg, kind="dim", compute=compute, tables=tables, plot=plot)


def main(argv: Sequence[str]) -> int:
    """Command line: the common options (sitemap.arg_parser), --measures and --dim-source."""
    ap = sm.arg_parser("femtic_plot_sitemap_dim.py", "Site maps of the dimensionality.")
    ap.add_argument("--measures", nargs="+", default=None, metavar="NAME",
                    help="dim, ptdim, ptskew, ellipt, swift, bahr (replaces SITE_MEASURES)")
    ap.add_argument("--dim-source", nargs="+", default=None, metavar="PATH",
                    help="\"results\", EDI directories or files, .npz collections "
                         "(replaces DIM_SOURCE)")
    args = ap.parse_args(list(argv))
    over = sm.overrides_from_args(ap, args, _config())
    if args.measures is not None:
        over["SITE_MEASURES"] = sm.measures_from_args(ap, args.measures)
    if args.dim_source is not None:
        src = args.dim_source
        over["DIM_SOURCE"] = src[0] if len(src) == 1 else src
    return run(settings(args.work_dir, **over))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
