#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_plot_sitemap_strike.py
=============================

Geoelectric strike: site maps and rose diagrams, without mtpy. Counterpart of
mt_plot_strikes.py in the family of the femtic_plot_sitemap_*.py scripts.

Methods (STRIKE_METHODS)
------------------------
"pt"        phase tensor azimuth alpha - beta (Caldwell et al., 2004), module dimens
"invariant" WAL rotational invariant strike (module dimens), only where defined
"tipper"    normal to the real induction vector (data type VTF, or "T" of the EDIs)

Impedance strikes are ambiguous by 90 deg: maps show crosses, rose diagrams both
directions. The tipper has no such ambiguity (bars). The mean of a site and band
is the circular mean; R (0..1) measures how well the values agree.

Output (in OUTPUT_DIR)
----------------------
<base>_strike_map_<method>   one panel per period band ("all bands" first)
<base>_strike_rose_all       rose diagrams of all sites, methods x bands
<base>_strike_sites.pdf      one page per site: roses and strike against period
<base>_strike_sites.csv, <base>_strike_summary.txt, profile tables

Data: DIM_SOURCE "results" (observed data of the results file) or EDI / .npz.
Settings: the CONFIG block below. Functions: modules/sitemap.py, modules/dimens.py.

Usage
-----
    python femtic_plot_sitemap_strike.py
    python femtic_plot_sitemap_strike.py -i last

Provenance: AI-generated code. Author: Claude (Anthropic), 2026-12-25. Review
before production use.

Changelog
---------
2026-12-31  Claude Sonnet 5.6 (Anthropic): SITE_LABEL_TYPE and OWNER_ELEMENT
            added (label sites with the FEMTIC site id).
2026-12-25  Claude Sonnet 5.6 (Anthropic): created.

@author: vrath
@project: py4mt
@created: 2026-12-25
@modified: 2026-12-31
"""
from __future__ import annotations

import csv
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
BAND_PER_DECADE: int = 1              # for "decades"
BAND_MIN_N: int = 20                  # bands with fewer data rows are dropped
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

# --- strike data ---
# "results" (default) = observed impedances (MT) and tipper (VTF) of the results file, the
# first used member of an ensemble; else EDI file(s) / directory or a .npz collection,
# station names matched to those of site.dat. Use the original data for perturbed (RTO) runs.
DIM_SOURCE: Union[str, Sequence[str]] = "results"
# DIM_SOURCE = "/media/vrath/LargeBack/Ensembles/annecy2026/edi_files/"
DIM_MISSING_ERROR_PERCENT: Optional[float] = 5.0   # DIM_SOURCE files without errors; None = stop

# --- strike ---
STRIKE_METHODS: Sequence[str] = ["pt", "invariant", "tipper"]
                                      # "pt": phase tensor azimuth alpha - beta; "invariant": WAL
                                      # strike (module dimens, only where its class defines one);
                                      # "tipper": normal to the real induction vector
STRIKE_ALL_BAND: bool = True          # an extra panel / column with all periods
STRIKE_MIN_ELLIPTICITY: float = 0.1   # "pt": smaller ellipticity (1-D, no strike) is left out; 0 = keep all
STRIKE_MAX_BETA: Optional[float] = None   # "pt": [deg] larger |beta| (3-D) is left out; None = keep all
STRIKE_MIN_TIPPER: float = 0.1        # "tipper": shorter real induction vectors are left out
STRIKE_ROTATE_DEG: float = 0.0        # [deg] the x axis of the data lies this far clockwise from north
STRIKE_MIN_N: int = 2                 # a site and band needs this many values for a bar on the map
STRIKE_SIZE_KM: Optional[float] = None    # [km] longest bar; None = 0.8 x median nearest-site distance
STRIKE_LENGTH_BY_R: bool = True       # bar length = STRIKE_SIZE_KM x R (R = 1: all values agree)
STRIKE_LW: float = 1.6                # [pt]
STRIKE_COLORS: Dict[str, str] = {"pt": "tab:red", "invariant": "tab:blue", "tipper": "black"}
STRIKE_ROSE_BIN: float = 10.0         # [deg] width of a rose sector (a divisor of 90)
STRIKE_ROSE_EQUAL_AREA: bool = True   # radius = sqrt(count), so that area shows the count
STRIKE_SITE_PLOTS: bool = True        # <base>_strike_sites.pdf: one page per site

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
SITE_SIZE: float = 6.0                # [pt^2] small: the strike bars are the content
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
    dict(text="Montagne d'Age", at=(6.04, 45.92), coords="lonlat", rotation=70, fontsize=6,
          fontstyle="italic", color="navy"),
    dict(text="Montagne de Mandallaz", at=(6.073, 45.97), coords="lonlat", rotation=50, fontsize=6,
          fontstyle="italic", color="navy"),
    dict(text="Vuache fault", at=(6.085, 45.925), coords="lonlat", rotation=-42, fontsize=6,
      fontstyle="italic", color="navy"),
]
TEXT_FONTSIZE: float = 9.0            # [pt]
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
OUTPUT_DIR: str = "sitemap_geol"           # relative to WORK_DIR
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
_OWN = tuple(k for k in _SETTING_NAMES if k.startswith("STRIKE_"))
_LABELS = {"pt": "phase tensor strike", "invariant": "invariant (WAL) strike",
           "tipper": "tipper strike"}


def _config() -> Dict[str, Any]:
    """The settings of the CONFIG block that sitemap.py knows."""
    return {k: globals()[k] for k in _SETTING_NAMES if k not in _OWN}


def _period(method: str) -> float:
    """Ambiguity of a method [deg]: 90 for impedance strikes, 180 with the tipper."""
    return 180.0 if method == "tipper" else 90.0


def settings(work_dir: Optional[str] = None, **overrides: Any) -> Dict[str, Any]:
    """The settings of this script as a dict, with `overrides` (see sitemap.settings)."""
    own = {k: globals()[k] for k in _OWN}
    own.update({k: overrides.pop(k) for k in list(overrides) if k in _OWN})
    cfg = sm.settings(_config(), work_dir,
                      **{"WORKFLOW": ["waldim"], "SITE_MEASURES": "ptdim", **overrides})
    bad = [m for m in own["STRIKE_METHODS"] if m not in _LABELS]
    if bad or not own["STRIKE_METHODS"]:
        raise ValueError(f"STRIKE_METHODS: give one or more of {list(_LABELS)}, got {bad}")
    n = 90.0 / own["STRIKE_ROSE_BIN"]
    if abs(n - round(n)) > 1e-9:
        raise ValueError("STRIKE_ROSE_BIN must divide 90")
    cfg.update(own)
    return cfg


# ---------------------------------------------------------------------------
# Data: strike per site and frequency
# ---------------------------------------------------------------------------
def tipper_strike(t: np.ndarray, rot: Any, min_length: float) -> np.ndarray:
    """
    Strike [deg, 0..180) from tipper rows t (n, 2) = (Tx, Ty): the normal of the real
    induction vector (independent of the arrow convention); NaN where it is shorter
    than `min_length`. `rot` = rotation angle(s) of the data [deg].
    """
    re_ = np.real(np.asarray(t, complex).reshape(-1, 2))
    out = np.mod(np.degrees(np.arctan2(re_[:, 1], re_[:, 0])) + 90.0 + rot, 180.0)
    length = np.hypot(re_[:, 0], re_[:, 1])
    out[~(np.isfinite(length) & (length > 0.0) & (length >= min_length))] = np.nan
    return out


def _tipper_from_results(rd) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """{site index: (freq, T (n, 2))} of the VTF rows of the first used member."""
    cfg, ref = rd.cfg, rd.kept[0]
    res = sm.fm.resolve_run(ref["path"], iteration=cfg["ITERATION"], pattern=cfg["ITER_PATTERN"])
    ds = sm.fm.build_dataset([res["data"]])
    with sm._print_once(rd.seen):
        ids = sm.assign_sites(ds, rd.sites, match=cfg["SITE_MATCH"],
                              tol=1000.0 * cfg["SITE_MATCH_TOL"],
                              offset=cfg["SITE_ID_OFFSET"])[1]["id_to_site"]
    dtype = np.asarray(ds["datatype_name"])
    comp = np.asarray(ds["component_name"])
    value = np.asarray(ds["obs_re"], float) + 1j * np.asarray(ds["obs_im"], float)
    found: Dict[int, Dict[float, list]] = {}
    for i in np.flatnonzero(dtype == "VTF"):
        j = ids.get(int(ds["site_id"][i]))
        name = str(comp[i])
        if j is None or name not in ("Tzx", "Tzy"):
            continue
        pair = found.setdefault(j, {}).setdefault(float(ds["freq"][i]), [np.nan, np.nan])
        pair[name == "Tzy"] = value[i]
    return {j: (np.array(list(d)), np.array(list(d.values()), complex))
            for j, d in found.items()}


def _tipper_from_files(rd) -> Dict[int, Tuple[np.ndarray, np.ndarray, Any]]:
    """{site index: (freq, T (n, 2), rot)} of the EDI / .npz files of DIM_SOURCE."""
    src = rd.cfg["DIM_SOURCE"]
    paths: List[str] = []
    for p in ([src] if isinstance(src, (str, os.PathLike)) else src):
        p = os.fspath(p)
        paths += (sorted(os.path.join(p, f) for f in os.listdir(p)
                         if f.lower().endswith(".edi")) if os.path.isdir(p) else [p])
    by_name = {str(s["name"]).strip().casefold(): j for j, s in enumerate(rd.sites)}
    out: Dict[int, Tuple[np.ndarray, np.ndarray, Any]] = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        if p.lower().endswith(".npz"):
            with np.load(p, allow_pickle=True) as z:      # trusted files only
                recs = (list(z["records"].tolist()) if "records" in z.files
                        else [{k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}])
        else:
            import data_proc
            recs = [data_proc.load_edi(p, drop_invalid_periods=False)]
        for r in recs:
            name = stem if p.lower().endswith(".edi") else str(r.get("station", stem))
            j = by_name.get(name.strip().casefold())
            if j is None or r.get("T") is None:
                continue
            rot = r.get("rot")
            rot = 0.0 if rot is None else np.nan_to_num(np.asarray(rot, float))
            out[j] = (np.asarray(r["freq"], float),
                      np.asarray(r["T"], complex).reshape(-1, 2), rot)
    return out


def strike_values(rd, found: Dict[int, dict]) -> Dict[str, Dict[int, tuple]]:
    """{method: {site index: (freq, strike [deg, 0..period))}}, finite values only."""
    cfg = rd.cfg
    used = set(int(j) for j in rd.used)
    turn = float(cfg["STRIKE_ROTATE_DEG"])
    out: Dict[str, Dict[int, tuple]] = {m: {} for m in cfg["STRIKE_METHODS"]}

    def add(method: str, j: int, freq: np.ndarray, angle: np.ndarray) -> None:
        ok = np.isfinite(angle) & np.isfinite(freq) & (freq > 0.0)
        if j in used and ok.any():
            out[method][j] = (freq[ok], np.mod(angle[ok] + turn, _period(method)))

    for j, r in found.items():
        freq = np.asarray(r["freq"], float)
        if "pt" in out:
            angle = np.array(r["pt_azimuth_deg"], float)
            angle[~(np.asarray(r["pt_ellipticity"], float)
                    >= cfg["STRIKE_MIN_ELLIPTICITY"])] = np.nan
            if cfg["STRIKE_MAX_BETA"] is not None:
                angle[~(np.abs(np.asarray(r["pt_beta_deg"], float))
                        <= cfg["STRIKE_MAX_BETA"])] = np.nan
            add("pt", j, freq, angle)
        if "invariant" in out:
            add("invariant", j, freq, np.array(r["strike_deg"], float))
    if "tipper" in out:
        if cfg["DIM_SOURCE"] == "results":
            tips = {j: (f, t, 0.0) for j, (f, t) in _tipper_from_results(rd).items()}
        else:
            tips = _tipper_from_files(rd)
        for j, (f, t, rot) in tips.items():
            add("tipper", j, f, tipper_strike(t, rot, cfg["STRIKE_MIN_TIPPER"]))
    return out


def mean_direction(angle: np.ndarray, period: float) -> Tuple[float, float]:
    """(circular mean [deg, 0..period), resultant length R in 0..1); NaN, 0 without data."""
    if not len(angle):
        return float("nan"), 0.0
    z = np.mean(np.exp(2j * np.pi * np.asarray(angle, float) / period))
    mean = float(np.mod(np.angle(z) * period / (2.0 * np.pi), period))
    return mean, float(abs(z))


def band_statistics(values: Dict[str, Dict[int, tuple]], n_sites: int,
                    cfg: Dict[str, Any]) -> Tuple[List[str], Dict[str, list]]:
    """
    (band labels, {method: per band a dict(angles {site: array}, pooled, mean, R, n
    (arrays per site index))}). The bands are those of BANDS over the frequencies of
    all methods; "all" comes first with STRIKE_ALL_BAND.
    """
    every = [f for per in values.values() for f, _ in per.values()]
    if not every:
        return [], {}
    freq = np.concatenate(every)
    bands = sm.band_selections(np.repeat(freq, 4), cfg["BANDS"], axis=cfg["BAND_AXIS"],
                               per_decade=cfg["BAND_PER_DECADE"], min_n=cfg["BAND_MIN_N"])
    bands = [(label, mask[::4]) for label, mask in bands if not label.startswith("all") and mask[::4].any()]
    if cfg["STRIKE_ALL_BAND"] or not bands:
        bands.insert(0, ("all bands", np.ones(freq.size, bool)))
    stats: Dict[str, list] = {m: [] for m in values}
    for _, mask in bands:
        keep = np.unique(freq[mask])
        for m, per in values.items():
            angles = {j: a[np.isin(f, keep)] for j, (f, a) in per.items()}
            mean = np.full(n_sites, np.nan)
            res, num = np.zeros(n_sites), np.zeros(n_sites, int)
            for j, a in angles.items():
                num[j] = a.size
                mean[j], res[j] = mean_direction(a, _period(m))
            pooled = np.concatenate([np.zeros(0)] + list(angles.values()))
            stats[m].append(dict(angles=angles, pooled=pooled, mean=mean, R=res, n=num))
    return [label for label, _ in bands], stats


def compute(rd) -> Optional[int]:
    """Strike values and band statistics (rd.strike, rd.bands, rd.values)."""
    cfg = rd.cfg
    data = None
    if cfg["DIM_SOURCE"] == "results":
        ref = rd.kept[0]
        data = ref.get("z", {})
        rd.strike_from = "observed data of " + (f"member {ref['name']}" if rd.ens
                                                else ref["res"]["path"])
        if any(not sm.same_impedances(data, m.get("z", {})) for m in rd.kept[1:]):
            sm._say(f"WARNING: strike: the observed impedances differ between the members "
                    f"(perturbed data?); those of {ref['name']} are used. DIM_SOURCE can "
                    "name the original data.")
    else:
        src = cfg["DIM_SOURCE"]
        rd.strike_from = "data of " + ", ".join(
            map(str, [src] if isinstance(src, (str, os.PathLike)) else src))
    try:
        found, notes = sm.classify_sites(cfg, rd.sites, data)
        for msg in notes:
            sm._say(msg)
        rd.values = strike_values(rd, found)
        rd.bands, rd.strike = band_statistics(rd.values, len(rd.sites), cfg)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"{sm._TAG} strike: {exc}", file=sys.stderr)
        return 1
    if not rd.bands:
        print(f"{sm._TAG} strike: no value at any site.", file=sys.stderr)
        return 1
    for m, per in rd.values.items():
        sm._say(f"{_LABELS[m]}: {sum(a.size for _, a in per.values())} values at "
                f"{len(per)} sites, {rd.strike_from}.")
    return None


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _direction_text(mean: float, method: str) -> str:
    if not np.isfinite(mean):
        return "-"
    return f"{mean:.0f}" if method == "tipper" else f"{mean:.0f}/{mean + 90.0:.0f}"


def tables(rd, stem: str) -> Tuple[List[str], str, list]:
    """Table per site, band and method; summary text; columns of the profile tables."""
    path = f"{stem}_strike_sites.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "lat", "lon", "method", "band", "n", "mean_deg", "R"])
        for m, per_band in rd.strike.items():
            for label, s in zip(rd.bands, per_band):
                for j in rd.used:
                    row = rd.site_rows[j]
                    mean = f"{s['mean'][j]:.1f}" if s["n"][j] else ""
                    w.writerow([row["name"], f"{row['lat']:.6f}", f"{row['lon']:.6f}", m, label,
                                s["n"][j], mean, f"{s['R'][j]:.3f}" if s["n"][j] else ""])
    lines = sm.run_header(rd, "femtic_plot_sitemap_strike.py: geoelectric strike")
    lines += sm.overlay_summary(rd.ov.profiles, rd.ov.lines, rd.ov.markers, rd.ov.texts)
    lines += [f"source: {rd.strike_from}",
              "angles [deg] clockwise from north; impedance strikes have a 90 deg ambiguity",
              "all sites pooled (mean direction, R, n):"]
    columns = []
    for m, per_band in rd.strike.items():
        lines.append(f"  {_LABELS[m]}")
        for label, s in zip(rd.bands, per_band):
            mean, res = mean_direction(s["pooled"], _period(m))
            lines.append(f"    {label:<24s} {_direction_text(mean, m):>8s}   R = {res:.2f}"
                         f"   n = {s['pooled'].size}")
            columns.append((f"strike {m} | {label}", s["mean"]))
    return [path], "\n".join(lines) + "\n", columns


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def draw_rose(ax, angle: np.ndarray, method: str, cfg: Dict[str, Any], title: str = "") -> None:
    """Rose diagram on a polar axis, north up, clockwise; all ambiguous directions."""
    width, period = float(cfg["STRIKE_ROSE_BIN"]), _period(method)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    nbin = int(round(360.0 / width))
    folded = np.concatenate([np.mod(angle + k * period, 360.0)
                             for k in range(int(360 / period))])
    index = np.floor(np.mod(folded + 0.5 * width, 360.0) / width).astype(int) % nbin
    count = np.bincount(index, minlength=nbin).astype(float)
    radius = np.sqrt(count) if cfg["STRIKE_ROSE_EQUAL_AREA"] else count
    ax.bar(np.radians(width * np.arange(nbin)), radius, width=np.radians(width),
           color=cfg["STRIKE_COLORS"][method], edgecolor="black", linewidth=0.4)
    ax.set_yticklabels([])
    ax.set_xticks(np.radians(np.arange(0, 360, 45)))
    ax.tick_params(labelsize=6, pad=-2)
    mean, res = mean_direction(angle, period)
    text = (f"{_direction_text(mean, method)} deg, R = {res:.2f}, n = {angle.size}"
            if angle.size else "no data")
    ax.set_title(f"{title}\n{text}" if title else text, fontsize=7)


def rose_figure(rows: Sequence[Tuple[str, Sequence[np.ndarray]]], bands: Sequence[str],
                cfg: Dict[str, Any], title: str, series: Optional[dict] = None):
    """Grid of rose diagrams (methods x bands); `series` {method: (freq, angle)} below."""
    import matplotlib.pyplot as plt
    nr, nc = len(rows), len(bands)
    extra = 1 if series else 0
    fig = plt.figure(figsize=(max(2.3 * nc, 7.0), 2.5 * nr + 2.6 * extra + 0.5),
                     constrained_layout=True)
    grid = fig.add_gridspec(nr + extra, nc)
    for i, (method, per_band) in enumerate(rows):
        for k, (label, angle) in enumerate(zip(bands, per_band)):
            ax = fig.add_subplot(grid[i, k], projection="polar")
            draw_rose(ax, angle, method, cfg, label if i == 0 else "")
            if k == 0:
                ax.set_ylabel(_LABELS[method], fontsize=8, labelpad=18)
    if series:
        ax = fig.add_subplot(grid[nr, :])
        for method, (freq, angle) in series.items():
            for k in range(int(180 / _period(method))):
                ax.semilogx(1.0 / freq, angle + k * _period(method), ls="",
                            marker={"pt": "o", "invariant": "x", "tipper": "s"}[method],
                            ms={"pt": 6.0, "invariant": 4.0, "tipper": 3.5}[method],
                            mfc="none" if method == "pt" else cfg["STRIKE_COLORS"][method],
                            color=cfg["STRIKE_COLORS"][method],
                            label=_LABELS[method] if k == 0 else None)
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 45))
        ax.set_xlabel("Period [s]", fontsize=8)
        ax.set_ylabel("Strike [deg]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        if series:
            ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    return fig


def map_figure(rd, method: str, size_km: float):
    """One map per band: at every site a bar (tipper) or cross along the mean strike."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    cfg, used = rd.cfg, rd.used
    n = len(rd.bands)
    nr, nc = sm.panel_grid(n, int(cfg["PANEL_COLS"]), bool(cfg["PANEL_COLS_ADAPT"]))
    pw, ph = (float(v) / 2.54 for v in cfg["PANEL_SIZE"])
    fig, axs = plt.subplots(nr, nc, figsize=(pw * nc, ph * nr + 0.5), squeeze=False,
                            constrained_layout=True)
    arms = [0.0] if method == "tipper" else [0.0, 90.0]
    for k, (label, s) in enumerate(zip(rd.bands, rd.strike[method])):
        ax = axs[k // nc][k % nc]
        ok = s["n"][used] >= int(cfg["STRIKE_MIN_N"])
        sm.draw_panel(ax, frame=rd.map.frame, bbox=rd.map.bbox, relief=rd.map.relief,
                      relief_extent=rd.map.relief_extent, lon=rd.lon_s, lat=rd.lat_s,
                      values=np.where(ok, 1.0, np.nan), names=rd.site_names, cmap=None,
                      norm=None, cfg=cfg, credit=rd.map.credit, overlays=rd.ov.overlays,
                      fixed_color="black", panel=k, n_panels=n)
        segments = []
        for i in np.flatnonzero(ok):
            j = used[i]
            half = 0.5 * size_km * (s["R"][j] if cfg["STRIKE_LENGTH_BY_R"] else 1.0)
            for arm in arms:
                a = np.radians(s["mean"][j] + arm)
                lon, lat = sm.local_lonlat(half * np.sin(a) * np.array([-1.0, 1.0]),
                                           half * np.cos(a) * np.array([-1.0, 1.0]),
                                           rd.lon_s[i], rd.lat_s[i])
                segments.append(np.column_stack(sm.to_frame(rd.map.frame, lon, lat)))
        ax.add_collection(LineCollection(segments, colors=cfg["STRIKE_COLORS"][method],
                                         linewidths=float(cfg["STRIKE_LW"]), zorder=5.2),
                          autolim=False)
        mean, res = mean_direction(s["pooled"], _period(method))
        ax.set_title(f"{label}\nall sites {_direction_text(mean, method)} deg, R = {res:.2f}",
                     fontsize=sm.font_size(cfg, "PANEL_TITLE_FONTSIZE", 1.0))
        handles = sm.overlay_handles(rd.ov.overlays, cfg, panel=0, n_panels=n)
        if k == 0 and handles and cfg["LEGEND_LOC"]:
            ax.legend(handles=handles, loc=cfg["LEGEND_LOC"],
                      fontsize=sm.font_size(cfg, "LEGEND_FONTSIZE", -1.0), framealpha=0.8)
    for k in range(n, nr * nc):
        axs[k // nc][k % nc].set_visible(False)
    title = sm.content_title(rd, _LABELS[method], f"Geoelectric strike: {_LABELS[method]}")
    if title:
        sm.fit_title(fig.suptitle(title, fontsize=sm.font_size(cfg, "TITLE_FONTSIZE", 3.0)))
    if cfg["PANEL_FIT"]:                        # cut the figure to the maps
        sm.fit_to_maps(fig, [axs[k // nc][k % nc] for k in range(n)], nr, nc)
    return fig


def plot(rd, emit) -> None:
    """Strike maps, the pooled rose diagrams and the catalogue of the sites."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    cfg = rd.cfg
    methods = [m for m in rd.strike if rd.values[m]]
    for m in rd.strike:
        if m not in methods:
            sm._say(f"{_LABELS[m]}: no value at a site, no plot.")
    if not methods:
        return
    if cfg["STRIKE_SIZE_KM"] is not None:
        size = float(cfg["STRIKE_SIZE_KM"])
    else:
        width_km = abs(rd.map.bbox[1] - rd.map.bbox[0]) * 111.2 * np.cos(np.radians(rd.lat_s.mean()))
        size = sm.auto_pt_size_km(rd.lon_s, rd.lat_s, 0.05 * width_km)
    sm._say(f"strike bars: longest {size:.3g} km.")
    for m in methods:
        emit(map_figure(rd, m, size), f"strike_map_{m}")
    rows = [(m, [s["pooled"] for s in rd.strike[m]]) for m in methods]
    emit(rose_figure(rows, rd.bands, cfg, "Strike, all sites"), "strike_rose_all")
    if not cfg["STRIKE_SITE_PLOTS"]:
        return
    path = os.path.join(cfg["OUTPUT_DIR"], cfg["OUTPUT_BASENAME"] + "_strike_sites.pdf")
    pages = 0
    with PdfPages(path) as pdf:
        for j in rd.used:
            series = {m: rd.values[m][j] for m in methods if j in rd.values[m]}
            if not series:
                continue
            rows = [(m, [s["angles"].get(j, np.zeros(0)) for s in rd.strike[m]]) for m in methods]
            fig = rose_figure(rows, rd.bands, cfg, f"Strike, site {rd.site_rows[j]['name']}",
                              series)
            pdf.savefig(fig)
            plt.close(fig)
            pages += 1
    sm._say(f"site catalogue: {pages} pages in {path}.")


def run(cfg: Dict[str, Any]) -> int:
    """The strike maps and rose diagrams with the settings `cfg` (see settings())."""
    return sm.run_maps(cfg, kind="strike", compute=compute, tables=tables, plot=plot)


def main(argv: Sequence[str]) -> int:
    """Command line: the common options (sitemap.arg_parser)."""
    ap = sm.arg_parser("femtic_plot_sitemap_strike.py", "Site maps and rose diagrams of strike.")
    args = ap.parse_args(list(argv))
    return run(settings(args.work_dir, **sm.overrides_from_args(ap, args, _config())))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
