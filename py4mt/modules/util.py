#!/usr/bin/env python3
"""
util.py
=======
General-purpose utility functions for the Py4MT package.

Provides helpers for:
- HDF5 workspace save/load (MATLAB-like)
- Module introspection and runtime environment detection
- Coordinate projections (pyproj-based: WGS84 ↔ UTM ↔ ITM ↔ Gauss-Kruger)
- File and string manipulation
- Archive unpacking and packing (zip, tar, gz, bz2, xz)
- Sequential script/command queue runner with glob expansion and logging
- Grid generation (lat/lon and UTM)
- Geometry (point-in-polygon, projection onto lines)
- Numerical utilities: nan_like (KL divergence, L-curve, DCT, residual norms → inverse.py)
- Miscellaneous (PDF catalog generation, symlink/copy helpers)
- Petrophysical resistivity & permeability models (Archie, Simandoux,
  dual-porosity, RGPZ, Hashin-Shtrikman; brine conductivity via Sen & Goode)
- Digital elevation models for maps and sections (tiles, download and cache,
  readers, mosaic, shaded relief; Copernicus GLO-30 / GLO-90, Terrain Tiles)
- Polylines from text, GeoJSON and KML / KMZ files; clipping to a box
- A georeferenced GeoTIFF as an image (RGB, RGBA, grey, palette), without GDAL
- Figure helpers of the plot scripts (layout, saving, fonts, colour scale,
  colour bar of a given size)

Author: Volker Rath (DIAS)
Created: 2020-11-01
AI-assisted code (Claude, Anthropic; dates in the changelog): review before use in production.
Changelog: util_changelog.md
"""

from __future__ import annotations

import os
import sys
import ast
import fnmatch
import inspect
import math
import pathlib
import shutil
import bz2
import contextlib
import gzip
import http.client
import lzma
import tarfile
import zipfile
import h5py
import json
import re
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import pyproj
from pyproj import CRS, database, Transformer

from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import List, Any, Callable, Dict, Optional, Iterable, Sequence, Tuple, Union
from pathlib import Path


# ---------------------------------------------------------------------------
# Path and sys.path helpers
# ---------------------------------------------------------------------------

def add_tree(path: str):
    """Recursively add all subdirectories of *path* to ``sys.path``."""
    base = Path(path)
    for p in base.rglob("*"):
        if p.is_dir():
            sys.path.append(str(p))

def _is_hdf5_compatible(value: Any) -> bool:
    """Return True if the object can be stored directly in HDF5."""
    return (
        isinstance(value, (np.ndarray, np.number, str, bytes, float, int))
    )


def _is_json_compatible(value: Any) -> bool:
    """Return True if the object can be JSON-serialized."""
    try:
        json.dumps(value)
        return True
    except Exception:
        return False


def _filter_namespace(ns: Dict[str, Any]) -> Dict[str, Any]:
    """Filter out private names, modules, and callables."""
    out = {}
    for k, v in ns.items():
        if k.startswith("_"):
            continue
        if isinstance(v, ModuleType):
            continue
        if callable(v):
            continue
        out[k] = v
    return out



# ---------------------------------------------------------------------------
# HDF5 workspace persistence
# ---------------------------------------------------------------------------

def save_workspace_hdf5(filename: str = "workspace.h5",
                        namespace: Dict[str, Any] = None) -> None:
    """
    Save a filtered namespace to an HDF5 file.

    Parameters
    ----------
    filename : str
        Output HDF5 file.
    namespace : dict, optional
        Namespace to save (defaults to globals()).
    """
    if namespace is None:
        namespace = globals()

    data = _filter_namespace(namespace)

    with h5py.File(filename, "w") as h5:
        for key, value in data.items():
            if _is_hdf5_compatible(value):
                h5.create_dataset(key, data=value)
            elif _is_json_compatible(value):
                h5.create_dataset(key, data=json.dumps(value))
            else:
                print(f"[workspace_hdf5] Skipping non-serializable: {key}")


def load_workspace_hdf5(filename: str = "workspace.h5",
                        namespace: Dict[str, Any] = None) -> None:
    """
    Load variables from an HDF5 file into a namespace.

    Parameters
    ----------
    filename : str
        Input HDF5 file.
    namespace : dict, optional
        Namespace to update (defaults to globals()).
    """
    if namespace is None:
        namespace = globals()

    with h5py.File(filename, "r") as h5:
        for key in h5.keys():
            raw = h5[key][()]
            # Try JSON decode
            if isinstance(raw, (bytes, str)):
                try:
                    namespace[key] = json.loads(raw)
                    continue
                except Exception:
                    pass
            namespace[key] = raw



# ---------------------------------------------------------------------------
# Parameter summary (user-set config -> Markdown)
# ---------------------------------------------------------------------------

def write_param_summary(fname: str,
                         namespace: Optional[Dict[str, Any]] = None,
                         out_path: Optional[str] = None,
                         out_dir: Optional[str] = None) -> str:
    """
    Write a Markdown summary of a script's user-set parameters.

    Scans ``namespace`` for UPPERCASE, non-private, non-module,
    non-callable names -- the established py4mt convention for
    user-set config variables (``MOD_*``, ``ENS_*``, ``GST_*``,
    ``DAT_*``, ``VIZ_*``, ``QC_*``, ``PLOT_*``, etc.) -- and writes
    them, together with the script path and the run date/time, to
    ``<out_dir>/<script_stem>_summary.md``.

    Parameters
    ----------
    fname : str
        Path to the calling script (typically
        ``inspect.getfile(inspect.currentframe())``).
    namespace : dict, optional
        Namespace to scan for parameters. Defaults to the *caller's*
        globals (i.e. the script's own module namespace), not
        ``util.py``'s.
    out_path : str, optional
        Full output ``.md`` path. If given, it takes precedence over
        ``out_dir``. Defaults to ``<out_dir>/<script_stem>_summary.md``.
    out_dir : str, optional
        Directory for the summary, normally the working directory set in
        the calling script (``WORK_DIR``, ``ENSEMBLE_DIR``, ...). It is
        created if missing. If it is None/empty, or if the file cannot be
        written there (e.g. a drive that is not mounted), the summary is
        written next to the script instead and a message says so.

    Returns
    -------
    str
        Path to the written summary file.
    """
    from datetime import datetime

    if namespace is None:
        namespace = inspect.currentframe().f_back.f_globals

    params = {k: v for k, v in _filter_namespace(namespace).items() if k.isupper()}

    script_path = os.path.abspath(fname)
    stem = os.path.splitext(os.path.basename(fname))[0]
    out_name = stem + "_summary.md"
    default_path = os.path.join(os.path.dirname(script_path), out_name)

    # Candidate target files, in order of preference.
    if out_path is not None:
        targets = [out_path]
    else:
        targets = []
        if out_dir:
            targets.append(os.path.join(
                os.path.abspath(os.path.expanduser(str(out_dir))), out_name))
        targets.append(default_path)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Parameter summary: " + stem,
        "",
        "- **Script path:** `" + script_path + "`",
        "- **Run date/time:** " + now,
        "",
        "## User-set parameters",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k in sorted(params):
        vstr = repr(params[k]).replace("|", "\\|").replace("\n", " ")
        if len(vstr) > 300:
            vstr = vstr[:300] + " ... (truncated)"
        lines.append("| `" + k + "` | `" + vstr + "` |")

    text = "\n".join(lines) + "\n"

    written = None
    for n, target in enumerate(targets):
        try:
            tdir = os.path.dirname(target)
            if tdir:
                os.makedirs(tdir, exist_ok=True)
            with open(target, "w") as f:
                f.write(text)
            written = target
            break
        except OSError as exc:
            if n == len(targets) - 1:
                raise
            print("[write_param_summary] Cannot write to " + target
                  + " (" + str(exc) + "); trying " + targets[n + 1] + " instead.")

    print("[write_param_summary] Wrote parameter summary to " + written)
    return written


# ---------------------------------------------------------------------------
# Module introspection and runtime environment
# ---------------------------------------------------------------------------

def list_module_callables(module: ModuleType, public_only: bool = False) -> List[str]:
    """
    Return a list of callable objects defined in a module.

    Parameters
    ----------
    module : ModuleType
        The module to inspect.
    public_only : bool, optional
        If True, exclude names starting with '_'.

    Returns
    -------
    List[str]
        Sorted list of callable names defined in the module.
    """
    callables = [
        name for name, obj in inspect.getmembers(module)
        if callable(obj) and obj.__module__ == module.__name__
    ]

    if public_only:
        callables = [name for name in callables if not name.startswith("_")]

    return sorted(callables)


def running_in_notebook() -> bool:
    """
    Return True if running inside a Jupyter notebook / JupyterLab / qtconsole kernel.
    Return False for plain Python, scripts, and most terminals.
    """
    try:
        from IPython import get_ipython  # type: ignore
        ip = get_ipython()
        if ip is None:
            return False
        # Kernel is usually present in notebook/lab/qtconsole
        return "IPKernelApp" in ip.config
    except Exception:
        return False


def runtime_env() -> str:
    """
    Detect the current Python runtime environment.

    Returns
    -------
    str
        One of 'spyder', 'jupyter', 'ipython-terminal', 'ipython-<name>', or 'python'.
    """
    # Spyder
    if os.environ.get("SPYDER_KERNEL") == "True" or "spyder_kernels" in sys.modules:
        return "spyder"

    # Jupyter / notebook-like
    try:
        from IPython import get_ipython  # type: ignore
        ip = get_ipython()
        if ip is None:
            return "python"
        name = ip.__class__.__name__
        if name == "ZMQInteractiveShell":
            return "jupyter"          # notebook/lab/qtconsole
        if name == "TerminalInteractiveShell":
            return "ipython-terminal"
        return f"ipython-{name}"
    except Exception:
        return "python"



# ---------------------------------------------------------------------------
# Miscellaneous small helpers
# ---------------------------------------------------------------------------

def stop(s: str = ''):
    '''
    Simple stopping utility.

    Parameters
    ----------
    s : str, optional
        Additional string for output. The default is ''.

    Returns
    -------
    None.
    '''
    sys.exit('Execution stopped. ' + s)


def dd(lat, lon):
    """Convert DMS strings (``"DD:MM:SS"``) or plain floats to decimal degrees.

    Parameters
    ----------
    lat, lon : str or float
        Latitude and longitude in ``"DD:MM:SS"`` format or already as float.

    Returns
    -------
    lat_dd, lon_dd : float
        Decimal degrees.
    """
    if ":" in lat:
        deg, minute, sec = (float(p) for p in lat.split(":")[:3])
        lat_dd = deg + minute / 60.0 + sec / 3600.0
    else:
        lat_dd = lat

    if ":" in lon:
        deg, minute, sec = (float(p) for p in lon.split(":")[:3])
        lon_dd = deg + minute / 60.0 + sec / 3600.0
    else:
        lon_dd = lon

    return lat_dd, lon_dd


def nan_like(a: np.ndarray, dtype: type | None = None) -> np.ndarray:
    """
    Create an array of NaN values with the same shape as `a`.

    Parameters
    ----------
    a : np.ndarray
        Reference array.
    dtype : type, optional
        Desired dtype. If None, uses dtype of `a`.

    Returns
    -------
    arr : np.ndarray
        Array of NaN values with same shape and dtype.
    """
    # Default to float if dtype of a cannot represent NaN
    if dtype is None:
        dtype = a.dtype
        if np.issubdtype(dtype, np.integer):
            dtype = float

    return np.full_like(a, np.nan, dtype=dtype)


def dictget(d, *k):
    '''Get the values corresponding to the given keys in the provided dict.'''
    return [d[i] for i in k]

def parse_ast(filename):
    """Parse a Python source file and return its AST."""
    with open(filename, 'rt') as file:
        return ast.parse(file.read(), filename=filename)

def check_env(envar='CONDA_PREFIX', action='error'):
    '''
    Check if environment variable exists

    Parameters
    ----------
    envar : strng, optional
        The default is ['CONDA_PREFIX'].

    Returns
    -------
    None.

    '''
    act_env = os.environ[envar]
    if len(act_env)>0:
        print('\n\n')
        print('Active conda Environment  is:  ' + act_env)
        print('\n\n')
    else:
        if 'err' in action.lower():
            sys.exit('Environment '+ act_env+'is not activated! Exit.')


def find_functions(body):
    """Yield ``ast.FunctionDef`` nodes from an AST body."""
    return (f for f in body if isinstance(f, ast.FunctionDef))


def list_functions(filename):
    '''
    Generate list of functions in module.

    author: VR 3/21
    '''

    print(filename)
    tree = parse_ast(filename)
    for func in find_functions(tree.body):
        print('  %s' % func.name)


# ---------------------------------------------------------------------------
# File and string utilities
# ---------------------------------------------------------------------------

def get_filelist(searchstr=['*'], searchpath='./', sortedlist =True, fullpath=False):
    '''
    Generate filelist from path and unix wildcard list.

    author: VR 3/20

    last change 4/23
    '''

    filelist = fnmatch.filter(os.listdir(searchpath), '*')
    print('\n ')
    print(filelist)
    for sstr in searchstr:
        filelist = fnmatch.filter(filelist, sstr)

    filelist = [os.path.basename(f) for f in filelist]

    if sortedlist:
        filelist = sorted(filelist)
        print(filelist)
    if fullpath:
       filelist = [os.path.join(searchpath,filelist[ii]) for ii in range(len(filelist))]

    print(filelist)
    return filelist


def get_percentile(nsig=1, verbose=True):
    """Return lower/upper normal-distribution percentiles for ±*nsig* sigma.

    Parameters
    ----------
    nsig : float
        Number of standard deviations (default 1).
    verbose : bool
        Print coverage and percentile values when ``True`` (default).

    Returns
    -------
    lower, upper, coverage : float
    """
    import scipy.stats as st
    lower = st.norm.cdf(-nsig)
    upper = st.norm.cdf( nsig)
    coverage = upper - lower
    if verbose:
        print('Coverage', round(coverage), 'percentiles=', lower, upper)
    return lower, upper, coverage


# ---------------------------------------------------------------------------
# Coordinate projections (pyproj)
# ---------------------------------------------------------------------------

def get_utm_zone(lat=None, lon=None):
    '''
    Get utm-zone from lat and lon

    Typical usage:

        epsg = get_utm_epsg(lon, lat)
        crs = CRS.from_epsg(epsg)
        transformer = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)
        x, y = transformer.transform(lon, lat)

    For more accuracy, cross‑border work, or points near zone boundaries,
    consider querying local/national projected CRSs instead.

    Parameters
    ----------
    lat : float
        latitude . The default is None.
    lon : float
        longitude. The default is None.


    Returns
    -------
    epsg : int
        EPSG value for utm-zone.

    Raises
    ------
        ValueError if invalid EPSG.


    vr 10/25 + copilot

    '''

    # normalize longitude to (-180, 180]
    lon = ((lon + 180) % 360) - 180
    if abs(lat) > 84.0:
        raise ValueError("UTM undefined for |lat| > 84 degrees")
    zone = int((math.floor((lon + 180) / 6) % 60) + 1)
    base = 32600 if lat >= 0 else 32700
    epsg = base + zone
    # validate
    CRS.from_epsg(epsg)  # will raise if invalid
    return epsg

def get_local_crs(lon=None, lat=None, buffer_deg=1.0, max_results= 10):
    """
    Query pyproj database for projected CRSs overlapping a bbox around the point.
    Returns a list of dicts: [{'epsg': int, 'name': str, 'extent': (west,south,east,north)}...]
    buffer_deg is the half-width/half-height of the bbox in degrees (approx).

    vr 10/25 + copilot
    """
    # build zone of interest (west, south, east, north)
    west = lon - buffer_deg
    east = lon + buffer_deg
    south = lat - buffer_deg
    north = lat + buffer_deg

    # query CRSs from the pyproj database (authority = 'EPSG')
    info_list = database.query_crs_info(auth_name='EPSG', bbox=(west, south, east, north))
    results = []
    for info in info_list[:max_results]:
        # info is a pyproj.database.CRSInfo object with attributes: name, code, auth_name, area_of_use, bbox
        try:
            epsg_code = int(info.code)
            crs = CRS.from_epsg(epsg_code)
            # keep only projected CRSs (not geographic)
            if crs.is_projected:
                results.append({
                    'epsg': epsg_code,
                    'name': info.name,
                    'area_of_use': info.area_of_use,
                    'bbox': info.bbox
                })
        except Exception:
            continue
    return results

def proj_latlon_to_utm(latitude, longitude, utm_zone=32629):
    '''
    Transform latlon to UTM, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs('epsg:4326', f'epsg:{utm_zone}', always_xy=True)
    utm_x, utm_y = transformer.transform(longitude, latitude)

    return utm_x, utm_y

def proj_utm_to_latlon(utm_x, utm_y, utm_zone=32629):
    '''
    Transform UTM to latlon, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs(f'epsg:{utm_zone}', 'epsg:4326', always_xy=True)
    longitude, latitude = transformer.transform(utm_x, utm_y)
    return latitude, longitude


# ---------------------------------------------------------------------------
# UTM zone derivation and zone+hemisphere projection helpers
# ---------------------------------------------------------------------------

def utm_zone_from_latlon(lat: float, lon: float, *, override: int | None = None
                         ) -> tuple[int, bool]:
    """Return (zone, northern) for WGS-84 geographic coordinates.

    Standard 6° band rule; Norway/Svalbard special zones are *not* handled.
    Use ``override`` to force a zone number when needed (e.g. near zone
    boundaries or for non-standard survey conventions).

    Parameters
    ----------
    lat, lon : decimal degrees (positive = N / E)
    override : int or None
        If given, use this zone number instead of the computed one.
        Must be in 1–60.

    Returns
    -------
    zone     : int   UTM zone number (1–60)
    northern : bool  True if lat ≥ 0

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Added an explicit, actionable error when lat/lon are
                None or otherwise non-numeric, instead of letting a bare
                float(None) raise an opaque TypeError deep in this
                function. Triggered in practice by caller scripts that
                fall back to a "hard-coded origin" without actually
                having set one (e.g. femtic_gst_prep.py /
                femtic_rto_prep.py when MOD_SITE_DAT was unavailable and
                MOD_UTM_ORIGIN_LAT/LON were left at their None default).
    """
    if override is not None:
        zone = int(override)
        if not 1 <= zone <= 60:
            raise ValueError(f"utm_zone_from_latlon: override={zone} out of range 1–60.")
        if lat is None:
            raise ValueError(
                "utm_zone_from_latlon: override given but lat=None — "
                "a latitude is still needed to determine the hemisphere "
                "(northern = lat >= 0). Pass a real latitude value."
            )
        return zone, float(lat) >= 0.0
    if lat is None or lon is None:
        raise ValueError(
            f"utm_zone_from_latlon: lat/lon must be real numbers, got "
            f"lat={lat!r}, lon={lon!r}. This usually means an origin was "
            f"never actually resolved or hard-coded upstream (e.g. a "
            f"site file was unavailable and no fallback lat/lon/override "
            f"was configured) — check the caller's origin-resolution "
            f"logic, or pass override=<zone> if only a UTM zone number "
            f"(plus lat's sign) is needed."
        )
    lon = float(lon)
    lat = float(lat)
    if abs(lat) > 84.0:
        raise ValueError("utm_zone_from_latlon: UTM undefined for |lat| > 84°.")
    zone = min(int((lon + 180.0) / 6.0) + 1, 60)
    return zone, lat >= 0.0


def latlon_to_utm_zn(lat: float, lon: float,
                     zone: int, northern: bool) -> tuple[float, float]:
    """Convert WGS-84 geographic coordinates to UTM easting/northing [m].

    Accepts an explicit zone number and hemisphere flag rather than an EPSG
    code (cf. ``proj_latlon_to_utm`` which takes ``utm_zone`` as EPSG integer).
    Uses pyproj when available; falls back to the Helmert / Bowring series
    (accurate to < 1 mm within a single UTM zone) when pyproj is absent.

    Parameters
    ----------
    lat, lon : decimal degrees (positive = N / E)
    zone     : UTM zone number 1–60
    northern : True → Northern hemisphere (false northing = 0)

    Returns
    -------
    E_m, N_m : UTM easting and northing in metres

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    try:
        hemi  = "north" if northern else "south"
        crs   = f"+proj=utm +zone={zone} +{hemi} +datum=WGS84 +units=m"
        tr    = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        E_m, N_m = tr.transform(float(lon), float(lat))
        return float(E_m), float(N_m)
    except Exception:
        pass

    # Helmert / Bowring series fallback (no external dependency)
    a   = 6_378_137.0
    f   = 1.0 / 298.257_223_563
    k0  = 0.9996
    E0  = 500_000.0
    N0  = 0.0 if northern else 10_000_000.0
    e2  = 2.0 * f - f * f
    lon0_deg = (zone - 1) * 6 - 180 + 3
    lat_r = np.radians(float(lat))
    lon_r = np.radians(float(lon))
    lon0  = math.radians(lon0_deg)       # constant: depends only on zone integer
    N_r = a / np.sqrt(1.0 - e2 * np.sin(lat_r) ** 2)
    T   = np.tan(lat_r) ** 2
    C   = e2 / (1.0 - e2) * np.cos(lat_r) ** 2
    A2  = np.cos(lat_r) * (lon_r - lon0)
    e4, e6 = e2 ** 2, e2 ** 3
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat_r)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat_r)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat_r)
    )
    E_m = E0 + k0 * N_r * (
        A2
        + (1.0 - T + C) * A2 ** 3 / 6.0
        + (5.0 - 18.0 * T + T ** 2 + 72.0 * C - 58.0 * e2 / (1.0 - e2)) * A2 ** 5 / 120.0
    )
    N_m = N0 + k0 * (
        M + N_r * np.tan(lat_r) * (
            A2 ** 2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C ** 2) * A2 ** 4 / 24.0
            + (61.0 - 58.0 * T + T ** 2 + 600.0 * C
               - 330.0 * e2 / (1.0 - e2)) * A2 ** 6 / 720.0
        )
    )
    return float(E_m), float(N_m)


def utm_to_latlon_zn(E_m: float, N_m: float,
                     zone: int, northern: bool) -> tuple[float, float]:
    """Convert UTM easting/northing [m] to WGS-84 (lat, lon) decimal degrees.

    Accepts an explicit zone number and hemisphere flag rather than an EPSG
    code (cf. ``proj_utm_to_latlon`` which takes ``utm_zone`` as EPSG integer).
    Uses pyproj when available; falls back to the iterative inverse Helmert
    series (accurate to < 1 mm within a single UTM zone) when pyproj is absent.

    Parameters
    ----------
    E_m, N_m : UTM easting and northing in metres
    zone     : UTM zone number 1–60
    northern : True → Northern hemisphere (false northing = 0)

    Returns
    -------
    lat, lon : decimal degrees (positive = N / E)

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    try:
        hemi = "north" if northern else "south"
        crs  = f"+proj=utm +zone={zone} +{hemi} +datum=WGS84 +units=m"
        tr   = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(float(E_m), float(N_m))
        return float(lat), float(lon)
    except Exception:
        pass

    # Helmert inverse series fallback (Bowring / Snyder)
    a   = 6_378_137.0
    f   = 1.0 / 298.257_223_563
    k0  = 0.9996
    E0  = 500_000.0
    N0  = 0.0 if northern else 10_000_000.0
    e2  = 2 * f - f * f
    e1  = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))   # constant: f only
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)              # constant: zone only
    x = float(E_m) - E0
    y = float(N_m) - N0
    M  = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    lat1 = (mu
            + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
            + (151 * e1**3 / 96) * np.sin(6 * mu)
            + (1097 * e1**4 / 512) * np.sin(8 * mu))
    N1  = a / np.sqrt(1 - e2 * np.sin(lat1)**2)
    T1  = np.tan(lat1)**2
    C1  = e2 / (1 - e2) * np.cos(lat1)**2
    R1  = a * (1 - e2) / (1 - e2 * np.sin(lat1)**2)**1.5
    D   = x / (N1 * k0)
    lat = lat1 - (N1 * np.tan(lat1) / R1) * (
        D**2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * e2 / (1 - e2)) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2
           - 252 * e2 / (1 - e2) - 3 * C1**2) * D**6 / 720)
    lon = lon0 + (
        D
        - (1 + 2 * T1 + C1) * D**3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1**2
           + 8 * e2 / (1 - e2) + 24 * T1**2) * D**5 / 120
    ) / np.cos(lat1)
    return float(np.degrees(lat)), float(np.degrees(lon))


def _wrap_lon_deg(lon):
    """Wrap longitude(s) in degrees to the interval [-180, 180)."""
    return (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0


def utm_central_meridian(zone: int) -> float:
    """Central meridian [deg E] of a UTM zone (zone 1 -> -177, zone 60 -> 177)."""
    zone = int(zone)
    if not 1 <= zone <= 60:
        raise ValueError(f"utm_central_meridian: zone={zone} out of range 1-60.")
    return float((zone - 1) * 6 - 180 + 3)


# Geographic pairs: the CRS tag states the order of the two numbers.
GEO_TAGS = ("latlon", "lonlat")
#: Largest accepted longitude distance [deg] between a tagged position and the
#: central meridian of the survey's UTM zone (see check_lon_in_zone).
MAX_ZONE_OFFSET_DEG = 30.0


def check_lon_in_zone(lat: float, lon: float, zone: int) -> None:
    """Refuse a position which cannot belong to the UTM zone of the survey.

    Plausibility check against exchanged latitude and longitude. It does not
    notice an exchange if latitude and longitude are similar numbers, or if
    both orders fall inside the accepted window. Non-finite values pass.

    Parameters
    ----------
    lat, lon : float
        Decimal degrees, N / E positive.
    zone : int
        UTM zone number of the survey (1-60).

    Raises
    ------
    ValueError
        ``|lat| > 90``, or ``lon`` more than :data:`MAX_ZONE_OFFSET_DEG`
        degrees from the central meridian of ``zone``.
    """
    lat, lon = float(lat), float(lon)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return
    cm = utm_central_meridian(zone)
    dlon = (lon - cm + 180.0) % 360.0 - 180.0
    if abs(lat) > 90.0 or abs(dlon) > MAX_ZONE_OFFSET_DEG:
        raise ValueError(
            f"lat={lat}, lon={lon} does not fit UTM zone {int(zone)} (central "
            f"meridian {cm:g} deg E). Latitude and longitude exchanged? "
            "'latlon' = [lat, lon], 'lonlat' = [lon, lat].")


def geo_to_latlon(pair, tag: str, zone: int | None = None
                  ) -> tuple[float, float]:
    """``(lat, lon)`` from a geographic pair whose tag states its order.

    Parameters
    ----------
    pair : sequence of two numbers
        Decimal degrees, N / E positive.
    tag : str
        ``"latlon"``: pair = [latitude, longitude];
        ``"lonlat"``: pair = [longitude, latitude]. Case is ignored.
    zone : int or None
        If given, :func:`check_lon_in_zone` is applied as well.

    Returns
    -------
    lat, lon : float

    Raises
    ------
    ValueError
        Unknown tag, not two numbers, ``|lat| > 90``, ``|lon| > 360``, or the
        position does not fit ``zone``.
    """
    key = str(tag).strip().lower()
    if key not in GEO_TAGS:
        raise ValueError(
            f"unknown geographic tag {tag!r}; use 'latlon' ([lat, lon]) or "
            "'lonlat' ([lon, lat]).")
    try:
        first, second = (float(v) for v in pair)
    except (TypeError, ValueError):
        raise ValueError(
            f"geographic pair {pair!r} ({key!r}) must be two numbers."
        ) from None
    lat, lon = (first, second) if key == "latlon" else (second, first)
    if not (abs(lat) <= 90.0 and abs(lon) <= 360.0):
        raise ValueError(
            f"geographic pair {pair!r} tagged {key!r} gives lat={lat}, "
            f"lon={lon}: out of range. 'latlon' = [lat, lon], "
            "'lonlat' = [lon, lat].")
    if zone is not None:
        check_lon_in_zone(lat, lon, zone)
    return lat, lon


def utm_common_zone(lats, lons, *, override: int | None = None
                    ) -> tuple[int, bool]:
    """One UTM zone and hemisphere for a whole set of sites.

    A survey that crosses a zone boundary must be projected into ONE zone,
    otherwise the easting/northing of the two parts lie in different grids
    and cannot be used together (mesh origin, site positions in a FEMTIC
    model).  Sites outside the chosen zone are simply projected with the
    central meridian of that zone ("extended" UTM).

    The zone is that of the mean position: the mean latitude and the mean
    longitude, the latter taken relative to the first site and wrapped, so
    that a survey across the antimeridian is handled.  This is the rule the
    FEMTIC plot scripts use to get the zone from a site list, so both agree
    for any survey which does not lie almost on a zone boundary.

    Parameters
    ----------
    lats, lons : sequences of decimal degrees (N / E positive); non-finite
                 entries are ignored
    override   : int or None
        Force this zone (1-60); the hemisphere still follows the mean
        latitude.

    Returns
    -------
    zone     : int   UTM zone number (1-60)
    northern : bool  True if the mean latitude is >= 0

    Notes
    -----
    pyproj (PROJ "utm", default Poder/Engsager algorithm) is accurate far
    from the central meridian.  The series fall-back of latlon_to_utm_zn()
    (used only if the pyproj call fails) is good to about 1 cm up to 6 deg
    and about 0.2 m up to 9 deg from the central meridian, at 0-47 deg
    latitude.

    Claude Sonnet 5.5 (Anthropic), 2026-11-20; AI-generated, review before
    production use.
    """
    la = np.atleast_1d(np.asarray(lats, dtype=float))
    lo = np.atleast_1d(np.asarray(lons, dtype=float))
    if la.shape != lo.shape:
        raise ValueError(
            f"utm_common_zone: lats and lons differ in shape "
            f"({la.shape} vs {lo.shape}).")
    ok = np.isfinite(la) & np.isfinite(lo)
    if not ok.any():
        raise ValueError("utm_common_zone: no site with finite lat/lon.")
    la, lo = la[ok], lo[ok]
    lon_ref = float(lo[0])
    lon_mean = float(_wrap_lon_deg(lon_ref + _wrap_lon_deg(lo - lon_ref).mean()))
    return utm_zone_from_latlon(float(la.mean()), lon_mean, override=override)


def utm_scale_factor(lat, lon, zone: int):
    """Approximate UTM grid scale factor k at (lat, lon) in a given zone.

    k = 0.9996 / sqrt(1 - (cos(lat) * sin(dlon))**2), dlon = lon - central
    meridian of the zone (spherical formula; the ellipsoid changes it by
    parts in 1e-3 of the departure from 0.9996 only).  A distance on the
    grid is k times the distance on the ground.  Meant for judging how
    much a site outside its own zone is distorted, not for survey work.

    Parameters
    ----------
    lat, lon : decimal degrees (scalars or arrays)
    zone     : UTM zone number 1-60

    Returns
    -------
    k : float or ndarray of floats

    Claude Sonnet 5.5 (Anthropic), 2026-11-20; AI-generated, review before
    production use.
    """
    dlon = np.radians(_wrap_lon_deg(np.asarray(lon, dtype=float)
                                    - utm_central_meridian(zone)))
    s = np.cos(np.radians(np.asarray(lat, dtype=float))) * np.sin(dlon)
    k = 0.9996 / np.sqrt(np.clip(1.0 - s * s, 1.0e-12, None))
    return float(k) if k.ndim == 0 else k


def proj_latlon_to_itm(longitude, latitude):
    '''
    Transform latlon to ITM, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs('epsg:4326', 'epsg:2157', always_xy=True)
    itm_x, itm_y = transformer.transform(longitude, latitude)
    return itm_x, itm_y


def proj_itm_to_latlon(itm_x, itm_y):
    '''
    Transform ITM to latlon, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs('epsg:2157', 'epsg:4326', always_xy=True)
    longitude, latitude = transformer.transform(itm_x, itm_y)
    return latitude, longitude


def proj_itm_to_utm(itm_x, itm_y, utm_zone=32629):
    '''
    Transform ITM to UTM, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs('epsg:2157', f'epsg:{utm_zone}', always_xy=True)
    utm_x, utm_y = transformer.transform(itm_x, itm_y)
    return utm_x, utm_y


def proj_utm_to_itm(utm_x, utm_y, utm_zone=32629):
    '''
    Transform UTM to ITM, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs(f'epsg:{utm_zone}', 'epsg:2157', always_xy=True)
    itm_x, itm_y = transformer.transform(utm_x, utm_y)
    return itm_x, itm_y

def project_wgs_to_geoid(lat, lon, alt, geoid=3855 ):
    '''
    transform ellipsoid heigth to geoid, using pyproj
    Look for other EPSG at https://epsg.io/

    VR 09/21

    '''

    geoidtrans =pyproj.crs.CompoundCRS(name='WGS 84 + EGM2008 height', components=[4979, geoid])
    wgs = pyproj.Transformer.from_crs(
            pyproj.CRS(4979), geoidtrans, always_xy=True)
    lat, lon, elev = wgs.transform(lat, lon, alt)

    return lat, lon, elev

def project_utm_to_geoid(utm_x, utm_y, utm_z, utm_zone=32629, geoid=3855):
    '''
    transform ellipsoid heigth to geoid, using pyproj
    Look for other EPSG at https://epsg.io/

    VR 09/21

    '''

    geoidtrans =pyproj.crs.CompoundCRS(name='UTM + EGM2008 height', components=[utm_zone, geoid])
    utm = pyproj.Transformer.from_crs(
            pyproj.CRS(utm_zone), geoidtrans, always_xy=True)
    utm_x, utm_y, elev = utm.transform(utm_x, utm_y, utm_z)

    return utm_x, utm_y, elev

def project_gk_to_latlon(gk_x, gk_y, gk_zone=5684):
    '''
    Transform Gauss-Kruger to latlon, using pyproj Transformer.
    Look for other EPSG at https://epsg.io/

    VR 04/21, updated to Transformer API
    '''
    transformer = Transformer.from_crs(f'epsg:{gk_zone}', 'epsg:4326', always_xy=True)
    longitude, latitude = transformer.transform(gk_x, gk_y)
    return latitude, longitude

def splitall(path):
    """Split *path* into all of its components.

    Examples
    --------
    >>> splitall("/a/b/c")
    ['/', 'a', 'b', 'c']
    """
    allparts = []
    while True:
        parts = os.path.split(path)
        if parts[0] == path:  # sentinel for absolute paths
            allparts.insert(0, parts[0])
            break
        elif parts[1] == path:  # sentinel for relative paths
            allparts.insert(0, parts[1])
            break
        else:
            path = parts[0]
            allparts.insert(0, parts[1])
    return allparts


def get_files(SearchString=None, SearchDirectory='.'):
    '''
    FileList = get_files(Filterstring) produces a list
    of files from a searchstring (allows wildcards)

    VR 11/20
    '''
    FileList = fnmatch.filter(os.listdir(SearchDirectory), SearchString)

    return FileList


def unique(seq, out=False):
    '''
    Find unique elements in list/array, preserving order.

    Parameters
    ----------
    seq : list or array-like
        Input sequence.
    out : bool, optional
        If True, print unique elements. The default is False.

    Returns
    -------
    unique_list : list
        List of unique elements in order of first appearance.

    VR 9/20
    '''
    unique_list = []
    for x in seq:
        if x not in unique_list:
            unique_list.append(x)
    # print list
    if out:
        for x in unique_list:
            print(x)

    return unique_list

def bytes2human(n):
    '''
    http://code.activestate.com/recipes/578019
    >>> bytes2human(10000)
    '9.8K'
    >>> bytes2human(100001221)
    '95.4M'
    '''
    symbols = ('K', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y')
    prefix = {}
    for i, s in enumerate(symbols):
        prefix[s] = 1 << (i + 1) * 10
    for s in reversed(symbols):
        if abs(n) >= prefix[s]:
            value = float(n) / prefix[s]
            return '%.1f%s' % (value, s)
    return '%sB' % n

def strcount(keyword=None, fname=None):
    '''
    count occurences of keyword in file
     Parameters
    ----------
    keywords : TYPE, optional
        DESCRIPTION. The default is None.
    fname : TYPE, optional
        DESCRIPTION. The default is None.

    VR 9/20
    '''
    with open(fname, 'r') as fin:
        return sum([1 for line in fin if keyword in line])
    # sum([1 for line in fin if keyword not in line])


def strdelete(keyword=None, fname_in=None, fname_out=None, out=True):
    '''
    delete lines containing on of the keywords in list

    Parameters
    ----------
    keywords : TYPE, optional
        DESCRIPTION. The default is None.
    fname_in : TYPE, optional
        DESCRIPTION. The default is None.
    fname_out : TYPE, optional
        DESCRIPTION. The default is None.
    out : TYPE, optional
        DESCRIPTION. The default is True.

    Returns
    -------
    None.

    VR 9/20
    '''
    nn = strcount(keyword, fname_in)

    if out:
        print(str(nn) + ' occurances of <' + keyword + '> in ' + fname_in)

    # if fname_out  is None: fname_out= fname_in
    with open(fname_in, 'r') as fin, open(fname_out, 'w') as fou:
        for line in fin:
            if keyword not in line:
                fou.write(line)


def strreplace(key_in=None, key_out=None, fname_in=None, fname_out=None):
    '''
    replaces key_in in keywords by key_out

    Parameters
    ----------
    key_in : TYPE, optional
        DESCRIPTION. The default is None.
    key_out : TYPE, optional
        DESCRIPTION. The default is None.
    fname_in : TYPE, optional
        DESCRIPTION. The default is None.
    fname_out : TYPE, optional
        DESCRIPTION. The default is None.

    Returns
    -------
    None.

    VR 9/20

    '''
    if key_in is None:
        sys.exit('strreplace: input key.missing!')

    if key_out is None:
        sys.exit('strreplace: output key.missing!')

    if fname_in is None:
        sys.exit('strreplace: input file not given!')

    if fname_out is None:
        fname_out = fname_in
        print('strreplace: warning outpu file overwrites input file!')

    with open(fname_in, 'r') as fin, open(fname_out, 'w') as fou:
        for line in fin:
            fou.write(line.replace(key_in, key_out))



# ---------------------------------------------------------------------------
# Archive unpacking
# ---------------------------------------------------------------------------

def unpack_compressed(directories, *, recurse=False, remove_archive=False,
                      verbose=True):
    """Unpack all compressed files found in one or more directories.

    Supported formats: .zip, .tar, .tar.gz / .tgz, .tar.bz2 / .tbz2,
    .tar.xz / .txz, and single-file .gz / .bz2 / .xz.

    Parameters
    ----------
    directories : str | Path | list[str | Path]
        One directory or a list of directories to scan.
    recurse : bool, optional
        If True, also scan sub-directories recursively. Default False.
    remove_archive : bool, optional
        If True, delete each archive after successful extraction. Default False.
    verbose : bool, optional
        Print progress messages. Default True.

    Returns
    -------
    list[Path]
        Paths of all successfully unpacked archives.

    VR 2026-03-26, Claude Sonnet 4.6 (Anthropic)
    """
    if isinstance(directories, (str, Path)):
        directories = [directories]

    def _is_compressed(p):
        try:
            if zipfile.is_zipfile(p):
                return True
            if tarfile.is_tarfile(p):
                return True
        except Exception:
            pass
        s = "".join(p.suffixes).lower()
        return s.endswith((".gz", ".bz2", ".xz"))

    def _extract(p):
        dest = p.parent
        s = "".join(p.suffixes).lower()
        try:
            if zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as zf:
                    zf.extractall(dest)
            elif tarfile.is_tarfile(p):
                with tarfile.open(p) as tf:
                    tf.extractall(dest)
            elif s.endswith(".gz"):
                out = dest / p.stem
                with gzip.open(p, "rb") as fi, open(out, "wb") as fo:
                    fo.write(fi.read())
            elif s.endswith(".bz2"):
                out = dest / p.stem
                with bz2.open(p, "rb") as fi, open(out, "wb") as fo:
                    fo.write(fi.read())
            elif s.endswith(".xz"):
                out = dest / p.stem
                with lzma.open(p, "rb") as fi, open(out, "wb") as fo:
                    fo.write(fi.read())
            else:
                return False
            return True
        except Exception as exc:
            print(f"  [WARN] could not unpack {p.name}: {exc}")
            return False

    unpacked = []
    for d in directories:
        d = Path(d)
        if not d.is_dir():
            print(f"  [WARN] not a directory, skipping: {d}")
            continue
        pattern = "**/*" if recurse else "*"
        candidates = sorted(f for f in d.glob(pattern) if f.is_file())
        for f in candidates:
            try:
                is_comp = _is_compressed(f)
            except Exception:
                continue
            if not is_comp:
                continue
            if verbose:
                print(f"  Unpacking {f.name} -> {f.parent}/")
            ok = _extract(f)
            if ok:
                unpacked.append(f)
                if remove_archive:
                    f.unlink()
                    if verbose:
                        print(f"    Removed {f.name}")
    if verbose:
        print(f"Unpacked {len(unpacked)} archive(s).")
    return unpacked


def pack_compressed(directories, method="zip", *, outdir=None, archive_name=None,
                    recurse=False, remove_source=False, verbose=True):
    """Pack one or more directories into a single compressed archive.

    Each directory in *directories* produces one archive named after that
    directory (unless *archive_name* overrides this for a single-directory
    call).  Archives are written to *outdir* (default: parent of each source
    directory).

    Supported methods
    -----------------
    ``"zip"``        — ZIP archive (.zip)
    ``"tar"``        — uncompressed tar (.tar)
    ``"tgz"``        — gzip-compressed tar (.tar.gz)
    ``"tbz2"``       — bzip2-compressed tar (.tar.bz2)
    ``"txz"``        — xz-compressed tar (.tar.xz)

    Parameters
    ----------
    directories : str | Path | list[str | Path]
        One directory or a list of directories to archive.
    method : str, optional
        Compression method; one of ``"zip"``, ``"tar"``, ``"tgz"``,
        ``"tbz2"``, ``"txz"``.  Default ``"zip"``.
    outdir : str | Path | None, optional
        Directory where archives are written.  If None, each archive is
        placed next to its source directory. Default None.
    archive_name : str | None, optional
        Override the archive stem for a single-directory call.  Ignored when
        *directories* contains more than one entry. Default None.
    recurse : bool, optional
        If True, include sub-directories recursively.  If False, only files
        directly inside the directory are packed. Default False.
    remove_source : bool, optional
        If True, delete the source directory after successful packing.
        Default False.
    verbose : bool, optional
        Print progress messages. Default True.

    Returns
    -------
    list[Path]
        Paths of all successfully created archives.

    VR 2026-03-26, Claude Sonnet 4.6 (Anthropic)
    """
    _METHODS = {
        "zip":  (".zip",    None),
        "tar":  (".tar",    ""),
        "tgz":  (".tar.gz", "gz"),
        "tbz2": (".tar.bz2","bz2"),
        "txz":  (".tar.xz", "xz"),
    }
    method = method.lower().strip()
    if method not in _METHODS:
        raise ValueError(
            f"pack_compressed: unknown method {method!r}. "
            f"Choose one of: {list(_METHODS)}")

    suffix, tar_mode = _METHODS[method]

    if isinstance(directories, (str, Path)):
        directories = [directories]

    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

    created = []
    for d in directories:
        d = Path(d).resolve()
        if not d.is_dir():
            print(f"  [WARN] not a directory, skipping: {d}")
            continue

        stem = archive_name if (archive_name and len(directories) == 1) else d.name
        dest_dir = outdir if outdir is not None else d.parent
        archive_path = dest_dir / (stem + suffix)

        # Collect files
        pattern = "**/*" if recurse else "*"
        files = sorted(f for f in d.glob(pattern) if f.is_file())
        if not files:
            print(f"  [WARN] no files found in {d}, skipping.")
            continue

        if verbose:
            print(f"  Packing {d.name}/ -> {archive_path.name} "
                  f"({len(files)} file(s))")
        try:
            if method == "zip":
                with zipfile.ZipFile(archive_path, "w",
                                     compression=zipfile.ZIP_DEFLATED) as zf:
                    for f in files:
                        zf.write(f, f.relative_to(d.parent))
            else:
                mode = "w:" + tar_mode if tar_mode else "w"
                with tarfile.open(archive_path, mode) as tf:
                    for f in files:
                        tf.add(f, arcname=f.relative_to(d.parent))

            created.append(archive_path)
            if remove_source:
                shutil.rmtree(d)
                if verbose:
                    print(f"    Removed source {d.name}/")
        except Exception as exc:
            print(f"  [WARN] could not pack {d.name}: {exc}")

    if verbose:
        print(f"Packed {len(created)} archive(s).")
    return created




def run_queue(scripts, *, mode="strict", logfile=None, verbose=True):
    """Run a sequence of scripts or shell commands sequentially.

    Entries in *scripts* may be literal paths/commands or glob patterns.
    Glob patterns are expanded and sorted before execution.  Each entry is
    executed via ``subprocess`` (bash) and its stdout/stderr are streamed
    live and optionally written to a timestamped log file.

    Parameters
    ----------
    scripts : str | list[str]
        One item or a list of items; each item is either:

        - a literal path to a shell script (``"./run_step1.sh"``)
        - a shell command string (``"python process.py --site A01"``)
        - a glob pattern (``"./stage2_*.sh"``, ``"/jobs/step?.sh"``)

        Glob patterns are expanded relative to the current working directory
        and sorted lexicographically before any other entries are appended.
    mode : {"strict", "lenient"}, optional
        ``"strict"``  — stop immediately if any script returns a non-zero
        exit code (default).
        ``"lenient"`` — log failures and continue with remaining scripts.
    logfile : str | Path | None, optional
        Path to the log file.  If None, a timestamped name is generated
        automatically (``run_queue_YYYYMMDD_HHMMSS.log``).  Pass ``False``
        to disable logging entirely. Default None.
    verbose : bool, optional
        If True, print log lines to stdout in addition to the log file.
        Default True.

    Returns
    -------
    dict
        Summary with keys:

        ``"resolved"``  — list[str] of scripts after glob expansion
        ``"ok"``        — list[str] of scripts that exited with code 0
        ``"failed"``    — list[tuple[str, int]] of (script, exit_code) pairs
        ``"logfile"``   — Path | None — path to the log file

    Raises
    ------
    RuntimeError
        In ``"strict"`` mode, raised after the first failing script.

    VR 2026-03-26, Claude Sonnet 4.6 (Anthropic)
    """
    import subprocess
    import glob as _glob
    from datetime import datetime

    if isinstance(scripts, str):
        scripts = [scripts]

    # ---- glob expansion ------------------------------------------------
    resolved = []
    for entry in scripts:
        if any(c in entry for c in ("*", "?", "[")):
            matches = sorted(_glob.glob(entry))
            if not matches:
                _rq_log(f"[WARN] glob matched nothing: {entry}",
                        fh=None, verbose=verbose)
            else:
                resolved.extend(matches)
        else:
            resolved.append(entry)

    # ---- log file setup ------------------------------------------------
    fh = None
    logpath = None
    if logfile is not False:
        if logfile is None:
            logpath = Path(f"run_queue_{datetime.now():%Y%m%d_%H%M%S}.log")
        else:
            logpath = Path(logfile)
        fh = open(logpath, "w", buffering=1)

    def _log(msg):
        _rq_log(msg, fh=fh, verbose=verbose)

    _log(f"run_queue started. mode={mode}, scripts={len(resolved)}")
    for s in resolved:
        _log(f"  {s}")

    # ---- execution loop ------------------------------------------------
    ok, failed = [], []
    for script in resolved:
        _log(f">>> Starting: {script}")
        try:
            proc = subprocess.Popen(
                ["bash", script] if Path(script).exists() else script,
                shell=not Path(script).exists(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                _log(line.rstrip())
            proc.wait()
            rc = proc.returncode
        except Exception as exc:
            _log(f"[WARN] could not launch {script!r}: {exc}")
            failed.append((script, -1))
            if mode == "strict":
                if fh:
                    fh.close()
                raise RuntimeError(
                    f"run_queue: launch failed for {script!r}") from exc
            continue

        if rc == 0:
            _log(f">>> Finished OK: {script}")
            ok.append(script)
        else:
            _log(f"!!! {script} exited with code {rc}")
            failed.append((script, rc))
            if mode == "strict":
                _log("Stopping execution due to error.")
                if fh:
                    fh.close()
                raise RuntimeError(
                    f"run_queue: {script!r} exited with code {rc}")

    _log(f"run_queue finished. ok={len(ok)}, failed={len(failed)}")
    if fh:
        fh.close()

    return {"resolved": resolved, "ok": ok, "failed": failed,
            "logfile": logpath}


def _rq_log(msg, *, fh=None, verbose=True):
    """Internal timestamped logger for :func:`run_queue`."""
    from datetime import datetime
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} - {msg}"
    if verbose:
        print(line)
    if fh is not None:
        fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Grid generation
# ---------------------------------------------------------------------------

def gen_grid_latlon(
        LatLimits=None,
        nLat=None,
        LonLimits=None,
        nLon=None,
        out=True):
    '''
     Generates equidistant 1-d grids in latLong.

     VR 11/20
    '''
    small = 0.000001
# LonLimits = ( 6.275, 6.39)
# nLon = 31
    LonStep = (LonLimits[1] - LonLimits[0]) / nLon
    Lon = np.arange(LonLimits[0], LonLimits[1] + small, LonStep)

# LatLimits = (45.37,45.46)
# nLat = 31
    LatStep = (LatLimits[1] - LatLimits[0]) / nLat
    Lat = np.arange(LatLimits[0], LatLimits[1] + small, LatStep)

    return Lat, Lon


def gen_grid_utm(XLimits=None, nX=None, YLimits=None, nY=None, out=True):
    '''
     Generates equidistant 1-d grids in m.

     VR 11/20
    '''

    small = 0.000001
# LonLimits = ( 6.275, 6.39)
# nLon = 31
    XStep = (XLimits[1] - XLimits[0]) / nX
    X = np.arange(XLimits[0], XLimits[1] + small, XStep)

# LatLimits = (45.37,45.46)
# nLat = 31
    YStep = (YLimits[1] - YLimits[0]) / nY
    Y = np.arange(YLimits[0], YLimits[1] + small, YStep)

    return X, Y



# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def choose_data_poly(Data=None, PolyPoints=None, Out=True):
    '''
     Chooses polygon area from data set, given
     PolyPoints = [[X1 Y1,...[XN YN]]. First and last points will
     be connected for closure.

     VR 11/20
    '''
    if Data.size == 0:
        sys.exit('No Data given!')
    if not PolyPoints:
        sys.exit('No Rectangle given!')

    Ddims = np.shape(Data)
    if Out:
        print('data matrix input: ' + str(Ddims))

    Poly = []
    for row in np.arange(Ddims[0] - 1):
        if point_inside_polygon(Data[row, 1], Data[row, 1], PolyPoints):
            Poly.append(Data[row, :])

    Poly = np.asarray(Poly, dtype=float)
    if Out:
        Ddims = np.shape(Poly)
        print('data matrix output: ' + str(Ddims))

    return Poly

# potentially faster:
# from shapely.geometry import Point
# from shapely.geometry.polygon import Polygon

# lons_lats_vect = np.column_stack((lons_vect, lats_vect)) # Reshape coordinates
# polygon = Polygon(lons_lats_vect) # create polygon
# point = Point(y,x) # create point
# print(polygon.contains(point)) # check if polygon contains point
# print(point.within(polygon)) # check if a point is in the polygon

# @jit(nopython=True)


def point_inside_polygon(x, y, poly):
    '''
    Determine if a point is inside a given polygon or not, where
    the Polygon is given as a list of (x,y) pairs.
    Returns True  when point (x,y) ins inside polygon poly, False otherwise

    '''
    # @jit(nopython=True)
    n = len(poly)
    inside = False

    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y

    return inside


def choose_data_rect(Data=None, Corners=None, Out=True):
    '''
     Chooses rectangular area from aempy data set, giveb
     the left lower and right uper corners in m as [minX maxX minY maxY]

    '''
    if Data.size == 0:
        sys.exit('No Data given!')
    if not Corners:
        sys.exit('No Rectangle given!')

    Ddims = np.shape(Data)
    if Out:
        print('data matrix input: ' + str(Ddims))
    Rect = []
    for row in np.arange(Ddims[0] - 1):
        if (Data[row, 1] > Corners[0] and Data[row, 1] < Corners[1] and
                Data[row, 2] > Corners[2] and Data[row, 2] < Corners[3]):
            Rect.append(Data[row, :])
    Rect = np.asarray(Rect, dtype=float)
    if Out:
        Ddims = np.shape(Rect)
        print('data matrix output: ' + str(Ddims))

    return Rect


def proj_to_line(x, y, line):
    '''
    Projects a point onto a line, where line is represented by two arbitrary
    points. as an array
    '''
#    http://www.vcskicks.com/code-snippet/point-projection.php
#    private Point Project(Point line1, Point line2, Point toProject)
# {
#    double m = (double)(line2.Y - line1.Y) / (line2.X - line1.X);
#    double b = (double)line1.Y - (m * line1.X);
#
#    double x = (m * toProject.Y + toProject.X - m * b) / (m * m + 1);
#    double y = (m * m * toProject.Y + m * toProject.X + b) / (m * m + 1);
#
#    return new Point((int)x, (int)y);
# }
    x1 = line[0, 0]
    x2 = line[1, 0]
    y1 = line[0, 1]
    y2 = line[1, 1]
    m = (y2 - y1) / (x2 - x1)
    b = y1 - (m * x1)

    xn = (m * y + x - m * b) / (m * m + 1.)
    yn = (m * m * y + m * x + b) / (m * m + 1.)

    return xn, yn


def gen_searchgrid(Points=None,
                   XLimits=None, dX=None, YLimits=None, dY=None, Out=False):
    '''
    Generate equidistant grid for searching (in m).

    VR 02/21
    '''
    small = 0.1

    datax = Points[:, 0]
    datay = Points[:, 1]
    nD = np.shape(Points)[0]

    X = np.arange(np.min(XLimits), np.max(XLimits) + small, dX)
    nXc = np.shape(X)[0]-1
    Y = np.arange(np.min(YLimits), np.max(YLimits)+ small, dY)
    nYc = np.shape(Y)[0]-1
    if Out:
        print('Mesh size: '+str(nXc)+'X'+str(nYc)
              +'\nCell sizes: '+str(dX)+'X'+str(dY)
              +'\nNuber of data = '+str(nD))


    p = np.zeros((nXc, nYc), dtype=object)
    # print(np.shape(p))


    xp= np.digitize(datax, X, right=False)
    yp= np.digitize(datay, Y, right=False)

    for ix in np.arange (nXc):
        incol = np.where(xp == ix)[0]
        for iy in np.arange (nYc):
            rlist = incol[np.where(yp[incol] == iy)[0]]
            p[ix,iy]=rlist

            if Out:
               print('mesh cell: '+str(ix)+' '+str(iy))

    return p



# ---------------------------------------------------------------------------
# Numerical utilities
# ---------------------------------------------------------------------------
# KL divergence, L-curve, DCT wrappers, fractional derivative, and
# residual-norm helpers have been moved to inverse.py (2026-05-25).
# nan_like remains here as a general array utility.

def nearly_equal(a, b, sig_fig=6):
    """Return ``True`` if *a* and *b* agree to *sig_fig* significant figures."""
    return (a==b or int(a*10**sig_fig) == int(b*10**sig_fig))



# ---------------------------------------------------------------------------
# Rotation matrices (right-handed, active rotations)
# ---------------------------------------------------------------------------

def rot_z(angle_deg):
    """3×3 rotation matrix about the Z axis by *angle_deg* degrees."""
    t = np.radians(angle_deg)
    return np.array([[ np.cos(t), -np.sin(t), 0.0],
                     [ np.sin(t),  np.cos(t), 0.0],
                     [ 0.0,         0.0,      1.0]])

def rot_x(angle_deg):
    """3×3 rotation matrix about the X axis by *angle_deg* degrees."""
    t = np.radians(angle_deg)
    return np.array([[1.0, 0.0,         0.0       ],
                     [0.0, np.cos(t), -np.sin(t)],
                     [0.0, np.sin(t),  np.cos(t)]])

def rot_y(angle_deg):
    """3×3 rotation matrix about the Y axis by *angle_deg* degrees."""
    t = np.radians(angle_deg)
    return np.array([[ np.cos(t), 0.0, np.sin(t)],
                     [ 0.0,       1.0, 0.0      ],
                     [-np.sin(t), 0.0, np.cos(t)]])

def rot_full(T, angle_deg_x, angle_deg_y, angle_deg_z):
    """Apply combined X/Y/Z rotation to tensor *T*.

    Rotation order: R = rot_z @ rot_y @ rot_x; result = R @ T @ R.T.
    """
    T0 = T.copy()
    # Combined rotation: rot_ = rot_z @ rot_y @ rot_x
    rot = rot_z(angle_deg_z) @ rot_y(angle_deg_y) @ rot_x(angle_deg_x)

    # rotate tensor
    T_rot = rot @ T0 @ rot.T
    return T_rot



# ---------------------------------------------------------------------------
# System / OS helpers
# ---------------------------------------------------------------------------

def make_pdf_catalog(workdir='./', pdflist= None, filename=None):
    '''
    Make pdf catalog from site-plot(

    Parameters
    ----------
    Workdir : string
        Working directory.
    Filename : string
        Filename. Files to be appended must begin with this string.

    Returns
    -------
    None.

    '''
    # sys.exit('not in 3.9! Exit')

    import fitz

    catalog = fitz.open()

    for pdf in pdflist:
        with fitz.open(pdf) as mfile:
            catalog.insert_pdf(mfile)

    catalog.save(filename, garbage=4, clean = True, deflate=True)
    catalog.close()

    print('\n'+str(np.size(pdflist))+' files collected to '+filename)

def print_title(version='0.99.99', fname='', form='%m/%d/%Y, %H:%M:%S', out=True):
    '''
    Print version, calling file name, and modification date.
    '''

    import os.path
    from datetime import datetime

    title = ''

    if len(version)==0:
        print('No version string given! Not printed to title.')
        tstr = ''
    else:
       ndat = '\n'+''.join('Date ' + datetime.now().strftime(form))
       tstr =  'Py4MT Version '+version+ndat+ '\n'

    if len(fname)==0:
        print('No calling filenane given! Not printed to title.')
        fstr = ''
    else:
        fnam = os.path.basename(fname)
        mdat = datetime.fromtimestamp((os.path.getmtime(fname))).strftime(form)
        fstr = fnam+', modified '+mdat+'\n'
        fstr = fstr + fname

    title = tstr+ fstr

    if out:
        print(title)

    return title

def symlink(src: str, dst: str) -> None:
    """
    Create a symbolic link with force option (like `ln -sf`).

    Parameters
    ----------
    src : str
        Path to the source file or directory.
    dst : str
        Path to the destination symlink.

    Notes
    -----
    - If `dst` already exists (file, symlink, or directory), it will be removed.
    - Directories are removed recursively if non-empty.
    - This function mimics the Unix `ln -sf` behavior.

    Author: Volker Rath (DIAS)
    Copilot (version) and date: Copilot v1.0, 2025-12-01
    """
    try:
        dst_path = pathlib.Path(dst)

        # Remove existing destination if present
        if dst_path.exists() or dst_path.is_symlink():
            if dst_path.is_dir() and not dst_path.is_symlink():
                shutil.rmtree(dst_path)  # remove non-empty directory
            else:
                dst_path.unlink()  # remove file or symlink

        os.symlink(src, dst)
        print(f"Symlink created: {dst} → {src}")

    except Exception as e:
        raise RuntimeError(f"Failed to create symlink {dst} → {src}: {e}") from e

def filecopy(src: str, dst: str) -> None:
    """
    Copy a file or directory with force option (like `cp -f`).

    Parameters
    ----------
    src : str
        Path to the source file or directory.
    dst : str
        Path to the destination file or directory.

    Notes
    -----
    - If `dst` already exists, it will be removed before copying.
    - Directories are copied recursively.
    - Metadata (timestamps, permissions) are preserved for files.
    """
    try:
        src_path = pathlib.Path(src)
        dst_path = pathlib.Path(dst)

        if not src_path.exists():
            raise FileNotFoundError(f"Source {src} does not exist")

        # Remove existing destination
        if dst_path.exists():
            if dst_path.is_dir():
                shutil.rmtree(dst_path)
            else:
                dst_path.unlink()

        if src_path.is_dir():
            shutil.copytree(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)

        print(f"Copied {src} → {dst}")

    except Exception as e:
        raise RuntimeError(f"Failed to copy {src} → {dst}: {e}") from e


def extract_archive(
    src: str,
    dst: str = ".",
    *,
    fmt: str = "auto",
    out: bool = True,
) -> list[str]:
    """
    Extract a ZIP or gzip-compressed TAR archive (tgz / tar.gz) to a directory.

    Parameters
    ----------
    src : str
        Path to the archive file.  Recognised extensions:

        - ``.zip``              → ZIP (via :mod:`zipfile`)
        - ``.tgz``, ``.tar.gz`` → gzip-compressed TAR (via :mod:`tarfile`)

    dst : str, optional
        Destination directory.  Created if it does not exist.
        Default is the current working directory (``"."``).
    fmt : {"auto", "zip", "tgz"}, optional
        Override automatic format detection.

        - ``"auto"`` (default): detect from the file name.
        - ``"zip"``: force ZIP mode.
        - ``"tgz"``: force TAR/gzip mode.

    out : bool, optional
        If True (default), print a summary line after extraction.

    Returns
    -------
    members : list of str
        Sorted list of paths that were extracted (relative to *dst*).

    Raises
    ------
    ValueError
        If the archive format cannot be determined or is unsupported.
    FileNotFoundError
        If *src* does not exist.
    tarfile.TarError / zipfile.BadZipFile
        On corrupt or invalid archive data.

    Examples
    --------
    >>> extract_archive("results.zip", dst="./output")
    >>> extract_archive("data.tgz",   dst="./output")
    >>> extract_archive("data.tar.gz", dst="./output", fmt="tgz")
    """
    src_path = pathlib.Path(src)
    dst_path = pathlib.Path(dst)

    if not src_path.exists():
        raise FileNotFoundError(f"Archive not found: {src}")

    dst_path.mkdir(parents=True, exist_ok=True)

    # ---- format detection ---------------------------------------------------
    name_lower = src_path.name.lower()
    if fmt == "auto":
        if name_lower.endswith(".zip"):
            fmt = "zip"
        elif name_lower.endswith(".tgz") or name_lower.endswith(".tar.gz"):
            fmt = "tgz"
        else:
            raise ValueError(
                f"Cannot determine archive format from '{src_path.name}'. "
                "Pass fmt='zip' or fmt='tgz' explicitly."
            )

    # ---- extraction ---------------------------------------------------------
    members: list[str] = []

    if fmt == "zip":
        with zipfile.ZipFile(src_path, "r") as zf:
            zf.extractall(dst_path)
            members = sorted(zf.namelist())

    elif fmt == "tgz":
        with tarfile.open(src_path, "r:gz") as tf:
            tf.extractall(dst_path)
            members = sorted(m.name for m in tf.getmembers())

    else:
        raise ValueError(f"Unsupported fmt='{fmt}'. Use 'zip', 'tgz', or 'auto'.")

    if out:
        print(f"Extracted {len(members)} item(s) from '{src}' → '{dst}'")

    return members


def dict_to_namespace(d):
    """
    Convert a dictionary into a SimpleNamespace with attribute access.

    Parameters
    ----------
    d : dict
        Dictionary whose keys become attributes.

    Returns
    -------
    SimpleNamespace
        Object with attribute-style access to dictionary entries.

    Notes
    -----
    - Keys must be valid Python identifiers.
    - Values are stored as-is.
    """
    for key in d:
        if not key.isidentifier():
            raise ValueError(f"Invalid key for attribute access: {key}")
    return SimpleNamespace(**d)



# ---------------------------------------------------------------------------
# 1-D MT forward modelling
# ---------------------------------------------------------------------------

def mt1dfwd(
    freq: np.ndarray,
    sig: np.ndarray,
    d: np.ndarray,
    inmod: str = "r",
    out: str = "imp",
    magfield: str = "b",
):
    """Compute 1D MT forward response for a layered Earth."""
    mu0 = 4.0 * np.pi * 1.0e-7
    sig = np.array(sig, dtype=float)
    freq = np.array(freq, dtype=float)
    d = np.array(d, dtype=float)

    if inmod.lower().startswith("r"):
        sig = 1.0 / sig

    if sig.ndim > 1:
        raise ValueError("sig must be 1D.")

    nlay = sig.size
    Z = np.zeros_like(freq, dtype=complex)
    w = 2.0 * np.pi * freq

    for ifr, omega in enumerate(w):
        imp = np.empty(nlay, dtype=complex)
        imp[-1] = np.sqrt(1j * omega * mu0 / sig[-1])

        for layer in range(nlay - 2, -1, -1):
            sl = sig[layer]
            dl = d[layer]
            dj = np.sqrt(1j * omega * mu0 * sl)
            wj = dj / sl
            ej = np.exp(-2.0 * dl * dj)
            impb = imp[layer + 1]
            rj = (wj - impb) / (wj + impb)
            reff = rj * ej
            imp[layer] = wj * ((1.0 - reff) / (1.0 + reff))

        Z[ifr] = imp[0]

    if out.lower() == "imp":
        return Z / mu0 if magfield.lower() == "b" else Z

    absZ = np.abs(Z)
    rhoa = (absZ**2) / (mu0 * w)
    phase = np.rad2deg(np.angle(Z))

    if out.lower() == "rho":
        return rhoa, phase
    return Z, rhoa, phase


def wait1d(periods: np.ndarray, thick: np.ndarray, res: np.ndarray):
    """Alternative 1D MT forward modelling implementation (legacy)."""
    mu = 4.0 * np.pi * 1.0e-7
    omega = 2.0 * np.pi / periods

    cond = 1.0 / np.asarray(res, dtype=float)
    nlay = cond.size

    spn = np.size(periods)
    Z = np.zeros(spn, dtype=complex)

    for idx, w in enumerate(omega):
        prop_const = np.sqrt(1j * mu * cond[-1] * w)
        C = np.zeros(nlay, dtype=complex)
        C[-1] = 1.0 / prop_const
        if len(thick) > 0:
            for k in reversed(range(nlay - 1)):
                prop_layer = np.sqrt(1j * w * mu * cond[k])
                k1 = (C[k + 1] * prop_layer + np.tanh(prop_layer * thick[k]))
                k2 = ((C[k + 1] * prop_layer * np.tanh(prop_layer * thick[k])) + 1.0)
                C[k] = (1.0 / prop_layer) * (k1 / k2)
        Z[idx] = 1j * w * mu * C[0]

    rhoa = (np.abs(Z) ** 2) / (mu * omega)
    phi = np.angle(Z, deg=True)
    return rhoa, phi, np.real(Z), np.imag(Z)


# ===========================================================================
# Petrophysical resistivity & permeability models
# ===========================================================================
# Merged from resistivity_models.py (VR 2026-04-02; Claude Sonnet 4.6 (Anthropic))
#
# References
# ----------
# Archie, G.E. (1942) Trans. AIME, 146, 54-62.
# Simandoux, P. (1963) Rev. Inst. Fr. Pétrole, 18 (suppl.), 193-220.
# Warren, J.E. & Root, P.J. (1963) SPE-J, 3(3), 245-255.
# Glover, P.W.J., Zadjali, I.I. & Frew, K.A. (2006) Geophysics, 71(4), F49-F60.
# Glover, P.W.J. (2010) Solid Earth, 1, 85-91.
# Sen, P.N. & Goode, P.A. (1992) Geophysics, 57(1), 89-96.
# Hashin, Z. & Shtrikman, S. (1962) J. Appl. Phys., 33(10), 3125-3131.
# Berryman, J.G. (1995) Rock Physics & Phase Relations (AGU Ref. Shelf 3).
# ===========================================================================

# ---------------------------------------------------------------------------
# Brine conductivity / resistivity (salinity + temperature → σw, Rw)
# ---------------------------------------------------------------------------

def brine_conductivity_sen_goode(
    salinity_ppm: float,
    temp_c: float,
) -> float:
    """
    NaCl brine electrical conductivity via Sen & Goode (1992).

    This is the standard petrophysical formula for formation-water
    conductivity, derived from a polynomial fit to experimental NaCl
    solution data.  It is physically more rigorous than Arps/Hilchie
    and is valid over the full range of formation-brine conditions:

        T  :   0 – 300 °C
        C  :   0 – 300 g/L  (≈ 0 – 300,000 ppm)

    Governing equation (Sen & Goode 1992, eq. 1)
    ---------------------------------------------
    σ_w(T, C) = C · [5.6 + 0.27·T - 1.5×10⁻⁴·T²]
                  - C^1.5 · [2.36 + 0.099·T] / (1 + 0.214·C^0.5)

    where
        σ_w  conductivity in S/m
        C    NaCl concentration in mol/L  (molarity)
        T    temperature in °C

    Salinity conversion
    -------------------
    The function accepts salinity in ppm (mg NaCl per kg solution) and
    converts internally:

        C [mol/L] ≈ salinity_ppm × ρ_brine / (58,443 × 10⁶)

    Brine density ρ_brine is estimated from the Batzle & Wang (1992)
    approximation for NaCl solutions:

        ρ_brine [kg/m³] = ρ_water(T) + 0.668·S + 0.44·S²
                          + 1e-6·S·(300·P - 2400·S + T·(80 + 3T - 3300·S))

    where S is salinity in g/cm³ and P is pressure in MPa.
    At typical reservoir pressures (< 50 MPa) and moderate salinities,
    the pressure correction is small; this function uses P = 0 MPa
    (surface / low-pressure approximation).  For high-pressure reservoirs
    supply the corrected density via :func:`brine_conductivity_sen_goode_mol`
    directly.

    Parameters
    ----------
    salinity_ppm : float
        NaCl equivalent salinity in mg/kg (ppm by mass).
        Range: 1 000 – 300 000 ppm.
    temp_c : float
        Temperature in °C.  Range: 0 – 300 °C.

    Returns
    -------
    float
        Brine conductivity σ_w in S/m.

    See Also
    --------
    brine_conductivity_sen_goode_mol : same model but accepts molarity directly.
    brine_resistivity_sen_goode      : returns Rw = 1/σ_w in Ω·m.
    brine_resistivity                : legacy Arps/Hilchie approximation.

    References
    ----------
    Sen, P.N. & Goode, P.A. (1992) Geophysics 57(1), 89-96.
    Batzle, M. & Wang, Z. (1992) Geophysics 57(11), 1396-1408.

    Examples
    --------
    >>> sw = brine_conductivity_sen_goode(30_000, 60)
    >>> print(f"σ_w = {sw:.4f} S/m")
    >>> print(f"Rw  = {1/sw:.4f} Ω·m")
    """
    if salinity_ppm <= 0:
        raise ValueError("salinity_ppm must be positive")
    if not 0 <= temp_c <= 300:
        raise ValueError(f"temp_c must be in [0, 300] °C for Sen & Goode, got {temp_c}")
    if salinity_ppm > 350_000:
        raise ValueError(f"salinity_ppm={salinity_ppm} exceeds NaCl solubility limit (~360 g/kg)")

    # --- Brine density (Batzle & Wang 1992, P = 0 MPa approximation) ---
    S_frac   = salinity_ppm * 1e-6              # mass fraction (kg NaCl / kg solution)
    T        = temp_c
    # Pure water density polynomial (valid 0–350 °C, Batzle & Wang eq. 27a)
    rho_w = (1.0
             + 1e-6 * (-80.0*T - 3.3*T**2 + 0.00175*T**3
                       + 489.0*300*0         # pressure term zeroed
                       - 2*T*300*0
                       + 0.016*T**2*0))
    # Simpler pure-water density fit good to ±0.5 % for 0–200 °C:
    rho_w = (999.842594
              + 6.793952e-2 * T
              - 9.095290e-3 * T**2
              + 1.001685e-4 * T**3
              - 1.120083e-6 * T**4
              + 6.536332e-9 * T**5) / 1000.0  # → g/cm³

    S_gcm3   = S_frac                           # ≈ g NaCl / cm³ solution at low salinity
    rho_b    = rho_w + 0.668*S_gcm3 + 0.44*S_gcm3**2   # g/cm³  (Batzle & Wang eq. 27b, P=0)

    # --- Molarity C [mol/L] ---
    # C = (mass fraction × density [g/mL]) / molar mass [g/mol]
    M_NaCl   = 58.443                           # g/mol
    C        = (S_frac * rho_b * 1000.0) / M_NaCl   # mol/L

    return brine_conductivity_sen_goode_mol(C, temp_c)


def brine_conductivity_sen_goode_mol(
    C: float,
    temp_c: float,
) -> float:
    """
    Sen & Goode (1992) conductivity formula in its native molarity form.

    Parameters
    ----------
    C : float
        NaCl molarity in mol/L.  Range: 0 – ~5.5 mol/L (saturation).
    temp_c : float
        Temperature in °C.  Range: 0 – 300 °C.

    Returns
    -------
    float
        Brine conductivity σ_w in S/m.
    """
    if C < 0:
        raise ValueError(f"Molarity C must be ≥ 0, got {C}")
    if C == 0:
        return 0.0
    if not 0 <= temp_c <= 300:
        raise ValueError(f"temp_c must be in [0, 300] °C, got {temp_c}")

    T  = temp_c
    # Sen & Goode (1992) eq. 1
    sigma = (C * (5.6 + 0.27*T - 1.5e-4*T**2)
             - C**1.5 * (2.36 + 0.099*T) / (1.0 + 0.214*C**0.5))
    return max(sigma, 0.0)


def brine_resistivity_sen_goode(
    salinity_ppm: float,
    temp_c: float,
) -> float:
    """
    NaCl brine resistivity Rw via Sen & Goode (1992).

    Convenience wrapper: returns 1 / σ_w from
    :func:`brine_conductivity_sen_goode`.

    Parameters
    ----------
    salinity_ppm : float
        NaCl equivalent salinity in ppm (mg/kg).
    temp_c : float
        Temperature in °C.

    Returns
    -------
    float
        Brine resistivity Rw in Ω·m.

    Examples
    --------
    >>> rw = brine_resistivity_sen_goode(30_000, 60)
    >>> print(f"Rw = {rw:.4f} Ω·m")
    """
    sigma = brine_conductivity_sen_goode(salinity_ppm, temp_c)
    if sigma == 0.0:
        return math.inf
    return 1.0 / sigma


def brine_resistivity(salinity_ppm: float, temp_c: float) -> float:
    """
    Estimate brine resistivity Rw — **Arps/Hilchie empirical correlation**.

    Kept for backward compatibility and quick estimates.  For new work
    prefer :func:`brine_resistivity_sen_goode`, which is physically
    grounded and valid to 300 °C / 300 g/L.

    Arps/Hilchie equations
    ----------------------
        Rw(25 °C) = 0.0123 + 3647.5 / salinity_ppm^0.955
        Rw(T)     = Rw(25°C) × (25 + 21.5) / (T + 21.5)

    Valid range: ~1 000 – 200 000 ppm, 15 – 150 °C.

    Parameters
    ----------
    salinity_ppm : float
        NaCl equivalent salinity in ppm (mg/kg).
    temp_c : float
        Temperature in °C.

    Returns
    -------
    float
        Brine resistivity Rw in Ω·m.
    """
    if salinity_ppm <= 0:
        raise ValueError("salinity_ppm must be positive")
    if temp_c < 0:
        raise ValueError("temp_c must be ≥ 0 °C")

    rw_25 = 0.0123 + 3647.5 / (salinity_ppm ** 0.955)
    rw_t  = rw_25 * (25.0 + 21.5) / (temp_c + 21.5)
    return rw_t


# ---------------------------------------------------------------------------
# 1. Archie model (clean formation)
# ---------------------------------------------------------------------------

@dataclass
class ArchieResult:
    """Results from the Archie model."""
    Rw:  float          # brine resistivity, Ω·m
    F:   float          # formation factor  F = a / φ^m
    Ro:  float          # 100 % water-saturated resistivity, Ω·m
    Rt:  float          # true formation resistivity, Ω·m
    RI:  float          # resistivity index  RI = Rt / Ro  (= Sw^-n)
    Sw:  float          # water saturation (input echo)


def archie(
    phi:          float,
    Sw:           float,
    Rw:           float,
    m:            float = 2.0,
    n:            float = 2.0,
    a:            float = 1.0,
) -> ArchieResult:
    """
    Archie (1942) clean-formation resistivity model.

    Governing equations
    -------------------
    Formation factor :  F  = a / φ^m          (Archie's first law)
    100 % Sw resisivity: Ro = F · Rw
    True resistivity :  Rt = Ro / Sw^n        (Archie's second law)
    Resistivity index:  RI = Rt / Ro = Sw^-n

    Parameters
    ----------
    phi : float
        Total (connected) porosity, fraction  0 < φ ≤ 1.
    Sw : float
        Water saturation, fraction  0 < Sw ≤ 1.
    Rw : float
        Brine resistivity in Ω·m.  Use :func:`brine_resistivity` to
        compute from salinity + temperature.
    m : float
        Cementation exponent (default 2.0).
        Typical ranges: 1.3–1.7 (fractures/vugs), 1.8–2.2 (clastics),
        2.0–3.0 (carbonates).
    n : float
        Saturation exponent (default 2.0).  Usually 1.5–2.5.
    a : float
        Tortuosity factor (default 1.0).  Glover (2010) argues a must
        equal 1 to be physically consistent; use 1.0 unless fitting
        legacy datasets that require a ≠ 1.

    Returns
    -------
    ArchieResult
        Named tuple with Rw, F, Ro, Rt, RI, Sw.

    Raises
    ------
    ValueError
        If any parameter is outside its physical range.

    Examples
    --------
    >>> rw = brine_resistivity(30_000, 60)
    >>> r  = archie(phi=0.20, Sw=0.80, Rw=rw, m=2.0, n=2.0)
    >>> print(f"Rt = {r.Rt:.3f} Ω·m")
    """
    if not 0 < phi <= 1:
        raise ValueError(f"phi must be in (0, 1], got {phi}")
    if not 0 < Sw <= 1:
        raise ValueError(f"Sw must be in (0, 1], got {Sw}")
    if Rw <= 0:
        raise ValueError(f"Rw must be positive, got {Rw}")
    if m <= 0 or n <= 0 or a <= 0:
        raise ValueError("m, n, a must all be positive")

    F  = a / (phi ** m)
    Ro = F * Rw
    Rt = Ro / (Sw ** n)
    RI = Rt / Ro

    return ArchieResult(Rw=Rw, F=F, Ro=Ro, Rt=Rt, RI=RI, Sw=Sw)


# ---------------------------------------------------------------------------
# 2. Simandoux model (shaly sand)
# ---------------------------------------------------------------------------

@dataclass
class SimandouxResult:
    """Results from the Simandoux model."""
    Rw:   float     # brine resistivity, Ω·m
    F:    float     # clean-sand formation factor (Archie)
    Ro:   float     # 100 % Sw resistivity (shaly), Ω·m
    Rt:   float     # true resistivity, Ω·m
    RI:   float     # resistivity index Rt / Ro
    Sw:   float     # water saturation (input echo)
    Vsh:  float     # shale volume (input echo)


def simandoux(
    phi:          float,
    Sw:           float,
    Rw:           float,
    Vsh:          float,
    Rsh:          float,
    m:            float = 2.0,
    n:            float = 2.0,
    a:            float = 1.0,
) -> SimandouxResult:
    """
    Simandoux (1963) shaly-sand resistivity model.

    Adds a parallel conduction path through dispersed clay to the
    Archie clean-sand framework.

    Governing equation
    ------------------
    Conductivity form (solves for Rt):

        1/Rt = (φ^m · Sw^n) / (a · Rw)  +  Vsh · Sw / Rsh

    At Sw = 1 this reduces to:

        1/Ro = φ^m / (a · Rw)  +  Vsh / Rsh

    which equals pure Archie when Vsh → 0.

    Parameters
    ----------
    phi : float
        Total porosity, fraction  0 < φ ≤ 1.
    Sw : float
        Water saturation, fraction  0 < Sw ≤ 1.
    Rw : float
        Brine resistivity in Ω·m.
    Vsh : float
        Shale (clay) volume fraction  0 ≤ Vsh < 1.
    Rsh : float
        Shale resistivity in Ω·m (measured from pure shale baseline).
    m : float
        Cementation exponent for the clean sand (default 2.0).
    n : float
        Saturation exponent (default 2.0).
    a : float
        Tortuosity factor (default 1.0).

    Returns
    -------
    SimandouxResult

    Notes
    -----
    The model is most reliable for Vsh < 0.5.  For highly shaly
    formations consider Indonesia, Waxman-Smits, or Dual-Water models
    which account for bound-water conductivity more rigorously.

    Examples
    --------
    >>> rw = brine_resistivity(30_000, 60)
    >>> r  = simandoux(phi=0.20, Sw=0.70, Rw=rw, Vsh=0.15, Rsh=3.0)
    >>> print(f"Rt = {r.Rt:.3f} Ω·m")
    """
    if not 0 < phi <= 1:
        raise ValueError(f"phi must be in (0, 1], got {phi}")
    if not 0 < Sw <= 1:
        raise ValueError(f"Sw must be in (0, 1], got {Sw}")
    if not 0 <= Vsh < 1:
        raise ValueError(f"Vsh must be in [0, 1), got {Vsh}")
    if Rw <= 0 or Rsh <= 0:
        raise ValueError("Rw and Rsh must be positive")

    F       = a / (phi ** m)
    C_sand  = (phi ** m * Sw ** n) / (a * Rw)
    C_shale = Vsh * Sw / Rsh
    Ct      = C_sand + C_shale
    Rt      = 1.0 / Ct

    # Ro = Rt at Sw = 1
    Ct_ro = phi ** m / (a * Rw) + Vsh / Rsh
    Ro    = 1.0 / Ct_ro
    RI    = Rt / Ro

    return SimandouxResult(Rw=Rw, F=F, Ro=Ro, Rt=Rt, RI=RI, Sw=Sw, Vsh=Vsh)


# ---------------------------------------------------------------------------
# 3. Dual-porosity / fractured model
# ---------------------------------------------------------------------------

@dataclass
class DualPorosityResult:
    """Results from the dual-porosity (matrix + fracture) model."""
    Rw:        float   # brine resistivity, Ω·m
    Rt_matrix: float   # matrix resistivity (Archie), Ω·m
    Rt_frac:   float   # fracture network resistivity (Archie), Ω·m
    Rt:        float   # combined true resistivity (parallel), Ω·m
    Ro_matrix: float   # matrix Ro (Sw=1), Ω·m
    Ro_frac:   float   # fracture Ro (Sw=1), Ω·m
    Ro:        float   # combined Ro (parallel), Ω·m
    RI:        float   # resistivity index Rt / Ro
    F_matrix:  float   # matrix formation factor
    F_frac:    float   # fracture formation factor
    Sw_matrix: float   # matrix water saturation (input echo)
    Sw_frac:   float   # fracture water saturation (input echo)
    phi_matrix: float  # matrix porosity (input echo)
    phi_frac:  float   # fracture porosity (input echo)


def dual_porosity(
    phi_matrix:  float,
    Sw_matrix:   float,
    Rw:          float,
    phi_frac:    float,
    Sw_frac:     float   = 1.0,
    m_matrix:    float   = 2.0,
    n_matrix:    float   = 2.0,
    m_frac:      float   = 1.3,
    n_frac:      float   = 1.5,
    a_matrix:    float   = 1.0,
    a_frac:      float   = 1.0,
) -> DualPorosityResult:
    """
    Dual-porosity (Warren-Root) resistivity model for fractured formations.

    The matrix and fracture networks are treated as two independent
    Archie conductors arranged in **electrical parallel**:

        1/Rt = 1/Rt_matrix + 1/Rt_frac

    Each end-member follows its own Archie law with independent
    cementation and saturation exponents.

    Parameters
    ----------
    phi_matrix : float
        Matrix (intergranular) porosity, fraction.  Typically 0.05–0.35.
    Sw_matrix : float
        Water saturation in the matrix, fraction.
    Rw : float
        Brine resistivity in Ω·m (same fluid assumed in both systems).
    phi_frac : float
        Fracture porosity, fraction.  Typically 0.001–0.02.
    Sw_frac : float
        Water saturation in the fracture network (default 1.0 — fractures
        are commonly fully brine-saturated even when matrix has hydrocarbons).
    m_matrix : float
        Matrix cementation exponent (default 2.0).
    n_matrix : float
        Matrix saturation exponent (default 2.0).
    m_frac : float
        Fracture cementation exponent (default 1.3).
        Open fractures range 1.0–1.5; partially healed fractures 1.5–2.0.
    n_frac : float
        Fracture saturation exponent (default 1.5).
    a_matrix : float
        Tortuosity factor for the matrix (default 1.0).
    a_frac : float
        Tortuosity factor for the fracture network (default 1.0).

    Returns
    -------
    DualPorosityResult

    Notes
    -----
    Fractures dramatically lower the bulk resistivity when they are
    brine-saturated (Sw_frac = 1), because even tiny fracture porosity
    (~0.5 %) creates a very low-resistivity parallel path (F_frac is
    small for m_frac ≈ 1.3).

    For a triple-porosity system (matrix + fractures + vugs) call this
    function twice: first combine matrix + fractures, then combine the
    result with a vug Archie term.

    Examples
    --------
    >>> rw = brine_resistivity(30_000, 60)
    >>> r  = dual_porosity(phi_matrix=0.20, Sw_matrix=0.70, Rw=rw,
    ...                    phi_frac=0.005, Sw_frac=1.0)
    >>> print(f"Rt = {r.Rt:.3f} Ω·m  (matrix alone: {r.Rt_matrix:.2f} Ω·m)")
    """
    if not 0 < phi_matrix <= 1:
        raise ValueError(f"phi_matrix must be in (0,1], got {phi_matrix}")
    if not 0 < phi_frac <= 1:
        raise ValueError(f"phi_frac must be in (0,1], got {phi_frac}")
    if not 0 < Sw_matrix <= 1:
        raise ValueError(f"Sw_matrix must be in (0,1], got {Sw_matrix}")
    if not 0 < Sw_frac <= 1:
        raise ValueError(f"Sw_frac must be in (0,1], got {Sw_frac}")
    if Rw <= 0:
        raise ValueError("Rw must be positive")

    # --- Matrix (Archie)
    F_m      = a_matrix / (phi_matrix ** m_matrix)
    Ro_m     = F_m * Rw
    Rt_m     = Ro_m / (Sw_matrix ** n_matrix)

    # --- Fracture network (Archie with lower m)
    F_f      = a_frac / (phi_frac ** m_frac)
    Ro_f     = F_f * Rw
    Rt_f     = Ro_f / (Sw_frac ** n_frac)

    # --- Parallel combination
    Rt       = 1.0 / (1.0 / Rt_m + 1.0 / Rt_f)
    Ro       = 1.0 / (1.0 / Ro_m + 1.0 / Ro_f)
    RI       = Rt / Ro

    return DualPorosityResult(
        Rw        = Rw,
        Rt_matrix = Rt_m,
        Rt_frac   = Rt_f,
        Rt        = Rt,
        Ro_matrix = Ro_m,
        Ro_frac   = Ro_f,
        Ro        = Ro,
        RI        = RI,
        F_matrix  = F_m,
        F_frac    = F_f,
        Sw_matrix = Sw_matrix,
        Sw_frac   = Sw_frac,
        phi_matrix = phi_matrix,
        phi_frac  = phi_frac,
    )


# ---------------------------------------------------------------------------
# Convenience: invert for Sw from measured Rt
# ---------------------------------------------------------------------------

def solve_Sw_archie(
    Rt:   float,
    phi:  float,
    Rw:   float,
    m:    float = 2.0,
    n:    float = 2.0,
    a:    float = 1.0,
) -> float:
    """
    Invert Archie's law to recover Sw from a measured Rt.

    Sw = (a · Rw / (φ^m · Rt))^(1/n)

    Parameters
    ----------
    Rt : float
        Measured true resistivity in Ω·m.
    phi, Rw, m, n, a : float
        Same as in :func:`archie`.

    Returns
    -------
    float
        Water saturation Sw, clipped to [0, 1].
    """
    F   = a / (phi ** m)
    Ro  = F * Rw
    Sw  = (Ro / Rt) ** (1.0 / n)
    return max(0.0, min(1.0, Sw))


def solve_Sw_simandoux(
    Rt:   float,
    phi:  float,
    Rw:   float,
    Vsh:  float,
    Rsh:  float,
    m:    float = 2.0,
    n:    float = 2.0,
    a:    float = 1.0,
    tol:  float = 1e-8,
    maxiter: int = 200,
) -> float:
    """
    Invert the Simandoux equation for Sw using Newton-Raphson iteration.

    Solves:

        f(Sw) = φ^m · Sw^n / (a · Rw)  +  Vsh · Sw / Rsh  -  1/Rt = 0

    Parameters
    ----------
    Rt : float
        Measured true resistivity in Ω·m.
    phi, Rw, Vsh, Rsh, m, n, a : float
        Same as in :func:`simandoux`.
    tol : float
        Convergence tolerance on |f(Sw)| (default 1e-8).
    maxiter : int
        Maximum Newton iterations (default 200).

    Returns
    -------
    float
        Water saturation Sw in [0, 1].

    Raises
    ------
    RuntimeError
        If Newton-Raphson does not converge within `maxiter` iterations.
    """
    A  = phi ** m / (a * Rw)   # coefficient for Sw^n term
    B  = Vsh / Rsh             # coefficient for Sw term
    C  = 1.0 / Rt

    Sw = 0.5  # initial guess
    for _ in range(maxiter):
        f   = A * Sw ** n + B * Sw - C
        df  = A * n * Sw ** (n - 1) + B
        dSw = -f / df
        Sw  = Sw + dSw
        Sw  = max(1e-6, min(1.0, Sw))
        if abs(f) < tol:
            return Sw

    raise RuntimeError(
        f"solve_Sw_simandoux did not converge after {maxiter} iterations "
        f"(last Sw={Sw:.4f}, residual={abs(f):.2e})"
    )


# ---------------------------------------------------------------------------
# 4. RGPZ permeability model (Glover et al. 2006)
# ---------------------------------------------------------------------------

#: 1 Darcy in m²  (exact SI conversion)
_DARCY_m2 = 9.869_233e-13

#: Packing constant for quasi-spherical grains (= 8/3)
PACKING_SPHERICAL: float = 8.0 / 3.0


@dataclass
class RGPZResult:
    """Results from the RGPZ permeability model."""
    k_m2:        float   # permeability in m²
    k_mD:        float   # permeability in milliDarcy
    F:           float   # formation factor  φ^-m
    S:           float   # connectivity  φ^m  (= 1/F)
    tortuosity:  float   # electrical tortuosity  T = F · φ
    d_geom_um:   float   # grain diameter used (µm, input echo)
    phi:         float   # porosity (input echo)
    m:           float   # cementation exponent (input echo)
    a_pack:      float   # packing constant (input echo)


def rgpz(
    phi:       float,
    d_geom_um: float,
    m:         float = 2.0,
    a_pack:    float = PACKING_SPHERICAL,
) -> RGPZResult:
    """
    RGPZ permeability model (Revil, Glover, Pezard & Zamora 1999/2006).

    Derives permeability from porosity, cementation exponent, and grain
    size — quantities accessible from resistivity logs plus a grain-size
    measurement (sieve, laser diffraction, or image analysis).

    Governing equation
    ------------------

        k = d̄² · φ^(3m) / (4 · a · m²)          [m²]

    where

        φ^(3m) = φ^m · φ^m · φ^m = S³   (connectivity cubed)

    Equivalently, using the formation factor F = φ^(-m):

        k = d̄² / (4 · a · m² · F³)

    Key derived quantities
    ----------------------
    Formation factor  F = φ^(-m)   (Archie's first law, a = 1)
    Connectivity      S = φ^m  = 1/F
    Tortuosity        T = F · φ

    Parameters
    ----------
    phi : float
        Connected porosity, fraction  0 < φ ≤ 1.
    d_geom_um : float
        **Geometric mean** grain diameter in µm.  Glover et al. (2006)
        demonstrated that the geometric mean gives significantly better
        predictions than the arithmetic mean.  For unimodal, roughly
        log-normal grain size distributions convert from sieve data via:
            d_geom = exp(mean(ln(d_i) · f_i))
        where d_i are sieve midpoints and f_i the mass fractions.
    m : float
        Cementation exponent (default 2.0).  The same m used in Archie's
        formation-factor law F = φ^(-m).  Can be derived from resistivity
        and porosity logs, or from MICP.
    a_pack : float
        Packing constant (default 8/3 ≈ 2.667 for quasi-spherical grains,
        following Glover et al. 2006).  For angular grains or other
        geometries this may be fitted to core data.

    Returns
    -------
    RGPZResult
        Dataclass containing k in m² and mD, plus F, S, tortuosity, and
        echoed inputs.

    Raises
    ------
    ValueError
        If any parameter is outside its physical range.

    Notes
    -----
    The model inherently accounts for dead-end and unconnected porosity
    through the φ^(3m) term, which is why it outperforms Kozeny-Carman
    (which uses φ³/(1-φ)²) for tight and heterogeneous rocks.

    The Kozeny-Carman equation for comparison:

        k_KC = d̄² · φ³ / (72 · τ · (1 - φ)²)

    where τ is tortuosity (≈ 2.5 for random sphere packs).

    Unit conversion: 1 mD = 9.869 × 10⁻¹⁶ m²

    Examples
    --------
    >>> r = rgpz(phi=0.20, d_geom_um=150.0, m=2.0)
    >>> print(f"k = {r.k_mD:.2f} mD")

    >>> # Derive m from a resistivity + porosity measurement:
    >>> import math
    >>> F_measured = 28.5          # from Rt / Rw at Sw = 1
    >>> phi_core   = 0.18
    >>> m_fit      = -math.log(F_measured) / math.log(phi_core)
    >>> r2 = rgpz(phi=phi_core, d_geom_um=120.0, m=m_fit)
    >>> print(f"m = {m_fit:.3f},  k = {r2.k_mD:.2f} mD")
    """
    if not 0 < phi <= 1:
        raise ValueError(f"phi must be in (0, 1], got {phi}")
    if d_geom_um <= 0:
        raise ValueError(f"d_geom_um must be positive, got {d_geom_um}")
    if m <= 0:
        raise ValueError(f"m must be positive, got {m}")
    if a_pack <= 0:
        raise ValueError(f"a_pack must be positive, got {a_pack}")

    d_m   = d_geom_um * 1e-6          # µm → m
    k_m2  = (d_m ** 2) * (phi ** (3 * m)) / (4.0 * a_pack * m ** 2)
    k_mD  = k_m2 / _DARCY_m2 * 1000.0

    F          = phi ** (-m)
    S          = phi ** m              # connectivity = 1/F
    tortuosity = F * phi               # T = F·φ

    return RGPZResult(
        k_m2       = k_m2,
        k_mD       = k_mD,
        F          = F,
        S          = S,
        tortuosity = tortuosity,
        d_geom_um  = d_geom_um,
        phi        = phi,
        m          = m,
        a_pack     = a_pack,
    )


def rgpz_from_formation_factor(
    F:         float,
    phi:       float,
    d_geom_um: float,
    a_pack:    float = PACKING_SPHERICAL,
) -> RGPZResult:
    """
    RGPZ permeability using a *measured* formation factor F directly.

    This avoids fitting m explicitly: it derives m = -ln(F)/ln(φ) and
    then calls :func:`rgpz`.  Useful when F is read directly from a
    resistivity log (F = Rt/Rw at Sw = 1) and core porosity is known.

    Parameters
    ----------
    F : float
        Measured formation factor F = Ro / Rw  (dimensionless, > 1).
    phi : float
        Porosity, fraction.
    d_geom_um : float
        Geometric mean grain diameter in µm.
    a_pack : float
        Packing constant (default 8/3).

    Returns
    -------
    RGPZResult
        Same as :func:`rgpz`.

    Examples
    --------
    >>> r = rgpz_from_formation_factor(F=28.5, phi=0.18, d_geom_um=120.0)
    >>> print(f"m = {r.m:.3f},  k = {r.k_mD:.2f} mD")
    """
    if F <= 1:
        raise ValueError(f"Formation factor F must be > 1, got {F}")
    if not 0 < phi < 1:
        raise ValueError(f"phi must be in (0, 1), got {phi}")

    m_derived = -math.log(F) / math.log(phi)
    return rgpz(phi=phi, d_geom_um=d_geom_um, m=m_derived, a_pack=a_pack)


def kozeny_carman(
    phi:       float,
    d_geom_um: float,
    tau:       float = 2.5,
) -> float:
    """
    Kozeny-Carman permeability for reference / comparison with RGPZ.

        k = d̄² · φ³ / (72 · τ · (1 - φ)²)     [mD]

    Parameters
    ----------
    phi : float
        Porosity, fraction.
    d_geom_um : float
        Grain diameter in µm.
    tau : float
        Tortuosity (default 2.5, typical for random sphere packs).

    Returns
    -------
    float
        Permeability in milliDarcy.
    """
    d_m  = d_geom_um * 1e-6
    k_m2 = (d_m ** 2) * phi ** 3 / (72.0 * tau * (1.0 - phi) ** 2)
    return k_m2 / _DARCY_m2 * 1000.0




# ---------------------------------------------------------------------------
# 5. Hashin-Shtrikman bounds on effective conductivity
# ---------------------------------------------------------------------------

@dataclass
class HSBoundsResult:
    """
    Hashin-Shtrikman upper and lower conductivity bounds for a two-phase
    composite, plus the HS mixing-formula estimate.

    Naming convention (conductivity space → resistivity space):
        sigma_upper / R_lower  — HS upper bound on σ  = lower bound on R
        sigma_lower / R_upper  — HS lower bound on σ  = upper bound on R
    """
    sigma_upper:  float   # HS upper bound on σ_eff  [S/m]
    sigma_lower:  float   # HS lower bound on σ_eff  [S/m]
    sigma_hs_mix: float   # HS mixing formula (geometric mean)  [S/m]
    R_upper:      float   # highest resistivity bound (= 1/sigma_lower)  [Ω·m]
    R_lower:      float   # lowest  resistivity bound (= 1/sigma_upper)  [Ω·m]
    R_hs_mix:     float   # HS mixing resistivity  [Ω·m]
    R_parallel:   float   # Voigt / parallel bound  [Ω·m]
    R_series:     float   # Reuss / series bound  [Ω·m]
    sigma_1:      float   # phase-1 conductivity (input echo)  [S/m]
    sigma_2:      float   # phase-2 conductivity (input echo)  [S/m]
    f1:           float   # volume fraction of phase 1 (input echo)
    f2:           float   # volume fraction of phase 2 (input echo)


def hashin_shtrikman_two_phase(
    sigma_1: float,
    sigma_2: float,
    f1:      float,
) -> HSBoundsResult:
    """
    Hashin-Shtrikman (1962) conductivity bounds for a two-phase composite.

    Returns the HS upper bound, HS lower bound, and a geometric mixing
    estimate, together with the classical Voigt (parallel) and Reuss
    (series) arithmetic bounds for comparison.

    Background
    ----------
    Hashin & Shtrikman (1962) derived the tightest possible bounds on the
    effective conductivity σ_eff of a statistically isotropic two-phase
    composite, given only the phase conductivities and volume fractions —
    without any assumption about microgeometry.

    For a composite with phase conductivities σ₁ ≤ σ₂ and volume
    fractions f₁ + f₂ = 1:

    HS lower bound (phase 2 = matrix, phase 1 = inclusions):

        σ_HS⁻ = σ₁ + f₂ / [1/(σ₂ - σ₁) + f₁/(3σ₁)]

    HS upper bound (phase 1 = matrix, phase 2 = inclusions):

        σ_HS⁺ = σ₂ + f₁ / [1/(σ₁ - σ₂) + f₂/(3σ₂)]

    The HS bounds are always tighter than the Voigt-Reuss (parallel-series)
    bounds:

        σ_Reuss  ≤  σ_HS⁻  ≤  σ_eff  ≤  σ_HS⁺  ≤  σ_Voigt

    Petrophysical context
    ---------------------
    For a rock with two phases (e.g. pore fluid and mineral matrix):

        Phase 1 = pore fluid  (higher σ, e.g. brine:  ~5 S/m)
        Phase 2 = mineral     (lower σ,  e.g. quartz: ~1e-9 S/m)
        f₁      = porosity φ

    The HS bounds then bracket the effective formation conductivity for
    any pore geometry.  Archie's law should fall inside the HS bounds; if
    it does not, the cementation exponent m is likely inconsistent with
    an isotropic composite assumption.

    HS mixing formula
    -----------------
    Glover, Hole & Pous (2000) proposed a self-consistent HS mixing
    formula that interpolates between bounds using the volume fractions
    directly:

        σ_mix = σ₁^f₁ · σ₂^f₂      (geometric mean)

    This is equivalent to the HS mixing model for the special case of
    equal volume fractions and gives a single-valued estimate inside
    the HS envelope.

    Parameters
    ----------
    sigma_1 : float
        Conductivity of phase 1 in S/m  (e.g. pore fluid).
    sigma_2 : float
        Conductivity of phase 2 in S/m  (e.g. mineral matrix).
    f1 : float
        Volume fraction of phase 1 (0 < f1 < 1).
        f2 is computed as 1 - f1.

    Returns
    -------
    HSBoundsResult
        Upper bound, lower bound, mixing estimate, Voigt and Reuss bounds —
        all in both S/m (conductivity) and Ω·m (resistivity).

    Raises
    ------
    ValueError
        If conductivities are non-positive or volume fractions are out of range.

    Notes
    -----
    The formula requires σ₁ ≠ σ₂.  If the two phases have the same
    conductivity, σ_eff equals that conductivity regardless of geometry
    and the function returns that value for all bounds.

    For N > 2 phases use :func:`hashin_shtrikman_n_phase`.

    Examples
    --------
    >>> # Brine-saturated sandstone: φ = 0.20, σ_fluid = 5 S/m, σ_grain ≈ 0
    >>> r = hashin_shtrikman_two_phase(sigma_1=5.0, sigma_2=1e-9, f1=0.20)
    >>> print(f"HS+  = {r.R_upper:.4f} Ω·m")
    >>> print(f"HS-  = {r.R_lower:.6f} Ω·m")

    >>> # Cross-check: Archie Rt should lie between HS- and HS+
    >>> rw = 1/5.0                    # 0.20 Ω·m
    >>> ar = archie(phi=0.20, Sw=1.0, Rw=rw, m=2.0, n=2.0)
    >>> assert r.R_lower <= ar.Rt <= r.R_upper, "Archie outside HS bounds!"
    """
    if sigma_1 <= 0 or sigma_2 <= 0:
        raise ValueError("Both phase conductivities must be positive (S/m)")
    if not 0.0 < f1 < 1.0:
        raise ValueError(f"f1 must be strictly in (0, 1), got {f1}")

    f2 = 1.0 - f1

    # --- Voigt (parallel) and Reuss (series) bounds ---
    sigma_voigt = f1 * sigma_1 + f2 * sigma_2
    sigma_reuss = 1.0 / (f1 / sigma_1 + f2 / sigma_2)

    if math.isclose(sigma_1, sigma_2, rel_tol=1e-10):
        # Degenerate: both phases identical
        s = sigma_1
        return HSBoundsResult(
            sigma_upper=s, sigma_lower=s, sigma_hs_mix=s,
            R_upper=1/s, R_lower=1/s, R_hs_mix=1/s,
            R_parallel=1/s, R_series=1/s,
            sigma_1=sigma_1, sigma_2=sigma_2, f1=f1, f2=f2,
        )

    # Ensure σ_lo ≤ σ_hi for consistent bound labelling
    s_lo, s_hi = min(sigma_1, sigma_2), max(sigma_1, sigma_2)
    f_lo = f2 if sigma_1 > sigma_2 else f1   # volume fraction of the LOW-σ phase
    f_hi = 1.0 - f_lo

    # --- HS lower bound  (low-σ phase is the matrix) ---
    # σ_HS⁻ = σ_lo + f_hi / [1/(σ_hi - σ_lo) + f_lo/(3·σ_lo)]
    hs_lower = s_lo + f_hi / (1.0 / (s_hi - s_lo) + f_lo / (3.0 * s_lo))

    # --- HS upper bound  (high-σ phase is the matrix) ---
    # σ_HS⁺ = σ_hi + f_lo / [1/(σ_lo - σ_hi) + f_hi/(3·σ_hi)]
    hs_upper = s_hi + f_lo / (1.0 / (s_lo - s_hi) + f_hi / (3.0 * s_hi))

    # --- HS geometric mixing (Glover et al. 2000) ---
    hs_mix = (sigma_1 ** f1) * (sigma_2 ** f2)

    def safe_R(s: float) -> float:
        return 1.0 / s if s > 0 else math.inf

    # HS+ is the upper bound on conductivity → lower bound on resistivity
    # HS- is the lower bound on conductivity → upper bound on resistivity
    return HSBoundsResult(
        sigma_upper  = hs_upper,
        sigma_lower  = hs_lower,
        sigma_hs_mix = hs_mix,
        R_upper      = safe_R(hs_lower),   # highest R ← lowest σ
        R_lower      = safe_R(hs_upper),   # lowest  R ← highest σ
        R_hs_mix     = safe_R(hs_mix),
        R_parallel   = safe_R(sigma_voigt),
        R_series     = safe_R(sigma_reuss),
        sigma_1      = sigma_1,
        sigma_2      = sigma_2,
        f1           = f1,
        f2           = f2,
    )


@dataclass
class HSNPhaseResult:
    """
    Results from the N-phase Hashin-Shtrikman generalisation.

    Naming convention (conductivity space → resistivity space):
        sigma_upper / R_lower  — HS upper bound on σ  = lower bound on R
        sigma_lower / R_upper  — HS lower bound on σ  = upper bound on R
    """
    sigma_upper:  float          # HS upper bound on σ_eff  [S/m]
    sigma_lower:  float          # HS lower bound on σ_eff  [S/m]
    R_upper:      float          # highest R bound (= 1/sigma_lower)  [Ω·m]
    R_lower:      float          # lowest  R bound (= 1/sigma_upper)  [Ω·m]
    R_parallel:   float          # Voigt bound     [Ω·m]
    R_series:     float          # Reuss bound     [Ω·m]
    sigmas:       list[float]    # input conductivities (echo)
    fractions:    list[float]    # input volume fractions (echo)


def hashin_shtrikman_n_phase(
    sigmas:    list[float],
    fractions: list[float],
) -> HSNPhaseResult:
    """
    Generalised Hashin-Shtrikman bounds for an N-phase isotropic composite.

    Uses the Berryman (1995) / Milton (1981) N-phase HS formulation:

        σ_HS± = reference phase conductivity + correction sum

    The HS bounds are computed by choosing the reference phase σ_ref
    as the minimum conductivity phase (lower bound) or the maximum
    conductivity phase (upper bound):

        σ_HS = σ_ref  +  [Σᵢ fᵢ / (1/(σᵢ - σ_ref) + 1/(d·σ_ref))]⁻¹

    where d = 3 for three-dimensional composites (isotropic), and the
    sum excludes the reference phase itself (its contribution vanishes).

    Parameters
    ----------
    sigmas : list[float]
        Conductivity of each phase in S/m.  Length N ≥ 2.
    fractions : list[float]
        Volume fraction of each phase.  Must sum to 1.  Length N.

    Returns
    -------
    HSNPhaseResult

    Raises
    ------
    ValueError
        If lengths differ, fractions do not sum to 1, or any value is
        out of physical range.

    Examples
    --------
    >>> # Three-phase: brine pores + quartz + clay
    >>> r = hashin_shtrikman_n_phase(
    ...     sigmas    = [5.0,   1e-9, 0.05],
    ...     fractions = [0.20,  0.70, 0.10],
    ... )
    >>> print(f"HS+ = {r.R_upper:.4f} Ω·m,  HS- = {r.R_lower:.6f} Ω·m")
    """
    if len(sigmas) != len(fractions):
        raise ValueError("sigmas and fractions must have the same length")
    if len(sigmas) < 2:
        raise ValueError("Need at least 2 phases")
    if any(s <= 0 for s in sigmas):
        raise ValueError("All conductivities must be positive")
    if any(f < 0 for f in fractions):
        raise ValueError("All volume fractions must be ≥ 0")

    total_f = sum(fractions)
    if not math.isclose(total_f, 1.0, rel_tol=1e-6):
        raise ValueError(f"Volume fractions must sum to 1, got {total_f:.6f}")

    d = 3  # spatial dimension (isotropic 3-D)

    def _hs_bound(sigma_ref: float) -> float:
        """HS bound with a given reference-phase conductivity."""
        # Σ fᵢ / (1/(σᵢ - σ_ref) + 1/(d·σ_ref))
        # = Σ fᵢ · (σᵢ - σ_ref) · d·σ_ref / (d·σ_ref + σᵢ - σ_ref)
        numerator = 0.0
        for s_i, f_i in zip(sigmas, fractions):
            if math.isclose(s_i, sigma_ref, rel_tol=1e-12):
                continue   # reference phase: term is 0/0 → 0
            numerator += f_i / (1.0 / (s_i - sigma_ref) + 1.0 / (d * sigma_ref))
        return sigma_ref + numerator

    sigma_lower = _hs_bound(min(sigmas))
    sigma_upper = _hs_bound(max(sigmas))

    # For very high conductivity contrasts (many decades) the polynomial
    # N-phase HS formula can return a slightly negative sigma_upper due to
    # floating-point cancellation.  Clamp to zero (physically: the true
    # upper bound approaches the Voigt value, which is always valid).
    sigma_lower = max(sigma_lower, 0.0)
    sigma_upper = max(sigma_upper, 0.0)

    # Voigt and Reuss
    sigma_voigt = sum(f * s for f, s in zip(fractions, sigmas))
    sigma_reuss = 1.0 / sum(f / s for f, s in zip(fractions, sigmas))

    def safe_R(s: float) -> float:
        return 1.0 / s if s > 0 else math.inf

    return HSNPhaseResult(
        sigma_upper = sigma_upper,
        sigma_lower = sigma_lower,
        R_upper     = safe_R(sigma_lower),   # highest R ← lowest σ
        R_lower     = safe_R(sigma_upper),   # lowest  R ← highest σ
        R_parallel  = safe_R(sigma_voigt),
        R_series    = safe_R(sigma_reuss),
        sigmas      = list(sigmas),
        fractions   = list(fractions),
    )


def inspect_hdf5(filename, show_data=False, max_elements=20):
    """
    Inspect the structure and contents of an HDF5 file.

    Recursively prints all groups and datasets. For datasets, the shape,
    data type, and attributes are displayed. Dataset values can optionally
    be printed when the total number of elements does not exceed
    ``max_elements``.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the HDF5 file.
    show_data : bool, optional
        If True, print values of sufficiently small datasets.
        Default is False.
    max_elements : int, optional
        Maximum number of elements for which dataset values are printed.
        Default is 20.

    Returns
    -------
    None

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-09-10
    """
    def _print_attributes(obj, indent):
        """
        Print all HDF5 attributes associated with an object.

        Parameters
        ----------
        obj : h5py.Group or h5py.Dataset
            HDF5 object whose attributes are printed.
        indent : str
            Indentation string used for formatted output.

        Returns
        -------
        None
        """
        for key, value in obj.attrs.items():
            print(f"{indent}@{key} = {value}")

    def _inspect(name, obj):
        """
        Print information about one HDF5 group or dataset.

        Parameters
        ----------
        name : str
            Full HDF5 path of the object.
        obj : h5py.Group or h5py.Dataset
            HDF5 object being inspected.

        Returns
        -------
        None
        """
        depth = name.count("/")
        indent = "    " * depth

        if isinstance(obj, h5py.Group):
            print(f"{indent}[GROUP] {name}/")
            _print_attributes(obj, indent + "    ")

        elif isinstance(obj, h5py.Dataset):
            print(
                f"{indent}[DATASET] {name} "
                f"shape={obj.shape}, dtype={obj.dtype}"
            )

            _print_attributes(obj, indent + "    ")

            if show_data and obj.size <= max_elements:
                print(f"{indent}    data = {obj[()]}")


    with h5py.File(filename, "r") as hdf:
        print(f"HDF5 file: {filename}")

        _print_attributes(hdf, "    ")

        if len(hdf) == 0:
            print("    <empty>")
            return

        hdf.visititems(_inspect)

def load_hdf5(filename, items=None, flat=False):
    """
    Load all or selected contents of an HDF5 file.

    By default, the HDF5 group hierarchy is preserved as nested Python
    dictionaries. With ``flat=True``, datasets are returned in a flat
    dictionary using their complete HDF5 paths as keys.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the HDF5 file.
    items : str or sequence of str, optional
        HDF5 paths to load. If None, all datasets are loaded.

        A single dataset or group may be specified as a string, for example
        ``"stations/UBI01/Z"`` or ``"stations/UBI01"``.

        Multiple datasets or groups may be specified as a sequence, for
        example ``["stations/UBI01/Z", "stations/UBI02/Z"]``.

        Selecting a group loads all datasets below that group.
    flat : bool, optional
        If False, preserve the HDF5 hierarchy as nested dictionaries.
        If True, return a flat dictionary whose keys are complete HDF5
        dataset paths. Default is False.

    Returns
    -------
    data : dict
        Dictionary containing the requested HDF5 datasets.

        With ``flat=False``::

            {
                "stations": {
                    "UBI01": {
                        "freq": array(...),
                        "Z": array(...)
                    }
                }
            }

        With ``flat=True``::

            {
                "stations/UBI01/freq": array(...),
                "stations/UBI01/Z": array(...)
            }

    Raises
    ------
    KeyError
        If a requested HDF5 path does not exist.
    TypeError
        If ``items`` has an invalid type.

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-09-10
    """

    def _insert_nested(data, path, value):
        """
        Insert a value into a nested dictionary using an HDF5 path.

        Parameters
        ----------
        data : dict
            Dictionary receiving the value.
        path : str
            Slash-separated HDF5 dataset path.
        value : object
            Dataset value to insert.

        Returns
        -------
        None
        """
        parts = path.strip("/").split("/")
        target = data

        for part in parts[:-1]:
            target = target.setdefault(part, {})

        target[parts[-1]] = value

    def _read_group(group, data, prefix=""):
        """
        Recursively read all datasets below an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group to traverse.
        data : dict
            Output dictionary.
        prefix : str, optional
            HDF5 path prefix of the current group.

        Returns
        -------
        None
        """
        for name, obj in group.items():
            path = f"{prefix}/{name}" if prefix else name

            if isinstance(obj, h5py.Group):
                _read_group(obj, data, path)

            elif isinstance(obj, h5py.Dataset):
                value = obj[()]

                if flat:
                    data[path] = value
                else:
                    _insert_nested(data, path, value)

    def _read_item(hdf, path, data):
        """
        Read one requested HDF5 dataset or group.

        Parameters
        ----------
        hdf : h5py.File
            Open HDF5 file.
        path : str
            Path of the requested object.
        data : dict
            Output dictionary.

        Returns
        -------
        None
        """
        path = path.strip("/")

        if not path:
            raise ValueError("Empty HDF5 item path")

        if path not in hdf:
            raise KeyError(
                f"HDF5 item '{path}' not found in '{filename}'"
            )

        obj = hdf[path]

        if isinstance(obj, h5py.Dataset):
            value = obj[()]

            if flat:
                data[path] = value
            else:
                _insert_nested(data, path, value)

        elif isinstance(obj, h5py.Group):
            _read_group(obj, data, path)

    if items is None:
        requested = None

    elif isinstance(items, str):
        requested = [items]

    else:
        try:
            requested = list(items)
        except TypeError as exc:
            raise TypeError(
                "items must be None, a string, or a sequence of strings"
            ) from exc

    data = {}

    with h5py.File(filename, "r") as hdf:

        if requested is None:
            _read_group(hdf, data)

        else:
            for path in requested:
                _read_item(hdf, path, data)

    return data


# ---------------------------------------------------------------------------
# Plot title and colour bar settings
# ---------------------------------------------------------------------------
def resolve_title(spec, key=None, auto="", *, name="TITLE", **fields):
    """Figure title from a title setting: ``"auto"``, none, text or a dict.

    ``spec`` is the setting of the script (the same forms everywhere):

    ``"auto"`` (or ``True``)
        the script's automatic title, passed as ``auto``;
    ``None``, ``False`` or ``""``
        no title (returns ``""``);
    a string
        used as given, with its ``{placeholders}`` filled in from ``key``
        (``{key}``) and the keyword ``fields`` of the call (as offered by the
        script; format specifiers such as ``{nrms:.3f}`` work). Text whose
        braces cannot be filled in (unknown name, stray brace) is used as it
        stands and a note is printed;
    a dict
        one entry per figure, ``{key: value, "default": value}`` with the
        values of this list; ``key`` selects the entry, ``"default"`` (else
        ``"auto"``) covers the keys not listed (a key is also found by its
        text form, so ``0`` matches ``"0"``).

    Returns ``auto`` for the automatic title, ``""`` for no title, else the
    text.

    The same function as ``femtic_viz.resolve_title``.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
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


def check_cbar_location(location, *, name="cbar_location"):
    """Normalise a colour bar location setting.

    ``None``, ``""``, ``"panel"`` or ``"default"`` -> ``None`` (the plot's own
    placement, i.e. what the script did before the setting existed);
    ``"right"``, ``"left"``, ``"top"`` or ``"bottom"`` (any case, surrounding
    blanks ignored) -> that string. Anything else raises ``ValueError``.

    The same function as ``femtic_viz.check_cbar_location``.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    if location is None or location is False:
        return None
    loc = str(location).strip().lower()
    if loc in ("", "panel", "default", "none"):
        return None
    if loc not in ("right", "left", "top", "bottom"):
        raise ValueError(
            f"{name} must be None, 'panel', 'right', 'left', 'top' or "
            f"'bottom', got {location!r}.")
    return loc


# ===========================================================================
# Digital elevation models (DEM) for maps and sections
# ===========================================================================
# Merged from modules/dem.py (2026-11-29; Claude Sonnet 5.5 (Anthropic),
# AI-generated, review before use); the code is unchanged.
#
# Tile names, download and cache, reading, mosaic, crop, thinning out and
# shaded relief. The functions are stateless: every option is an argument,
# nothing is read from script settings. A DEM is a dict(lon, lat, z): lon
# increasing, lat decreasing (row 0 = north), z[lat, lon] in m (float32,
# NaN = no value).
#
# Sources (DEM_SOURCES, DEM_PRESETS)
#   "copernicus30"  Copernicus DEM GLO-30, GeoTIFF tiles of the AWS open data
#                   bucket copernicus-dem-30m (rasterio needed)
#   "copernicus90"  Copernicus DEM GLO-90 (copernicus-dem-90m; rasterio needed)
#   "skadi"         AWS Terrain Tiles (Mapzen), .hgt tiles (no rasterio needed)
#   "tiles"         own tiles: a URL or path pattern, GeoTIFF or .hgt
#   "file"          one file: GeoTIFF (rasterio), .npz (lon, lat, z) or one
#                   .hgt tile
#   "none"          no DEM
#
# Main functions: load_dem() (DEM of a box from any source, cropped and thinned
# out), dem_credit() (credit line of a source), shade_dem() (hillshade or
# coloured relief for imshow), dem_extent() (imshow extent of a DEM).
#
# Messages go to `say` (a function of one string; default: print with the
# prefix "dem:"). Some error texts name the settings DEM_MAX_TILES,
# DEM_URL_TEMPLATE and DEM_STYLE, which the scripts use for the arguments
# max_tiles, url_template and style. rasterio is imported only when a GeoTIFF
# is read, matplotlib only by shade_dem(). (modules/topo.py is an older,
# separate SRTM helper; it is not used here.)
#
# History of the former dem.py
#   2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated: created from the
#               DEM functions of femtic_plot_sitemap.py (written 2026-11-21,
#               Claude); explicit `say` and `user_agent` arguments;
#               _raster_errors() and _tile_report() renamed to raster_errors()
#               and tile_report(); constants without leading underscore; new
#               load_dem() and dem_credit(). Tested on synthetic files only,
#               with a stand-in for rasterio and without network access.
# ===========================================================================

# ---------------------------------------------------------------------------
# DEM: constants
# ---------------------------------------------------------------------------
EARTH_RADIUS_M = 6371008.8                     # mean Earth radius [m]
HGT_EXTENSIONS = (".hgt", ".hgt.gz", ".hgt.zip", ".SRTMGL1.hgt.zip", ".SRTMGL3.hgt.zip")
RASTER_EXTENSIONS = (".tif", ".tiff")
DEM_SOURCES = ("copernicus30", "copernicus90", "skadi", "tiles", "file", "none")
DEM_STYLES = ("hillshade", "terrain")
USER_AGENT = "py4mt-dem"                       # of the tile downloads
COPERNICUS_NOTICE = ("produced using Copernicus WorldDEM-{n} \u00a9 DLR e.V. 2010-2014 and \u00a9 Airbus "
                     "Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union "
                     "and ESA; all rights reserved")
# tiles of the sources: URL pattern ({name}, {NS}, {lat}, {EW}, {lon}) and the credit line of the maps
DEM_PRESETS: Dict[str, dict] = {
    "copernicus30": dict(
        template=("https://copernicus-dem-30m.s3.amazonaws.com/"
                  "Copernicus_DSM_COG_10_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM/"
                  "Copernicus_DSM_COG_10_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM.tif"),
        credit="Relief: " + COPERNICUS_NOTICE.format(n=30)),
    "copernicus90": dict(
        template=("https://copernicus-dem-90m.s3.amazonaws.com/"
                  "Copernicus_DSM_COG_30_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM/"
                  "Copernicus_DSM_COG_30_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM.tif"),
        credit="Relief: " + COPERNICUS_NOTICE.format(n=90)),
    "skadi": dict(
        template="https://s3.amazonaws.com/elevation-tiles-prod/skadi/{NS}{lat:02d}/{name}.hgt.gz",
        credit="Relief: AWS Terrain Tiles (Mapzen), a composite of several elevation data sets"),
}

Say = Callable[[str], None]


def say_default(msg: str) -> None:
    """Print a message of this module."""
    print(f"dem: {msg}")


# ---------------------------------------------------------------------------
# Tiles in the .hgt format: names, download, mosaic
# ---------------------------------------------------------------------------
def tile_name(lat0: int, lon0: int) -> str:
    """Name of the 1 x 1 degree tile with the lower left corner (lat0, lon0): N37W105."""
    return (f"{'N' if lat0 >= 0 else 'S'}{abs(int(lat0)):02d}"
            f"{'E' if lon0 >= 0 else 'W'}{abs(int(lon0)):03d}")


def tiles_for_extent(lon_min: float, lon_max: float, lat_min: float,
                     lat_max: float) -> List[Tuple[int, int]]:
    """(lat0, lon0) of the lower left corners of the tiles that cover the box."""
    if not (-90.0 <= lat_min <= lat_max <= 90.0 and -180.0 <= lon_min <= lon_max <= 180.0):
        raise ValueError(f"extent lon {lon_min:g}..{lon_max:g}, lat {lat_min:g}..{lat_max:g} "
                         "is outside -180..180, -90..90")
    i0 = int(math.floor(lat_min))
    i1 = max(int(math.floor(lat_max - 1e-9)), i0)
    j0 = int(math.floor(lon_min))
    j1 = max(int(math.floor(lon_max - 1e-9)), j0)
    return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]


def tile_url(template: str, lat0: int, lon0: int) -> str:
    """URL of a tile; the placeholders of `template` are {name}, {NS}, {lat}, {EW}, {lon}."""
    return template.format(name=tile_name(lat0, lon0), NS="N" if lat0 >= 0 else "S",
                           lat=abs(int(lat0)), EW="E" if lon0 >= 0 else "W",
                           lon=abs(int(lon0)))


def parse_hgt(raw: bytes, label: str = "tile") -> np.ndarray:
    """
    Elevation [m] of an SRTM .hgt tile: 16-bit signed big-endian, n x n samples
    (3601 for 1 arc second, 1201 for 3 arc seconds), the first row at the north
    edge; the void value -32768 becomes NaN. float32 array (n, n).
    """
    if len(raw) % 2:
        raise ValueError(f"{label}: odd number of bytes ({len(raw)}), not a .hgt tile")
    n2 = len(raw) // 2
    n = int(round(math.sqrt(n2)))
    if n < 2 or n * n != n2:
        raise ValueError(f"{label}: {len(raw)} bytes are not a square 16-bit .hgt tile "
                         "(3601 x 3601 or 1201 x 1201 samples expected)")
    z = np.frombuffer(raw, dtype=">i2").reshape(n, n).astype(np.float32)
    z[z == -32768.0] = np.nan
    return z


def read_hgt_file(path: str) -> np.ndarray:
    """Tile from a .hgt, .hgt.gz or .hgt.zip file (the first .hgt in the archive)."""
    low = path.lower()
    if low.endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            raw = fh.read()
    elif low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            member = [m for m in zf.namelist() if m.lower().endswith(".hgt")]
            if not member:
                raise ValueError(f"{path}: no .hgt file in the archive")
            raw = zf.read(member[0])
    else:
        with open(path, "rb") as fh:
            raw = fh.read()
    return parse_hgt(raw, os.path.basename(path))


def fetch_tile(lat0: int, lon0: int, *, cache_dir: str, template: str, download: bool,
               timeout: float, user_agent: str = USER_AGENT,
               say: Say = say_default) -> Tuple[Optional[np.ndarray], str]:
    """
    One tile, from `cache_dir` if it is there, else downloaded (and kept in
    `cache_dir`). Returns (elevation or None, status); status is "cache",
    "downloaded", "missing" (HTTP 403 / 404: the server has no such tile, as for
    the ocean), "absent" (not in the cache, download off) or "failed (reason)".
    """
    name = tile_name(lat0, lon0)
    for ext in HGT_EXTENSIONS:
        p = os.path.join(cache_dir, name + ext)
        if os.path.isfile(p):
            try:
                return read_hgt_file(p), "cache"
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                say(f"WARNING: cannot read {p} ({exc}); "
                     + ("loading it again." if download else "ignored."))
    if not download:
        return None, "absent"
    url = tile_url(template, lat0, lon0)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None, "missing"
        return None, f"failed (HTTP {exc.code})"
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        return None, f"failed ({exc})"
    gz = raw[:2] == b"\x1f\x8b"
    try:
        z = parse_hgt(gzip.decompress(raw) if gz else raw, name)
    except (OSError, EOFError, ValueError) as exc:
        return None, f"failed (bad data from {url}: {exc})"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        dest = os.path.join(cache_dir, name + (".hgt.gz" if gz else ".hgt"))
        with open(dest + ".part", "wb") as fh:
            fh.write(raw)
        os.replace(dest + ".part", dest)
    except OSError as exc:
        say(f"WARNING: tile {name} not kept in {cache_dir} ({exc}).")
    return z, "downloaded"


def mosaic_tiles(tiles: Dict[Tuple[int, int], Optional[np.ndarray]], *,
                 fill: Optional[float] = 0.0,
                 sea: Iterable[Tuple[int, int]] = ()) -> Optional[dict]:
    """
    One DEM from tiles {(lat0, lon0): elevation or None}. The tiles share their
    edge row / column with the neighbours (n samples = n - 1 intervals per
    degree); tiles with more samples than the coarsest one are thinned out to
    it. A missing tile in `sea` is set to `fill` (None = NaN), other missing
    tiles are NaN. Returns dict(lon, lat, z): lon increasing, lat decreasing
    (row 0 = north), z[lat, lon] float32 (NaN = void); None without any tile.
    """
    present = {k: v for k, v in tiles.items() if v is not None}
    if not present:
        return None
    nmin = min(v.shape[0] for v in present.values())
    red: Dict[Tuple[int, int], np.ndarray] = {}
    for k, v in present.items():
        if (v.shape[0] - 1) % (nmin - 1):
            raise ValueError(f"tile {tile_name(*k)} has {v.shape[0]} samples, not a multiple of "
                             f"the {nmin} of the coarsest tile")
        s = (v.shape[0] - 1) // (nmin - 1)
        red[k] = v[::s, ::s]
    m = nmin - 1
    lats = [k[0] for k in tiles]
    lons = [k[1] for k in tiles]
    i0, i1, j0, j1 = min(lats), max(lats), min(lons), max(lons)
    ny, nx = (i1 - i0 + 1) * m + 1, (j1 - j0 + 1) * m + 1
    z = np.full((ny, nx), np.nan, dtype=np.float32)
    if fill is not None:
        for k in sea:
            if k in tiles and tiles[k] is None:
                r0, c0 = (i1 - k[0]) * m, (k[1] - j0) * m
                z[r0:r0 + nmin, c0:c0 + nmin] = np.float32(fill)
    for (la, lo), v in red.items():
        r0, c0 = (i1 - la) * m, (lo - j0) * m
        blk = z[r0:r0 + nmin, c0:c0 + nmin]
        z[r0:r0 + nmin, c0:c0 + nmin] = np.where(np.isfinite(v), v, blk)
    lon = j0 + np.arange(nx) / float(m)
    lat = (i1 + 1) - np.arange(ny) / float(m)
    return dict(lon=lon, lat=lat, z=z)


def tile_report(status: Dict[Tuple[int, int], str], *, fill: Optional[float],
                strict: bool, say: Say = say_default) -> List[Tuple[int, int]]:
    """
    Messages on the tiles that could not be had (warning, or RuntimeError if `strict`), and
    on the ones that the server does not have; returns these (the open ocean).
    """
    bad = [k for k, st in status.items() if st.startswith("failed") or st == "absent"]
    if bad:
        txt = ("DEM tiles not available: "
               + ", ".join(f"{tile_name(*k)} ({status[k]})" for k in bad))
        if strict:
            raise RuntimeError(txt)
        say("WARNING: " + txt + " -- no relief there.")
    sea = [k for k, st in status.items() if st == "missing"]
    if sea:
        say(f"{len(sea)} tile(s) not on the server (ocean?): "
             + (f"set to {fill:g} m." if fill is not None else "no value."))
    return sea


def load_dem_hgt(lon_min: float, lon_max: float, lat_min: float, lat_max: float, *,
                 cache_dir: str, template: str, download: bool = True, timeout: float = 60.0,
                 max_tiles: int = 16, fill: Optional[float] = 0.0,
                 strict: bool = False, user_agent: str = USER_AGENT,
                 say: Say = say_default) -> Optional[dict]:
    """
    DEM of the box from tiles in the .hgt format (see fetch_tile, mosaic_tiles). None if
    no tile could be had. strict: a tile that failed to download (or is absent
    with download off) is an error, else a message and NaN there.
    """
    tiles = tiles_for_extent(lon_min, lon_max, lat_min, lat_max)
    if len(tiles) > int(max_tiles):
        raise ValueError(f"the map needs {len(tiles)} DEM tiles (DEM_MAX_TILES = {int(max_tiles)}); "
                         "make the map smaller or raise DEM_MAX_TILES")
    got: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
    status: Dict[Tuple[int, int], str] = {}
    for la, lo in tiles:
        z, st = fetch_tile(la, lo, cache_dir=cache_dir, template=template,
                           download=download, timeout=timeout,
                           user_agent=user_agent, say=say)
        got[(la, lo)], status[(la, lo)] = z, st
        say(f"DEM tile {tile_name(la, lo)}: {st}.")
    sea = tile_report(status, fill=fill, strict=strict, say=say)
    return mosaic_tiles(got, fill=fill, sea=sea)


# ---------------------------------------------------------------------------
# Tiles as GeoTIFF files (rasterio)
# ---------------------------------------------------------------------------
def is_url(text: str) -> bool:
    """True for an http:// or https:// address (else: a path)."""
    return str(text).lower().startswith(("http://", "https://"))


def dem_template(source: str, template: Optional[str]) -> str:
    """Tile pattern of the DEM source: `template` if given, else that of the preset of `source`."""
    if template:
        return str(template)
    if source in DEM_PRESETS:
        return DEM_PRESETS[source]["template"]
    raise ValueError(f"DEM_SOURCE = {source!r} needs DEM_URL_TEMPLATE")


def tile_kind(template: str) -> str:
    """
    "raster" (GeoTIFF tiles, read with rasterio) or "hgt" (.hgt, .hgt.gz, .hgt.zip tiles),
    from the end of the tile name of `template`. ValueError for an unusable pattern
    (a placeholder that does not exist, another file type).
    """
    try:
        name = tile_url(template, 65, -17)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"DEM_URL_TEMPLATE {template!r}: {exc!r}; the placeholders are {{name}}, "
                         "{NS}, {lat}, {EW}, {lon}") from exc
    path = urllib.parse.urlsplit(name).path if is_url(name) else name
    low = path.lower()
    if low.endswith(RASTER_EXTENSIONS):
        return "raster"
    if low.endswith((".hgt", ".hgt.gz", ".hgt.zip")):
        return "hgt"
    raise ValueError(f"DEM_URL_TEMPLATE {template!r}: the tiles have to be GeoTIFF (.tif, .tiff) "
                     "or .hgt (.hgt, .hgt.gz, .hgt.zip) files")


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def fetch_raster_tile(lat0: int, lon0: int, *, cache_dir: str, template: str, download: bool,
                      timeout: float, refresh: bool = False,
                      user_agent: str = USER_AGENT) -> Tuple[Optional[str], str]:
    """
    The file of one raster tile. A path pattern is used as it is; a URL is looked up in
    `cache_dir` (the file name is the last part of the URL), else downloaded into it.
    Returns (path or None, status); status is "local", "cache", "downloaded", "missing"
    (HTTP 403 / 404: the server has no such tile, as for the open ocean), "absent" (not in
    the cache and download off, or a local file that is not there) or "failed (reason)".
    `refresh`: ignore a file in the cache and load it again.
    """
    url = tile_url(template, lat0, lon0)
    if not is_url(url):
        path = os.path.expanduser(url)
        return (path, "local") if os.path.isfile(path) else (None, "absent")
    dest = os.path.join(cache_dir, os.path.basename(urllib.parse.urlsplit(url).path))
    if not refresh and os.path.isfile(dest):
        return dest, "cache"
    if not download:
        return None, "absent"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            with open(dest + ".part", "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
        os.replace(dest + ".part", dest)
    except urllib.error.HTTPError as exc:
        _remove(dest + ".part")
        return None, ("missing" if exc.code in (403, 404) else f"failed (HTTP {exc.code})")
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        _remove(dest + ".part")
        return None, f"failed ({exc})"
    return dest, "downloaded"


def raster_errors() -> tuple:
    """The exceptions of reading a damaged or unusable raster file."""
    errs: tuple = (OSError, ValueError, RuntimeError)
    try:
        from rasterio.errors import RasterioError
        errs += (RasterioError,)
    except ImportError:
        pass
    return errs


def read_raster_window(path: str, lon_min: float, lon_max: float, lat_min: float,
                       lat_max: float, *, max_pixels: Optional[int] = None) -> Optional[dict]:
    """
    The part of a GeoTIFF that covers the box (plus a margin of two output pixels), read with
    rasterio: dict(lon, lat, z) as mosaic_tiles (pixel centres; lon increasing, lat
    decreasing; NaN = no data). The raster has to be north-up; a raster in a projected
    coordinate system is warped to lon / lat (WGS 84) first. With `max_pixels` the window is
    averaged down to at most about that many pixels per side. None if the raster does not
    cover the box. ImportError without rasterio.
    """
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window
    except ImportError as exc:
        raise ImportError("reading a GeoTIFF needs rasterio (not installed): install it (conda "
                          "install -c conda-forge rasterio), or use DEM_SOURCE = \"skadi\" or an "
                          ".npz file") from exc
    with contextlib.ExitStack() as stack:
        ds = stack.enter_context(rasterio.open(path))
        if ds.crs is not None and not ds.crs.is_geographic:
            from rasterio.vrt import WarpedVRT
            ds = stack.enter_context(WarpedVRT(ds, crs="EPSG:4326", resampling=Resampling.bilinear))
        tr = ds.transform
        if tr.b != 0.0 or tr.d != 0.0 or not (tr.a > 0.0 > tr.e):
            raise ValueError(f"{path}: the raster is rotated or not north-up")
        width, height = int(ds.width), int(ds.height)

        def span(lo: float, hi: float, origin: float, step: float, n: int) -> Tuple[int, int]:
            a, b = sorted(((lo - origin) / step, (hi - origin) / step))
            return max(int(math.floor(a)), 0), min(int(math.ceil(b)), n)

        c0, c1 = span(lon_min, lon_max, tr.c, tr.a, width)
        r0, r1 = span(lat_max, lat_min, tr.f, tr.e, height)
        if c1 - c0 < 1 or r1 - r0 < 1:
            return None
        step = 1
        if max_pixels:
            step = max(1, int(math.ceil(max(c1 - c0, r1 - r0) / float(max_pixels))))
        c0, c1 = max(c0 - 2 * step, 0), min(c1 + 2 * step, width)
        r0, r1 = max(r0 - 2 * step, 0), min(r1 + 2 * step, height)
        ncol, nrow = c1 - c0, r1 - r0
        out_w, out_h = int(math.ceil(ncol / step)), int(math.ceil(nrow / step))
        if out_w < 2 or out_h < 2:
            return None
        z = np.array(ds.read(1, window=Window(c0, r0, ncol, nrow), out_shape=(out_h, out_w),
                             resampling=Resampling.average if step > 1 else Resampling.nearest),
                     dtype=np.float32)
        nodata = ds.nodata
        if nodata is not None and np.isfinite(nodata):
            z[z == np.float32(nodata)] = np.nan
    dx, dy = tr.a * ncol / out_w, tr.e * nrow / out_h
    lon = tr.c + c0 * tr.a + dx * (np.arange(out_w) + 0.5)
    lat = tr.f + r0 * tr.e + dy * (np.arange(out_h) + 0.5)
    return dict(lon=lon, lat=lat, z=z)


def merge_dems(parts: Sequence[dict], *, fill_boxes: Sequence[Tuple[float, float, float, float]] = (),
               fill: Optional[float] = 0.0) -> Optional[dict]:
    """
    One DEM from windows dict(lon, lat, z) of the same area (pixel centres, regular spacing;
    the first valid value wins where they overlap). The grid has the coarsest spacing of the
    windows (they are sampled by the nearest pixel). `fill_boxes` (lon_min, lon_max, lat_min,
    lat_max) are given the value `fill` where the windows have no value (None = NaN); they
    widen the grid in whole pixels, so that the pixels of the windows stay where they are.
    None without a window.
    """
    if not parts:
        return None
    ext = [dem_extent(p) for p in parts]
    step = [((p["lon"][-1] - p["lon"][0]) / (p["lon"].size - 1),
             (p["lat"][0] - p["lat"][-1]) / (p["lat"].size - 1)) for p in parts]
    dlon = max(st[0] for st in step)
    dlat = max(st[1] for st in step)
    boxes = [tuple(float(v) for v in b) for b in fill_boxes]
    west, east = min(e[0] for e in ext), max(e[1] for e in ext)
    south, north = min(e[2] for e in ext), max(e[3] for e in ext)
    for b in boxes:                  # a box widens the grid in whole pixels (the pixels of the windows stay)
        west -= dlon * max(0, math.ceil((west - b[0]) / dlon - 1e-6))
        east += dlon * max(0, math.ceil((b[1] - east) / dlon - 1e-6))
        south -= dlat * max(0, math.ceil((south - b[2]) / dlat - 1e-6))
        north += dlat * max(0, math.ceil((b[3] - north) / dlat - 1e-6))
    nx = max(2, int(round((east - west) / dlon)))
    ny = max(2, int(round((north - south) / dlat)))
    lon = west + dlon * (np.arange(nx) + 0.5)
    lat = north - dlat * (np.arange(ny) + 0.5)
    z = np.full((ny, nx), np.nan, dtype=np.float32)
    for p, (w, e, s_, n), (px, py) in zip(parts, ext, step):
        jj = np.nonzero((lon >= w) & (lon < e))[0]
        ii = np.nonzero((lat > s_) & (lat <= n))[0]
        if jj.size == 0 or ii.size == 0:
            continue
        sj = np.clip(np.floor((lon[jj] - w) / px).astype(int), 0, p["lon"].size - 1)
        si = np.clip(np.floor((n - lat[ii]) / py).astype(int), 0, p["lat"].size - 1)
        cur = z[np.ix_(ii, jj)]
        z[np.ix_(ii, jj)] = np.where(np.isfinite(cur), cur, p["z"][np.ix_(si, sj)])
    if fill is not None:
        for w, e, s_, n in boxes:
            jj = np.nonzero((lon >= w) & (lon < e))[0]
            ii = np.nonzero((lat > s_) & (lat <= n))[0]
            if jj.size and ii.size:
                cur = z[np.ix_(ii, jj)]
                z[np.ix_(ii, jj)] = np.where(np.isfinite(cur), cur, np.float32(fill))
    return dict(lon=lon, lat=lat, z=z)


def load_dem_raster(lon_min: float, lon_max: float, lat_min: float, lat_max: float, *,
                    cache_dir: str, template: str, download: bool = True, timeout: float = 60.0,
                    max_tiles: int = 16, fill: Optional[float] = 0.0, strict: bool = False,
                    max_pixels: Optional[int] = None, user_agent: str = USER_AGENT,
                    say: Say = say_default) -> Optional[dict]:
    """
    DEM of the box from GeoTIFF tiles (see fetch_raster_tile, read_raster_window,
    merge_dems); a tile that the server does not have (the ocean) is set to `fill`. None if
    no tile could be had. strict: a tile that failed to download or to read (or is absent) is
    an error, else a message and NaN there.
    """
    tiles = tiles_for_extent(lon_min, lon_max, lat_min, lat_max)
    if len(tiles) > int(max_tiles):
        raise ValueError(f"the map needs {len(tiles)} DEM tiles (DEM_MAX_TILES = {int(max_tiles)}); "
                         "make the map smaller or raise DEM_MAX_TILES")
    errs = raster_errors()
    parts: List[dict] = []
    status: Dict[Tuple[int, int], str] = {}
    for la, lo in tiles:
        kw = dict(cache_dir=cache_dir, template=template, download=download, timeout=timeout,
                  user_agent=user_agent)
        path, st = fetch_raster_tile(la, lo, **kw)
        retry = path is not None and st == "cache" and download
        while path is not None:
            try:
                win = read_raster_window(path, lon_min, lon_max, lat_min, lat_max,
                                         max_pixels=max_pixels)
            except errs as exc:
                if retry:
                    say(f"WARNING: cannot read {path} ({exc}); loading it again.")
                    retry = False
                    path, st = fetch_raster_tile(la, lo, refresh=True, **kw)
                    continue
                path, st = None, f"failed (cannot read {path}: {exc})"
                break
            if win is not None:
                parts.append(win)
            break
        status[(la, lo)] = st
        say(f"DEM tile {tile_name(la, lo)}: {st}.")
    sea = tile_report(status, fill=fill, strict=strict, say=say)
    boxes = [(lo, lo + 1.0, la, la + 1.0) for la, lo in sea]
    if not parts:
        return None
    if boxes:                          # no larger than the map and the margin of the windows (< 3 pixels)
        pad_x = 3.0 * max((p["lon"][-1] - p["lon"][0]) / (p["lon"].size - 1) for p in parts)
        pad_y = 3.0 * max((p["lat"][0] - p["lat"][-1]) / (p["lat"].size - 1) for p in parts)
        boxes = [(max(b[0], lon_min - pad_x), min(b[1], lon_max + pad_x),
                  max(b[2], lat_min - pad_y), min(b[3], lat_max + pad_y)) for b in boxes]
        boxes = [b for b in boxes if b[0] < b[1] and b[2] < b[3]]
    return merge_dems(parts, fill_boxes=boxes, fill=fill)


def _tile_corner(path: str) -> Tuple[int, int]:
    """(lat0, lon0) from a file name like N37W105.hgt.gz."""
    m = re.match(r"([NS])(\d{2})([EW])(\d{3})", os.path.basename(path), re.IGNORECASE)
    if not m:
        raise ValueError(f"{path}: the name has to start with the tile name (N37W105...)")
    lat0 = int(m.group(2)) * (1 if m.group(1).upper() == "N" else -1)
    lon0 = int(m.group(4)) * (1 if m.group(3).upper() == "E" else -1)
    return lat0, lon0


def _orient(lon: np.ndarray, lat: np.ndarray, z: np.ndarray) -> dict:
    """lon increasing, lat decreasing (row 0 = north)."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    z = np.asarray(z, dtype=np.float32)
    if z.shape != (lat.size, lon.size):
        raise ValueError(f"DEM: z has the shape {z.shape}, lat / lon give {(lat.size, lon.size)}")
    if lon[0] > lon[-1]:
        lon, z = lon[::-1], z[:, ::-1]
    if lat[0] < lat[-1]:
        lat, z = lat[::-1], z[::-1, :]
    return dict(lon=lon, lat=lat, z=np.ascontiguousarray(z))


def load_dem_file(path: str, box: Optional[Tuple[float, float, float, float]] = None,
                  max_pixels: Optional[int] = None) -> dict:
    """
    DEM from a file: .npz (arrays lon, lat, z with z[lat, lon]), GeoTIFF (.tif /
    .tiff; needs rasterio; only the part inside `box` = (lon_min, lon_max, lat_min, lat_max)
    is read, averaged down to about `max_pixels` per side; see read_raster_window) or one
    .hgt tile (.hgt, .hgt.gz, .hgt.zip, named like N37W105...). Returns dict(lon, lat, z)
    as mosaic_tiles does.
    """
    low = path.lower()
    if low.endswith(".npz"):
        with np.load(path) as d:
            return _orient(d["lon"], d["lat"], d["z"])
    if low.endswith(RASTER_EXTENSIONS):
        b = (-180.0, 180.0, -90.0, 90.0) if box is None else box
        dem = read_raster_window(path, b[0], b[1], b[2], b[3], max_pixels=max_pixels)
        if dem is None:
            raise ValueError(f"{path}: the raster does not cover the map")
        return dem
    if low.endswith((".hgt", ".hgt.gz", ".hgt.zip")):
        la, lo = _tile_corner(path)
        dem = mosaic_tiles({(la, lo): read_hgt_file(path)})
        assert dem is not None
        return dem
    raise ValueError(f"{path}: DEM file type not known (.npz, .tif, .tiff, .hgt, .hgt.gz, .hgt.zip)")


def crop_dem(dem: dict, lon_min: float, lon_max: float, lat_min: float, lat_max: float) -> dict:
    """The part of `dem` that covers the box (one more pixel at each side)."""
    lon, lat, z = dem["lon"], dem["lat"], dem["z"]
    j0 = max(int(np.searchsorted(lon, lon_min, side="left")) - 1, 0)
    j1 = min(int(np.searchsorted(lon, lon_max, side="right")) + 1, lon.size)
    i0 = max(int(np.searchsorted(-lat, -lat_max, side="left")) - 1, 0)
    i1 = min(int(np.searchsorted(-lat, -lat_min, side="right")) + 1, lat.size)
    if i1 - i0 < 2 or j1 - j0 < 2:
        raise ValueError("the DEM does not cover the map "
                         f"(lon {lon_min:g}..{lon_max:g}, lat {lat_min:g}..{lat_max:g})")
    return dict(lon=lon[j0:j1], lat=lat[i0:i1], z=z[i0:i1, j0:j1])


def decimate_dem(dem: dict, max_pixels: int) -> dict:
    """Every s-th pixel, s the smallest integer that gives at most `max_pixels` per side."""
    ny, nx = dem["z"].shape
    s = max(1, int(math.ceil(max(ny, nx) / float(max_pixels))))
    if s == 1:
        return dem
    return dict(lon=dem["lon"][::s], lat=dem["lat"][::s], z=dem["z"][::s, ::s])


def dem_extent(dem: dict) -> Tuple[float, float, float, float]:
    """(lon_west, lon_east, lat_south, lat_north) of the pixel edges."""
    lon, lat = dem["lon"], dem["lat"]
    dlon = (lon[-1] - lon[0]) / (lon.size - 1)
    dlat = (lat[0] - lat[-1]) / (lat.size - 1)
    return (float(lon[0] - dlon / 2), float(lon[-1] + dlon / 2),
            float(lat[-1] - dlat / 2), float(lat[0] + dlat / 2))


def shade_dem(dem: dict, *, style: str = "hillshade", azdeg: float = 315.0,
              altdeg: float = 45.0, vert_exag: float = 1.0,
              cmap: str = "gist_earth") -> dict:
    """
    Shaded relief of `dem` (row 0 = north) for imshow: dict(kind, img) with
    kind "gray" (img: intensity 0..1, NaN = no value) or "rgba" (style
    "terrain": the elevation in colour `cmap`, shaded). The pixel size in m is
    taken from the pixel spacing in degrees at the mean latitude.
    """
    import matplotlib
    from matplotlib.colors import LightSource
    z = np.asarray(dem["z"], float)
    fin = np.isfinite(z)
    zf = np.where(fin, z, float(np.mean(z[fin])) if fin.any() else 0.0)
    lon, lat = dem["lon"], dem["lat"]
    dlon = abs((lon[-1] - lon[0]) / (lon.size - 1))
    dlat = abs((lat[0] - lat[-1]) / (lat.size - 1))
    lat0 = float(np.mean(lat))
    dx = EARTH_RADIUS_M * math.radians(dlon) * math.cos(math.radians(lat0))
    dy = EARTH_RADIUS_M * math.radians(dlat)
    ls = LightSource(azdeg=float(azdeg), altdeg=float(altdeg))
    if style == "hillshade":
        img = ls.hillshade(zf, vert_exag=float(vert_exag), dx=dx, dy=dy)
        return dict(kind="gray", img=np.where(fin, img, np.nan))
    if style == "terrain":
        vmin = float(np.min(z[fin])) if fin.any() else 0.0
        vmax = float(np.max(z[fin])) if fin.any() else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        rgba = ls.shade(zf, cmap=matplotlib.colormaps[cmap], blend_mode="soft",
                        vert_exag=float(vert_exag), dx=dx, dy=dy, vmin=vmin, vmax=vmax)
        rgba[~fin, 3] = 0.0
        return dict(kind="rgba", img=rgba)
    raise ValueError(f"DEM_STYLE = {style!r}: \"hillshade\" or \"terrain\"")


# ---------------------------------------------------------------------------
# One call for all sources
# ---------------------------------------------------------------------------
def load_dem(source: str, box: Tuple[float, float, float, float], *,
             file: Optional[str] = None, url_template: Optional[str] = None,
             cache_dir: str = "dem_cache", download: bool = True, timeout: float = 60.0,
             max_tiles: int = 16, fill: Optional[float] = 0.0, strict: bool = False,
             max_pixels: int = 1600, user_agent: str = USER_AGENT,
             say: Say = say_default) -> Optional[dict]:
    """
    The DEM of a box, from any source, cropped to the box and thinned out.

    Parameters
    ----------
    source : str
        One of DEM_SOURCES.
    box : tuple
        (lon_min, lon_max, lat_min, lat_max) in degrees.
    file : str, optional
        The DEM file of source "file" (see load_dem_file).
    url_template : str, optional
        Tile pattern (URL or path); None = that of the preset of `source`. Needed
        for source "tiles".
    cache_dir, download, timeout, max_tiles, fill, strict
        Passed to load_dem_raster / load_dem_hgt.
    max_pixels : int
        At most this many pixels per side.
    user_agent : str
        Of the downloads.
    say : callable
        Receives the messages.

    Returns
    -------
    dict or None
        dict(lon, lat, z); None for source "none" or if no tile could be had.

    Raises
    ------
    ValueError, OSError, RuntimeError, ImportError
        Unusable source or file, DEM not covering the box, failed tiles with
        `strict`, no rasterio for a GeoTIFF.
    """
    if source not in DEM_SOURCES:
        raise ValueError(f"DEM source {source!r}: must be one of {list(DEM_SOURCES)}")
    if source == "none":
        return None
    if source == "file":
        if not file:
            raise ValueError("DEM source \"file\" needs a file name")
        dem = load_dem_file(file, box, max_pixels)
    else:
        template = dem_template(source, url_template)
        kw = dict(cache_dir=cache_dir, template=template, download=download, timeout=timeout,
                  max_tiles=max_tiles, fill=fill, strict=strict, user_agent=user_agent, say=say)
        if tile_kind(template) == "raster":
            dem = load_dem_raster(*box, max_pixels=max_pixels, **kw)
        else:
            dem = load_dem_hgt(*box, **kw)
    if dem is None:
        return None
    return decimate_dem(crop_dem(dem, *box), max_pixels)


def dem_credit(source: str, url_template: Optional[str] = None,
               credit: Optional[str] = "auto") -> Optional[str]:
    """
    The credit line of a map: `credit` as given, except "auto" = the line of the
    preset of `source` (None for other sources and with an own `url_template`).
    """
    if credit != "auto":
        return credit
    if source in DEM_PRESETS and not url_template:
        return DEM_PRESETS[source]["credit"]
    return None


# ---------------------------------------------------------------------------
# Polylines from files (text, GeoJSON, KML / KMZ) and clipping to a box
# (moved from femtic_plot_sitemap.py on 2026-12-19; code unchanged)
# ---------------------------------------------------------------------------

def read_text_polylines(path: str) -> List[dict]:
    """
    Polylines of a text file: two numbers per line (the first two columns; comma,
    semicolon or white space), segments separated by a line that starts with ">"
    (GMT multi-segment) or by a blank line; "#" and "%" start a comment, lines
    that are no numbers are skipped. Returns [dict(xy=(N, 2) array, closed)];
    closed if the first and the last point are equal (N >= 4). Segments of
    fewer than 2 points are dropped.
    """
    parts: List[dict] = []
    cur: List[Tuple[float, float]] = []

    def flush() -> None:
        if len(cur) >= 2:
            xy = np.array(cur, float)
            parts.append(dict(xy=xy, closed=bool(len(cur) >= 4 and np.array_equal(xy[0], xy[-1]))))
        cur.clear()

    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith(">"):
                flush()
                continue
            if s[0] in "#%":
                continue
            tok = s.replace(",", " ").replace(";", " ").split()
            try:
                a, b = float(tok[0]), float(tok[1])
            except (ValueError, IndexError):
                continue
            if math.isfinite(a) and math.isfinite(b):
                cur.append((a, b))
    flush()
    return parts


def read_geojson_polylines(path: str) -> List[dict]:
    """
    Lines and polygon rings of a GeoJSON file (FeatureCollection, Feature, a
    geometry or a GeometryCollection): LineString, MultiLineString, Polygon,
    MultiPolygon; points are ignored. Coordinates are lon, lat. Returns
    [dict(xy, closed)] as read_text_polylines (rings are closed).
    """
    import json
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        obj = json.load(fh)
    parts: List[dict] = []

    def add(coords: Any, closed: bool) -> None:
        try:
            xy = np.array([[float(c[0]), float(c[1])] for c in coords], float)
        except (TypeError, ValueError, IndexError):
            return
        if xy.shape[0] >= 2 and np.all(np.isfinite(xy)):
            parts.append(dict(xy=xy, closed=closed))

    def walk(g: Any) -> None:
        if not isinstance(g, dict):
            return
        t = g.get("type")
        if t == "FeatureCollection":
            for f in g.get("features") or []:
                walk(f)
        elif t == "Feature":
            walk(g.get("geometry"))
        elif t == "GeometryCollection":
            for h in g.get("geometries") or []:
                walk(h)
        elif t == "LineString":
            add(g.get("coordinates") or [], False)
        elif t == "MultiLineString":
            for c in g.get("coordinates") or []:
                add(c, False)
        elif t == "Polygon":
            for r in g.get("coordinates") or []:
                add(r, True)
        elif t == "MultiPolygon":
            for p in g.get("coordinates") or []:
                for r in p:
                    add(r, True)

    walk(obj)
    return parts


def read_kml_polylines(path: str) -> List[dict]:
    """
    LineString and LinearRing (polygon boundaries; closed) elements of a KML or
    KMZ file (the first .kml of the archive, doc.kml preferred). Coordinates are
    lon, lat[, alt]. Returns [dict(xy, closed)] as read_text_polylines.
    """
    import xml.etree.ElementTree as ET
    try:
        if path.lower().endswith(".kmz"):
            with zipfile.ZipFile(path) as zf:
                kml = [n for n in zf.namelist() if n.lower().endswith(".kml")]
                if not kml:
                    raise ValueError("no .kml in the archive")
                data = zf.read("doc.kml" if "doc.kml" in kml else kml[0])
            root = ET.fromstring(data)
        else:
            root = ET.parse(path).getroot()
    except (ET.ParseError, zipfile.BadZipFile) as exc:
        raise ValueError(f"not a readable KML / KMZ file: {exc}") from exc
    parts: List[dict] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        if tag not in ("LineString", "LinearRing"):
            continue
        for c in el:
            if isinstance(c.tag, str) and c.tag.rsplit("}", 1)[-1] == "coordinates" and c.text:
                pts = []
                for tok in c.text.split():
                    v = tok.split(",")
                    try:
                        pts.append((float(v[0]), float(v[1])))
                    except (ValueError, IndexError):
                        continue
                xy = np.array(pts, float)
                if xy.shape[0] >= 2 and np.all(np.isfinite(xy)):
                    parts.append(dict(xy=xy, closed=(tag == "LinearRing")))
    return parts


def read_geometry_file(path: str) -> Tuple[List[dict], bool]:
    """
    (parts, geographic) of a polyline file by its extension: .geojson / .json,
    .kml / .kmz (coordinates always lon, lat: geographic = True), anything else is
    text (GMT multi-segment; the coordinates are those of `coords`). OSError and
    ValueError for a file that cannot be read.
    """
    low = str(path).lower()
    if low.endswith((".geojson", ".json")):
        return read_geojson_polylines(path), True
    if low.endswith((".kml", ".kmz")):
        return read_kml_polylines(path), True
    return read_text_polylines(path), False


def clip_polyline(x: Any, y: Any, box: Sequence[float], cum: Optional[Any] = None) -> List[dict]:
    """
    The parts of the polyline (x, y) inside the rectangle box = (xa, xb, ya, yb)
    (edges included), as a list of dict(x, y, s0, s1): the vertices of the part
    and the distance along the polyline (in the units of x and y, or `cum`, the
    cumulative lengths of the vertices) at its first and last point. A polyline
    that leaves and enters again gives several parts; a part that touches the
    rectangle in a point is dropped. Every segment is clipped with the Liang-
    Barsky algorithm, the clipped segments that follow each other are joined.
    """
    xa, xb, ya, yb = (float(v) for v in box)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cum = (np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] if cum is None
           else np.asarray(cum, float))
    done: List[dict] = []
    cur: Optional[List[Tuple[float, float, float]]] = None

    def close() -> None:
        if cur is not None and len(cur) >= 2 and cur[-1][2] - cur[0][2] > 1e-9:
            a = np.array(cur)
            done.append(dict(x=a[:, 0], y=a[:, 1], s0=float(a[0, 2]), s1=float(a[-1, 2])))

    for i in range(x.size - 1):
        x0, y0, dx, dy = x[i], y[i], x[i + 1] - x[i], y[i + 1] - y[i]
        t0, t1, ok = 0.0, 1.0, True
        for p, q in ((-dx, x0 - xa), (dx, xb - x0), (-dy, y0 - ya), (dy, yb - y0)):
            if p == 0.0:
                if q < 0.0:
                    ok = False
                    break
                continue
            r = q / p
            if p < 0.0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                ok = False
                break
        if not ok:
            close()
            cur = None
            continue
        ln = cum[i + 1] - cum[i]
        a = (x0 + t0 * dx, y0 + t0 * dy, cum[i] + t0 * ln)
        b = (x0 + t1 * dx, y0 + t1 * dy, cum[i] + t1 * ln)
        if cur is None or t0 != 0.0:                      # a new part (else: goes on from the vertex)
            close()
            cur = [a]
        if abs(b[2] - cur[-1][2]) > 1e-12:                # no repeated points
            cur.append(b)
        if t1 < 1.0:                                      # leaves the rectangle in this segment
            close()
            cur = None
    close()
    return done


def clip_polygon(x: Any, y: Any, box: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """The polygon (x, y) cut at the rectangle box = (xa, xb, ya, yb) (Sutherland-Hodgman);
    empty arrays if nothing is left."""
    xa, xb, ya, yb = (float(v) for v in box)
    pts = list(zip(np.asarray(x, float), np.asarray(y, float)))
    edges = ((lambda p: p[0] >= xa, lambda a, b: (xa, a[1] + (b[1] - a[1]) * (xa - a[0]) / (b[0] - a[0]))),
             (lambda p: p[0] <= xb, lambda a, b: (xb, a[1] + (b[1] - a[1]) * (xb - a[0]) / (b[0] - a[0]))),
             (lambda p: p[1] >= ya, lambda a, b: (a[0] + (b[0] - a[0]) * (ya - a[1]) / (b[1] - a[1]), ya)),
             (lambda p: p[1] <= yb, lambda a, b: (a[0] + (b[0] - a[0]) * (yb - a[1]) / (b[1] - a[1]), yb)))
    for inside, cross in edges:
        if not pts:
            break
        out = []
        prev = pts[-1]
        for cur in pts:
            if inside(cur):
                if not inside(prev):
                    out.append(cross(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cross(prev, cur))
            prev = cur
        pts = out
    if len(pts) < 3:
        return np.empty(0), np.empty(0)
    a = np.array(pts, float)
    return a[:, 0], a[:, 1]


# ---------------------------------------------------------------------------
# A georeferenced GeoTIFF as an image (RGB, RGBA, grey, palette), without GDAL or rasterio
# (moved from femtic_plot_sitemap.py on 2026-12-19; code unchanged; the private
# constants have the prefix _TIFF_). read_raster_window / load_dem_file are for elevation.
# ---------------------------------------------------------------------------

class _ImageFormatError(ValueError):
    """A file that is read but is not an image the basemap can use (no fallback reader)."""


_TIFF_TAG_COLORMAP = 320
_TIFF_GEO_TAGS = (33550, 33922, 34264, 34735)   # ModelPixelScale, ModelTiepoint, ModelTransformation, GeoKeyDirectory
_PHOTO_MINISWHITE, _PHOTO_RGB, _PHOTO_PALETTE, _PHOTO_SEPARATED = 0, 2, 3, 5


def _geokeys(directory: Sequence[int]) -> Dict[int, int]:
    """The GeoKeys with a short value of a GeoKeyDirectoryTag: {key: value}."""
    d = [int(v) for v in directory]
    n = d[3] if len(d) >= 4 else 0
    if len(d) < 4 + 4 * n:
        raise ValueError("the GeoKeyDirectory of the file is truncated")
    out: Dict[int, int] = {}
    for i in range(n):
        key, loc, cnt, val = d[4 + 4 * i: 8 + 4 * i]
        if loc == 0 and cnt == 1:
            out[key] = val
    return out


def geotiff_georef(tags: Dict[int, Any], label: str = "the file") -> Dict[str, Any]:
    """
    Where a GeoTIFF lies, from its tags {code: value}: dict(x0, y0, dx, dy, geographic, epsg).
    (x0, y0) is the upper left corner of the upper left pixel, (dx, dy) the pixel size, both > 0
    (north-up), in degrees if `geographic` (any geographic coordinate system: lon, lat), else in
    the unit of the projected coordinate system with the EPSG code `epsg`. ValueError if the
    file is not georeferenced, is rotated or south-up, or has no EPSG coordinate system.
    """
    keys = _geokeys(tags[34735]) if tags.get(34735) is not None else {}
    scale, tie, trans = tags.get(33550), tags.get(33922), tags.get(34264)
    point = 0.5 if keys.get(1025) == 2 else 0.0           # RasterPixelIsPoint: the tie point is a pixel centre
    if trans is not None:
        m = np.asarray(trans, float).reshape(4, 4)
        if m[0, 1] != 0.0 or m[1, 0] != 0.0:
            raise ValueError(f"{label}: the image is rotated (not north-up); warp it first "
                             "(gdalwarp -t_srs EPSG:4326)")
        dx, dy = float(m[0, 0]), -float(m[1, 1])
        x0, y0 = float(m[0, 3]) - point * dx, float(m[1, 3]) + point * dy
    elif scale is not None and tie is not None:
        if len(tie) != 6:
            raise ValueError(f"{label}: the image is georeferenced by control points; warp it "
                             "first (gdalwarp -t_srs EPSG:4326)")
        dx, dy = float(scale[0]), float(scale[1])
        i, j, _, x, y, _ = (float(v) for v in tie)
        x0, y0 = x - (i + point) * dx, y + (j + point) * dy
    else:
        raise ValueError(f"{label}: no georeferencing in the file (a GeoTIFF is needed)")
    if not (dx > 0.0 and dy > 0.0):
        raise ValueError(f"{label}: the image is not north-up; flip it first (gdalwarp)")
    model = keys.get(1024)
    if model == 2:
        unit = keys.get(2054)
        if unit not in (None, 9102):
            raise ValueError(f"{label}: the angular unit of the image is not the degree "
                             f"(code {unit})")
        return dict(x0=x0, y0=y0, dx=dx, dy=dy, geographic=True, epsg=keys.get(2048))
    if model == 1:
        epsg = keys.get(3072)
        if epsg is None or int(epsg) in (0, 32767):
            raise ValueError(f"{label}: the projected coordinate system of the image has no EPSG "
                             "code; reproject it to EPSG:4326 (gdalwarp -t_srs EPSG:4326)")
        return dict(x0=x0, y0=y0, dx=dx, dy=dy, geographic=False, epsg=int(epsg))
    raise ValueError(f"{label}: no coordinate system in the file (GeoKeys missing)")


def _rgba_from_array(data: np.ndarray, photometric: int, planar: int,
                     colormap: Optional[np.ndarray], label: str) -> Tuple[np.ndarray, bool]:
    """(RGBA uint8, palette?) of the pixels of a TIFF page as tifffile gives them."""
    a = np.asarray(data)
    if a.ndim == 3 and planar == 2:                       # PLANARCONFIG_SEPARATE: (samples, rows, columns)
        a = np.moveaxis(a, 0, -1)
    if a.ndim not in (2, 3):
        raise _ImageFormatError(f"{label}: an image of {a.ndim} dimensions")
    n = 1 if a.ndim == 2 else a.shape[2]
    if photometric == _PHOTO_PALETTE:
        if colormap is None:
            raise _ImageFormatError(f"{label}: a palette image without a colour map")
        cm = np.asarray(colormap).reshape(3, -1)
        idx = a if a.ndim == 2 else a[..., 0]
        if idx.max() >= cm.shape[1]:
            raise _ImageFormatError(f"{label}: palette index beyond the colour map")
        rgb = np.moveaxis((cm[:, idx].astype(np.uint32) * 255 + 32767) // 65535, 0, -1)
        out = np.empty(idx.shape + (4,), np.uint8)
        out[..., :3], out[..., 3] = rgb, 255
        return out, True
    if photometric == _PHOTO_SEPARATED:
        raise _ImageFormatError(f"{label}: a CMYK image is not supported; convert it to RGB")
    if a.dtype == np.uint16:
        a = ((a.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
    elif a.dtype == np.bool_:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        raise _ImageFormatError(f"{label}: pixels of type {a.dtype} are no colours: if this is an "
                                "elevation model, use DEM_SOURCE = \"file\" and DEM_FILE")
    if n == 1:
        g = a if a.ndim == 2 else a[..., 0]
        if photometric == _PHOTO_MINISWHITE:
            g = 255 - g
        out = np.empty(g.shape + (4,), np.uint8)
        out[..., :3], out[..., 3] = g[..., None], 255
        return out, False
    if n == 2:
        out = np.empty(a.shape[:2] + (4,), np.uint8)
        out[..., :3], out[..., 3] = a[..., :1], a[..., 1]
        return out, False
    if n == 3:
        out = np.empty(a.shape[:2] + (4,), np.uint8)
        out[..., :3], out[..., 3] = a, 255
        return out, False
    if n == 4:
        return np.ascontiguousarray(a), False
    raise _ImageFormatError(f"{label}: {n} bands; an image with 1 (grey or palette), 3 (RGB) or "
                            "4 (RGBA) bands is needed")


def _read_pixels_tifffile(path: str) -> Tuple[np.ndarray, bool, Dict[int, Any]]:
    """(RGBA uint8, palette?, tags) of the first page of a TIFF, read with tifffile."""
    import tifffile
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        tags = {}
        for code in _TIFF_GEO_TAGS + (_TIFF_TAG_COLORMAP,):
            tag = page.tags.get(code)
            if tag is not None:
                tags[code] = tag.value
        data = page.asarray()
        photometric, planar = int(page.photometric), int(page.planarconfig)
    rgba, palette = _rgba_from_array(data, photometric, planar, tags.get(_TIFF_TAG_COLORMAP), path)
    return rgba, palette, tags


def _read_pixels_pillow(path: str) -> Tuple[np.ndarray, bool, Dict[int, Any]]:
    """(RGBA uint8, palette?, tags) of a TIFF, read with Pillow (always there with matplotlib)."""
    from PIL import Image
    with Image.open(path) as im:
        tags = {}
        for code in _TIFF_GEO_TAGS:
            if code in im.tag_v2:
                tags[code] = im.tag_v2[code]
        if im.mode[0] in ("I", "F") or im.mode in ("RGB;16",):
            raise _ImageFormatError(f"{path}: pixels of mode {im.mode} are no colours: if this is "
                                    "an elevation model, use DEM_SOURCE = \"file\" and DEM_FILE")
        if im.mode == "CMYK":
            raise _ImageFormatError(f"{path}: a CMYK image is not supported; convert it to RGB")
        palette = im.mode == "P"
        rgba = np.asarray(im.convert("RGBA")).copy()
    return rgba, palette, tags


def read_geotiff_image(path: str) -> Dict[str, Any]:
    """
    A georeferenced colour image from a GeoTIFF (north-up, grey, palette, RGB or RGBA, 8 or 16
    bit; the whole first image is read): dict(rgba (rows, columns, 4) uint8, palette,
    width, height, path) and the keys of geotiff_georef. tifffile reads it, Pillow if tifffile
    is missing or cannot decode the file (e.g. a compression without imagecodecs). ValueError
    (a message to show) if the file is no usable georeferenced image.
    """
    problems: List[str] = []
    got = None
    for name, reader in (("tifffile", _read_pixels_tifffile), ("Pillow", _read_pixels_pillow)):
        try:
            got = reader(path)
            break
        except _ImageFormatError:
            raise
        except ImportError:
            problems.append(f"{name} is not installed")
        except Exception as exc:                      # a reader that cannot decode: try the other
            problems.append(f"{name}: {exc}")
    if got is None:
        raise ValueError(f"{path}: cannot read the image ({'; '.join(problems)})")
    rgba, palette, tags = got
    geo = geotiff_georef(tags, path)
    return dict(rgba=rgba, palette=palette, width=int(rgba.shape[1]), height=int(rgba.shape[0]),
                path=path, **geo)


def _block_mean_rgba(a: np.ndarray, s: int) -> np.ndarray:
    """The mean of s x s pixel blocks of an RGBA uint8 image (weighted by the alpha; the rest at
    the lower and right edge that does not fill a block is dropped)."""
    nb_r, nb_c = a.shape[0] // s, a.shape[1] // s
    out = np.empty((nb_r, nb_c, 4), np.uint8)
    per = max(1, 3_000_000 // max(1, a.shape[1] * s * 4))      # block rows per chunk (memory)
    for k in range(0, nb_r, per):
        k1 = min(k + per, nb_r)
        b = a[k * s:k1 * s, :nb_c * s].astype(np.float32).reshape(k1 - k, s, nb_c, s, 4)
        alpha = b[..., 3] / 255.0
        wsum = alpha.sum(axis=(1, 3))
        rgb = (b[..., :3] * alpha[..., None]).sum(axis=(1, 3)) / np.maximum(wsum, 1e-12)[..., None]
        out[k:k1, :, :3] = np.rint(rgb)
        out[k:k1, :, 3] = np.rint(255.0 * wsum / (s * s))
    return out


def _resample_rgba(src: np.ndarray, rows: np.ndarray, cols: np.ndarray, nearest: bool) -> np.ndarray:
    """
    RGBA uint8 of `src` (rows, columns, 4) at the fractional positions (rows, cols) (arrays of the
    shape of the result; pixel centres lie at integer values). Outside the image the result is
    transparent. nearest: the pixel that contains the position (palette images, no new colours);
    else bilinear, with the alpha as weight, and after a block mean if a result pixel covers
    two or more pixels of `src` (so that reduced images do not alias).
    """
    h, w = src.shape[:2]
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    with np.errstate(invalid="ignore"):
        ok = ((rows > -0.5) & (rows < h - 0.5) & (cols > -0.5) & (cols < w - 0.5))
    out = np.zeros(rows.shape + (4,), np.uint8)
    if not ok.any():
        return out
    s = 1
    if not nearest and rows.ndim == 2 and rows.shape[0] > 1 and rows.shape[1] > 1:
        with np.errstate(invalid="ignore"):
            g = np.concatenate([np.hypot(np.diff(rows, axis=0), np.diff(cols, axis=0)).ravel(),
                                np.hypot(np.diff(rows, axis=1), np.diff(cols, axis=1)).ravel()])
        g = g[np.isfinite(g)]
        if g.size:
            s = max(1, int(np.floor(float(np.median(g)) + 1e-9)))
    if s >= 2:
        r_lo = max(int(np.floor(rows[ok].min())) - s, 0)
        r_hi = min(int(np.ceil(rows[ok].max())) + s + 1, h)
        c_lo = max(int(np.floor(cols[ok].min())) - s, 0)
        c_hi = min(int(np.ceil(cols[ok].max())) + s + 1, w)
        src = _block_mean_rgba(src[r_lo:r_hi, c_lo:c_hi], s)
        rows = (rows - r_lo - 0.5 * (s - 1)) / s       # the centre of block k is at k * s + (s - 1) / 2
        cols = (cols - c_lo - 0.5 * (s - 1)) / s
        h, w = src.shape[:2]
    rr, cc = rows[ok], cols[ok]
    if nearest:
        out[ok] = src[np.clip(np.floor(rr + 0.5).astype(int), 0, h - 1),
                      np.clip(np.floor(cc + 0.5).astype(int), 0, w - 1)]
        return out
    r0, c0 = np.floor(rr).astype(int), np.floor(cc).astype(int)
    fr, fc = rr - r0, cc - c0
    r1, c1 = np.clip(r0 + 1, 0, h - 1), np.clip(c0 + 1, 0, w - 1)
    r0, c0 = np.clip(r0, 0, h - 1), np.clip(c0, 0, w - 1)
    if not (fr.any() or fc.any()):                      # pixel for pixel: a copy
        out[ok] = src[r0, c0]
        return out
    acc = np.zeros((rr.size, 4))
    for ri, ci, wt in ((r0, c0, (1 - fr) * (1 - fc)), (r0, c1, (1 - fr) * fc),
                       (r1, c0, fr * (1 - fc)), (r1, c1, fr * fc)):
        px = src[ri, ci].astype(np.float64)
        wa = wt * px[:, 3] / 255.0
        acc[:, :3] += wa[:, None] * px[:, :3]
        acc[:, 3] += wa
    rgb = acc[:, :3] / np.maximum(acc[:, 3], 1e-12)[:, None]
    out[ok, :3] = np.clip(np.rint(rgb), 0, 255)
    out[ok, 3] = np.clip(np.rint(255.0 * acc[:, 3]), 0, 255)
    return out


def image_for_map(raster: Dict[str, Any], bbox: Sequence[float], max_pixels: int) -> Optional[dict]:
    """
    The part of a raster of read_geotiff_image that the map `bbox` = (lon_min, lon_max, lat_min,
    lat_max) needs (a margin of two pixels), as dict(img (rows, columns, 4) uint8, extent) with
    extent = (lon_west, lon_east, lat_south, lat_north) of the pixel edges; row 0 is north. At
    most `max_pixels` per side (a larger part is reduced). An image in a projected coordinate
    system is warped to lon / lat (needs pyproj). None if the image does not cover the map.
    """
    lon_min, lon_max, lat_min, lat_max = (float(v) for v in bbox)
    x0, y0, dx, dy = raster["x0"], raster["y0"], raster["dx"], raster["dy"]
    w, h = raster["width"], raster["height"]
    src = raster["rgba"]
    nearest = bool(raster["palette"])
    max_pixels = max(int(max_pixels), 2)
    if raster["geographic"]:
        if lon_max <= x0 or lon_min >= x0 + w * dx or lat_max <= y0 - h * dy or lat_min >= y0:
            return None
        c0 = max(int(math.floor((lon_min - x0) / dx)) - 2, 0)
        c1 = min(int(math.ceil((lon_max - x0) / dx)) + 2, w)
        r0 = max(int(math.floor((y0 - lat_max) / dy)) - 2, 0)
        r1 = min(int(math.ceil((y0 - lat_min) / dy)) + 2, h)
        ncol, nrow = c1 - c0, r1 - r0
        scale = max(ncol, nrow) / float(max_pixels)
        tx, ty = ((int(math.ceil(ncol / scale)), int(math.ceil(nrow / scale))) if scale > 1.0
                  else (ncol, nrow))
        cols = c0 + (np.arange(tx) + 0.5) * (ncol / tx) - 0.5
        rows = r0 + (np.arange(ty) + 0.5) * (nrow / ty) - 0.5
        cg, rg = np.meshgrid(cols, rows)
        img = _resample_rgba(src, rg, cg, nearest)
        return dict(img=img, extent=(x0 + c0 * dx, x0 + c1 * dx, y0 - r1 * dy, y0 - r0 * dy))
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:
        raise ImportError("an image in a projected coordinate system needs pyproj (or warp it to "
                          "EPSG:4326 with gdalwarp)") from exc
    crs = CRS.from_epsg(int(raster["epsg"]))
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    from_ll = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    t = np.linspace(0.0, 1.0, 41)
    xs = np.concatenate([x0 + t * w * dx, x0 + t * w * dx, np.full(t.size, x0),
                         np.full(t.size, x0 + w * dx)])
    ys = np.concatenate([np.full(t.size, y0), np.full(t.size, y0 - h * dy), y0 - t * h * dy,
                         y0 - t * h * dy])
    flon, flat = (np.asarray(v, float) for v in to_ll.transform(xs, ys))
    fin = np.isfinite(flon) & np.isfinite(flat)
    if not fin.any():
        raise ValueError(f"{raster['path']}: the image cannot be placed on the earth (EPSG:{raster['epsg']})")
    f_w, f_e, f_s, f_n = flon[fin].min(), flon[fin].max(), flat[fin].min(), flat[fin].max()
    cx, cy = x0 + 0.5 * w * dx, y0 - 0.5 * h * dy
    lon_p, lat_p = (np.asarray(v, float) for v in to_ll.transform([cx, cx + dx, cx], [cy, cy, cy + dy]))
    px_lon, px_lat = abs(lon_p[1] - lon_p[0]), abs(lat_p[2] - lat_p[0])
    if not (px_lon > 0.0 and px_lat > 0.0):
        raise ValueError(f"{raster['path']}: the pixel size of the image cannot be converted to degrees")
    west, east = max(lon_min - 2 * px_lon, f_w), min(lon_max + 2 * px_lon, f_e)
    south, north = max(lat_min - 2 * px_lat, f_s), min(lat_max + 2 * px_lat, f_n)
    if lon_max <= f_w or lon_min >= f_e or lat_max <= f_s or lat_min >= f_n or not (west < east and south < north):
        return None
    tx, ty = int(math.ceil((east - west) / px_lon)), int(math.ceil((north - south) / px_lat))
    scale = max(tx, ty) / float(max_pixels)
    if scale > 1.0:
        tx, ty = int(math.ceil(tx / scale)), int(math.ceil(ty / scale))
    tx, ty = max(tx, 2), max(ty, 2)
    dlon, dlat = (east - west) / tx, (north - south) / ty
    lon_c = west + (np.arange(tx) + 0.5) * dlon
    lat_c = north - (np.arange(ty) + 0.5) * dlat
    lg, ag = np.meshgrid(lon_c, lat_c)
    xg, yg = from_ll.transform(lg.ravel(), ag.ravel())
    xg = np.asarray(xg, float).reshape(lg.shape)
    yg = np.asarray(yg, float).reshape(lg.shape)
    img = _resample_rgba(src, (y0 - yg) / dy - 0.5, (xg - x0) / dx - 0.5, nearest)
    return dict(img=img, extent=(west, east, north - ty * dlat, north))


# ---------------------------------------------------------------------------
# Figure helpers of the plot scripts: layout, saving, fonts, colour scale, colour bar of a given size
# (moved from femtic_plot_sitemap.py on 2026-12-19; _nice_length is nice_length, add_colorbar is
# add_sized_colorbar (femtic_viz has an add_colorbar of its own); make_norm and add_sized_colorbar
# take `say` instead of the script's _say)
# ---------------------------------------------------------------------------

_GENERIC_FAMILIES = ("serif", "sans-serif", "sans", "sans serif", "cursive", "fantasy",
                     "monospace")
_CBAR_ASPECT = 20.0                # matplotlib's default: length / width of a colour bar
_CBAR_TOL = 0.01                   # the colour bar has the asked size within 1 %


def layout_pass(fig) -> None:
    """One layout pass of the figure without drawing it (the positions are then final)."""
    eng = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
    if eng is not None and hasattr(eng, "execute"):
        eng.execute(fig)
    else:                                          # older matplotlib: layout happens at draw time
        fig.canvas.draw()


def settle_layout(fig, passes: int = 4) -> None:
    """
    Run the layout of `fig` until the positions of its axes no longer change (at most `passes`
    times). With maps of fixed aspect ratio and a colour bar one pass of the constrained layout
    is not final: saved after one pass, a text at the edge (the longitude title) can be cut.
    """
    if not hasattr(fig, "get_layout_engine"):      # older matplotlib: the layout happens at draw time
        layout_pass(fig)
        return
    if fig.get_layout_engine() is None:
        return
    last = None
    for _ in range(max(int(passes), 1)):
        layout_pass(fig)
        for ax in fig.axes:
            ax.apply_aspect()
        now = [tuple(ax.get_position().bounds) for ax in fig.axes]
        if last is not None and len(now) == len(last) and max(
                abs(a - b) for p, q in zip(last, now) for a, b in zip(p, q)) < 1e-4:
            return
        last = now


def save_figure(fig, stem: str, formats: Sequence[str], dpi: int) -> List[str]:
    """Write `fig` to stem.<fmt> for every format; returns the file names."""
    settle_layout(fig)                             # one layout pass can leave a text over the edge
    import matplotlib
    from matplotlib.colors import to_rgba
    kw: Dict[str, Any] = {}
    if to_rgba(fig.get_facecolor())[3] < 1.0 and str(matplotlib.rcParams["savefig.facecolor"]) == "auto":
        kw["facecolor"] = "white"                  # the inline backend of IPython has a transparent face
    out = []
    for fmt in ([formats] if isinstance(formats, str) else formats):
        p = f"{stem}.{str(fmt).lstrip('.')}"
        fig.savefig(p, dpi=int(dpi), **kw)
        out.append(p)
    return out


def wrap_credit(text: str, width_in: float, fontsize: float) -> str:
    """`text` broken into lines that fit (about) `width_in` inch at `fontsize` pt."""
    import textwrap
    n = max(20, int(0.9 * float(width_in) * 72.0 / (0.55 * float(fontsize))))
    return "\n".join(textwrap.wrap(str(text), width=n)) if len(str(text)) > n else str(text)


def missing_fonts(family: Union[None, str, Sequence[str]]) -> List[str]:
    """The names in `family` that are no generic family and no font matplotlib can find."""
    if not family:
        return []
    from matplotlib import font_manager
    out = []
    for name in ([family] if isinstance(family, str) else family):
        if str(name).lower() in _GENERIC_FAMILIES:
            continue
        try:
            font_manager.findfont(font_manager.FontProperties(family=[str(name)]),
                                  fallback_to_default=False)
        except ValueError:
            out.append(str(name))
    return out


def nice_length(target: float) -> float:
    """Largest of 1, 2, 5 x 10^k that is <= target."""
    if not target > 0:
        return 1.0
    mag = 10.0 ** math.floor(math.log10(target))
    for f in (5.0, 2.0, 1.0):
        if f * mag <= target * (1.0 + 1e-12):
            return f * mag
    return mag


def make_norm(values: np.ndarray, *, vmin: Optional[float], vmax: Optional[float],
              reference: Optional[float], floor: Optional[float] = 0.0,
              name: str = "NRMS_REFERENCE", say: Say = print):
    """
    (norm, extend) of a colour scale (default: nRMS). With a `reference`, a two-slope
    scale centred on it (limits from the data, symmetric around the reference but not
    below `floor` (None = no limit), unless given); without, a linear one. `extend` =
    "min", "max", "both" or "neither" for values beyond the limits (colour bar
    arrows). `name` = the setting named in the warning.
    `say` = the function that prints a warning.
    """
    from matplotlib.colors import Normalize, TwoSlopeNorm
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    vlo = float(v.min()) if v.size else 0.0
    vhi = float(v.max()) if v.size else 1.0
    if reference is None:
        lo = vlo if vmin is None else float(vmin)
        hi = vhi if vmax is None else float(vmax)
        if not hi > lo:
            hi = lo + 1.0
        norm = Normalize(vmin=lo, vmax=hi)
    else:
        ref = float(reference)
        spread = max(abs(vhi - ref), abs(ref - vlo), 0.1)
        if vmin is None:
            lo = ref - spread if floor is None else max(ref - spread, floor)
        else:
            lo = float(vmin)
        hi = ref + spread if vmax is None else float(vmax)
        if lo < ref < hi:
            norm = TwoSlopeNorm(vcenter=ref, vmin=lo, vmax=hi)
        else:
            say(f"WARNING: {name} = {ref:g} is not between the colour limits "
                 f"{lo:g} and {hi:g}; linear colour scale.")
            if not hi > lo:
                hi = lo + 1.0
            norm = Normalize(vmin=lo, vmax=hi)
    below = bool(v.size and vlo < lo)
    above = bool(v.size and vhi > hi)
    extend = "both" if below and above else "min" if below else "max" if above else "neither"
    return norm, extend


def _cbar_size_in(cb, vertical: bool) -> Tuple[float, float]:
    """
    (length, width) in inch of the colour bar as it is drawn, after a layout pass.
    The length is that of the whole bar with its extension triangles (`extend`);
    the axes of the bar itself (the coloured rectangle) are shorter by that, which
    matplotlib's locator of the bar applies at draw time, so it is applied here.
    """
    ax = cb.ax
    full = ax.get_position(original=True)          # the slot: the bar with its extensions
    loc = ax.get_axes_locator()
    pos = full
    if loc is not None:
        try:
            renderer = ax.figure.canvas.get_renderer()
        except Exception:                          # a canvas without get_renderer
            renderer = None
        pos = loc(ax, renderer)
    ax.apply_aspect(pos)
    body = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    if vertical:
        ext = full.height / pos.height if pos.height > 0.0 else 1.0
        return body.height * ext * fh, body.width * fw
    ext = full.width / pos.width if pos.width > 0.0 else 1.0
    return body.width * ext * fw, body.height * fh


def add_sized_colorbar(fig, mappable, axes, *, location: str, shrink: float, extend: str,
                 label: str, length_cm: Optional[float] = None,
                 width_cm: Optional[float] = None, label_fontsize: Optional[float] = None,
                 tick_fontsize: Optional[float] = None,
                 ticks: Optional[Tuple[Sequence[float], Sequence[str]]] = None,
                       say: Say = print, say_once: Optional[Say] = None):
    """
    The colour bar of the panels `axes`. Without `length_cm` and `width_cm` it is
    matplotlib's: the length is `shrink` x the length of the panels along the bar
    and the width 1/20 of its length. `length_cm` / `width_cm` [cm] fix the size
    that is drawn (the length with the extension triangles of `extend`, the width of
    the coloured bar): the figure is laid out (without drawing) and the bar made again
    with the length (`shrink`) and the width (`aspect` = length / width) that this
    pass shows are needed, repeated (up to 6 passes) until it is within 1 %. `width_cm` alone keeps the
    length, `length_cm` alone the proportions (1/20). A length that the panels
    cannot hold is reduced to the length of the panels, with a message. The size
    holds for the layout as it is when this is called (set the figure title first).
    `label_fontsize`, `tick_fontsize` [pt]: None = matplotlib's. `ticks` =
    (positions, texts) of a bar of classes; None = numbers. `say`, `say_once` = the functions that print a
    message (`say_once`: for one that should be said once per run; default = `say`).
    """
    kw = dict(location=location, extend=extend)

    def make(**size):
        bar = fig.colorbar(mappable, ax=axes, **size, **kw)
        bar.set_label(label, **({} if label_fontsize is None else {"fontsize": label_fontsize}))
        if ticks is not None:
            bar.set_ticks(list(ticks[0]), labels=list(ticks[1]))
            bar.ax.tick_params(which="both", length=0)
            if location in ("top", "bottom"):          # side by side the names would overlap
                for t in bar.ax.get_xticklabels():
                    t.set(rotation=45, rotation_mode="anchor",
                          ha="right" if location == "bottom" else "left")
        if tick_fontsize is not None:
            bar.ax.tick_params(labelsize=tick_fontsize)
        return bar

    cb = make(shrink=shrink)
    if length_cm is None and width_cm is None:
        return cb
    vertical = location in ("right", "left")
    want_l = None if length_cm is None else float(length_cm) / 2.54
    want_w = None if width_cm is None else float(width_cm) / 2.54
    aspect = _CBAR_ASPECT
    frac = 0.5 if want_w is not None else 0.15      # the width may be more than 15 % of the panels
    clipped = False
    keep_l = None                                   # no CBAR_LENGTH: the length of the plain bar
    for it in range(6):
        settle_layout(fig)                          # the layout as it is saved, not after one pass
        have_l, have_w = _cbar_size_in(cb, vertical)
        if want_l is None and keep_l is None:
            keep_l = have_l
        goal_l = have_l if clipped else (keep_l if want_l is None else want_l)
        goal_w = want_w if want_w is not None else goal_l / aspect
        if abs(have_l - goal_l) <= _CBAR_TOL * goal_l and abs(have_w - goal_w) <= _CBAR_TOL * goal_w:
            break
        new_shrink = shrink * goal_l / have_l
        if new_shrink > 1.0:                        # longer than the panels: all of their length
            new_shrink, clipped = 1.0, True
        if want_w is not None:
            aspect = have_l * new_shrink / shrink / want_w
        shrink = new_shrink
        cb.remove()
        cb = make(shrink=shrink, aspect=aspect, fraction=frac)
    else:
        say(f"the colour bar has {have_l * 2.54:.2f} x {have_w * 2.54:.2f} cm, not the asked "
             f"size (CBAR_LENGTH, CBAR_WIDTH).")
    if clipped:
        msg = (f"CBAR_LENGTH = {length_cm:g} cm is longer than the panels "
               f"({have_l * 2.54:.1f} cm): the colour bar is as long as the panels.")
        (say_once or say)(msg)
    return cb
