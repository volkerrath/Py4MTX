#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_proc.py
=================
Magnetotelluric (MT) data processing and I/O utilities.

This module provides a light-weight, self-contained interface to read and
write standard MT transfer functions in EDI format:

- Impedance tensor Z (2×2 complex)
- Tipper T (1×2 complex), if present
- Phase tensor Φ (2×2 real), computed from Z

Two EDI "flavours" are supported:

1) Phoenix / SPECTRA-based EDIs
-------------------------------
Phoenix EDIs may contain ``>SPECTRA`` blocks with a 7×7 real-valued matrix
encoding auto- and cross-spectra plus metadata, for example::

    >SPECTRA  FREQ=1.040E+04 ROTSPEC=0 BW=2.6000E+03 AVGT=5.1245E+05 // 49

If any ``>SPECTRA`` blocks are present and ``prefer_spectra=True`` (default),
the module will:

- parse the SPECTRA blocks (:func:`parse_spectra_blocks`)
- reconstruct the complex Hermitian spectra matrix (:func:`reconstruct_S_phoenix`)
- recover Z and T from S (:func:`ZT_from_S`)

No Z/T error estimates are derived for SPECTRA EDIs in this implementation.

2) Classical table-based EDIs
-----------------------------
Classical EDIs provide tabulated values using blocks such as::

    >FREQ
    >ZXXR  >ZXXI  >ZXYR  >ZXYI  >ZYXR  >ZYXI  >ZYYR  >ZYYI
    >ZXX.VAR  >ZXY.VAR  >ZYX.VAR  >ZYY.VAR
    >TXR.EXP  >TXI.EXP  >TYR.EXP  >TYI.EXP
    >TXVAR.EXP  >TYVAR.EXP
    >ZROT

For table-style EDIs, the module:

- parses component blocks (:func:`_extract_block_values`)
- assembles Z and T (:func:`_build_impedance`, :func:`_build_tipper`)
- reads optional Z rotation angles (``>ZROT``) and stores them in ``edi["rot"]``

High-level entry points
-----------------------

- :func:`load_edi`:
  Read an EDI file (Phoenix or classical) and return an in-memory dictionary.
- :func:`compute_pt`:
  Compute phase tensor and (optionally) propagate impedance errors via
  Monte-Carlo simulation.
- :func:`save_edi`:
  Write an EDI dictionary back to a classical table-style EDI file.

Dictionary layout
-----------------

A typical dictionary returned by :func:`load_edi` looks like::

    edi = {
        "freq": (n,),                      # Hz
        "Z": (n, 2, 2) complex,            # impedance, mV/km/nT (MT field units)
        "T": (n, 1, 2) complex or None,    # tipper
        "Z_err": (n, 2, 2) float or None,  # variance or std (see "err_kind")
        "T_err": (n, 1, 2) float or None,
        "P": (n, 2, 2) float or None,      # phase tensor (filled by compute_pt)
        "P_err": (n, 2, 2) float or None,
        "rot": (n,) float or None,         # degrees; from ROTSPEC or ZROT
        "err_kind": "var" or "std",
        "freq_order": "inc", "dec", or "keep",
        "Z_units": "mV/km/nT",            # always; rho_a formula uses 1e6/(mu0*omega)
        "manufacturer": "metronix",        # or "phoenix" / "delta" / "auto"
        "ft_convention": "e-iwt",          # "e+iwt_corrected" after Phoenix fix
        # only with manufacturer="auto" (see detect_ft_convention):
        "ft_detected": "e-iwt",            # "e-iwt" / "e+iwt" / "undetermined"
        "ft_detect_fraction": 1.0,         # share of the votes for that result
        "ft_detect_nvotes": 18,            # number of votes counted
        "ft_detect_source": "data",        # "data" / "header" / "fallback:<manufacturer>"
        "source_kind": "spectra" or "tables",
        "station": str or None,
        "lat_deg": float or None,
        "lon_deg": float or None,
        "elev_m": float or None,
        # convenience aliases used in some legacy code:
        "lat": float or None,
        "lon": float or None,
        "elev": float or None,
    }

Notes
-----

- Frequencies are returned in **ascending** order by default (``freq_order="inc"``).
  Pass ``freq_order="dec"`` for descending order or ``freq_order="keep"`` to
  preserve the original EDI file order.
- For table-style EDIs, variance blocks such as ``ZXX.VAR`` and ``TXVAR.EXP``
  are read. By default these are interpreted as **variances** (``err_kind="var"``).

Author: Volker Rath (DIAS)
Created with the help of ChatGPT (GPT-5 Thinking) on 2026-02-13 (UTC)
AI-assisted code (Claude, Anthropic; dates in the changelog): review before use in production.
Changelog: data_proc_changelog.md
"""

from __future__ import annotations

import re
import sys
import os
import json
import inspect
import warnings

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Mapping

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, make_smoothing_spline
from scipy.signal import savgol_filter

_MU0: float = 4.0 * np.pi * 1.0e-7

# Z is stored in MT field units: mV/km per nT.
# SI conversion: Z_SI [Ohm] = Z_mtunit * mu0 * 1e3
# => |Z_SI|^2 = |Z_mtunit|^2 * mu0^2 * 1e6
# => rho_a [Ohm·m] = |Z_mtunit|^2 * mu0^2 * 1e6 / (mu0 * omega)
#                  = |Z_mtunit|^2 * _Z_MT_TO_SI_SQ / (mu0 * omega)
_Z_MT_TO_SI_SQ: float = _MU0 ** 2 * 1.0e6   # = (mu0*1e3)^2 / 1e6... see above

# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def get_data_list(dirname=None, ext='.edi', sort=False, fullpath=True):
    """
    List files with given extension in a directory.

    Parameters
    ----------
    dirname : str
        Directory containing data files.
    ext : str

    sort : bool
        If True, return files in sorted order.
    fullpath : bool
        If True, return full paths; otherwise return file names only.

    Returns
    -------
    data_files : list[str]
        List of data file paths or names.

    Notes
    -----
    Hidden files (starting with '.') are ignored. Raises SystemExit if no data files
    are found.
    """
    data_files = []
    files = os.listdir(dirname)
    for entry in files:
        # print(entry)
        if entry.endswith(ext) and not entry.startswith('.'):
            if fullpath:
                data_files.append(dirname+entry)
            else:
                data_files.append(entry)

    ns = np.size(data_files)
    if ns ==0:
        sys.exit('No data files ('+ext +') found in '+dirname+'! Exit.')

    if sort:
        data_files = sorted(data_files)

    return data_files

# Alias kept for backward compatibility.
get_edi_list = get_data_list


def read_sitelist(path: str | Path,
                  site_names=None) -> list[dict]:
    """Read a FEMTIC sitelist CSV produced by ``mt_make_sitelist.py``.

    Expected column order (comma-separated, no header line, ``#`` = comment)::

        name, lat, lon, elev, sitenum, easting, northing

    where *lat*/*lon* are WGS-84 decimal degrees, *elev* is elevation [m],
    *sitenum* is the 0-based site index written by the script, and
    *easting*/*northing* are UTM metres in ONE zone for all sites (since
    2026-11-20, ``UTM_ZONE_MODE = "common"`` of mt_make_sitelist.py: sites on
    the other side of a zone boundary are projected into the same zone).  The
    zone is given in a comment line at the top of the list, e.g.
    ``# utm_zone=33 hemisphere=N mode=common central_meridian=15.0``, which
    this reader skips.  A list written with ``UTM_ZONE_MODE = "per_site"`` has
    ``# utm_zone=per_site zones=32N/33N ...`` and mixes grids if the sites lie
    in different zones.

    Parameters
    ----------
    path       : path to the FEMTIC sitelist file
    site_names : str, list of str, or None
                 If None, all sites are returned.  Otherwise only rows whose
                 ``name`` matches (case-insensitive) are included.

    Returns
    -------
    list of dict, one per site, with keys:

        ``name`` (str), ``lat`` (float), ``lon`` (float), ``elev`` (float),
        ``sitenum`` (int), ``easting`` (float), ``northing`` (float)

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If any data line has fewer than 7 columns or non-numeric fields.

    Notes
    -----
    This function returns raw parsed values only — no coordinate-system
    conversion is applied.  Callers that need model-local metres should
    convert ``easting``/``northing`` via ``fem.utm_to_model`` (femtic.py)
    or ``utl.utm_to_model`` after this call.

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"read_sitelist: file not found: {path}")

    # Normalise name filter to a set of lower-case strings (or None = all)
    _filter: set | None = None
    if site_names is not None:
        _names = [site_names] if isinstance(site_names, str) else list(site_names)
        _filter = {s.lower() for s in _names}

    result: list[dict] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for lineno, row in enumerate(fh, 1):
            line = row.split("#")[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                raise ValueError(
                    f"read_sitelist {path}:{lineno}: expected 7 columns "
                    f"(name,lat,lon,elev,sitenum,easting,northing), "
                    f"got {len(parts)}: {row.rstrip()}"
                )
            name = parts[0]
            if _filter is not None and name.lower() not in _filter:
                continue
            try:
                result.append(dict(
                    name     = name,
                    lat      = float(parts[1]),
                    lon      = float(parts[2]),
                    elev     = float(parts[3]),
                    sitenum  = int(parts[4]),
                    easting  = float(parts[5]),
                    northing = float(parts[6]),
                ))
            except ValueError as exc:
                raise ValueError(
                    f"read_sitelist {path}:{lineno}: cannot parse values: {exc}"
                ) from exc
    return result


# ---------------------------------------------------------------------------
# EDI text I/O helpers
# ---------------------------------------------------------------------------

def read_edi_text(path: str | Path, encoding: str = "latin-1") -> str:
    """Read an EDI file as raw text.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the EDI file.
    encoding : str, optional
        Text encoding used to decode the file. Phoenix/Metronix outputs are
        commonly encoded in ISO-8859-1 (``"latin-1"``). Default is
        ``"latin-1"``.

    Returns
    -------
    str
        Complete file content as a single string.
    """
    p = Path(path)
    return p.read_text(encoding=encoding, errors="ignore")


def _has_spectra(text: str) -> bool:
    """Return True if Phoenix ``>SPECTRA`` blocks occur in the file text."""
    return ">SPECTRA" in text.upper()


def _split_lines(text: str) -> List[str]:
    """Split text into lines (no further processing)."""
    return text.splitlines()


def _extract_header_lines(lines: List[str]) -> List[str]:
    """Extract header lines up to the first data or spectra block.

    Everything from the start of the file up to the first line starting with
    ``">FREQ"``, ``">ZXXR"`` or ``">SPECTRA"`` is considered header.
    """
    header: List[str] = []
    for ln in lines:
        u = ln.strip().upper()
        if u.startswith(">FREQ") or u.startswith(">ZXXR") or u.startswith(">SPECTRA"):
            break
        header.append(ln)
    return header


def _parse_simple_meta(header_lines: List[str]) -> Dict[str, Any]:
    """Parse basic metadata fields from header lines.

    The parser is intentionally conservative and only tries to guess a few
    common keys found in many EDIs.

    Parameters
    ----------
    header_lines : list of str
        Header lines from an EDI file.

    Returns
    -------
    dict
        Contains (possibly None) entries for:

        - ``station``: station / site name
        - ``lat_deg``: latitude in decimal degrees
        - ``lon_deg``: longitude in decimal degrees
        - ``elev_m``: elevation in meters
    """
    station = None
    lat_deg = None
    lon_deg = None
    elev_m = None

    for ln in header_lines:
        u = ln.upper()

        if "DATAID" in u and station is None:
            try:
                rhs = ln.split("=", 1)[1].strip()
                if rhs.startswith('"') and '"' in rhs[1:]:
                    station = rhs.split('"', 2)[1]
                else:
                    station = rhs.split()[0]
            except Exception:
                pass

        if "LAT" in u and "REFLAT" not in u and lat_deg is None:
            try:
                rhs = ln.split("=", 1)[1].strip().strip('"')
                if ":" in rhs:
                    deg, minute, sec = (float(p) for p in rhs.split(":")[:3])
                    if deg >= 0.:
                        lat_deg = deg + minute / 60.0 + sec / 3600.0
                    else:
                        lat_deg = deg - minute / 60.0 - sec / 3600.0
                else:
                    lat_deg = float(rhs.split()[0])
            except Exception:
                pass

        if ("LON" in u or "LONG" in u) and "REFLON" not in u and lon_deg is None:
            try:
                rhs = ln.split("=", 1)[1].strip().strip('"')
                if ":" in rhs:
                    #print(rhs)
                    deg, minute, sec = (float(p) for p in rhs.split(":")[:3])
                    if deg >= 0.:
                        lon_deg = deg + minute / 60.0 + sec / 3600.0
                    else:
                        lon_deg = deg - minute / 60.0 - sec / 3600.0
                    #print(lon_deg)
                else:
                    lon_deg = float(rhs.split()[0])
            except Exception:
                pass

        if "ELEV" in u and "REFELEV" not in u and elev_m is None:
            try:
                rhs = ln.split("=", 1)[1].strip().strip('"')
                elev_m = float(rhs.split()[0])
            except Exception:
                pass

    return {
        "station": station,
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "elev_m": elev_m,
    }


def _extract_block_values(lines: List[str], keyword: str) -> Optional[np.ndarray]:
    """Extract numeric values from a classical EDI block.

    Parameters
    ----------
    lines : list of str
        EDI file lines.
    keyword : str
        Block keyword without leading ``">"`` (e.g. ``"FREQ"``, ``"ZXXR"``,
        ``"ZXX.VAR"``, ``"TXR.EXP"``). Matching is case-insensitive.

    Returns
    -------
    numpy.ndarray or None
        1D numeric array if the block exists, otherwise ``None``.

    Notes
    -----
    - The scan starts at the block header line and continues until the next
      line beginning with ``">"`` (or EOF).
    - Numbers in Fortran ``D`` exponent format are supported.
    - Comments starting with ``"//"`` are ignored.
    """
    up_kw = ">" + keyword.upper()
    n = len(lines)
    start_idx = None

    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith(up_kw):
            start_idx = i + 1
            break

    if start_idx is None:
        return None

    vals: List[float] = []
    idx = start_idx
    num_pattern = r"[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[EeDd][+\-]?\d+)?"

    while idx < n:
        ln = lines[idx].strip()
        if ln.startswith(">"):
            break
        if ln.startswith("//") or ln == "":
            idx += 1
            continue
        for s in re.findall(num_pattern, ln):
            try:
                vals.append(float(s.replace("D", "E")))
            except ValueError:
                pass
        idx += 1

    if not vals:
        return None
    return np.asarray(vals, dtype=float)


# ---------------------------------------------------------------------------
# Classical table-based impedance, tipper, rotation
# ---------------------------------------------------------------------------


def _build_impedance(
    freq: np.ndarray,
    z_real_blocks: Dict[str, np.ndarray],
    z_imag_blocks: Dict[str, np.ndarray],
    z_var_blocks: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Assemble the complex impedance tensor Z and (optional) variance array."""
    n = freq.size
    Z = np.zeros((n, 2, 2), dtype=np.complex128)
    Z_var = np.full((n, 2, 2), np.nan, dtype=float)

    comp_map = {"ZXX": (0, 0), "ZXY": (0, 1), "ZYX": (1, 0), "ZYY": (1, 1)}

    for base, (i, j) in comp_map.items():
        r = z_real_blocks.get(base + "R")
        im = z_imag_blocks.get(base + "I")
        if r is None or im is None:
            continue
        if r.size < n or im.size < n:
            raise ValueError(f"Block {base}R/I has fewer than {n} entries.")
        Z[:, i, j] = r[:n] + 1j * im[:n]

        var_arr = z_var_blocks.get(base + ".VAR")
        if var_arr is not None:
            if var_arr.size < n:
                raise ValueError(f"Block {base}.VAR has fewer than {n} entries.")
            Z_var[:, i, j] = var_arr[:n]

    if np.all(np.isnan(Z_var)):
        return Z, None
    return Z, Z_var


def _build_tipper(
    freq: np.ndarray,
    t_blocks_re: Dict[str, np.ndarray],
    t_blocks_im: Dict[str, np.ndarray],
    t_var_blocks: Dict[str, np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Assemble the complex tipper T and (optional) variance array."""
    n = freq.size

    txr = t_blocks_re.get("TXR.EXP")
    txi = t_blocks_im.get("TXI.EXP")
    tyr = t_blocks_re.get("TYR.EXP")
    tyi = t_blocks_im.get("TYI.EXP")

    if txr is None or txi is None or tyr is None or tyi is None:
        return None, None

    for arr_name, arr in [
        ("TXR.EXP", txr),
        ("TXI.EXP", txi),
        ("TYR.EXP", tyr),
        ("TYI.EXP", tyi),
    ]:
        if arr.size < n:
            raise ValueError(f"Block {arr_name} has fewer than {n} entries.")

    Tx = txr[:n] + 1j * txi[:n]
    Ty = tyr[:n] + 1j * tyi[:n]

    T = np.zeros((n, 1, 2), dtype=np.complex128)
    T[:, 0, 0] = Tx
    T[:, 0, 1] = Ty

    txvar = t_var_blocks.get("TXVAR.EXP")
    tyvar = t_var_blocks.get("TYVAR.EXP")
    if txvar is None or tyvar is None:
        return T, None

    if txvar.size < n or tyvar.size < n:
        raise ValueError("Tipper variance blocks have insufficient entries.")

    T_var = np.full((n, 1, 2), np.nan, dtype=float)
    T_var[:, 0, 0] = txvar[:n]
    T_var[:, 0, 1] = tyvar[:n]

    return T, T_var


# ---------------------------------------------------------------------------
# Phoenix SPECTRA handling
# ---------------------------------------------------------------------------


def parse_spectra_blocks(edi_text: str) -> List[Tuple[float, float, float, np.ndarray]]:
    """Parse Phoenix ``>SPECTRA`` blocks.

    Returns a list of tuples ``(freq_hz, avgt_s, rot_deg, mat7)`` where ``mat7``
    is the 7×7 Phoenix real-valued encoding.
    """
    lines = edi_text.splitlines()
    n_lines = len(lines)
    i = 0
    num_pattern = r"[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[EeDd][+\-]?\d+)?"

    blocks: List[Tuple[float, float, float, np.ndarray]] = []

    while i < n_lines:
        line = lines[i]
        if not line.lstrip().upper().startswith(">SPECTRA"):
            i += 1
            continue

        block_lines = [line]
        i += 1
        while i < n_lines and not lines[i].lstrip().startswith(">"):
            block_lines.append(lines[i])
            i += 1

        block_text = "\n".join(block_lines) + "\n"

        fm = re.search(
            r"FREQ\s*=?\s*([0-9.]+[ED][+\-]?\d+|[0-9.]+)",
            block_text,
            flags=re.IGNORECASE,
        )
        if not fm:
            continue
        freq_hz = float(fm.group(1).replace("D", "E"))

        am = re.search(
            r"AVGT\s*=?\s*([0-9.]+[ED][+\-]?\d+|[0-9.]+)",
            block_text,
            flags=re.IGNORECASE,
        )
        avgt_s = float(am.group(1).replace("D", "E")) if am else float("nan")

        rm = re.search(
            r"ROTSPEC\s*=?\s*([0-9.\-+]+[ED][+\-]?\d+|[0-9.\-+]+)",
            block_text,
            flags=re.IGNORECASE,
        )
        rot_deg = float(rm.group(1).replace("D", "E")) if rm else float("nan")

        num_strings: List[str] = []
        for ln in block_lines:
            if not ln.strip():
                continue
            if ln.lstrip().startswith(">"):
                continue
            num_strings.extend(re.findall(num_pattern, ln))

        if len(num_strings) < 49:
            continue

        vals = [float(s.replace("D", "E")) for s in num_strings[:49]]
        mat7 = np.array(vals, dtype=float).reshape(7, 7)
        blocks.append((freq_hz, avgt_s, rot_deg, mat7))

    return blocks


def reconstruct_S_phoenix(mat7: np.ndarray) -> np.ndarray:
    """Reconstruct complex 7×7 spectra matrix from Phoenix real-valued encoding."""
    S = np.zeros((7, 7), dtype=np.complex128)
    for i in range(7):
        S[i, i] = mat7[i, i]
        for j in range(i + 1, 7):
            re_ij = mat7[j, i]
            im_ij = mat7[i, j]
            S[i, j] = re_ij + 1j * im_ij
            S[j, i] = re_ij - 1j * im_ij
    return S


def ZT_from_S(S: np.ndarray, ref: str = "RH") -> Tuple[np.ndarray, np.ndarray]:
    """Recover impedance Z and tipper T from a Phoenix spectra matrix S."""
    h1, h2 = 0, 1
    hz = 2
    ex, ey = 3, 4

    SHH = np.array([[S[h1, h1], S[h1, h2]], [S[h2, h1], S[h2, h2]]], dtype=np.complex128)
    SEH = np.array([[S[ex, h1], S[ex, h2]], [S[ey, h1], S[ey, h2]]], dtype=np.complex128)
    SBH = np.array([[S[hz, h1], S[hz, h2]]], dtype=np.complex128)

    try:
        SHH_inv = np.linalg.inv(SHH)
    except np.linalg.LinAlgError:
        SHH_inv = np.linalg.pinv(SHH)

    Z = SEH @ SHH_inv
    T = SBH @ SHH_inv

    # Unit note: Phoenix SPECTRA cross-spectra have E in µV/m and H in nT.
    # Z = S_EH / S_HH therefore has units µV/m / nT = µV m⁻¹ nT⁻¹.
    # Since 1 µV/m = 1 mV/km, this is already in py4mt's target units
    # (mV km⁻¹ nT⁻¹).  No scaling factor is needed.

    if ref.upper() == "LH":
        Z = -Z
        T = -T

    return Z, T


def _load_from_spectra(text: str, *, ref: str = "RH") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``freq``, ``Z``, ``T`` and ``rot`` arrays from Phoenix SPECTRA blocks."""
    blocks = parse_spectra_blocks(text)
    if not blocks:
        raise RuntimeError("No usable >SPECTRA blocks found in EDI text.")

    n = len(blocks)
    freq = np.empty(n, dtype=float)
    Z = np.empty((n, 2, 2), dtype=np.complex128)
    T = np.empty((n, 1, 2), dtype=np.complex128)
    rot = np.empty(n, dtype=float)

    for k, (f, _avgt, r, mat7) in enumerate(blocks):
        freq[k] = f
        rot[k] = r
        S = reconstruct_S_phoenix(mat7)
        Zk, Tk = ZT_from_S(S, ref=ref)
        Z[k] = Zk
        T[k] = Tk

    return freq, Z, T, rot


def load_edi(
    path: str | Path,
    *,
    prefer_spectra: bool = True,
    ref: str = "RH",
    err_kind: str = "var",
    drop_invalid_periods: bool = True,
    invalid_sentinel: float = 1.0e30,
    freq_order: str = "inc",
    manufacturer: str = "metronix",
    auto_fallback: str = "metronix",
    ft_detect_pars: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load an EDI file into a dictionary.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the EDI file.
    prefer_spectra : bool, optional
        If ``True`` (default) and Phoenix ``>SPECTRA`` blocks are present,
        reconstruct Z/T from the spectra.  Set to ``False`` to force
        classical table parsing.
    ref : str, optional
        Reference channel used when recovering Z/T from Phoenix spectra.
        Default is ``"RH"``.
    err_kind : {"var", "std"}, optional
        Interpretation of variance blocks — ``"var"`` (default) keeps them as
        variances; ``"std"`` converts to standard deviations.
    drop_invalid_periods : bool, optional
        If ``True`` (default), rows whose Z or T values exceed
        ``invalid_sentinel`` or are non-finite are removed.
    invalid_sentinel : float, optional
        Absolute threshold above which a value is considered invalid.
        Default is ``1e30``.
    freq_order : {"inc", "dec", "keep"}, optional
        Controls the order of frequencies in the returned dictionary:

        - ``"inc"``  — ascending frequency (default, equivalent to the
          previous hard-wired behaviour).
        - ``"dec"``  — descending frequency (i.e. ascending period).
        - ``"keep"`` — preserve the order as found in the EDI file.

    manufacturer : {"metronix", "phoenix", "delta", "auto"}, optional
        Instrument manufacturer.  Default is ``"metronix"``.

        MT processing software uses different Fourier-transform sign
        conventions (e⁻ⁱωᵗ vs. e⁺ⁱωᵗ), which conjugates all transfer
        functions:

        - ``"metronix"`` (ADU series) — e⁻ⁱωᵗ, the standard geophysical
          convention.  No correction applied.
        - ``"phoenix"`` (MTU/MTU-5C series) — e⁺ⁱωᵗ, conjugates Z and T
          relative to the Metronix/standard convention.  ``Im(Z)`` and
          ``Im(T)`` are negated on load so that the returned arrays follow
          the standard (e⁻ⁱωᵗ) convention.
        - ``"delta"`` — treated identically to ``"metronix"`` (no
          correction).
        - ``"auto"`` - for EDIs whose writer is not known (many processing
          codes do not put the manufacturer into the file): the convention
          is detected per station from the data with
          :func:`detect_ft_convention` (and an explicit ``exp(+-iwt)`` tag in
          the file, if there is one), and Z and T are conjugated if the file
          is exp(+iwt).  If the detection is inconclusive, *auto_fallback* is
          used and a :class:`UserWarning` is issued.

        The applied correction is recorded in ``edi["ft_convention"]``
        (``"e-iwt"`` or ``"e+iwt_corrected"``).  With ``"auto"`` the keys
        ``ft_detected``, ``ft_detect_fraction``, ``ft_detect_nvotes`` and
        ``ft_detect_source`` document how the decision was made.
    auto_fallback : {"metronix", "phoenix", "delta"}, optional
        Manufacturer (i.e. convention) assumed when ``manufacturer="auto"``
        and the detection is inconclusive.  Default ``"metronix"`` (no
        correction).
    ft_detect_pars : dict or None, optional
        Keyword arguments for :func:`detect_ft_convention` (``margin_deg``,
        ``min_votes``, ``decisive``) when ``manufacturer="auto"``.

    Returns
    -------
    dict
        Site dictionary; see the module docstring for the full layout.
        Additional key ``"manufacturer"`` (str) records the value passed in.
    """
    _valid_manufacturers = {"metronix", "phoenix", "delta", "auto"}
    manufacturer = manufacturer.lower()
    if manufacturer not in _valid_manufacturers:
        raise ValueError(
            f"Unknown manufacturer {manufacturer!r}; "
            f"expected one of {sorted(_valid_manufacturers)}."
        )
    auto_fallback = str(auto_fallback).lower()
    if auto_fallback not in {"metronix", "phoenix", "delta"}:
        raise ValueError(
            f"Unknown auto_fallback {auto_fallback!r}; "
            f"expected 'metronix', 'phoenix' or 'delta'."
        )
    if err_kind not in {"var", "std"}:
        raise ValueError(f"Unknown err_kind {err_kind!r}; expected 'var' or 'std'.")
    freq_order = freq_order.lower()
    if freq_order not in {"inc", "dec", "keep"}:
        raise ValueError(f"Unknown freq_order {freq_order!r}; expected 'inc', 'dec', or 'keep'.")

    text = read_edi_text(path)
    lines = _split_lines(text)
    header_lines = _extract_header_lines(lines)
    meta = _parse_simple_meta(header_lines)

    use_spectra = _has_spectra(text) and prefer_spectra
    rot: Optional[np.ndarray] = None

    if use_spectra:
        freq, Z, T, rot = _load_from_spectra(text, ref=ref)
        Z_var = None
        T_var = None
        source_kind = "spectra"
    else:
        freq_vals = _extract_block_values(lines, "FREQ")
        if freq_vals is None:
            raise RuntimeError("Could not find >FREQ block in EDI file.")
        freq = freq_vals.copy()

        z_real_blocks: Dict[str, np.ndarray] = {}
        z_imag_blocks: Dict[str, np.ndarray] = {}
        z_var_blocks: Dict[str, np.ndarray] = {}

        for key in ["ZXXR", "ZXYR", "ZYXR", "ZYYR"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                z_real_blocks[key] = arr
        for key in ["ZXXI", "ZXYI", "ZYXI", "ZYYI"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                z_imag_blocks[key] = arr
        for key in ["ZXX.VAR", "ZXY.VAR", "ZYX.VAR", "ZYY.VAR"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                z_var_blocks[key] = arr

        Z, Z_var = _build_impedance(freq, z_real_blocks, z_imag_blocks, z_var_blocks)

        t_blocks_re: Dict[str, np.ndarray] = {}
        t_blocks_im: Dict[str, np.ndarray] = {}
        t_var_blocks: Dict[str, np.ndarray] = {}

        for key in ["TXR.EXP", "TYR.EXP"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                t_blocks_re[key] = arr
        for key in ["TXI.EXP", "TYI.EXP"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                t_blocks_im[key] = arr
        for key in ["TXVAR.EXP", "TYVAR.EXP"]:
            arr = _extract_block_values(lines, key)
            if arr is not None:
                t_var_blocks[key] = arr

        T, T_var = _build_tipper(freq, t_blocks_re, t_blocks_im, t_var_blocks)

        # Unconditionally suppress all-sentinel tipper (e.g. all 1E+32),
        # regardless of drop_invalid_periods.  Must happen before the
        # row-masking logic so that save_edi never writes sentinel blocks.
        if T is not None:
            _t_bad = (
                ~np.isfinite(T.real) | ~np.isfinite(T.imag)
                | (np.abs(T.real) > invalid_sentinel)
                | (np.abs(T.imag) > invalid_sentinel)
            )
            if _t_bad.all():
                T = None
                T_var = None

        zrot_vals = _extract_block_values(lines, "ZROT")
        if zrot_vals is not None:
            if zrot_vals.size < freq.size:
                raise ValueError("ZROT block has fewer entries than frequencies.")
            rot = zrot_vals[: freq.size].copy()

        source_kind = "tables"

    # Sort / reorder frequencies according to freq_order
    if freq_order == "inc":
        order = np.argsort(freq)
    elif freq_order == "dec":
        order = np.argsort(freq)[::-1]
    else:  # "keep" — preserve EDI file order
        order = np.arange(freq.size, dtype=int)
    freq = freq[order]
    Z = Z[order]
    if T is not None:
        T = T[order]
    if Z_var is not None:
        Z_var = Z_var[order]
    if T_var is not None:
        T_var = T_var[order]
    if rot is not None:
        rot = np.asarray(rot, dtype=float)[order]

    # Drop invalid rows (if requested)
    mask_valid = np.ones(freq.shape, dtype=bool)
    if drop_invalid_periods:

        def _collapse_any(bad: np.ndarray) -> np.ndarray:
            if bad.ndim == 1:
                return bad
            axes = tuple(range(1, bad.ndim))
            return np.any(bad, axis=axes)

        # Z: check each (i,j) component independently.  If every frequency of a
        # component is invalid (all-sentinel block), skip that component rather
        # than vetoing all periods.
        comp_indices = [(i, j) for i in range(2) for j in range(2)]
        for ci, cj in comp_indices:
            bad_comp = (~np.isfinite(Z.real[:, ci, cj]) | ~np.isfinite(Z.imag[:, ci, cj]) |
                        (np.abs(Z.real[:, ci, cj]) > invalid_sentinel) |
                        (np.abs(Z.imag[:, ci, cj]) > invalid_sentinel))
            if bad_comp.all():
                # Entire component is filled with sentinels — zero it out and skip.
                Z[:, ci, cj] = 0.0
            else:
                mask_valid &= ~bad_comp

        if T is not None:
            bad_T = ~np.isfinite(T.real) | ~np.isfinite(T.imag)
            bad_T |= (np.abs(T.real) > invalid_sentinel) | (np.abs(T.imag) > invalid_sentinel)
            t_valid = ~_collapse_any(bad_T)
            if np.any(t_valid):
                # Only constrain by tipper if it contains at least some valid rows.
                mask_valid &= t_valid
            else:
                # All tipper values are invalid — treat tipper as absent.
                T = None
                T_var = None

        if Z_var is not None:
            for ci, cj in comp_indices:
                bad_comp_var = (~np.isfinite(Z_var[:, ci, cj]) |
                                (np.abs(Z_var[:, ci, cj]) > invalid_sentinel))
                if bad_comp_var.all():
                    # Entire variance component is sentinel — zero it out and skip.
                    Z_var[:, ci, cj] = 0.0
                else:
                    mask_valid &= ~bad_comp_var

        if T_var is not None:
            bad_Tvar = ~np.isfinite(T_var) | (np.abs(T_var) > invalid_sentinel)
            if bad_Tvar.all():
                T_var = None
            else:
                mask_valid &= ~_collapse_any(bad_Tvar)

    freq = freq[mask_valid]
    Z = Z[mask_valid]
    if Z_var is not None:
        Z_var = Z_var[mask_valid]
    if T is not None:
        T = T[mask_valid]
    if T_var is not None:
        T_var = T_var[mask_valid]
    if rot is not None:
        rot = rot[mask_valid]

    # Map var->err according to err_kind
    Z_err = None if Z_var is None else (Z_var if err_kind == "var" else np.sqrt(Z_var))
    T_err = None if T_var is None else (T_var if err_kind == "var" else np.sqrt(T_var))

    # ---- FT-convention correction ----------------------------------------
    # Phoenix instruments use e^{+iωt}, which conjugates all transfer
    # functions relative to the standard geophysical e^{-iωt} convention.
    # Negate Im(Z) and Im(T) so that the returned arrays are always in the
    # standard convention regardless of manufacturer.
    # manufacturer="auto": decide from the data (and an explicit header tag).
    ft_info: Dict[str, Any] = {}
    if manufacturer == "auto":
        _det = detect_ft_convention({"Z": Z}, header=text, **(ft_detect_pars or {}))
        _conv = _det["convention"]
        _src = _det["source"]
        if _conv is None:
            _conv = "e+iwt" if auto_fallback == "phoenix" else "e-iwt"
            _src = "fallback:" + auto_fallback
            warnings.warn(
                f"load_edi: FT convention of {Path(path).name} could not be "
                f"detected ({_det['reason']}); assuming {_conv} "
                f"(auto_fallback={auto_fallback!r}).",
                UserWarning,
                stacklevel=2,
            )
        if _det["agree"] is False:
            warnings.warn(
                f"load_edi: {Path(path).name}: the header says "
                f"{_det['header_convention']} but the data say "
                f"{_det['data_convention']}; the data are used.",
                UserWarning,
                stacklevel=2,
            )
        flip = _conv == "e+iwt"
        ft_info = {
            "ft_detected": _det["convention"] or "undetermined",
            "ft_detect_fraction": float(_det["fraction"]),
            "ft_detect_nvotes": int(_det["n_votes"]),
            "ft_detect_source": _src,
        }
    else:
        flip = manufacturer == "phoenix"

    if flip:
        Z = Z.conj()
        if T is not None:
            T = T.conj()
        ft_convention = "e+iwt_corrected"
    else:
        ft_convention = "e-iwt"

    edi: Dict[str, Any] = {
        "freq":        freq,
        "Z":           Z,
        "T":           T,
        "Z_err":       Z_err,
        "T_err":       T_err,
        "P":           None,
        "P_err":       None,
        "rot":         rot,
        "err_kind":    err_kind,
        "freq_order":  freq_order,
        "Z_units":     "mV/km/nT",   # MT field units: mV km⁻¹ nT⁻¹
        "manufacturer": manufacturer,
        "ft_convention": ft_convention,
        "header_raw":  header_lines,
        "source_kind": source_kind,
        # metadata
        "station": meta.get("station"),
        "lat_deg": meta.get("lat_deg"),
        "lon_deg": meta.get("lon_deg"),
        "elev_m": meta.get("elev_m"),
        # convenience aliases
        "lat": meta.get("lat_deg"),
        "lon": meta.get("lon_deg"),
        "elev": meta.get("elev_m"),
    }

    # Keep full meta dict too (for forward compatibility)
    edi.update(meta)
    edi.update(ft_info)

    return edi


# ---------------------------------------------------------------------------
# Processing helpers — errors, interpolation, rotation
# ---------------------------------------------------------------------------

_VALID_FT_CONVENTIONS = frozenset({"e-iwt", "e+iwt"})


# Entries of a station dictionary that depend on the FT convention.  Z = X + iY:
# the complex conjugate (e-iwt <-> e+iwt) turns Y into -Y, so
#   complex quantities   -> conjugate            (Z, T, Zdet, Zavg, and their *_orig copies)
#   phase tensor X^-1 Y  -> minus the tensor     (P, P_orig)
#   phase arg(Z)         -> minus the phase      (phi, from compute_rhophas)
# Magnitudes (rho, |Z|, Zssq), the error arrays and the angles of the rotation are the same
# in both conventions.
_FT_CONJ_KEYS = ("Z", "T", "Z_orig", "T_orig", "Zdet", "Zavg")
_FT_NEG_KEYS = ("P", "P_orig", "phi")

# label in data_dict["ft_convention"] -> convention of the stored arrays; load_edi leaves
# "e+iwt_corrected" after it has conjugated Phoenix data: the arrays are exp(-iwt)
_FT_LABEL_TO_CONVENTION = {"e-iwt": "e-iwt", "e+iwt_corrected": "e-iwt", "e+iwt": "e+iwt"}


def _is_numeric_array(v: Any) -> bool:
    """True for a numeric array-like (not None, not an object array holding None)."""
    if v is None:
        return False
    return np.asarray(v).dtype != object


def correct_ft_convention(
    data_dict: Dict[str, Any],
    *,
    from_convention: str,
    to_convention: str,
) -> None:
    """Apply (or reverse) an FT sign-convention correction in-place.

    MT processing software uses two sign conventions for the Fourier
    transform — e⁻ⁱωᵗ (standard / Metronix / DELTA) and e⁺ⁱωᵗ (Phoenix).
    The two are related by complex conjugation of all transfer functions.
    This function converts between them by negating Im(Z) and Im(T).

    Operates **in-place**; returns ``None``.  Besides ``Z`` and ``T`` the
    quantities that were computed from them follow, if present: the complex
    invariants ``Zdet`` and ``Zavg`` and the ``*_orig`` copies of ``Z`` and
    ``T`` are conjugated, and the phase tensor ``P`` (``P_orig``) and the
    phase ``phi`` change sign (the phase tensor is ``X^-1 Y`` with
    ``Z = X + iY``, so it is minus itself in the other convention; for
    ordinary data ``P`` and ``phi`` are positive in e+iwt, in the first
    quadrant for xy, and negative in e-iwt).  Magnitudes (``rho``, ``Zssq``)
    and the error arrays are the same in both conventions and are not
    touched.  (Before 2026-12-21 only ``Z`` and ``T`` were converted, and the
    phase tensor was said to be convention-invariant, which it is not.)

    Parameters
    ----------
    data_dict : dict
        Station dictionary as returned by :func:`load_edi`.
    from_convention : {"e-iwt", "e+iwt"}
        FT convention currently stored in *data_dict*.
        The legacy label ``"e+iwt_corrected"`` (written by :func:`load_edi`
        after its own Phoenix fix) is normalised to ``"e+iwt"`` automatically.
        Note that this label, when it is *stored* in ``data_dict``, means that
        the arrays are already e-iwt; see :func:`stored_ft_convention`.
    to_convention : {"e-iwt", "e+iwt"}
        Target FT convention.  For virtually all downstream uses this is
        ``"e-iwt"`` (the geophysical standard).

    Raises
    ------
    ValueError
        If either convention string is not recognised.
    KeyError
        If *data_dict* does not contain key ``"Z"``.

    Notes
    -----
    If ``from_convention == to_convention`` the function returns immediately
    without touching the arrays.  Applying the correction twice is therefore
    idempotent with respect to the net result.
    """
    from_convention = from_convention.strip().lower()
    to_convention   = to_convention.strip().lower()

    # Normalise the label written by load_edi's built-in Phoenix fix.
    if from_convention == "e+iwt_corrected":
        from_convention = "e+iwt"

    for _label, _val in [("from_convention", from_convention),
                          ("to_convention",   to_convention)]:
        if _val not in _VALID_FT_CONVENTIONS:
            raise ValueError(
                f"Unknown {_label!r} value {_val!r}; "
                f"expected one of {sorted(_VALID_FT_CONVENTIONS)}."
            )

    if from_convention == to_convention:
        return

    if "Z" not in data_dict:
        raise KeyError("data_dict does not contain key 'Z'.")

    for _k in _FT_CONJ_KEYS:
        if _is_numeric_array(data_dict.get(_k)):
            data_dict[_k] = np.conj(data_dict[_k])

    for _k in _FT_NEG_KEYS:
        if _is_numeric_array(data_dict.get(_k)):
            data_dict[_k] = -np.asarray(data_dict[_k])

    data_dict["ft_convention"] = to_convention


def stored_ft_convention(data_dict: Mapping[str, Any]) -> str:
    """FT convention of the arrays stored in a station dictionary.

    Read from ``data_dict["ft_convention"]``: ``"e-iwt"`` and the label
    ``"e+iwt_corrected"`` that :func:`load_edi` leaves after it has conjugated
    Phoenix data mean that the arrays are exp(-iwt); ``"e+iwt"`` means
    exp(+iwt).  A missing or unknown label counts as ``"e-iwt"``.

    Returns
    -------
    str
        ``"e-iwt"`` or ``"e+iwt"``.
    """
    label = str(data_dict.get("ft_convention") or "").strip().lower()
    return _FT_LABEL_TO_CONVENTION.get(label, "e-iwt")


def convert_ft_convention(
    data_dict: Mapping[str, Any],
    to_convention: str,
) -> Dict[str, Any]:
    """Copy of a station dictionary in the FT convention *to_convention*.

    For the output files: the processing can run in one convention (the
    script works in e-iwt) and the data can be written in the other one.  The
    convention of *data_dict* is taken from its label
    (:func:`stored_ft_convention`); the conversion is that of
    :func:`correct_ft_convention` (``Z``, ``T``, ``Zdet``, ``Zavg`` conjugated,
    ``P`` and ``phi`` with the sign changed), and ``ft_convention`` of the
    copy is *to_convention*, so that :func:`save_edi` states it in the file.

    *data_dict* is not changed (the arrays that change are new arrays, the
    others are shared with the copy).

    Parameters
    ----------
    data_dict : dict
        Station dictionary, e.g. from :func:`load_edi`.
    to_convention : {"e-iwt", "e+iwt"}
        Convention of the returned copy.

    Returns
    -------
    dict
        Converted shallow copy.  If the stored convention is already
        *to_convention*, an unconverted copy with the label set to it.
    """
    to_c = str(to_convention).strip().lower()
    if to_c not in _VALID_FT_CONVENTIONS:
        raise ValueError(
            f"Unknown 'to_convention' value {to_c!r}; "
            f"expected one of {sorted(_VALID_FT_CONVENTIONS)}."
        )
    out = dict(data_dict)
    correct_ft_convention(out, from_convention=stored_ft_convention(data_dict),
                          to_convention=to_c)
    out["ft_convention"] = to_c
    return out


# ---------------------------------------------------------------------------
# FT sign-convention detection
# ---------------------------------------------------------------------------
#
# Physics behind the data test (x = north, y = east, z = down):
#
#   time dependence exp(-iwt):  Zxy = |Z| exp(-i*pi/4),  Zyx = -Zxy   (1-D Earth)
#   time dependence exp(+iwt):  Zxy = |Z| exp(+i*pi/4),  Zyx = -Zxy
#
# so for layered / 2-D / 3-D Earths with the usual phases between 0 and 90 deg
# the sign of sin(2*phi) of an off-diagonal element, phi = arg(Zij), is -1 for
# exp(-iwt) and +1 for exp(+iwt).  The sign is not changed by a reversal of
# the polarity of a sensor (phi -> phi + pi) or by an exchange of the x and y
# axes, which are the usual ways in which EDIs differ.  The determinant
# Zdet = Zxx*Zyy - Zxy*Zyx is invariant against rotation of the axes and has
# the phase ~ phi_xy + phi_yx (0..180 deg for exp(+iwt), -180..0 for exp(-iwt)),
# so the sign of Im(Zdet) is the most robust single indicator.

_EXPLICIT_FT_PATTERNS = (
    # exp(-iwt), exp(+i*omega*t), exp{-i w t}, exp(- i \omega t)
    re.compile(r"exp\s*[\(\{]?\s*([+\-\u2212])\s*[ij]\s*\*?\s*"
               r"(?:\\omega|omega|\u03c9|w)\s*\*?\s*t", re.IGNORECASE),
    # e^(-iwt), e^-iwt, e^{+i w t}
    re.compile(r"\be\s*\^\s*[\(\{]?\s*([+\-\u2212])\s*[ij]\s*\*?\s*"
               r"(?:\\omega|omega|\u03c9|w)\s*\*?\s*t", re.IGNORECASE),
    # e-iwt, e+iwt
    re.compile(r"\be\s*([+\-\u2212])\s*[ij]\s*\*?\s*"
               r"(?:\\omega|omega|\u03c9|w)\s*\*?\s*t", re.IGNORECASE),
)

_MANUFACTURER_FINGERPRINTS = (
    ("phoenix", ("phoenix", "ssmt2000", "mtutools", "mtu-5", "mtu5")),
    ("metronix", ("metronix", "adu-0", "adu0", "mapros")),
)


def scan_edi_header_convention(text: str | List[str]) -> Dict[str, Any]:
    """Look for an explicit FT sign-convention tag in the text of an EDI file.

    Matches ``exp(-iwt)``, ``exp(+i*omega*t)``, ``e^{-iwt}``, ``e-iwt`` and
    similar spellings (case-insensitive) in every non-numeric line of the
    file.  Also reports a manufacturer fingerprint and the ``PROGVERS`` string
    if there are any.  This is only a *hint*: many EDIs carry no such tag,
    and a tag can be wrong; the data test of :func:`detect_ft_convention`
    decides.

    Parameters
    ----------
    text : str or list of str
        Text of the EDI file (or its lines).

    Returns
    -------
    dict
        ``convention`` (``"e-iwt"``, ``"e+iwt"`` or ``None``), ``line`` (the
        line that matched, or ``None``), ``manufacturer_hint`` (``"phoenix"``,
        ``"metronix"`` or ``None``; informative only) and ``program`` (the
        ``PROGVERS`` value or ``None``).
    """
    lines = text.splitlines() if isinstance(text, str) else list(text)
    conv: Optional[str] = None
    hit: Optional[str] = None
    program: Optional[str] = None
    low_parts: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s[0] in "0123456789+-.":      # numeric data line
            continue
        low_parts.append(s.lower())
        if program is None:
            m = re.search(r'PROGVERS\s*=\s*"?([^"\n]*)', s, re.IGNORECASE)
            if m:
                program = m.group(1).strip() or None
        if conv is None:
            for pat in _EXPLICIT_FT_PATTERNS:
                m = pat.search(s)
                if m:
                    conv = "e-iwt" if m.group(1) in ("-", "\u2212") else "e+iwt"
                    hit = s
                    break
    low = "\n".join(low_parts)
    hint: Optional[str] = None
    for name, keys in _MANUFACTURER_FINGERPRINTS:
        if any(k in low for k in keys):
            hint = name
            break
    return {"convention": conv, "line": hit,
            "manufacturer_hint": hint, "program": program}


def _ft_votes(sin_arg: np.ndarray, ok: np.ndarray, thr: float) -> Tuple[int, int]:
    """Count (n_plus, n_minus) signs of *sin_arg* where *ok* and |sin_arg| > thr."""
    s = sin_arg[ok & (np.abs(sin_arg) > thr)]
    return int((s > 0).sum()), int((s < 0).sum())


def detect_ft_convention(
    data: Any,
    *,
    header: str | List[str] | None = None,
    margin_deg: float = 5.0,
    min_votes: int = 6,
    decisive: float = 0.75,
    invalid_sentinel: float = 1.0e30,
) -> Dict[str, Any]:
    """Detect the Fourier-transform sign convention (exp(-iwt) / exp(+iwt)).

    EDI files do not state which convention they use, and processing codes
    differ.  The two conventions are related by complex conjugation of Z (and
    T), and can be told apart from the *data*: with x = north, y = east,
    z = down, the phase of the off-diagonal impedances of a layered, 2-D or
    3-D Earth lies in the first/third quadrant for exp(+iwt) and in the
    fourth/second quadrant for exp(-iwt) (1-D: ``Zxy`` at +45 / -45 deg).

    The test counts, per frequency, the sign of

    - ``sin(arg(Zdet))`` (Zdet = Zxx*Zyy - Zxy*Zyx; rotation invariant),
    - ``sin(2*arg(Zxy))`` and ``sin(2*arg(Zyx))``

    (+1 = exp(+iwt), -1 = exp(-iwt)).  Points whose phase is within
    *margin_deg* of a quadrant boundary are ignored, because noise can flip
    their sign.  The result is taken from the Zdet votes if at least
    *min_votes* are left and one convention has at least the fraction
    *decisive* of them; otherwise from the pooled Zxy/Zyx votes under the same
    rule; otherwise from an explicit ``exp(+-iwt)`` tag in *header* (if given
    and found); otherwise the result is ``None`` (inconclusive).  If the data
    decide and the header says the opposite, the data win and ``agree`` is
    False.

    Not reliable for: data in which most phases are outside 0..90 deg (strong
    current channelling, static-shift-like phase excursions, wrong sensor
    polarity of one component only), or very few frequencies.  Check the
    ``fraction`` of the result.

    Parameters
    ----------
    data : dict or ndarray
        Site dictionary with key ``"Z"`` (n, 2, 2) complex, or the array.
    header : str or list of str, optional
        Text (or lines) of the EDI file, searched for an explicit tag with
        :func:`scan_edi_header_convention`.
    margin_deg : float, optional
        Exclusion margin around the quadrant boundaries (degrees of phase).
    min_votes : int, optional
        Minimum number of votes (= usable frequencies) needed for a decision
        from the data; twice as many for the pooled Zxy/Zyx votes.
    decisive : float, optional
        Fraction (0.5 .. 1) of the votes the winning convention needs.
    invalid_sentinel : float, optional
        Values with a larger magnitude are ignored.

    Returns
    -------
    dict
        ``convention`` ("e-iwt", "e+iwt" or None), ``source`` ("data",
        "header" or None), ``fraction`` (share of the deciding votes for the
        result; nan if none), ``n_votes`` (size of the deciding set),
        ``votes`` (dict ``{"det": (n_plus, n_minus), "xy": ..., "yx": ...}``,
        plus = exp(+iwt)), ``data_convention`` (what the data alone say),
        ``header_convention``, ``header_line``, ``manufacturer_hint``,
        ``program``, ``agree`` (True/False if both data and header decide,
        else None) and ``reason`` (text).
    """
    if not 0.5 < float(decisive) <= 1.0:
        raise ValueError("detect_ft_convention: decisive must be in (0.5, 1].")

    Z = np.asarray(data["Z"] if isinstance(data, Mapping) else data)
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.ndim != 3 or Z.shape[1:] != (2, 2):
        raise ValueError("detect_ft_convention: Z must have shape (n, 2, 2).")

    thr = float(np.sin(np.radians(2.0 * float(margin_deg))))

    def _ok(a: np.ndarray) -> np.ndarray:
        return (np.isfinite(a.real) & np.isfinite(a.imag)
                & (np.abs(a) > 0.0) & (np.abs(a) < invalid_sentinel))

    votes: Dict[str, Tuple[int, int]] = {}
    for name, (i, j) in (("xy", (0, 1)), ("yx", (1, 0))):
        z = Z[:, i, j]
        ok = _ok(z)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = 2.0 * z.real * z.imag / np.abs(z) ** 2
        votes[name] = _ft_votes(s, ok, thr)

    zdet = Z[:, 0, 0] * Z[:, 1, 1] - Z[:, 0, 1] * Z[:, 1, 0]
    ok = _ok(zdet)
    for _i in range(2):                  # no sentinel / NaN in any component
        for _j in range(2):
            _z = Z[:, _i, _j]
            ok &= (np.isfinite(_z.real) & np.isfinite(_z.imag)
                   & (np.abs(_z) < invalid_sentinel))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = zdet.imag / np.abs(zdet)
    votes["det"] = _ft_votes(s, ok, thr)

    def _decide(npl: int, nmi: int, need: int) -> Tuple[Optional[str], float, int]:
        n = npl + nmi
        if n < need:
            return None, float("nan"), n
        if npl >= nmi:
            conv, frac = "e+iwt", npl / n
        else:
            conv, frac = "e-iwt", nmi / n
        if frac >= float(decisive):
            return conv, frac, n
        return None, frac, n

    # Zxy and Zyx vote at the same frequencies and are not independent, so the
    # pooled off-diagonal set needs twice as many votes as the Zdet set.
    c_det, f_det, n_det = _decide(*votes["det"], need=int(min_votes))
    c_off, f_off, n_off = _decide(votes["xy"][0] + votes["yx"][0],
                                  votes["xy"][1] + votes["yx"][1],
                                  need=2 * int(min_votes))
    if c_det is not None:
        data_conv, frac, nv, basis = c_det, f_det, n_det, "Zdet"
    elif c_off is not None:
        data_conv, frac, nv, basis = c_off, f_off, n_off, "Zxy/Zyx"
    else:
        data_conv, frac, nv, basis = None, max(f_det, f_off, key=lambda v: -1 if v != v else v), max(n_det, n_off), ""

    hdr = scan_edi_header_convention(header) if header is not None else {
        "convention": None, "line": None, "manufacturer_hint": None, "program": None}
    h_conv = hdr["convention"]

    agree: Optional[bool] = None
    if data_conv is not None and h_conv is not None:
        agree = (data_conv == h_conv)

    if data_conv is not None:
        conv, source = data_conv, "data"
        reason = (f"{basis}: {frac * 100:.0f}% of {nv} votes for {data_conv}"
                  + ("" if agree is None else
                     ("; header tag agrees" if agree else
                      f"; header tag says {h_conv} (data used)")))
    elif h_conv is not None:
        conv, source, frac, nv = h_conv, "header", float("nan"), 0
        reason = (f"data inconclusive ({n_det} Zdet / {n_off} Zxy-Zyx votes); "
                  f"header tag: {hdr['line']!r}")
    else:
        conv, source = None, None
        reason = (f"data inconclusive ({n_det} Zdet / {n_off} Zxy-Zyx votes, "
                  f"need >= {int(min_votes)} / {2 * int(min_votes)} and "
                  f"{decisive * 100:.0f}% agreement) and no header tag")

    return {
        "convention": conv,
        "source": source,
        "fraction": float(frac) if frac == frac else float("nan"),
        "n_votes": int(nv),
        "votes": votes,
        "data_convention": data_conv,
        "header_convention": h_conv,
        "header_line": hdr["line"],
        "manufacturer_hint": hdr["manufacturer_hint"],
        "program": hdr["program"],
        "agree": agree,
        "reason": reason,
    }


def estimate_errors(edi_dict: Dict[str, Any], method: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate error levels from the local scatter of Z (and T) relative to a
    smooth curve fitted to the data on the original frequency grid.

    Frequency and data arrays are **not** modified; only ``Z_err``, ``T_err``,
    ``P_err``, and ``err_kind`` are updated in the returned dict.

    Parameters
    ----------
    edi_dict : dict
        Site dictionary as returned by :func:`load_edi`.
    method : dict
        Configuration dict controlling the estimation strategy.  Recognised
        keys:

        ``"kind"`` : ``"spline_residual"`` | ``"spline_residual_smoothed"`` | ``"mad"``
            Estimation method (default: ``"spline_residual"``).

            ``"spline_residual"``
                Fit a GCV smoothing spline to Re and Im of each component on
                log-frequency; the pointwise absolute complex residual
                ``sqrt(r_re² + r_im²)`` becomes the per-point σ.

            ``"spline_residual_smoothed"``
                Same as above, but additionally smooth the resulting σ
                envelope with a second wide spline (controlled by
                ``"lam_smooth"``) to suppress single-point spikes.

            ``"mad"``
                Sliding-window median absolute deviation in log-frequency
                space applied independently to Re and Im; combined as
                ``sqrt(mad_re² + mad_im²)``.  Window width is set by
                ``"window_dec"`` (decades, default 1.0).

        ``"lam"`` : float or None
            Smoothing parameter for the primary spline.  ``None`` (default)
            lets :func:`make_spline` use GCV selection.

        ``"lam_smooth"`` : float or None
            Smoothing parameter for the secondary envelope spline used in
            ``"spline_residual_smoothed"``.  Default: ``None`` (GCV).

        ``"window_dec"`` : float
            Half-width of the sliding MAD window in decades.  Default 1.0.

        ``"floor_frac"`` : float or None
            If given, apply a fractional floor: σ_ij ≥ floor_frac × |Z_ij|.
            Prevents near-zero errors on extremely smooth sections.
            Default: ``None`` (no floor).

        ``"components"`` : ``"Z"`` | ``"ZT"`` | ``"ZTP"``
            Which arrays to process.  Default ``"ZT"`` (Z and tipper if
            present; phase tensor is skipped because it is derived).

    Returns
    -------
    dict
        Shallow copy of *edi_dict* with updated ``Z_err``, ``T_err``,
        ``P_err`` (if applicable) and ``err_kind = "std"``.

    Notes
    -----
    The spline-residual methods measure how much each measured data point
    deviates from the smooth curve that best represents the whole sounding.
    Points in noisy frequency bands (cultural noise, mode transitions) yield
    large residuals and therefore large σ; clean decades yield small σ.
    This is physically more meaningful than the original implementation
    (``np.std`` across axes of the interpolated array, which collapsed to
    near-zero).

    The ``"mad"`` method is more robust to clustered outliers but requires
    enough points per window to be stable.

    VR 2026-04-27, Claude Sonnet 4.6 (Anthropic)
    """
    edi_new = dict(edi_dict)  # shallow copy — freq and Z are not changed

    if "freq" not in edi_new:
        raise KeyError("edi_dict must contain 'freq'.")

    kind        = method.get("kind", "spline_residual")
    lam         = method.get("lam", None)
    lam_smooth  = method.get("lam_smooth", None)
    window_dec  = float(method.get("window_dec", 1.0))
    floor_frac  = method.get("floor_frac", None)
    components  = method.get("components", "ZT")

    logf = np.log10(np.asarray(edi_new["freq"], dtype=float).ravel())
    n    = logf.size

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spline_residual(logf: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Pointwise |residual| of a GCV spline fit to a real 1-D array."""
        spl = make_spline(logf, y, lam=lam)
        return np.abs(y - spl(logf))

    def _spline_residual_smoothed(logf: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Spline residual with secondary smoothing of the σ envelope."""
        sigma = _spline_residual(logf, y)
        # Smooth the envelope; sort is already handled inside make_spline
        spl2 = make_spline(logf, sigma, lam=lam_smooth)
        smoothed = spl2(logf)
        return np.maximum(smoothed, 0.0)  # variance envelope must be non-negative

    def _mad_sliding(logf: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sliding-window MAD in log-frequency space."""
        sigma = np.empty(n, dtype=float)
        for i in range(n):
            mask = np.abs(logf - logf[i]) <= window_dec
            if mask.sum() < 2:
                # Isolated point — fall back to absolute deviation from
                # nearest-neighbour linear interpolation
                neighbours = np.argsort(np.abs(logf - logf[i]))[:3]
                yref = np.interp(logf[i], logf[neighbours], y[neighbours])
                sigma[i] = np.abs(y[i] - yref)
            else:
                med = np.median(y[mask])
                sigma[i] = np.median(np.abs(y[mask] - med))
        return sigma

    def _err_1d(logf: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Dispatch to the selected method for a single real component."""
        if kind == "spline_residual":
            return _spline_residual(logf, y)
        elif kind == "spline_residual_smoothed":
            return _spline_residual_smoothed(logf, y)
        elif kind == "mad":
            return _mad_sliding(logf, y)
        else:
            raise ValueError(
                f"estimate_errors: unknown kind={kind!r}. "
                "Choose 'spline_residual', 'spline_residual_smoothed', or 'mad'."
            )

    def _err_complex(arr: np.ndarray) -> np.ndarray:
        """Per-element σ for a complex array of shape (n, ...).

        Returns a real array of the same shape with σ = sqrt(σ_re² + σ_im²).
        """
        out = np.zeros((n,) + arr.shape[1:], dtype=float)
        for idx in np.ndindex(arr.shape[1:]):
            sl = (slice(None),) + idx
            y = arr[sl]
            if np.iscomplexobj(y):
                r_re = _err_1d(logf, y.real)
                r_im = _err_1d(logf, y.imag)
                out[sl] = np.sqrt(r_re ** 2 + r_im ** 2)
            else:
                out[sl] = _err_1d(logf, np.asarray(y, dtype=float))
        return out

    def _apply_floor(sigma: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Optionally apply a fractional floor relative to |data|."""
        if floor_frac is None:
            return sigma
        return np.maximum(sigma, floor_frac * np.abs(data))

    # ------------------------------------------------------------------
    # Process requested components
    # ------------------------------------------------------------------

    if edi_new.get("Z") is not None:
        Z = np.asarray(edi_new["Z"], dtype=np.complex128)
        Z_err = _err_complex(Z)
        Z_err = _apply_floor(Z_err, Z)
        edi_new["Z_err"] = Z_err

    if "T" in components and edi_new.get("T") is not None:
        T = np.asarray(edi_new["T"], dtype=np.complex128)
        T_err = _err_complex(T)
        T_err = _apply_floor(T_err, T)
        edi_new["T_err"] = T_err

    if "P" in components and edi_new.get("P") is not None:
        P = np.asarray(edi_new["P"], dtype=float)
        P_err = _err_complex(P.astype(complex)).astype(float)
        P_err = _apply_floor(P_err, P)
        edi_new["P_err"] = P_err

    edi_new["err_kind"] = "std"
    return edi_new


# ---------------------------------------------------------------------------
# Frequency grids and interpolation
# ---------------------------------------------------------------------------

def make_freq_grid(
    freq_per_dec: float,
    fmin: float,
    fmax: float,
    *,
    anchor: float = 1.0,
    rtol: float = 1.0e-3,
    order: str = "inc",
) -> np.ndarray:
    """Log-spaced frequency grid anchored on absolute decades.

    The grid points are ``f_k = anchor * 10**(k / freq_per_dec)`` with integer
    ``k``; those inside ``[fmin, fmax]`` are returned.  Because ``k`` is an
    integer, the value of a grid point does not depend on *fmin*/*fmax*, so
    grids made for different sites are subsets of one grid, and sites with the
    same band get exactly the same frequencies (with ``anchor = 1`` the grid
    contains ..., 0.1, 1, 10, 100, ... Hz).

    Parameters
    ----------
    freq_per_dec : float
        Points per decade (> 0; normally an integer).
    fmin, fmax : float
        Band limits [Hz], ``0 < fmin <= fmax``.
    anchor : float, optional
        Frequency [Hz] that is a grid point.  Default 1.0.
    rtol : float, optional
        Relative tolerance: a grid point within ``rtol`` (relative) outside the
        band is kept (so that a site starting at 1.0004 Hz still gets the
        1 Hz point).  Default 1e-3.
    order : {"inc", "dec"}, optional
        Order of the returned array.  Default ascending.

    Returns
    -------
    numpy.ndarray
        Frequencies [Hz]; possibly empty if the band holds no grid point.
    """
    fpd = float(freq_per_dec)
    if not fpd > 0.0:
        raise ValueError("make_freq_grid: freq_per_dec must be > 0.")
    if not (fmin > 0.0 and fmax >= fmin and anchor > 0.0):
        raise ValueError("make_freq_grid: need 0 < fmin <= fmax and anchor > 0.")
    if str(order).lower() not in ("inc", "dec"):
        raise ValueError("make_freq_grid: order must be 'inc' or 'dec'.")

    dl = np.log10(1.0 + float(rtol))
    lo = np.log10(fmin / anchor) - dl
    hi = np.log10(fmax / anchor) + dl
    k_lo = int(np.ceil(fpd * lo - 1.0e-9))
    k_hi = int(np.floor(fpd * hi + 1.0e-9))
    k = np.arange(k_lo, k_hi + 1, dtype=float)
    grid = anchor * np.power(10.0, k / fpd)
    return grid if str(order).lower() == "inc" else grid[::-1].copy()


def make_freq_grid_n(
    n_freq: int,
    fmin: float,
    fmax: float,
    *,
    order: str = "inc",
) -> np.ndarray:
    """Exactly *n_freq* log-spaced frequencies between two limits.

    The points are equally spaced in ``log10(f)`` and include both limits:
    ``f_0 = fmin`` and ``f_{N-1} = fmax`` (exactly, not only within rounding),
    so the grid always has *n_freq* points -- unlike :func:`make_freq_grid`,
    whose number of points depends on where the band lies relative to the
    absolute decades.  The spacing is ``log10(fmax / fmin) / (n_freq - 1)``
    decades.

    Parameters
    ----------
    n_freq : int
        Number of frequencies, at least 2 (1 is accepted only for
        ``fmin == fmax``).  An integral float such as ``12.0`` is accepted.
    fmin, fmax : float
        Limits [Hz], ``0 < fmin <= fmax``; both are grid points.
    order : {"inc", "dec"}, optional
        Order of the returned array.  Default ascending.

    Returns
    -------
    numpy.ndarray
        ``n_freq`` frequencies [Hz].

    Raises
    ------
    ValueError
        If *n_freq* is not an integer >= 2 (or 1 with ``fmin == fmax``), the
        limits are not ``0 < fmin <= fmax``, or *order* is unknown.
    """
    try:
        n = int(n_freq)
        integral = (n == n_freq)
    except (TypeError, ValueError, OverflowError):
        integral = False
    if not integral:
        raise ValueError(f"make_freq_grid_n: n_freq must be an integer, got {n_freq!r}.")
    fmin, fmax = float(fmin), float(fmax)
    if not (np.isfinite(fmin) and np.isfinite(fmax) and 0.0 < fmin <= fmax):
        raise ValueError("make_freq_grid_n: need 0 < fmin <= fmax.")
    if str(order).lower() not in ("inc", "dec"):
        raise ValueError("make_freq_grid_n: order must be 'inc' or 'dec'.")
    if n < 1 or (n == 1 and fmin != fmax):
        raise ValueError(
            "make_freq_grid_n: n_freq must be >= 2 (1 only for fmin == fmax), "
            f"got {n_freq!r} for {fmin:.4g} - {fmax:.4g} Hz.")
    if n == 1:
        grid = np.array([fmin])
    else:
        grid = np.power(10.0, np.linspace(np.log10(fmin), np.log10(fmax), n))
        grid[0], grid[-1] = fmin, fmax           # the limits exactly
    return grid if str(order).lower() == "inc" else grid[::-1].copy()


def _grid_cover(
    new_logf: np.ndarray,
    lf_min: float,
    lf_max: float,
    extrap_decades: float = 0.0,
    rtol: float = 1.0e-3,
):
    """Which grid points (log10 f) does a data band [lf_min, lf_max] cover?

    Returns ``(keep, extrapolated)``: *keep* are the points inside the band
    (within *rtol*) or at most *extrap_decades* outside it; *extrapolated* are
    the kept points that lie outside the band by more than *rtol*.
    """
    dl = np.log10(1.0 + float(rtol))
    ed = max(float(extrap_decades), 0.0) + 1.0e-9
    new_logf = np.asarray(new_logf, dtype=float)
    keep = (new_logf >= lf_min - dl - ed) & (new_logf <= lf_max + dl + ed)
    extrap = keep & ((new_logf < lf_min - dl) | (new_logf > lf_max + dl))
    return keep, extrap


def freq_grid_coverage(
    grid: Any,
    freqs: Any,
    *,
    extrap_decades: float = 0.0,
    rtol: float = 1.0e-3,
    names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Which frequencies of a grid does each site get?

    A site gets the grid frequencies inside its own band (within *rtol*), plus
    those at most *extrap_decades* outside it (these are extrapolated, see
    :func:`interpolate_data`).  This is exactly the selection made by
    ``interpolate_data(site, newfreqs=grid, extrap_decades=...)``.

    Parameters
    ----------
    grid : array-like
        Frequency grid [Hz].
    freqs : sequence
        One entry per site: an array of frequencies [Hz] or a site dictionary
        with key ``"freq"``.
    extrap_decades : float, optional
        Extrapolation margin in decades (``1/x`` for "less than 1/x of a
        decade"); 0 = none.  Default 0.
    rtol : float, optional
        Relative tolerance at the band edges.  Default 1e-3.
    names : list of str, optional
        Site names for the output.

    Returns
    -------
    dict
        ``names`` (list), ``fmin``, ``fmax`` (nsite,), ``keep`` and
        ``extrapolated`` (nsite, ngrid) boolean arrays, ``n_keep``,
        ``n_extrap`` (nsite,), ``ngrid``.
    """
    g = np.asarray(grid, dtype=float).ravel()
    lg = np.log10(g)
    fmins, fmaxs, labels = [], [], []
    for n, item in enumerate(freqs):
        f = np.asarray(item["freq"] if isinstance(item, Mapping) else item,
                       dtype=float).ravel()
        f = f[np.isfinite(f) & (f > 0.0)]
        if f.size == 0:
            raise ValueError(f"freq_grid_coverage: site {n} has no valid frequency.")
        fmins.append(float(f.min()))
        fmaxs.append(float(f.max()))
        if names is not None:
            labels.append(str(names[n]))
        elif isinstance(item, Mapping) and item.get("station"):
            labels.append(str(item["station"]))
        else:
            labels.append(str(n))
    keep = np.zeros((len(labels), g.size), dtype=bool)
    ext = np.zeros_like(keep)
    for n in range(len(labels)):
        keep[n], ext[n] = _grid_cover(lg, np.log10(fmins[n]), np.log10(fmaxs[n]),
                                      extrap_decades, rtol)
    return {
        "names": labels,
        "fmin": np.asarray(fmins), "fmax": np.asarray(fmaxs),
        "keep": keep, "extrapolated": ext,
        "n_keep": keep.sum(axis=1), "n_extrap": ext.sum(axis=1),
        "ngrid": int(g.size),
    }


def common_freq_grid(
    freqs: Any,
    freq_per_dec: Optional[float] = None,
    *,
    n_freq: Optional[int] = None,
    freq_range: Any = "survey",
    anchor: float = 1.0,
    rtol: float = 1.0e-3,
    order: str = "inc",
    extrap_decades: float = 0.0,
    names: Optional[List[str]] = None,
    verbose: bool = True,
) -> np.ndarray:
    """One preset frequency grid for a whole set of sites.

    Inversions that are parallelised per frequency need all sites on the same
    frequencies.  This builds the grid (:func:`make_freq_grid`) once for the
    survey; ``interpolate_data(site, newfreqs=grid)`` then gives each site the
    part of the grid that its own band covers, so that every frequency of every
    site is a member of this grid and all sites with the same frequency agree
    on its value.

    Parameters
    ----------
    freqs : sequence
        One entry per site: an array of frequencies [Hz] or a site dictionary
        with key ``"freq"``.
    freq_per_dec : float, optional
        Points per decade: the grid is anchored on absolute decades
        (:func:`make_freq_grid`), so its number of points depends on the band.
        Give either this or *n_freq*, not both.
    n_freq : int, optional
        Exactly this many frequencies, log-spaced and including both limits of
        the band (:func:`make_freq_grid_n`); *anchor* and *rtol* do not apply
        to the grid.  Give either this or *freq_per_dec*, not both.
    freq_range : "survey", "common" or (fmin, fmax), optional
        ``"survey"`` (default): the band of the whole survey (lowest minimum to
        highest maximum), so that no site limits the grid; sites with a shorter
        band get a subset.  ``"common"``: only the band that *all* sites cover
        (highest minimum to lowest maximum), i.e. every site has every
        frequency.  A tuple gives the band explicitly [Hz] (the preset grid).
    anchor, rtol, order
        See :func:`make_freq_grid` (*rtol* is also the tolerance of the
        coverage report, *order* applies to both kinds of grid).
    extrap_decades : float, optional
        Used for the report only: grid frequencies at most this many decades
        outside a site's band count as covered (see :func:`interpolate_data`).
    names : list of str, optional
        Site names (same length as *freqs*) for the messages; default
        ``station`` of the dictionaries or the index.
    verbose : bool, optional
        Print the grid, the band of the survey, and which sites get only part
        of the grid.  Default True.

    Returns
    -------
    numpy.ndarray
        The frequency grid [Hz].

    Raises
    ------
    ValueError
        For ``freq_range="common"`` if the sites have no common band; if the
        band holds no grid point; if neither or both of *freq_per_dec* and
        *n_freq* are given.
    """
    if (freq_per_dec is None) == (n_freq is None):
        raise ValueError(
            "common_freq_grid: give exactly one of freq_per_dec (points per decade) "
            "and n_freq (number of frequencies).")
    cov0 = freq_grid_coverage(np.array([1.0]), freqs, names=names)   # band of each site
    fmins_a, fmaxs_a, labels = cov0["fmin"], cov0["fmax"], cov0["names"]
    i_lo = int(np.argmax(fmins_a))      # site with the highest minimum
    i_hi = int(np.argmin(fmaxs_a))      # site with the lowest maximum
    i_min = int(np.argmin(fmins_a))     # site with the lowest minimum
    i_max = int(np.argmax(fmaxs_a))     # site with the highest maximum

    if isinstance(freq_range, str):
        mode = freq_range.lower()
        if mode == "survey":
            f_lo, f_hi = float(fmins_a[i_min]), float(fmaxs_a[i_max])
        elif mode == "common":
            f_lo, f_hi = float(fmins_a[i_lo]), float(fmaxs_a[i_hi])
            if f_lo > f_hi * (1.0 + rtol):
                raise ValueError(
                    f"common_freq_grid: no common band; {labels[i_lo]} starts at "
                    f"{f_lo:.4g} Hz, {labels[i_hi]} ends at {f_hi:.4g} Hz. "
                    f"Use freq_range='survey' or (fmin, fmax), or drop a site.")
        else:
            raise ValueError(
                "common_freq_grid: freq_range must be 'survey', 'common' or (fmin, fmax).")
    else:
        mode = "range"
        f_lo, f_hi = (float(v) for v in freq_range)

    if n_freq is not None:
        grid = make_freq_grid_n(n_freq, f_lo, f_hi, order=order)
    else:
        grid = make_freq_grid(freq_per_dec, f_lo, f_hi, anchor=anchor, rtol=rtol, order=order)
    if grid.size == 0:
        raise ValueError(
            f"common_freq_grid: no grid point between {f_lo:.4g} and {f_hi:.4g} Hz.")

    if verbose:
        cov = freq_grid_coverage(grid, freqs, extrap_decades=extrap_decades,
                                 rtol=rtol, names=labels)
        ng = grid.size
        if n_freq is not None:
            _dec = np.log10(grid.max() / grid.min())
            print(f"  frequency grid: exactly {ng} points, log-spaced between the limits, "
                  f"{grid.min():.4g} - {grid.max():.4g} Hz"
                  + (f" ({_dec / (ng - 1):.3g} decade = {(ng - 1) / _dec:.3g} per decade "
                     f"on average)" if ng > 1 and _dec > 0 else ""))
        else:
            print(f"  frequency grid: {ng} points, {freq_per_dec:g} per decade, "
                  f"{grid.min():.4g} - {grid.max():.4g} Hz (anchor {anchor:g} Hz)")
        print(f"    band of the survey : {fmins_a.min():.4g} - {fmaxs_a.max():.4g} Hz "
              f"({len(labels)} sites)")
        if mode == "common":
            print(f"    common band        : {f_lo:.4g} - {f_hi:.4g} Hz")
            print(f"    lowest f limited by  {labels[i_lo]} ({fmins_a[i_lo]:.4g} Hz); "
                  f"highest f by {labels[i_hi]} ({fmaxs_a[i_hi]:.4g} Hz)")
        nfull = int(np.sum(cov["n_keep"] == ng))
        part = [n for n in range(len(labels)) if 0 < cov["n_keep"][n] < ng]
        none = [n for n in range(len(labels)) if cov["n_keep"][n] == 0]
        print(f"    {nfull} of {len(labels)} sites cover the whole grid"
              + (f" (extrapolation margin {extrap_decades:.3g} decade)"
                 if extrap_decades > 0 else ""))
        if part:
            print(f"    {len(part)} site(s) get part of the grid:")
            for n in part[:10]:
                print(f"      {labels[n]:<20s} {cov['n_keep'][n]:3d} of {ng} points "
                      f"({fmins_a[n]:.4g} - {fmaxs_a[n]:.4g} Hz)"
                      + (f", {cov['n_extrap'][n]} extrapolated" if cov['n_extrap'][n] else ""))
            if len(part) > 10:
                print(f"      ... and {len(part) - 10} more")
        if none:
            print(f"    WARNING: no grid frequency inside the band of {len(none)} site(s): "
                  + ", ".join(labels[n] for n in none[:10]))
    return grid


# Per-frequency quantities derived from Z; they are on the old grid after an
# interpolation and are therefore removed by interpolate_data().
_DERIVED_FREQ_KEYS = (
    "Zdet", "Zdet_err", "Zssq", "Zssq_err", "Zavg", "Zavg_err",
    "rho", "phi", "rho_err", "phi_err", "dplus", "extrapolated",
)


#: values of ``interp_method`` in :func:`interpolate_data`
INTERP_METHODS = ("gcvspline", "pchip", "gcv_full")


def check_interp_method(name: str) -> str:
    """Return *name* normalised; ``ValueError`` if it is not a known method.

    ``"linear"`` (the old signature default, never implemented) is taken as
    ``"gcvspline"``, with a warning.
    """
    method = str(name).strip().lower()
    if method == "linear":
        warnings.warn("interpolate_data: interp_method='linear' is not implemented; "
                      "using 'gcvspline' as before.", UserWarning, stacklevel=3)
        method = "gcvspline"
    if method not in INTERP_METHODS:
        raise ValueError(f"interp_method must be one of {INTERP_METHODS}, got {name!r}.")
    return method


def _gcv_full_fitter(x: np.ndarray, alpha: float = 1.0):
    """``fit(y) -> spline``: smoothing spline, GCV minimum over a wide lambda range.

    :func:`scipy.interpolate.make_smoothing_spline` with ``lam=None`` searches
    lambda in ``[0, n]`` with a local minimiser and can end far from the
    minimum of the GCV score. Here the score is evaluated on a log grid
    (1e-7 ... 1e6). The hat matrices depend on *x* only, so they are built once
    and used for every component of a station.

    *alpha* > 1 is the modified GCV of Kim and Gu (2004): the score is
    ``mean(res**2) / (1 - alpha * dof / n)**2``; it favours a smoother curve and
    is less easily led by single outliers.  ``alpha = 1`` is plain GCV.
    """
    order = np.argsort(x)
    xs = np.asarray(x, dtype=float)[order]
    n = xs.size
    lams = np.logspace(-7.0, 6.0, 131)
    hats = np.stack([make_smoothing_spline(xs, np.eye(n), lam=lam)(xs) for lam in lams])
    dof = np.trace(hats, axis1=1, axis2=2)

    def fit(y: np.ndarray):
        ys = np.asarray(y, dtype=float)[order]
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.mean((ys - hats @ ys) ** 2, axis=1) / (1.0 - alpha * dof / n) ** 2
            if alpha > 1.0:
                score = np.where(1.0 - alpha * dof / n > 0.0, score, np.inf)
        best = int(np.argmin(np.where(np.isfinite(score), score, np.inf)))
        return make_smoothing_spline(xs, ys, lam=lams[best])

    return fit


def interpolate_data(
    edi_dict: Dict[str, Any],
    *,
    newfreqs: Optional[np.ndarray] = None,
    freq_per_dec: Optional[int] = None,
    interp_method: str = "gcvspline",
    anchor: float = 1.0,
    rtol: float = 1.0e-3,
    extrap_decades: float = 0.0,
    outside: str = "clip",
) -> Dict[str, Any]:
    """Interpolate MT transfer functions to a new frequency grid.

    Parameters
    ----------
    edi_dict : dict
        Site dictionary as returned by :func:`load_edi`.
    newfreqs : array-like, optional
        Target frequency array [Hz] (the preset grid for the survey; see
        :func:`common_freq_grid`).  The site gets those frequencies of it that
        its own band covers (see *extrap_decades*, *outside*), in the order
        given.  Takes priority over *freq_per_dec*.
    freq_per_dec : int, optional
        Number of frequencies per decade.  Used when *newfreqs* is not given.
        The grid is anchored on absolute decades (:func:`make_freq_grid`):
        ``f = anchor * 10**(k / freq_per_dec)`` with integer ``k`` inside the
        band of this site, so all such grids are subsets of one grid.  For a
        survey, build the grid once with :func:`common_freq_grid` and pass it as
        *newfreqs* instead.  (Before 2026-11-20 the grid was a ``linspace`` from
        the site's own lowest to highest frequency, so it differed from site to
        site.)
    interp_method : {"gcvspline", "pchip", "gcv_full"}, optional
        How Z, T, P and rot are resampled in log-frequency:

        - ``"gcvspline"`` (default): smoothing spline with SciPy's own GCV
          choice of lambda (``make_spline``).  SciPy searches lambda in
          ``[0, n]`` only; on noisy components it can end at ``n`` (nearly a
          straight line) although the GCV score has a lower minimum.
        - ``"pchip"``: shape-preserving piecewise cubic Hermite interpolation;
          the curve passes through the data, nothing is smoothed.
        - ``"gcv_full"``: smoothing spline with the GCV minimum searched over
          1e-7 ... 1e6.  Where GCV favours no smoothing, the result passes
          (almost) through the data.

        The error arrays (Z_err, T_err, P_err) are interpolated linearly in
        log-frequency with every method (a spline can make variances negative).
    anchor : float, optional
        Frequency [Hz] that is a grid point for *freq_per_dec*.  Default 1.
    rtol : float, optional
        Relative tolerance for the band edges.  Default 1e-3.
    extrap_decades : float, optional
        Target frequencies up to this many decades outside the data band are
        kept and **extrapolated**; use ``1/x`` for "less than 1/x of a decade".
        Default 0 (no extrapolation: only grid frequencies inside the band).
        The extrapolation is linear in log-frequency, continuing the
        curve of Z, T, P with its value and slope at the edge of the band
        (an unconstrained cubic would run away); the error arrays keep their
        edge value.  Extrapolated data are therefore guesses with the error of
        the last measured frequency: keep the margin small, or inflate their
        errors using the ``extrapolated`` flag.
    outside : {"clip", "raise"}, optional
        What to do with target frequencies beyond the band plus
        *extrap_decades*.  ``"clip"`` (default): leave them out, so the site
        gets only the part of the grid that its band covers.  ``"raise"``:
        ``ValueError``.  If no target frequency is left, ``ValueError`` is
        raised in both cases.

    Returns
    -------
    dict
        Updated site dictionary with arrays resampled onto the new frequencies
        and the boolean array ``extrapolated`` (nf,) that marks the
        extrapolated ones.  For *freq_per_dec* the order follows
        ``freq_order`` of the input (ascending unless it is ``"dec"``);
        ``freq_order`` is set to match the new array.  Derived quantities that
        live on the old grid (Zdet, Zssq, Zavg, rho, phi, their errors, dplus)
        are removed; recompute them afterwards.
    """
    method = check_interp_method(interp_method)
    edi_new = dict(edi_dict)

    freq_old = np.asarray(edi_new["freq"], dtype=float).ravel()
    old_logf = np.log10(freq_old)
    lf_min, lf_max = float(old_logf.min()), float(old_logf.max())

    tag = str(edi_new.get("freq_order") or "").lower()
    if tag not in ("inc", "dec"):
        tag = "dec" if (freq_old.size > 1 and freq_old[-1] < freq_old[0]) else "inc"

    outside = str(outside).lower()
    if outside not in ("clip", "raise"):
        raise ValueError("interpolate_data: outside must be 'clip' or 'raise'.")

    if newfreqs is not None:
        new_freq = np.asarray(newfreqs, dtype=float).ravel().copy()
    elif freq_per_dec is not None:
        new_freq = make_freq_grid(
            freq_per_dec, float(freq_old.min()), float(freq_old.max()),
            anchor=anchor, rtol=rtol, order=tag)
    else:
        raise ValueError(
            "interpolate_data: provide either 'newfreqs' or 'freq_per_dec'.")

    if new_freq.size == 0:
        raise ValueError("interpolate_data: target frequency grid is empty.")
    if not np.all(np.isfinite(new_freq) & (new_freq > 0.0)):
        raise ValueError("interpolate_data: target frequencies must be finite and > 0.")

    keep, extrap = _grid_cover(np.log10(new_freq), lf_min, lf_max, extrap_decades, rtol)
    if not keep.all():
        if outside == "raise":
            raise ValueError(
                f"interpolate_data: station {edi_new.get('station')!r}: "
                f"{int((~keep).sum())} of {keep.size} target frequencies lie outside the "
                f"data band {freq_old.min():.4g} - {freq_old.max():.4g} Hz plus "
                f"{extrap_decades:g} decade (e.g. {new_freq[~keep][0]:.4g} Hz); "
                f"use outside='clip' or extrap_decades.")
        new_freq = new_freq[keep]
        extrap = extrap[keep]
        if new_freq.size == 0:
            raise ValueError(
                f"interpolate_data: station {edi_new.get('station')!r}: no target "
                f"frequency inside the data band {freq_old.min():.4g} - "
                f"{freq_old.max():.4g} Hz (extrap_decades = {extrap_decades:g}).")
    new_logf = np.log10(new_freq)
    nf = new_logf.size

    if method == "pchip":
        _asc = np.argsort(old_logf)

        def _fit(y):
            return PchipInterpolator(old_logf[_asc], y[_asc])
    elif method == "gcv_full":
        _fit = _gcv_full_fitter(old_logf)
    else:
        def _fit(y):
            return make_spline(old_logf, y, lam=None)

    edi_new["freq"] = new_freq
    if nf > 1 and np.all(np.diff(new_freq) > 0.0):
        edi_new["freq_order"] = "inc"
    elif nf > 1 and np.all(np.diff(new_freq) < 0.0):
        edi_new["freq_order"] = "dec"
    elif nf > 1:
        edi_new["freq_order"] = "keep"

    # target points beyond the band: spline value and slope at the edge, then a
    # straight line in log f (the spline itself would continue as a cubic)
    x_clip = np.clip(new_logf, lf_min, lf_max)
    below = new_logf < lf_min
    above = new_logf > lf_max

    def _eval_spline(spl) -> np.ndarray:
        y = np.asarray(spl(x_clip))
        if below.any():
            y[below] = spl(lf_min) + spl(lf_min, 1) * (new_logf[below] - lf_min)
        if above.any():
            y[above] = spl(lf_max) + spl(lf_max, 1) * (new_logf[above] - lf_max)
        return y

    def _interp_any(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((nf,) + arr.shape[1:], dtype=arr.dtype)
        for idx in np.ndindex(arr.shape[1:]):
            y = arr[(slice(None),) + idx]
            if np.iscomplexobj(y):
                sr = _fit(y.real)
                si = _fit(y.imag)
                out[(slice(None),) + idx] = _eval_spline(sr) + 1j * _eval_spline(si)
            else:
                s = _fit(y)
                out[(slice(None),) + idx] = _eval_spline(s)
        return out

    # Error arrays: piecewise-linear in log-frequency (constant beyond the
    # band).  A smoothing spline of a variance can go negative (it did, down to
    # -10 for noisy data), which turns into NaN in every later error
    # propagation; linear interpolation of non-negative values stays
    # non-negative.
    _order = np.argsort(old_logf)
    _xs = old_logf[_order]

    def _interp_err(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((nf,) + arr.shape[1:], dtype=arr.dtype)
        for idx in np.ndindex(arr.shape[1:]):
            y = arr[(slice(None),) + idx][_order]
            if np.iscomplexobj(y):
                out[(slice(None),) + idx] = (np.interp(new_logf, _xs, y.real)
                                             + 1j * np.interp(new_logf, _xs, y.imag))
            else:
                out[(slice(None),) + idx] = np.interp(new_logf, _xs, y)
        return out

    for key in ["Z", "T", "P", "rot"]:
        if key in edi_new and edi_new[key] is not None:
            edi_new[key] = _interp_any(np.asarray(edi_new[key]))
    for key in ["Z_err", "T_err", "P_err"]:
        if key in edi_new and edi_new[key] is not None:
            edi_new[key] = _interp_err(np.asarray(edi_new[key]))

    for key in _DERIVED_FREQ_KEYS:
        edi_new.pop(key, None)
    edi_new["extrapolated"] = np.asarray(extrap, dtype=bool)

    return edi_new


#: values of ``method`` in :func:`smooth_data`
SMOOTH_METHODS = ("gcv", "savgol")


def check_smooth_method(name: str) -> str:
    """Return *name* normalised; ``ValueError`` if it is not a known method."""
    method = str(name).strip().lower()
    if method not in SMOOTH_METHODS:
        raise ValueError(f"smooth method must be one of {SMOOTH_METHODS}, got {name!r}.")
    return method


def smooth_data(
    edi_dict: Dict[str, Any],
    *,
    method: str = "gcv",
    gcv_alpha: float = 1.0,
    z_normalise: bool = True,
    window_decades: float = 0.7,
    polyorder: int = 2,
) -> Dict[str, Any]:
    """Smooth Z, T (and P, if present) along frequency; the frequencies stay.

    Parameters
    ----------
    edi_dict : dict
        Site dictionary (:func:`load_edi`, :func:`interpolate_data`).
    method : {"gcv", "savgol"}, optional
        ``"gcv"`` (default): cubic smoothing spline in log10(f); lambda from the
        GCV minimum searched over 1e-7 ... 1e6, separately for every real
        part (Re and Im of each component), so that the amount of smoothing
        follows the noise of that part.  Works on any frequency spacing.
        ``"savgol"``: Savitzky-Golay filter (local polynomial) with a fixed
        window; needs frequencies that are equally spaced in log f (run
        :func:`interpolate_data` onto a grid first).
    gcv_alpha : float, optional
        ``"gcv"`` only.  1.0 (default) is plain GCV.  Values around 1.4 (modified
        GCV, Kim and Gu 2004) smooth more; on a sparse sounding this removes
        narrow real features, so look at the result.
    z_normalise : bool, optional
        ``"gcv"`` only.  Z is divided by a smooth envelope, ``sqrt(|Zxy*Zyx|)``
        (itself a GCV spline of its logarithm), before it is smoothed and
        multiplied back afterwards (default).  Z spans orders of magnitude and
        one lambda cannot suit both ends: without this the diagonal
        components can be flattened to a straight line.
    window_decades : float, optional
        ``"savgol"`` only.  Full window width in decades of frequency (rounded
        to an odd number of points).  Default 0.7.
    polyorder : int, optional
        ``"savgol"`` only.  Order of the local polynomial (default 2).

    Returns
    -------
    dict
        Copy with smoothed ``Z``, ``T`` (and ``P``).  The errors are not
        changed.  ``extrapolated`` is kept (the frequencies are the same);
        the other derived quantities (Zdet, Zssq, Zavg, rho, phi, dplus) refer
        to the unsmoothed data and are removed: recompute them afterwards.

    Raises
    ------
    ValueError
        Unknown *method*; non-finite values; fewer than 5 frequencies
        (``"gcv"``); frequencies not equally spaced in log f (``"savgol"``);
        duplicate frequencies.

    Notes
    -----
    Smoothing the data and keeping the errors makes neighbouring frequencies
    dependent: the error bars no longer describe independent data.  In a test on
    a synthetic 1-D earth with noise, the ``"gcv"`` method with ``z_normalise``
    halved the rms error of the unsmoothed data on a coarser grid; without the
    normalisation it made the diagonal impedances up to ten times worse.
    """
    method = check_smooth_method(method)
    edi_new = dict(edi_dict)

    freq = np.asarray(edi_new["freq"], dtype=float).ravel()
    n = freq.size
    order = np.argsort(freq)
    xs = np.log10(freq[order])
    if n > 1 and np.any(np.diff(xs) <= 0.0):
        raise ValueError("smooth_data: duplicate frequencies.")

    keys = [k for k in ("Z", "T", "P") if edi_new.get(k) is not None]
    for k in keys:
        a = np.asarray(edi_new[k])
        if a.shape[0] != n:
            raise ValueError(f"smooth_data: {k} has {a.shape[0]} rows, freq has {n}.")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"smooth_data: {k} has non-finite values (drop invalid periods first).")

    def _each_part(arr, fn):
        """Apply fn(1-d real, sorted by frequency) to every real part of arr."""
        a = np.asarray(arr)[order]
        out = np.empty_like(a)
        for idx in np.ndindex(a.shape[1:]):
            col = a[(slice(None),) + idx]
            if np.iscomplexobj(col):
                out[(slice(None),) + idx] = fn(col.real) + 1j * fn(col.imag)
            else:
                out[(slice(None),) + idx] = fn(col)
        res = np.empty_like(out)
        res[order] = out
        return res

    if method == "gcv":
        if n < 5:
            raise ValueError(f"smooth_data: 'gcv' needs at least 5 frequencies, got {n}.")
        fit = _gcv_full_fitter(xs, alpha=float(gcv_alpha))

        def _sm(y):
            return np.asarray(fit(y)(xs))

        env = None
        if z_normalise and "Z" in keys:
            Zs = np.asarray(edi_new["Z"])[order]
            e = np.sqrt(np.abs(Zs[:, 0, 1] * Zs[:, 1, 0]))
            bad = ~(np.isfinite(e) & (e > 0.0))
            if bad.any():
                e[bad] = np.sqrt(np.sum(np.abs(Zs[bad]) ** 2, axis=(1, 2)))
            if not np.all(e > 0.0):
                raise ValueError("smooth_data: Z is zero at some frequency; cannot normalise.")
            env = np.empty(n)
            env[order] = 10.0 ** _sm(np.log10(e))
        for k in keys:
            if k == "Z" and env is not None:
                edi_new[k] = _each_part(
                    np.asarray(edi_new[k]) / env[:, None, None], _sm) * env[:, None, None]
            else:
                edi_new[k] = _each_part(edi_new[k], _sm)
    else:
        d = np.diff(xs)
        if n < 3 or not np.allclose(d, d.mean(), rtol=1.0e-3, atol=0.0):
            raise ValueError(
                "smooth_data: 'savgol' needs frequencies equally spaced in log f; "
                "interpolate onto a grid first (freq_per_dec or n_freq).")
        po = int(polyorder)
        npts = int(round(float(window_decades) / float(d.mean())))
        npts = max(npts, po + 2)
        if npts % 2 == 0:
            npts += 1                      # the window must be odd
        if npts > n:
            npts = n if n % 2 == 1 else n - 1
        if npts <= po:
            raise ValueError(
                f"smooth_data: {n} frequencies are too few for a polynomial of order {po}.")

        def _sg(y):
            return savgol_filter(y, npts, po, mode="interp")

        for k in keys:
            edi_new[k] = _each_part(edi_new[k], _sg)

    for key in _DERIVED_FREQ_KEYS:
        if key != "extrapolated":
            edi_new.pop(key, None)
    return edi_new


def decimate_data(
    edi_dict: Dict[str, Any],
    *,
    freqs: Optional[np.ndarray] = None,
    step: Optional[int] = None,
    rtol: float = 1.0e-3,
) -> Dict[str, Any]:
    """Keep only some of the frequencies of a site (no interpolation).

    Parameters
    ----------
    edi_dict : dict
        Site dictionary.
    freqs : array-like, optional
        Frequencies [Hz] to keep; a site frequency is kept if it matches one of
        them within *rtol* (relative).  Use this for a survey: give every site
        the same *freqs* (e.g. ``grid[::step]`` of the survey grid) and all
        sites stay on common frequencies.
    step : int, optional
        Keep every *step*-th frequency of the site, counted from its first
        one.  Sites with different bands are then NOT on common frequencies;
        use *freqs* for a survey.  Give *freqs* or *step*, not both.
    rtol : float, optional
        Relative tolerance of the match (default 1e-3).

    Returns
    -------
    dict
        Copy with freq, Z, T, P, rot, Z_err, T_err, P_err and ``extrapolated``
        reduced to the kept frequencies; Zdet, Zssq, Zavg, rho, phi, dplus are
        removed (recompute them).

    Raises
    ------
    ValueError
        Neither or both of *freqs* and *step* given; no frequency kept.

    Notes
    -----
    Decimating noisy data keeps the noise of the points that are kept;
    smooth first (:func:`smooth_data`), or the points between are lost without
    having been averaged.
    """
    if (freqs is None) == (step is None):
        raise ValueError("decimate_data: give freqs or step (one of them).")
    edi_new = dict(edi_dict)
    freq = np.asarray(edi_new["freq"], dtype=float).ravel()
    n = freq.size
    if freqs is not None:
        tgt = np.log10(np.asarray(freqs, dtype=float).ravel())
        if tgt.size == 0:
            raise ValueError("decimate_data: freqs is empty.")
        dl = np.log10(1.0 + float(rtol))
        keep = np.min(np.abs(np.log10(freq)[:, None] - tgt[None, :]), axis=1) <= dl
    else:
        st = int(step)
        if st < 1:
            raise ValueError("decimate_data: step must be >= 1.")
        keep = np.zeros(n, dtype=bool)
        keep[::st] = True
    if not keep.any():
        raise ValueError(
            f"decimate_data: station {edi_new.get('station')!r}: no frequency kept.")

    for key in ("freq", "Z", "T", "P", "rot", "Z_err", "T_err", "P_err", "extrapolated"):
        a = edi_new.get(key)
        if a is not None:
            a = np.asarray(a)
            if a.ndim >= 1 and a.shape[0] == n:
                edi_new[key] = a[keep]
    for key in _DERIVED_FREQ_KEYS:
        if key != "extrapolated":
            edi_new.pop(key, None)
    return edi_new


def set_errors(
    data_dict: Dict[str, Any],
    *,
    mode: str = "fix",
    Z_rel: Optional[np.ndarray] = None,
    Z_rel_mode: str = "ij",
    T_abs: Optional[np.ndarray] = None,
    PT_abs: Optional[np.ndarray] = None,
    err_kind: Optional[str] = None,
    add_noise: bool = False,
    random_state: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Set or floor impedance, tipper, and phase-tensor error arrays.

    Parameters
    ----------
    data_dict : dict
        Site dictionary as returned by :func:`load_edi`.
    mode : ``"fix"`` | ``"floor"``
        ``"fix"``   — replace existing errors unconditionally.
        ``"floor"`` — only raise existing errors; values already larger are
                      left unchanged.
    Z_rel : array-like of shape (4,) or scalar, optional
        Relative error levels for Z components ordered
        ``[xx, xy, yx, yy]``.  Interpretation depends on *Z_rel_mode*.
    Z_rel_mode : ``"ij"`` | ``"ij*ii"``
        ``"ij"``    — σ_ij = Z_rel_ij × |Z_ij(ω)|
        ``"ij*ii"`` — σ_ij = Z_rel_ij × √(|Z_ii(ω)| × |Z_ij(ω)|) for
                      off-diagonal; diagonal treated as ``"ij"``.
    T_abs : array-like of shape (2,) or scalar, optional
        Absolute (constant) error levels for tipper components [Tx, Ty].
        A scalar is broadcast to both components.
    PT_abs : array-like of shape (4,) or scalar, optional
        Absolute (constant) error levels for phase-tensor components ordered
        ``[xx, xy, yx, yy]``.
    err_kind : ``"var"`` | ``"std"`` | None
        Output error convention.  ``None`` inherits from
        ``data_dict["err_kind"]`` (default ``"var"``).
    add_noise : bool, optional
        If ``True``, perturb the data arrays in place by drawing independent
        Gaussian noise N(0, σ) using the fixed error levels σ computed for
        this call.  Only permitted when ``mode="fix"``; raises
        ``ValueError`` otherwise.

        - **Z**: real and imaginary parts are perturbed independently, each
          from N(0, σ/√2), so the total complex perturbation has standard
          deviation σ per component.
        - **T**: same complex splitting as Z (real and imaginary parts each
          from N(0, σ/√2)).
        - **P**: real-valued; each element perturbed from N(0, σ).

        Default is ``False``.
    random_state : numpy.random.Generator or None, optional
        Random generator used when ``add_noise=True``.  Pass a seeded
        generator for reproducible results.  ``None`` creates a fresh
        default generator.

    Returns
    -------
    dict
        Updated site dictionary with ``Z_err``, ``T_err``, ``P_err``
        replaced or raised according to *mode*, and (when ``add_noise=True``)
        with ``Z``, ``T``, ``P`` replaced by noise-perturbed copies and the
        unmodified originals preserved as ``Z_orig``, ``T_orig``, ``P_orig``.

    Notes
    -----
    Only the arrays explicitly requested are modified — pass only the
    keyword arguments you need.  Missing ones are silently skipped.

    Errors are stored in the convention given by *err_kind*: variances (σ²)
    if ``"var"``, standard deviations (σ) if ``"std"``.

    When ``add_noise=True``, the ``*_orig`` keys are only added for the
    components that were actually perturbed (i.e. only when the corresponding
    ``Z_rel`` / ``T_abs`` / ``PT_abs`` argument was supplied and the matching
    data array was present in the dict).
    """
    edi_new = dict(data_dict)

    _ek = err_kind if err_kind is not None else str(
        edi_new.get("err_kind", "var")).strip().lower()
    _ek = "std" if _ek.startswith("std") else "var"

    mode = mode.strip().lower()
    if mode not in ("fix", "floor"):
        raise ValueError(
            f"set_errors: mode must be 'fix' or 'floor', got '{mode}'.")

    if add_noise and mode != "fix":
        raise ValueError(
            "set_errors: add_noise=True is only permitted with mode='fix'.")

    _rng = random_state if random_state is not None else np.random.default_rng()

    Z_rel_mode = Z_rel_mode.strip().lower()
    if Z_rel_mode not in ("ij", "ij*ii"):
        raise ValueError(
            f"set_errors: Z_rel_mode must be 'ij' or 'ij*ii', "
            f"got '{Z_rel_mode}'.")

    def _apply(existing: Optional[np.ndarray],
               target_std: np.ndarray) -> np.ndarray:
        """Return the new error array in the requested err_kind convention."""
        target = target_std ** 2 if _ek == "var" else target_std
        if mode == "fix" or existing is None:
            return target
        # floor: element-wise max in std space, then convert
        cur_std = (np.sqrt(np.asarray(existing, dtype=float))
                   if _ek == "var" else np.asarray(existing, dtype=float))
        floored = np.maximum(cur_std, target_std)
        return floored ** 2 if _ek == "var" else floored

    # ------------------------------------------------------------------
    # Z errors — relative to the data
    # ------------------------------------------------------------------
    if Z_rel is not None and edi_new.get("Z") is not None:
        Z = np.asarray(edi_new["Z"], dtype=np.complex128)   # (n, 2, 2)
        n = Z.shape[0]

        rel = np.asarray(Z_rel, dtype=float).ravel()
        if rel.size == 1:
            rel = np.full(4, rel[0])
        if rel.size != 4:
            raise ValueError("Z_rel must have 1 or 4 elements.")
        rel = rel.reshape(2, 2)   # [[xx, xy], [yx, yy]]

        absZ = np.abs(Z)          # (n, 2, 2)
        sigma_Z = np.zeros((n, 2, 2), dtype=float)

        for ci in range(2):
            for cj in range(2):
                r = rel[ci, cj]
                if Z_rel_mode == "ij" or ci == cj:
                    sigma_Z[:, ci, cj] = r * absZ[:, ci, cj]
                else:
                    # off-diagonal: geometric mean of diagonal and off-diag
                    sigma_Z[:, ci, cj] = r * np.sqrt(
                        absZ[:, ci, ci] * absZ[:, ci, cj])

        edi_new["Z_err"] = _apply(edi_new.get("Z_err"), sigma_Z)

        if add_noise:
            # Perturb real and imaginary parts independently from
            # N(0, σ/√2) so the total complex noise has std = σ.
            s = sigma_Z / np.sqrt(2.0)
            noise = (_rng.standard_normal(Z.shape) * s
                     + 1j * _rng.standard_normal(Z.shape) * s)
            edi_new["Z_orig"] = Z.copy()
            edi_new["Z"] = Z + noise

    # ------------------------------------------------------------------
    # Tipper errors — absolute / constant
    # ------------------------------------------------------------------
    if T_abs is not None and edi_new.get("T") is not None:
        T = np.asarray(edi_new["T"], dtype=np.complex128)   # (n, 1, 2)
        n = T.shape[0]

        t_abs = np.asarray(T_abs, dtype=float).ravel()
        if t_abs.size == 1:
            t_abs = np.array([t_abs[0], t_abs[0]])
        if t_abs.size != 2:
            raise ValueError("T_abs must have 1 or 2 elements [Tx, Ty].")

        sigma_T = np.zeros((n, 1, 2), dtype=float)
        sigma_T[:, 0, 0] = t_abs[0]
        sigma_T[:, 0, 1] = t_abs[1]

        edi_new["T_err"] = _apply(edi_new.get("T_err"), sigma_T)

        if add_noise:
            s = sigma_T / np.sqrt(2.0)
            noise = (_rng.standard_normal(T.shape) * s
                     + 1j * _rng.standard_normal(T.shape) * s)
            edi_new["T_orig"] = T.copy()
            edi_new["T"] = T + noise

    # ------------------------------------------------------------------
    # Phase-tensor errors — absolute / constant
    # ------------------------------------------------------------------
    if PT_abs is not None and edi_new.get("P") is not None:
        P = np.asarray(edi_new["P"], dtype=float)           # (n, 2, 2)
        n = P.shape[0]

        pt_abs = np.asarray(PT_abs, dtype=float).ravel()
        if pt_abs.size == 1:
            pt_abs = np.full(4, pt_abs[0])
        if pt_abs.size != 4:
            raise ValueError("PT_abs must have 1 or 4 elements.")
        pt_abs = pt_abs.reshape(2, 2)

        sigma_PT = np.broadcast_to(
            pt_abs[np.newaxis], (n, 2, 2)).copy().astype(float)

        edi_new["P_err"] = _apply(edi_new.get("P_err"), sigma_PT)

        if add_noise:
            # P is real-valued: single draw from N(0, σ).
            edi_new["P_orig"] = P.copy()
            edi_new["P"] = P + _rng.standard_normal(P.shape) * sigma_PT

    return edi_new


def _rotate_err(err: np.ndarray, R: np.ndarray, *, err_kind: str,
                tipper: bool = False) -> np.ndarray:
    """Propagate independent component errors through a rotation (first order).

    The rotation is linear in the components, ``Z'_ij = sum_kl R_ik R_jl Z_kl``
    (the phase tensor transforms in the same way; the tipper as
    ``T'_j = sum_l R_jl T_l``).  For components with independent errors the
    variances therefore transform with the SQUARED weights,
    ``var'_ij = sum_kl (R_ik R_jl)**2 var_kl``, which is ``Q V Q^T`` with
    ``Q = R**2`` (element-wise).  Rotating the error array like a tensor
    (``R E R^T``) is not correct: the signs of R enter, and the result can be
    negative (at 90 degrees the xy error became ``-err_yx``).

    Parameters
    ----------
    err : numpy.ndarray
        Error array, ``(n, 2, 2)`` for Z and P, ``(n, 1, 2)`` for the tipper.
    R : numpy.ndarray
        Rotation matrix ``[[c, s], [-s, c]]`` of the data rotation.
    err_kind : {"var", "std"}
        Convention of ``err``; the result is returned in the same convention.
    tipper : bool
        True for a ``(n, 1, 2)`` tipper error array.

    Returns
    -------
    numpy.ndarray
        Rotated error array, same shape and convention as ``err``.
    """
    E = np.asarray(err, dtype=float)
    Q = R ** 2
    V = E if err_kind == "var" else E ** 2
    if tipper:
        Vr = np.einsum("jl,nal->naj", Q, V)
    else:
        Vr = np.einsum("ik,jl,nkl->nij", Q, Q, V)
    return Vr if err_kind == "var" else np.sqrt(Vr)


def rotate_data(edi_dict: Dict[str, Any], angle: float = 0.0, degrees: bool = True) -> Dict[str, Any]:
    """Rotate transfer functions by a fixed horizontal rotation angle.

    Parameters
    ----------
    edi_dict : dict
        Site dictionary as returned by :func:`load_edi` (not modified).
    angle : float
        Rotation angle; the x axis turns towards the y axis by ``angle``.
    degrees : bool
        ``angle`` is in degrees (default) or in radians.

    Returns
    -------
    dict
        Copy of ``edi_dict`` with rotated ``Z``, ``T``, ``P``, their error
        arrays, and ``rot`` increased by ``angle`` [deg].

    Notes
    -----
    With ``R = [[c, s], [-s, c]]``, ``c = cos(angle)``, ``s = sin(angle)``:
    ``Z' = R Z R^T``, ``P' = R P R^T``, ``T' = T R^T``.

    The error arrays (``Z_err``, ``T_err``, ``P_err``) are propagated to first
    order, ``var'_ij = sum_kl (R_ik R_jl)**2 var_kl`` (tipper:
    ``var'_j = sum_l R_jl**2 var_l``), and stay in the convention of
    ``edi_dict["err_kind"]`` (``"var"`` if missing).  The components are taken
    as uncorrelated, because the covariances between them are not stored, so
    the rotated errors are an approximation; they are never negative.  An
    angle that is a multiple of 90 degrees only permutes them.  (Before
    2026-12-21 the error arrays were rotated like tensors, ``R E R^T``, which
    gave wrong and even negative errors.)

    Rotate ONCE, by the total angle: two rotations in a row give the same Z, T
    and P as one, but not the same errors, because the components of the first
    result are correlated and that is not tracked.

    The rotation invariants ``Zdet``, ``Zssq``, ``Zavg`` and their errors are
    not touched; run the "derived" stage after the rotation if quantities that
    depend on the components are wanted.
    """
    edi_new = dict(edi_dict)

    ang = np.radians(angle) if degrees else float(angle)
    c = np.cos(ang)
    s = np.sin(ang)
    R = np.array([[c, s], [-s, c]], dtype=float)

    _ek = "std" if str(edi_new.get("err_kind", "var")).strip().lower().startswith("std") else "var"

    if edi_new.get("Z") is not None:
        Z = np.asarray(edi_new["Z"], dtype=np.complex128)
        Zr = np.empty_like(Z)
        for k in range(Z.shape[0]):
            Zr[k] = R @ Z[k] @ R.T
        edi_new["Z"] = Zr

    if edi_new.get("P") is not None:
        A = np.asarray(edi_new["P"], dtype=float)
        Ar = np.empty_like(A)
        for k in range(A.shape[0]):
            Ar[k] = R @ A[k] @ R.T
        edi_new["P"] = Ar

    # errors: propagated, not rotated like tensors (see _rotate_err)
    for key in ["Z_err", "P_err"]:
        if edi_new.get(key) is not None:
            edi_new[key] = _rotate_err(edi_new[key], R, err_kind=_ek)

    if edi_new.get("T") is not None:
        T = np.asarray(edi_new["T"], dtype=np.complex128)
        Tr = np.empty_like(T)
        for k in range(T.shape[0]):
            Tr[k] = T[k] @ R.T
        edi_new["T"] = Tr

    if edi_new.get("T_err") is not None:
        edi_new["T_err"] = _rotate_err(edi_new["T_err"], R, err_kind=_ek, tipper=True)

    if edi_new.get("rot") is not None:
        rot = np.asarray(edi_new["rot"], dtype=float)
        edi_new["rot"] = rot + (angle if degrees else np.degrees(angle)) * np.ones_like(rot)

    return edi_new


# ---------------------------------------------------------------------------
# Error propagation helpers (analytic delta method and parametric bootstrap)
# ---------------------------------------------------------------------------

def _sigma_from_err(
    err: np.ndarray,
    *,
    err_kind: str,
) -> np.ndarray:
    """Convert an error/uncertainty array to 1-sigma standard deviations.

    Parameters
    ----------
    err : numpy.ndarray
        Error array (typically ``Z_err``) of shape ``(n, 2, 2)``.
    err_kind : {"var", "std"}
        Interpretation of ``err``. If ``"var"``, entries are variances and
        are square-rooted. If ``"std"``, entries are already 1-sigma standard
        deviations.

    Returns
    -------
    numpy.ndarray
        1-sigma standard deviations with the same shape as ``err``.

    Notes
    -----
    This helper treats the provided errors as referring to the *complex*
    impedance entry. When generating perturbations, real and imaginary parts
    are assumed independent and receive equal variance, i.e.
    ``Var(Re Z) = Var(Im Z) = sigma_complex**2 / 2``.
    """
    err = np.asarray(err, dtype=float)
    if err_kind == "var":
        return np.sqrt(err)
    if err_kind == "std":
        return err
    raise ValueError("err_kind must be 'var' or 'std'.")


def _z_to_x8(Zk: np.ndarray) -> np.ndarray:
    """Pack a complex 2×2 impedance into an 8-vector [Re/Im per entry].

    Parameters
    ----------
    Zk : numpy.ndarray
        Complex impedance matrix of shape ``(2, 2)``.

    Returns
    -------
    numpy.ndarray
        1-D float array of length 8 ordered as::

            [Zxx_re, Zxx_im, Zxy_re, Zxy_im, Zyx_re, Zyx_im, Zyy_re, Zyy_im]
    """
    Zk = np.asarray(Zk, dtype=np.complex128)
    return np.array(
        [
            Zk[0, 0].real, Zk[0, 0].imag,
            Zk[0, 1].real, Zk[0, 1].imag,
            Zk[1, 0].real, Zk[1, 0].imag,
            Zk[1, 1].real, Zk[1, 1].imag,
        ],
        dtype=float,
    )


def _x8_to_z(x: np.ndarray) -> np.ndarray:
    """Unpack an 8-vector [Re/Im per entry] into a complex 2×2 impedance.

    Parameters
    ----------
    x : numpy.ndarray
        1-D float array of length 8 as produced by :func:`_z_to_x8`.

    Returns
    -------
    numpy.ndarray
        Complex array of shape ``(2, 2)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size != 8:
        raise ValueError("x must have length 8.")
    return np.array(
        [
            [x[0] + 1j * x[1], x[2] + 1j * x[3]],
            [x[4] + 1j * x[5], x[6] + 1j * x[7]],
        ],
        dtype=np.complex128,
    )


def _x8_part_variances(sigma_complex_2x2: np.ndarray) -> np.ndarray:
    """Build per-component variances for the 8-vector representation.

    Parameters
    ----------
    sigma_complex_2x2 : numpy.ndarray
        1-sigma standard deviations of complex impedance entries, shape
        ``(2, 2)``.

    Returns
    -------
    numpy.ndarray
        Variances for the packed 8-vector (length 8) assuming independent
        real/imag parts with equal split, i.e. ``Var(Re)=Var(Im)=sigma^2/2``.
    """
    s = np.asarray(sigma_complex_2x2, dtype=float)
    if s.shape != (2, 2):
        raise ValueError("sigma_complex_2x2 must have shape (2, 2).")
    v00 = (s[0, 0] ** 2) / 2.0
    v01 = (s[0, 1] ** 2) / 2.0
    v10 = (s[1, 0] ** 2) / 2.0
    v11 = (s[1, 1] ** 2) / 2.0
    return np.array([v00, v00, v01, v01, v10, v10, v11, v11], dtype=float)


def _finite_diff_jacobian(
    fun,
    x0: np.ndarray,
    *,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Central finite-difference Jacobian of a vector-valued function.

    Parameters
    ----------
    fun : callable
        Function mapping ``x -> y`` where ``x`` is shape ``(p,)`` and the
        returned ``y`` is 1-D (shape ``(m,)``).
    x0 : numpy.ndarray
        Expansion point (shape ``(p,)``).
    eps : float, optional
        Relative step factor. The step for component i is
        ``h_i = eps * (abs(x0_i) + 1)``.

    Returns
    -------
    numpy.ndarray
        Jacobian matrix with shape ``(m, p)``.
    """
    x0 = np.asarray(x0, dtype=float).ravel()
    y0 = np.asarray(fun(x0), dtype=float).ravel()
    m = y0.size
    p = x0.size
    J = np.zeros((m, p), dtype=float)

    for i in range(p):
        h = eps * (abs(x0[i]) + 1.0)
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += h
        xm[i] -= h
        yp = np.asarray(fun(xp), dtype=float).ravel()
        ym = np.asarray(fun(xm), dtype=float).ravel()
        if yp.size != m or ym.size != m:
            raise ValueError("fun must return a consistent 1-D shape.")
        J[:, i] = (yp - ym) / (2.0 * h)

    return J


def _analytic_var_from_Z(
    Z: np.ndarray,
    sigma: np.ndarray,
    fun_real,
    *,
    fd_eps: float = 1.0e-6,
) -> np.ndarray:
    """Delta-method variances for real-valued outputs derived from Z.

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    sigma : numpy.ndarray
        1-sigma standard deviations of the complex impedance entries with the
        same shape as ``Z``.
    fun_real : callable
        Function accepting a complex ``(2, 2)`` impedance matrix and returning
        a real-valued array (any shape). The function is applied per frequency.
    fd_eps : float, optional
        Relative step factor for finite differences.

    Returns
    -------
    numpy.ndarray
        Variances of the flattened output for each frequency, shape
        ``(n, m)`` where ``m`` is the number of output entries. The caller
        can reshape the last dimension to match ``fun_real`` output.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    sigma = np.asarray(sigma, dtype=float)
    if Z.shape != sigma.shape or Z.shape[-2:] != (2, 2):
        raise ValueError("Z and sigma must have the same shape (n, 2, 2).")

    n = Z.shape[0]
    # Determine output size
    y0 = np.asarray(fun_real(Z[0]), dtype=float).ravel()
    m = y0.size
    var_out = np.full((n, m), np.nan, dtype=float)

    for k in range(n):
        Zk = Z[k]
        sigk = sigma[k]
        x0 = _z_to_x8(Zk)
        var_x = _x8_part_variances(sigk)

        def wrap(x):
            return np.asarray(fun_real(_x8_to_z(x)), dtype=float).ravel()

        J = _finite_diff_jacobian(wrap, x0, eps=fd_eps)
        var_out[k] = np.sum((J ** 2) * var_x[None, :], axis=1)

    return var_out


def _analytic_var_complex_scalar_from_Z(
    Z: np.ndarray,
    sigma: np.ndarray,
    fun_complex,
    *,
    fd_eps: float = 1.0e-6,
) -> np.ndarray:
    """Delta-method variance for a complex scalar derived from Z.

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    sigma : numpy.ndarray
        1-sigma standard deviations of the complex impedance entries with the
        same shape as ``Z``.
    fun_complex : callable
        Function accepting a complex ``(2, 2)`` impedance matrix and returning
        a complex scalar (Python complex or 0-D numpy complex).
    fd_eps : float, optional
        Relative step factor for finite differences.

    Returns
    -------
    numpy.ndarray
        Variance proxy for the complex output, shape ``(n,)``. We compute
        variances of real and imaginary parts and return their sum.
    """
    def fun_realimag(Zk):
        v = complex(fun_complex(Zk))
        return np.array([v.real, v.imag], dtype=float)

    var_ri = _analytic_var_from_Z(Z, sigma, fun_realimag, fd_eps=fd_eps)
    return var_ri[:, 0] + var_ri[:, 1]


def _valid_Z_rows(Z: np.ndarray, invalid_sentinel: float = 1.0e30) -> np.ndarray:
    """Return a boolean mask of rows in Z that contain no invalid elements.

    A row is invalid if any element is non-finite or has absolute value
    exceeding ``invalid_sentinel``.

    Parameters
    ----------
    Z : numpy.ndarray, shape (n, 2, 2), complex
    invalid_sentinel : float

    Returns
    -------
    valid : numpy.ndarray of bool, shape (n,)
        ``True`` where the row is fully valid.
    """
    bad = (~np.isfinite(Z.real) | ~np.isfinite(Z.imag) |
           (np.abs(Z.real) > invalid_sentinel) |
           (np.abs(Z.imag) > invalid_sentinel))
    return ~np.any(bad.reshape(Z.shape[0], -1), axis=1)


# ---------------------------------------------------------------------------
# Impedance invariants and D+ test
# ---------------------------------------------------------------------------

def compute_pt(
    Z: np.ndarray,
    Z_err: Optional[np.ndarray] = None,
    *,
    err_kind: str = "var",
    err_method: str = "bootstrap",
    nsim: int = 200,
    fd_eps: float = 1.0e-6,
    invalid_sentinel: float = 1.0e30,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute phase tensor and optionally propagate impedance errors.

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    Z_err : numpy.ndarray or None, optional
        Impedance uncertainties with the same shape as ``Z``. Interpretation
        is set by ``err_kind``.
    err_kind : {"var", "std"}, optional
        Specifies whether ``Z_err`` contains variances (``"var"``) or
        1-sigma standard deviations (``"std"``) of the *complex* impedance
        entries. Default is ``"var"``.
    err_method : {"none", "analytic", "bootstrap", "both"}, optional
        Error propagation method:

        - ``"none"``: do not compute errors (return ``PT_err=None``).
        - ``"analytic"``: delta-method (finite-difference Jacobian).
        - ``"bootstrap"``: parametric bootstrap (Monte-Carlo) using ``nsim``.
        - ``"both"``: return a dict with both error arrays.

        Default is ``"bootstrap"`` to keep backward behaviour.
    nsim : int, optional
        Number of bootstrap realisations for ``err_method="bootstrap"``.
        Default is 200.
    fd_eps : float, optional
        Relative finite-difference step for ``err_method="analytic"``.
        Default is 1e-6.
    random_state : numpy.random.Generator, optional
        Random generator to use for bootstrap. If None, a fresh generator is
        created.

    Returns
    -------
    PT : numpy.ndarray
        Phase tensor array of shape ``(n, 2, 2)`` (real-valued).
        Rows whose Z contains any invalid element are set to ``np.nan``.
    PT_err : numpy.ndarray or None
        Error estimate with shape ``(n, 2, 2)`` in the same convention as
        ``err_kind`` (variance if ``"var"``, standard deviation if ``"std"``),
        or a dict ``{"analytic": ..., "bootstrap": ...}`` if
        ``err_method="both"``.  Invalid rows are ``np.nan``.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.shape[-2:] != (2, 2):
        raise ValueError("Z must have shape (n, 2, 2).")

    n = Z.shape[0]
    PT = np.full((n, 2, 2), np.nan, dtype=float)

    valid = _valid_Z_rows(Z, invalid_sentinel=invalid_sentinel)

    # Deterministic phase tensor — skip invalid rows
    for k in range(n):
        if not valid[k]:
            continue
        X = Z[k].real
        Y = Z[k].imag
        try:
            X_inv = np.linalg.inv(X)
        except np.linalg.LinAlgError:
            continue
        PT[k] = X_inv @ Y

    if Z_err is None or err_method.lower() in ("none", "off", "false", "0"):
        return PT, None

    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")

    method = err_method.lower()
    if method not in ("analytic", "bootstrap", "both"):
        raise ValueError("err_method must be one of: 'none', 'analytic', 'bootstrap', 'both'.")

    sigma = _sigma_from_err(Z_err, err_kind=err_kind)

    # ---------------------- analytic (delta method)
    PT_err_analytic = None
    if method in ("analytic", "both"):

        def fun_real(Zk):
            X = Zk.real
            Y = Zk.imag
            try:
                X_inv = np.linalg.inv(X)
            except np.linalg.LinAlgError:
                return np.full((2, 2), np.nan, dtype=float)
            return (X_inv @ Y)

        var_flat = _analytic_var_from_Z(Z, sigma, fun_real, fd_eps=fd_eps)
        var_PT = var_flat.reshape(n, 2, 2)
        var_PT[~valid] = np.nan
        PT_err_analytic = var_PT if err_kind == "var" else np.sqrt(var_PT)

    # ---------------------- bootstrap (parametric)
    PT_err_boot = None
    if method in ("bootstrap", "both"):
        rng = np.random.default_rng() if random_state is None else random_state
        P_sims = np.full((nsim, n, 2, 2), np.nan, dtype=float)

        for sidx in range(nsim):
            d_re = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            d_im = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            Zs = (Z.real + d_re) + 1j * (Z.imag + d_im)

            for k in range(n):
                if not valid[k]:
                    continue
                X = Zs[k].real
                Y = Zs[k].imag
                try:
                    X_inv = np.linalg.inv(X)
                except np.linalg.LinAlgError:
                    continue
                P_sims[sidx, k] = X_inv @ Y

        with np.errstate(invalid="ignore"):
            var_PT = np.nanvar(P_sims, axis=0)
        PT_err_boot = var_PT if err_kind == "var" else np.sqrt(var_PT)

    if method == "analytic":
        return PT, PT_err_analytic
    if method == "bootstrap":
        return PT, PT_err_boot
    return PT, {"analytic": PT_err_analytic, "bootstrap": PT_err_boot}


def compute_zdet(
    Z: np.ndarray,
    Z_err: Optional[np.ndarray] = None,
    *,
    err_kind: str = "var",
    err_method: str = "bootstrap",
    nsim: int = 200,
    fd_eps: float = 1.0e-6,
    invalid_sentinel: float = 1.0e30,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute Berdichevsky's determinant rotational invariant of impedance.

    The determinant impedance is:

        ``Z_det = sqrt(det(Z)) = sqrt(Z_xx Z_yy - Z_xy Z_yx)``

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    Z_err : numpy.ndarray or None, optional
        Impedance uncertainties with the same shape as ``Z``. Interpretation
        is controlled by ``err_kind``.
    err_kind : {"var", "std"}, optional
        Interpretation of ``Z_err`` (variance or standard deviation of the
        complex impedance entries). Default is ``"var"``.
    err_method : {"none", "analytic", "bootstrap", "both"}, optional
        Error propagation method. See :func:`compute_pt` for details.
        Default is ``"bootstrap"``.
    nsim : int, optional
        Number of bootstrap realisations (if requested). Default is 200.
    fd_eps : float, optional
        Relative step for the analytic delta method. Default is 1e-6.
    random_state : numpy.random.Generator, optional
        Random generator for bootstrap.

    Returns
    -------
    zdet : numpy.ndarray
        Complex determinant impedance, shape ``(n,)``.
    zdet_err : numpy.ndarray or None
        Error estimate of shape ``(n,)`` (variance or standard deviation,
        depending on ``err_kind``), or a dict if ``err_method="both"``.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.shape[-2:] != (2, 2):
        raise ValueError("Z must have shape (n, 2, 2).")

    valid = _valid_Z_rows(Z, invalid_sentinel=invalid_sentinel)

    detZ = Z[:, 0, 0] * Z[:, 1, 1] - Z[:, 0, 1] * Z[:, 1, 0]
    zdet = np.sqrt(detZ)
    zdet[~valid] = np.nan

    if Z_err is None or err_method.lower() in ("none", "off", "false", "0"):
        return zdet, None

    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")

    method = err_method.lower()
    if method not in ("analytic", "bootstrap", "both"):
        raise ValueError("err_method must be one of: 'none', 'analytic', 'bootstrap', 'both'.")

    sigma = _sigma_from_err(Z_err, err_kind=err_kind)

    # analytic
    zdet_err_analytic = None
    if method in ("analytic", "both"):

        def fun_complex(Zk):
            detk = Zk[0, 0] * Zk[1, 1] - Zk[0, 1] * Zk[1, 0]
            return np.sqrt(detk)

        var_c = _analytic_var_complex_scalar_from_Z(Z, sigma, fun_complex, fd_eps=fd_eps)
        var_c[~valid] = np.nan
        zdet_err_analytic = var_c if err_kind == "var" else np.sqrt(var_c)

    # bootstrap
    zdet_err_boot = None
    if method in ("bootstrap", "both"):
        rng = np.random.default_rng() if random_state is None else random_state
        sims = np.full((nsim, zdet.size), np.nan, dtype=np.complex128)

        for sidx in range(nsim):
            d_re = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            d_im = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            Zs = (Z.real + d_re) + 1j * (Z.imag + d_im)
            dets = Zs[:, 0, 0] * Zs[:, 1, 1] - Zs[:, 0, 1] * Zs[:, 1, 0]
            sims[sidx] = np.where(valid, np.sqrt(dets), np.nan)

        with np.errstate(invalid="ignore"):
            var_re = np.nanvar(sims.real, axis=0)
            var_im = np.nanvar(sims.imag, axis=0)
        var_c = var_re + var_im
        var_c[~valid] = np.nan
        zdet_err_boot = var_c if err_kind == "var" else np.sqrt(var_c)

    if method == "analytic":
        return zdet, zdet_err_analytic
    if method == "bootstrap":
        return zdet, zdet_err_boot
    return zdet, {"analytic": zdet_err_analytic, "bootstrap": zdet_err_boot}


def compute_zssq(
    Z: np.ndarray,
    Z_err: Optional[np.ndarray] = None,
    *,
    err_kind: str = "var",
    err_method: str = "bootstrap",
    nsim: int = 200,
    fd_eps: float = 1.0e-6,
    invalid_sentinel: float = 1.0e30,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute the ssq rotational invariant (Rung–Arunwan / Szarka–Menvielle).

    Definition (one common convention):

        ``Z_ssq = sqrt( (Z_xx^2 + Z_xy^2 + Z_yx^2 + Z_yy^2) / 2 )``

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    Z_err : numpy.ndarray or None, optional
        Impedance uncertainties with the same shape as ``Z``. Interpretation
        is controlled by ``err_kind``.
    err_kind : {"var", "std"}, optional
        Interpretation of ``Z_err`` (variance or standard deviation of the
        complex impedance entries). Default is ``"var"``.
    err_method : {"none", "analytic", "bootstrap", "both"}, optional
        Error propagation method. See :func:`compute_pt` for details.
        Default is ``"bootstrap"``.
    nsim : int, optional
        Number of bootstrap realisations (if requested). Default is 200.
    fd_eps : float, optional
        Relative step for the analytic delta method. Default is 1e-6.
    random_state : numpy.random.Generator, optional
        Random generator for bootstrap.

    Returns
    -------
    zssq : numpy.ndarray
        Complex ssq impedance, shape ``(n,)``.
    zssq_err : numpy.ndarray or None
        Error estimate of shape ``(n,)`` (variance or standard deviation,
        depending on ``err_kind``), or a dict if ``err_method="both"``.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.shape[-2:] != (2, 2):
        raise ValueError("Z must have shape (n, 2, 2).")

    valid = _valid_Z_rows(Z, invalid_sentinel=invalid_sentinel)

    ssqZ = (Z[:, 0, 0] ** 2 + Z[:, 0, 1] ** 2 + Z[:, 1, 0] ** 2 + Z[:, 1, 1] ** 2) / 2.0
    zssq = np.sqrt(ssqZ)
    zssq[~valid] = np.nan

    if Z_err is None or err_method.lower() in ("none", "off", "false", "0"):
        return zssq, None

    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")

    method = err_method.lower()
    if method not in ("analytic", "bootstrap", "both"):
        raise ValueError("err_method must be one of: 'none', 'analytic', 'bootstrap', 'both'.")

    sigma = _sigma_from_err(Z_err, err_kind=err_kind)

    # analytic
    zssq_err_analytic = None
    if method in ("analytic", "both"):

        def fun_complex(Zk):
            ssqk = (Zk[0, 0] ** 2 + Zk[0, 1] ** 2 + Zk[1, 0] ** 2 + Zk[1, 1] ** 2) / 2.0
            return np.sqrt(ssqk)

        var_c = _analytic_var_complex_scalar_from_Z(Z, sigma, fun_complex, fd_eps=fd_eps)
        var_c[~valid] = np.nan
        zssq_err_analytic = var_c if err_kind == "var" else np.sqrt(var_c)

    # bootstrap
    zssq_err_boot = None
    if method in ("bootstrap", "both"):
        rng = np.random.default_rng() if random_state is None else random_state
        sims = np.full((nsim, zssq.size), np.nan, dtype=np.complex128)

        for sidx in range(nsim):
            d_re = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            d_im = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            Zs = (Z.real + d_re) + 1j * (Z.imag + d_im)
            ssq = (Zs[:, 0, 0] ** 2 + Zs[:, 0, 1] ** 2 + Zs[:, 1, 0] ** 2 + Zs[:, 1, 1] ** 2) / 2.0
            sims[sidx] = np.where(valid, np.sqrt(ssq), np.nan)

        with np.errstate(invalid="ignore"):
            var_re = np.nanvar(sims.real, axis=0)
            var_im = np.nanvar(sims.imag, axis=0)
        var_c = var_re + var_im
        var_c[~valid] = np.nan
        zssq_err_boot = var_c if err_kind == "var" else np.sqrt(var_c)

    if method == "analytic":
        return zssq, zssq_err_analytic
    if method == "bootstrap":
        return zssq, zssq_err_boot
    return zssq, {"analytic": zssq_err_analytic, "bootstrap": zssq_err_boot}


def compute_zavg(
    Z: np.ndarray,
    Z_err: Optional[np.ndarray] = None,
    *,
    err_kind: str = "var",
    err_method: str = "bootstrap",
    nsim: int = 200,
    fd_eps: float = 1.0e-6,
    invalid_sentinel: float = 1.0e30,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute the off-diagonal geometric-mean impedance invariant.

    Definition:

        ``Z_avg = sqrt( Z_xy * Z_yx )``

    where ``Z_xy = Z[:,0,1]`` and ``Z_yx = Z[:,1,0]``.  For a 1-D earth
    ``|Z_avg|`` equals the arithmetic mean of ``|Z_xy|`` and ``|Z_yx|``, and
    ``rho_a(Z_avg)`` recovers the standard Berdichevsky average resistivity.

    Parameters
    ----------
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    Z_err : numpy.ndarray or None, optional
        Impedance uncertainties with the same shape as ``Z``. Interpretation
        is controlled by ``err_kind``.
    err_kind : {"var", "std"}, optional
        Interpretation of ``Z_err`` (variance or standard deviation of the
        complex impedance entries). Default is ``"var"``.
    err_method : {"none", "analytic", "bootstrap", "both"}, optional
        Error propagation method. Default is ``"bootstrap"``.
    nsim : int, optional
        Number of bootstrap realisations (if requested). Default is 200.
    fd_eps : float, optional
        Relative step for the analytic delta method. Default is 1e-6.
    random_state : numpy.random.Generator, optional
        Random generator for bootstrap.

    Returns
    -------
    zavg : numpy.ndarray
        Complex off-diagonal geometric-mean impedance, shape ``(n,)``.
    zavg_err : numpy.ndarray or None
        Error estimate of shape ``(n,)`` (variance or standard deviation,
        depending on ``err_kind``), or a dict if ``err_method="both"``.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.shape[-2:] != (2, 2):
        raise ValueError("Z must have shape (n, 2, 2).")

    valid = _valid_Z_rows(Z, invalid_sentinel=invalid_sentinel)

    with np.errstate(invalid="ignore"):
        zavg = np.sqrt(Z[:, 0, 1] * Z[:, 1, 0])
    zavg[~valid] = np.nan

    if Z_err is None or err_method.lower() in ("none", "off", "false", "0"):
        return zavg, None

    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")

    method = err_method.lower()
    if method not in ("analytic", "bootstrap", "both"):
        raise ValueError("err_method must be one of: 'none', 'analytic', 'bootstrap', 'both'.")

    sigma = _sigma_from_err(Z_err, err_kind=err_kind)

    # analytic
    zavg_err_analytic = None
    if method in ("analytic", "both"):

        def fun_complex(Zk):
            return np.sqrt(Zk[0, 1] * Zk[1, 0])

        var_c = _analytic_var_complex_scalar_from_Z(Z, sigma, fun_complex, fd_eps=fd_eps)
        var_c[~valid] = np.nan
        zavg_err_analytic = var_c if err_kind == "var" else np.sqrt(var_c)

    # bootstrap
    zavg_err_boot = None
    if method in ("bootstrap", "both"):
        rng = np.random.default_rng() if random_state is None else random_state
        sims = np.full((nsim, zavg.size), np.nan, dtype=np.complex128)

        for sidx in range(nsim):
            d_re = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            d_im = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            Zs = (Z.real + d_re) + 1j * (Z.imag + d_im)
            with np.errstate(invalid="ignore"):
                sims[sidx] = np.where(valid, np.sqrt(Zs[:, 0, 1] * Zs[:, 1, 0]), np.nan)

        with np.errstate(invalid="ignore"):
            var_re = np.nanvar(sims.real, axis=0)
            var_im = np.nanvar(sims.imag, axis=0)
        var_c = var_re + var_im
        var_c[~valid] = np.nan
        zavg_err_boot = var_c if err_kind == "var" else np.sqrt(var_c)

    if method == "analytic":
        return zavg, zavg_err_analytic
    if method == "bootstrap":
        return zavg, zavg_err_boot
    return zavg, {"analytic": zavg_err_analytic, "bootstrap": zavg_err_boot}


def compute_rhoplus(
    freq: np.ndarray,
    Z_scalar: np.ndarray,
    Z_scalar_err: Optional[np.ndarray] = None,
    *,
    n_lambda_per_freq: int = 4,
    mu0: float = _MU0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the D⁺ (rho-plus) upper bound on apparent resistivity.

    The D⁺ test (Parker 1980; Parker & Whaler 1981) checks whether a scalar
    impedance dataset is consistent with *any* 1-D conductivity profile.  For
    a valid 1-D response the measured apparent resistivity ρ_a must satisfy

        ρ_a(ω) ≤ ρ⁺(ω)   for all ω,

    where ρ⁺ is the apparent resistivity of the optimum D⁺ model — the
    physically admissible response that best fits the observed data.

    The D⁺ model has the form

        c(ω) = Σ_k  Δa_k / (λ_k + iω),   Δa_k ≥ 0, λ_k > 0,

    where c = Z / (iωμ₀) is the Schmucker c-response.  Given a fixed grid of
    λ values, the coefficients Δa_k are found by non-negative least squares
    (NNLS).  The resulting ρ⁺(ω) = μ₀ω |c⁺(ω)|² is then an upper bound: any
    single ρ_a(ω_j) > ρ⁺(ω_j) signals an inconsistency with a 1-D model.

    Also known as **dplus** in Cordell's mtcode (Cordell et al., 2022).

    Parameters
    ----------
    freq : array_like, shape (n,)
        Frequencies in Hz.  Must be positive and in any order; they are
        sorted internally.
    Z_scalar : array_like, shape (n,)
        Complex scalar impedance at each frequency [V/m per A/m = Ω].
        Typically one of: Zxy, Zyx, Z_det, or Z_ssq.
    Z_scalar_err : array_like, shape (n,) or None, optional
        Standard deviation (or square-root of variance) of each complex
        impedance value.  When provided, each row of the NNLS system is
        divided by the corresponding σ so that noisier data contributes less.
        Pass ``None`` (default) for unweighted fitting.
    n_lambda_per_freq : int, optional
        Number of λ grid points per data frequency.  The λ grid spans
        [ω_min / 100, ω_max × 100] on a log scale with
        ``n_lambda_per_freq * n`` points total.  Default is 4.
    mu0 : float, optional
        Magnetic permeability.  Default is ``_MU0`` (vacuum).

    Returns
    -------
    rho_plus : numpy.ndarray, shape (n,)
        D⁺ upper bound on apparent resistivity [Ω·m] at each frequency.
    rho_a : numpy.ndarray, shape (n,)
        Observed apparent resistivity ρ_a = |Z|² / (μ₀ω) [Ω·m].
    pass_test : numpy.ndarray of bool, shape (n,)
        ``True`` where ρ_a ≤ ρ⁺ (consistent with 1-D); ``False`` where
        ρ_a > ρ⁺ (violation).

    Notes
    -----
    The λ grid covers many decades beyond the data bandwidth.  The NNLS
    solve is typically very fast (O(n²) for n ≲ 100 frequencies).

    The test is a *necessary* condition: a pass does not prove 1-D
    consistency; a failure proves that no 1-D model can explain the data.

    For tensor data, apply this function to each desired component
    independently, e.g. Zxy, Zyx, Z_det, or Z_ssq.

    References
    ----------
    Parker, R. L. (1980). The inverse problem of electromagnetic induction:
    existence and construction of solutions based on incomplete data.
    *J. Geophys. Res.*, 85, 4421–4428.

    Parker, R. L., & Whaler, K. A. (1981). Numerical methods for establishing
    solutions to the inverse problem of electromagnetic induction.
    *J. Geophys. Res.*, 86, 9574–9584.

    Parker, R. L., & Booker, J. R. (1996). Optimal one-dimensional inversion
    and bounding of magnetotelluric apparent resistivity and phase
    measurements. *Phys. Earth Planet. Inter.*, 98, 269–282.

    Cordell, D., Lee, B., & Unsworth, M. J. (2022). mtcode: A repository of
    MATLAB scripts for magnetotelluric data analysis, data editing, model
    building, and model viewing. doi:10.5281/zenodo.6784201
    https://github.com/darcycordell/mtcode

    Examples
    --------
    >>> rho_plus, rho_a, ok = compute_rhoplus(site['freq'], site['Z'][:, 0, 1])
    >>> print('D+ violations:', (~ok).sum(), 'of', len(ok))
    """
    from scipy.optimize import nnls as _nnls

    freq = np.asarray(freq, dtype=float).ravel()
    Z_scalar = np.asarray(Z_scalar, dtype=np.complex128).ravel()
    if Z_scalar.shape != freq.shape:
        raise ValueError("freq and Z_scalar must have the same length.")

    # Sort by frequency
    order = np.argsort(freq)
    freq = freq[order]
    Z_scalar = Z_scalar[order]

    omega = 2.0 * np.pi * freq
    n = freq.size

    # Convert Z from MT field units (mV/km/nT) to SI Ohm before forming c.
    # Z_SI [Ohm] = Z_mtunit * mu0 * 1e3
    # c = Z_SI / (i * omega * mu0) = Z_mtunit * 1e3 / (i * omega)
    Z_SI = Z_scalar * mu0 * 1.0e3
    c = Z_SI / (1j * omega * mu0)

    # Lambda grid
    n_lam = n_lambda_per_freq * n
    lam = np.logspace(
        np.log10(omega.min() / 100.0),
        np.log10(omega.max() * 100.0),
        n_lam,
    )

    # Build real-valued system matrix A (2n x n_lam)
    #   Re[1/(lam+iw)] =  lam / (lam^2 + w^2)
    #   Im[1/(lam+iw)] = -w   / (lam^2 + w^2)
    lam2 = lam[np.newaxis, :] ** 2          # (1, n_lam)
    w2 = (omega ** 2)[:, np.newaxis]        # (n, 1)
    denom = lam2 + w2                       # (n, n_lam)

    A_re = lam[np.newaxis, :] / denom       # (n, n_lam)
    A_im = -omega[:, np.newaxis] / denom    # (n, n_lam)
    A = np.vstack([A_re, A_im])             # (2n, n_lam)

    b = np.concatenate([c.real, c.imag])    # (2n,)

    # Optional error weighting
    if Z_scalar_err is not None:
        Z_scalar_err = np.asarray(Z_scalar_err, dtype=float).ravel()[order]
        # sigma of c = sigma_Z_SI / (omega * mu0) = sigma_Z_mtunit * 1e3 / omega
        sigma_c = Z_scalar_err * 1.0e3 / omega
        sigma_c = np.where(sigma_c > 0, sigma_c, sigma_c[sigma_c > 0].min())
        weights = np.concatenate([1.0 / sigma_c, 1.0 / sigma_c])
        A = A * weights[:, np.newaxis]
        b = b * weights

    # Non-negative least squares: da_k >= 0
    da, _ = _nnls(A, b)

    # Reconstruct c+ from the D+ model (using the *unweighted* A columns)
    if Z_scalar_err is not None:
        # Rebuild unweighted matrix for reconstruction
        A_re_uw = lam[np.newaxis, :] / (lam2 + w2)
        A_im_uw = -omega[:, np.newaxis] / (lam2 + w2)
        c_plus = A_re_uw @ da + 1j * (A_im_uw @ da)
    else:
        c_plus = A_re @ da + 1j * (A_im @ da)

    rho_plus = mu0 * omega * np.abs(c_plus) ** 2
    rho_a = np.abs(Z_SI) ** 2 / (mu0 * omega)
    pass_test = rho_a <= rho_plus

    return rho_plus, rho_a, pass_test


def _format_block(values: np.ndarray, n_per_line: int = 6,
                  nan_fill: float = 1.0e32) -> str:
    """Format a 1D array into an EDI numeric block string.

    Non-finite values (``nan``, ``±inf``) and values whose absolute value
    exceeds ``nan_fill`` are all replaced by ``nan_fill`` so that downstream
    codes receive a recognisable sentinel rather than garbage text.
    """
    vals = np.asarray(values, dtype=float).ravel()
    invalid = ~np.isfinite(vals) | (np.abs(vals) >= nan_fill)
    vals = np.where(invalid, nan_fill, vals)
    chunks: List[str] = []
    for i in range(0, vals.size, n_per_line):
        line_vals = vals[i : i + n_per_line]
        line = " ".join(f"{v: .6E}" for v in line_vals)
        chunks.append(" " + line)
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# EDI writer
# ---------------------------------------------------------------------------

def _ft_info_line(edi: Mapping[str, Any]) -> Optional[str]:
    """``>INFO`` line with the FT convention of the stored data (or None).

    ``"e+iwt_corrected"`` is the label :func:`load_edi` leaves after it has
    conjugated Phoenix data, i.e. the stored arrays are exp(-iwt).  The
    wording avoids the EDI keywords the header reader looks for.
    """
    label = str(edi.get("ft_convention") or "").strip().lower()
    if label in ("e-iwt", "e+iwt_corrected"):
        sign = "-"
    elif label == "e+iwt":
        sign = "+"
    else:
        return None
    return (f"  Fourier convention of Z and T: exp({sign}iwt); "
            f"Z in mV/km/nT; invalid values: 1.0E32")


def save_edi(
    edi: Optional[Dict[str, Any]] = None,
    *,
    path: str | Path,
    numbers_per_line: int = 6,
    add_pt_blocks: bool = True,
    pt_err_kind: Optional[str] = None,
    lon_keyword: str = "LON",
    write_convention: bool = True,
    **kwargs: Any,
) -> None:
    """Write an EDI dictionary to a classical table-style EDI file.

    Can be called as either::

        save_edi(data_dict, path="out.edi")
        save_edi(**data_dict, path="out.edi")

    Invalid values (NaN, +-inf, or |value| >= 1e32) are written as
    ``1.000000E+32``, the value given by ``EMPTY=1.0E32`` in the ``>HEAD``
    block (:func:`_format_block`); :func:`load_edi` treats everything above
    ``invalid_sentinel`` (1e30) as invalid.

    With ``write_convention=True`` (default) an ``>INFO`` line states the
    Fourier-transform convention of the stored Z and T (from
    ``edi["ft_convention"]``, if known), the unit of Z and the invalid-value
    marker, so that :func:`detect_ft_convention` / ``load_edi(manufacturer=
    "auto")`` find an explicit tag in files written here.
    """
    if edi is None:
        edi = kwargs
    p = Path(path)

    freq = np.asarray(edi["freq"], dtype=float).ravel()
    nfreq = freq.size

    Z = np.asarray(edi["Z"], dtype=np.complex128)
    if Z.shape != (freq.size, 2, 2):
        raise ValueError("edi['Z'] must have shape (n, 2, 2) matching freq.")

    Z_err = edi.get("Z_err")
    T = edi.get("T")
    T_err = edi.get("T_err")
    P = edi.get("P")
    P_err = edi.get("P_err")
    rot = edi.get("rot")

    station = edi.get("station", "UNKNOWN")
    lat_deg = edi.get("lat_deg", edi.get("lat"))
    lon_deg = edi.get("lon_deg", edi.get("lon"))
    elev_m = edi.get("elev_m", edi.get("elev"))
    err_kind = edi.get("err_kind", "var")

    # Determine frequency order for the >FREQ header tag.
    # Use stored freq_order if available; otherwise infer from the data.
    freq_order = edi.get("freq_order")
    if freq_order is None:
        if nfreq < 2:
            freq_order = "inc"
        elif freq[-1] > freq[0]:
            freq_order = "inc"
        elif freq[-1] < freq[0]:
            freq_order = "dec"
        else:
            freq_order = "keep"
    _order_tag = str(freq_order).upper()

    lines: List[str] = []

    # HEAD
    lines.append(">HEAD")
    lines.append(f'  DATAID="{station}"')
    if lat_deg is not None:
        lines.append(f"  LAT={float(lat_deg): .6f}")
    if lon_deg is not None:
        lines.append(f"  {lon_keyword}={float(lon_deg): .6f}")
    if elev_m is not None:
        lines.append(f"  ELEV={float(elev_m): .6f}")
    lines.append('  STDVERS="SEG 1.0"')
    lines.append('  PROGVERS="data_proc.py"')
    # lines.append('  PROGDATE="2025-12-21"')
    lines.append(f'  PROGDATE="{date.today().isoformat()}"')
    lines.append("  EMPTY=1.0E32")
    lines.append(f"  NFREQ={int(nfreq)}")
    lines.append("")

    # INFO
    _info_txt = edi.get("info")
    _conv_line = _ft_info_line(edi) if write_convention else None
    if _info_txt or _conv_line:
        lines.append(">INFO")
        if _info_txt:
            lines.append(str(_info_txt))
        if _conv_line:
            lines.append(_conv_line)

    # FREQ
    lines.append(f">FREQ NFREQ={int(nfreq)} ORDER={_order_tag} //{int(nfreq)}")
    lines.append(_format_block(freq, n_per_line=numbers_per_line))
    lines.append("")

    # Optional rotation block (ZROT)
    if rot is not None:
        rot_arr = np.asarray(rot, dtype=float).ravel()
        if rot_arr.size != freq.size:
            raise ValueError("rot must have same length as freq.")
        lines.append(">ZROT")
        lines.append(_format_block(rot_arr, n_per_line=numbers_per_line))
        lines.append("")

    # Impedance blocks
    comp_map = {"ZXX": (0, 0), "ZXY": (0, 1), "ZYX": (1, 0), "ZYY": (1, 1)}

    z_real_blocks: Dict[str, np.ndarray] = {}
    z_imag_blocks: Dict[str, np.ndarray] = {}
    z_var_blocks: Dict[str, np.ndarray] = {}

    for base, (i, j) in comp_map.items():
        Zij = Z[:, i, j]
        z_real_blocks[base + "R"] = Zij.real
        z_imag_blocks[base + "I"] = Zij.imag

        if Z_err is not None:
            Z_err_arr = np.asarray(Z_err, dtype=float)
            if Z_err_arr.shape != Z.shape:
                raise ValueError("edi['Z_err'] must have the same shape as edi['Z'].")
            var = Z_err_arr[:, i, j] ** 2 if err_kind == "std" else Z_err_arr[:, i, j]
            z_var_blocks[base + ".VAR"] = var

    for key, arr in z_real_blocks.items():
        lines.append(">" + key)
        lines.append(_format_block(arr, n_per_line=numbers_per_line))
        lines.append("")
    for key, arr in z_imag_blocks.items():
        lines.append(">" + key)
        lines.append(_format_block(arr, n_per_line=numbers_per_line))
        lines.append("")
    for key, arr in z_var_blocks.items():
        lines.append(">" + key)
        lines.append(_format_block(arr, n_per_line=numbers_per_line))
        lines.append("")

    # Tipper blocks
    n = freq.size
    if T is not None:
        T = np.asarray(T, dtype=np.complex128)
        if T.shape != (n, 1, 2):
            raise ValueError("edi['T'] must have shape (n, 1, 2).")

        Tx = T[:, 0, 0]
        Ty = T[:, 0, 1]

        lines.append(">TXR.EXP")
        lines.append(_format_block(Tx.real, n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">TXI.EXP")
        lines.append(_format_block(Tx.imag, n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">TYR.EXP")
        lines.append(_format_block(Ty.real, n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">TYI.EXP")
        lines.append(_format_block(Ty.imag, n_per_line=numbers_per_line))
        lines.append("")

        if T_err is not None:
            T_err_arr = np.asarray(T_err, dtype=float)
            if T_err_arr.shape != T.shape:
                raise ValueError("edi['T_err'] must have the same shape as edi['T'].")
            txvar = T_err_arr[:, 0, 0] ** 2 if err_kind == "std" else T_err_arr[:, 0, 0]
            tyvar = T_err_arr[:, 0, 1] ** 2 if err_kind == "std" else T_err_arr[:, 0, 1]

            lines.append(">TXVAR.EXP")
            lines.append(_format_block(txvar, n_per_line=numbers_per_line))
            lines.append("")
            lines.append(">TYVAR.EXP")
            lines.append(_format_block(tyvar, n_per_line=numbers_per_line))
            lines.append("")

    # Phase tensor blocks
    if add_pt_blocks and P is not None:
        P = np.asarray(P, dtype=float)
        if P.shape != (n, 2, 2):
            raise ValueError("edi['P'] must have shape (n, 2, 2).")

        lines.append(">PTXX")
        lines.append(_format_block(P[:, 0, 0], n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">PTXY")
        lines.append(_format_block(P[:, 0, 1], n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">PTYX")
        lines.append(_format_block(P[:, 1, 0], n_per_line=numbers_per_line))
        lines.append("")
        lines.append(">PTYY")
        lines.append(_format_block(P[:, 1, 1], n_per_line=numbers_per_line))
        lines.append("")

        if P_err is not None:
            P_err_arr = np.asarray(P_err, dtype=float)
            if P_err_arr.shape != P.shape:
                raise ValueError("edi['P_err'] must have the same shape as edi['P'].")

            if pt_err_kind is None:
                pt_err_kind = err_kind

            if pt_err_kind == "std":
                var_xx = P_err_arr[:, 0, 0] ** 2
                var_xy = P_err_arr[:, 0, 1] ** 2
                var_yx = P_err_arr[:, 1, 0] ** 2
                var_yy = P_err_arr[:, 1, 1] ** 2
            elif pt_err_kind == "var":
                var_xx = P_err_arr[:, 0, 0]
                var_xy = P_err_arr[:, 0, 1]
                var_yx = P_err_arr[:, 1, 0]
                var_yy = P_err_arr[:, 1, 1]
            else:
                raise ValueError("pt_err_kind must be 'std', 'var', or None.")

            lines.append(">PTXX.VAR")
            lines.append(_format_block(var_xx, n_per_line=numbers_per_line))
            lines.append("")
            lines.append(">PTXY.VAR")
            lines.append(_format_block(var_xy, n_per_line=numbers_per_line))
            lines.append("")
            lines.append(">PTYX.VAR")
            lines.append(_format_block(var_yx, n_per_line=numbers_per_line))
            lines.append("")
            lines.append(">PTYY.VAR")
            lines.append(_format_block(var_yy, n_per_line=numbers_per_line))
            lines.append("")

    # Apparent resistivity and phase blocks
    # Use precomputed arrays when present; otherwise derive from Z.
    _rho = edi.get("rho")
    _phi = edi.get("phi")
    if _rho is None:
        for _k in ("rhoa", "rho_a"):
            if _k in edi:
                _rho = edi[_k]
                break
    if _phi is None:
        for _k in ("pha", "phase"):
            if _k in edi:
                _phi = edi[_k]
                break

    if _rho is not None and _phi is not None:
        _rho = np.asarray(_rho, dtype=float)
        _phi = np.asarray(_phi, dtype=float)
        if _rho.ndim == 2 and _rho.shape == (n, 4):
            _rho = _rho.reshape(n, 2, 2)
        if _phi.ndim == 2 and _phi.shape == (n, 4):
            _phi = _phi.reshape(n, 2, 2)
    else:
        _omega = 2.0 * np.pi * freq
        _rho = np.zeros((n, 2, 2), dtype=float)
        _phi = np.zeros((n, 2, 2), dtype=float)
        for _i in range(2):
            for _j in range(2):
                _zij = Z[:, _i, _j]
                _rho[:, _i, _j] = np.abs(_zij) ** 2 * _Z_MT_TO_SI_SQ / (_MU0 * _omega)
                _phi[:, _i, _j] = np.degrees(np.angle(_zij))

    _rho_err = edi.get("rho_err")
    _phi_err = edi.get("phi_err")

    _rho_comp_map = {
        "XX": (0, 0), "XY": (0, 1), "YX": (1, 0), "YY": (1, 1)
    }
    for _name, (_i, _j) in _rho_comp_map.items():
        lines.append(f">RHO{_name}")
        lines.append(_format_block(_rho[:, _i, _j], n_per_line=numbers_per_line))
        lines.append("")
        lines.append(f">PHASE{_name}")
        lines.append(_format_block(_phi[:, _i, _j], n_per_line=numbers_per_line))
        lines.append("")

    if _rho_err is not None:
        _rho_err = np.asarray(_rho_err, dtype=float)
        if _rho_err.ndim == 2 and _rho_err.shape == (n, 4):
            _rho_err = _rho_err.reshape(n, 2, 2)
        if _rho_err.shape == (n, 2, 2):
            _sigma_rho = np.sqrt(_rho_err) if err_kind == "var" else _rho_err
            for _name, (_i, _j) in _rho_comp_map.items():
                lines.append(f">RHO{_name}.VAR")
                lines.append(_format_block(_sigma_rho[:, _i, _j] ** 2, n_per_line=numbers_per_line))
                lines.append("")

    if _phi_err is not None:
        _phi_err = np.asarray(_phi_err, dtype=float)
        if _phi_err.ndim == 2 and _phi_err.shape == (n, 4):
            _phi_err = _phi_err.reshape(n, 2, 2)
        if _phi_err.shape == (n, 2, 2):
            _sigma_phi = np.sqrt(_phi_err) if err_kind == "var" else _phi_err
            for _name, (_i, _j) in _rho_comp_map.items():
                lines.append(f">PHASE{_name}.VAR")
                lines.append(_format_block(_sigma_phi[:, _i, _j] ** 2, n_per_line=numbers_per_line))
                lines.append("")

    p.write_text("\n".join(lines) + "\n", encoding="latin-1")


# ---------------------------------------------------------------------------
# DataFrame conversion
# ---------------------------------------------------------------------------

def dataframe_from_edi(
    edi: Dict[str, Any],
    *,
    include_rho_phi: bool = True,
    include_tipper: bool = True,
    include_pt: bool = True,
    add_period: bool = True,
    err_kind: Optional[str] = None,
    mu0: float = _MU0,
) -> pd.DataFrame:
    """Convert an EDI dictionary to a tidy pandas DataFrame."""
    if "freq" not in edi or "Z" not in edi:
        raise KeyError("edi must contain at least 'freq' and 'Z' keys.")

    freq = np.asarray(edi["freq"], dtype=float).ravel()
    Z = np.asarray(edi["Z"], dtype=np.complex128)
    if Z.shape != (freq.size, 2, 2):
        raise ValueError("edi['Z'] must have shape (n, 2, 2) matching freq.")

    n = freq.size
    df = pd.DataFrame({"freq": freq})

    if add_period:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["period"] = np.where(freq > 0.0, 1.0 / freq, np.nan)

    rot = edi.get("rot")
    if rot is not None:
        rot_arr = np.asarray(rot, dtype=float).ravel()
        if rot_arr.size == n:
            df["rot"] = rot_arr

    if err_kind is None:
        err_kind = edi.get("err_kind", "var")
    if err_kind not in ("var", "std"):
        raise ValueError("err_kind must be 'var' or 'std'.")

    if include_rho_phi:
        omega = 2.0 * np.pi * freq
        comp_map = {"xx": (0, 0), "xy": (0, 1), "yx": (1, 0), "yy": (1, 1)}

        # Prefer precomputed apparent resistivity / phase if present in the EDI dict.
        # Supported conventions:
        #   - tensor arrays:  rho, phi   with shape (n,2,2) or (n,4)
        #   - per-component:  rho_xx, rho_xy, ... and phi_xx, phi_xy, ...
        used_precomputed = False

        rho_arr = None
        phi_arr = None

        for k in ("rho", "rhoa", "rho_a"):
            if k in edi:
                rho_arr = edi[k]
                break
        for k in ("phi", "pha", "phase"):
            if k in edi:
                phi_arr = edi[k]
                break

        if rho_arr is not None and phi_arr is not None:
            rho_arr = np.asarray(rho_arr, dtype=float)
            phi_arr = np.asarray(phi_arr, dtype=float)

            if rho_arr.ndim == 2 and rho_arr.shape == (n, 4):
                rho_arr = rho_arr.reshape(n, 2, 2)
            if phi_arr.ndim == 2 and phi_arr.shape == (n, 4):
                phi_arr = phi_arr.reshape(n, 2, 2)

            if rho_arr.shape != (n, 2, 2) or phi_arr.shape != (n, 2, 2):
                raise ValueError(
                    "Precomputed rho/phi must have shape (n,2,2) or (n,4) matching freq."
                )

            for name, (i, j) in comp_map.items():
                df[f"rho_{name}"] = rho_arr[:, i, j]
                df[f"phi_{name}"] = phi_arr[:, i, j]

            # Optional precomputed errors (variance or std, controlled by err_kind).
            rho_err = None
            phi_err = None
            for k in ("rho_err", "rhoa_err", "rho_a_err"):
                if k in edi:
                    rho_err = edi[k]
                    break
            for k in ("phi_err", "pha_err", "phase_err"):
                if k in edi:
                    phi_err = edi[k]
                    break

            if rho_err is not None:
                rho_err = np.asarray(rho_err, dtype=float)
                if rho_err.ndim == 2 and rho_err.shape == (n, 4):
                    rho_err = rho_err.reshape(n, 2, 2)
                if rho_err.shape != (n, 2, 2):
                    raise ValueError("Precomputed rho_err must have shape (n,2,2) or (n,4).")
                sigma_rho = np.sqrt(rho_err) if err_kind == "var" else rho_err
                for name, (i, j) in comp_map.items():
                    df[f"rho_{name}_err"] = sigma_rho[:, i, j]

            if phi_err is not None:
                phi_err = np.asarray(phi_err, dtype=float)
                if phi_err.ndim == 2 and phi_err.shape == (n, 4):
                    phi_err = phi_err.reshape(n, 2, 2)
                if phi_err.shape != (n, 2, 2):
                    raise ValueError("Precomputed phi_err must have shape (n,2,2) or (n,4).")
                sigma_phi = np.sqrt(phi_err) if err_kind == "var" else phi_err
                for name, (i, j) in comp_map.items():
                    df[f"phi_{name}_err"] = sigma_phi[:, i, j]

            used_precomputed = True

        if not used_precomputed:
            have_rho_cols = all(f"rho_{name}" in edi for name in comp_map)
            have_phi_cols = all(f"phi_{name}" in edi for name in comp_map)
            if have_rho_cols and have_phi_cols:
                for name in comp_map:
                    r = np.asarray(edi[f"rho_{name}"], dtype=float).ravel()
                    p = np.asarray(edi[f"phi_{name}"], dtype=float).ravel()
                    if r.size != n or p.size != n:
                        raise ValueError("Precomputed rho_*/phi_* must have length n.")
                    df[f"rho_{name}"] = r
                    df[f"phi_{name}"] = p

                # Optional per-component errors (variance or std)
                have_rho_err_cols = all(f"rho_{name}_err" in edi for name in comp_map)
                if have_rho_err_cols:
                    for name in comp_map:
                        e = np.asarray(edi[f"rho_{name}_err"], dtype=float).ravel()
                        if e.size != n:
                            raise ValueError("Precomputed rho_*_err must have length n.")
                        df[f"rho_{name}_err"] = np.sqrt(e) if err_kind == "var" else e

                have_phi_err_cols = all(f"phi_{name}_err" in edi for name in comp_map)
                if have_phi_err_cols:
                    for name in comp_map:
                        e = np.asarray(edi[f"phi_{name}_err"], dtype=float).ravel()
                        if e.size != n:
                            raise ValueError("Precomputed phi_*_err must have length n.")
                        df[f"phi_{name}_err"] = np.sqrt(e) if err_kind == "var" else e

                used_precomputed = True

        if not used_precomputed:
            for name, (i, j) in comp_map.items():
                Zij = Z[:, i, j]
                mag = np.abs(Zij)
                df[f"rho_{name}"] = (mag**2) * _Z_MT_TO_SI_SQ / (mu0 * omega)
                with np.errstate(divide="ignore", invalid="ignore"):
                    df[f"phi_{name}"] = np.degrees(np.arctan2(Zij.imag, Zij.real))

        # If rho/phi errors were not provided, optionally propagate from Z_err
        Z_err = edi.get("Z_err")
        if Z_err is not None:
            Z_err = np.asarray(Z_err, dtype=float)
            if Z_err.shape != Z.shape:
                raise ValueError("edi['Z_err'] must have the same shape as 'Z'.")

            sigma_Z = np.sqrt(Z_err) if err_kind == "var" else Z_err

            for name, (i, j) in comp_map.items():
                mag = np.abs(Z[:, i, j])
                denom = mu0 * omega
                std_rho = 2.0 * sigma_Z[:, i, j] * mag * _Z_MT_TO_SI_SQ / np.where(denom > 0.0, denom, np.nan)
                if f"rho_{name}_err" not in df.columns:
                    df[f"rho_{name}_err"] = std_rho

                with np.errstate(divide="ignore", invalid="ignore"):
                    std_phi_rad = np.where(mag > 0.0, sigma_Z[:, i, j] / mag, np.nan)
                if f"phi_{name}_err" not in df.columns:
                    df[f"phi_{name}_err"] = std_phi_rad * (180.0 / np.pi)

    if include_tipper and edi.get("T") is not None:
        T = np.asarray(edi["T"], dtype=np.complex128)
        if T.shape != (n, 1, 2):
            raise ValueError("edi['T'] must have shape (n, 1, 2).")
        tx = T[:, 0, 0]
        ty = T[:, 0, 1]
        df["Tx_re"] = tx.real
        df["Tx_im"] = tx.imag
        df["Ty_re"] = ty.real
        df["Ty_im"] = ty.imag

        T_err = edi.get("T_err")
        if T_err is not None:
            T_err = np.asarray(T_err, dtype=float)
            if T_err.shape != T.shape:
                raise ValueError("edi['T_err'] must have the same shape as 'T'.")
            sigma_T = np.sqrt(T_err) if err_kind == "var" else T_err
            df["Tx_re_err"] = sigma_T[:, 0, 0]
            df["Tx_im_err"] = sigma_T[:, 0, 0]
            df["Ty_re_err"] = sigma_T[:, 0, 1]
            df["Ty_im_err"] = sigma_T[:, 0, 1]

    if include_pt and edi.get("P") is not None:
        P = np.asarray(edi["P"], dtype=float)
        if P.shape != (n, 2, 2):
            raise ValueError("edi['P'] must have shape (n, 2, 2).")
        df["ptxx"] = P[:, 0, 0]
        df["ptxy"] = P[:, 0, 1]
        df["ptyx"] = P[:, 1, 0]
        df["ptyy"] = P[:, 1, 1]

        P_err = edi.get("P_err")
        if P_err is not None:
            P_err = np.asarray(P_err, dtype=float)
            if P_err.shape != P.shape:
                raise ValueError("edi['P_err'] must have the same shape as 'P'.")
            sigma_P = np.sqrt(P_err) if err_kind == "var" else P_err
            df["ptxx_err"] = sigma_P[:, 0, 0]
            df["ptxy_err"] = sigma_P[:, 0, 1]
            df["ptyx_err"] = sigma_P[:, 1, 0]
            df["ptyy_err"] = sigma_P[:, 1, 1]

    for key in ("station", "lat_deg", "lon_deg", "elev_m", "err_kind"):
        if key in edi:
            df.attrs[key] = edi[key]

    return df


# ---------------------------------------------------------------------------
# Spline fitting and bootstrap helpers
# ---------------------------------------------------------------------------

def make_spline(x: np.ndarray, y: np.ndarray, lam: float | None = None):
    """Fit a smoothing spline (SciPy) and return the spline object."""
    sort_idx = np.argsort(x)
    x_sorted, y_sorted = x[sort_idx], y[sort_idx]
    return make_smoothing_spline(x_sorted, y_sorted, lam=lam)


def estimate_variance(y_true: np.ndarray, y_fit: np.ndarray) -> float:
    """Estimate residual variance (unbiased, ddof=1)."""
    residuals = y_true - y_fit
    return float(np.var(residuals, ddof=1))


def bootstrap_confidence_band(
    x: np.ndarray,
    y: np.ndarray,
    lam: float | None = None,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap confidence band for smoothing-spline predictions."""
    sort_idx = np.argsort(x)
    x_eval, y_sorted = x[sort_idx], y[sort_idx]
    n = len(x_eval)
    preds = np.full((n_bootstrap, n), np.nan, dtype=float)

    rng = np.random.default_rng()

    for i in range(n_bootstrap):
        idx = rng.choice(len(x), len(x), replace=True)
        x_res, y_res = x[idx], y[idx]

        order = np.argsort(x_res)
        x_rs, y_rs = x_res[order], y_res[order]

        unique_x, unique_idx = np.unique(x_rs, return_index=True)
        y_unique = y_rs[unique_idx]
        if unique_x.size < 4:
            continue

        spline = make_smoothing_spline(unique_x, y_unique, lam=lam)
        preds[i, :] = spline(x_eval)

    alpha = 1.0 - ci
    lower = np.nanpercentile(preds, 100.0 * alpha / 2.0, axis=0)
    upper = np.nanpercentile(preds, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return x_eval, lower, upper


def choose_lambda_gcv(x: np.ndarray, y: np.ndarray, lam_grid: Optional[np.ndarray] = None):
    """Choose a smoothing parameter by a simple GCV-like score."""
    if lam_grid is None:
        lam_grid = np.logspace(-3, 3, 50)

    best_score = np.inf
    best_lam = None
    best_spline = None

    for lam in lam_grid:
        spline = make_smoothing_spline(x, y, lam=float(lam))
        residuals = y - spline(x)

        dof = getattr(spline, "c", np.asarray([0])).size
        denom = max(1e-12, 1.0 - (dof / max(1, len(x))))
        score = float(np.mean(residuals**2) / (denom**2))

        if score < best_score:
            best_score, best_lam, best_spline = score, float(lam), spline

    return best_spline, best_lam


def save_npz(
    data_dict: Any = None,
    *,
    path: str | Path,
    **kwargs: Any,
) -> None:
    """
    Save a site dictionary to a compressed ``.npz`` archive.

    Each dict entry is stored as a separate array so that individual
    fields can be accessed directly::

        np.load("SITE.npz", allow_pickle=True)["Z"]   # → (n,2,2) complex

    Can be called as either::

        save_npz(data_dict, path="out.npz")
        save_npz(**data_dict, path="out.npz")

    Non-array values (strings, None, scalars) are stored as 0-d object
    arrays and require ``allow_pickle=True`` on load.
    """
    if data_dict is None:
        data_dict = kwargs
    path = Path(path)

    # Convert every value to something np.savez can handle
    save_dict = {}
    for k, v in data_dict.items():
        if v is None:
            save_dict[k] = np.array(None, dtype=object)
        elif isinstance(v, np.ndarray):
            save_dict[k] = v
        elif isinstance(v, (str, bytes)):
            save_dict[k] = np.array(v, dtype=object)
        elif isinstance(v, (int, float, complex, bool, np.number)):
            save_dict[k] = np.array(v)
        else:
            # lists, nested structures → object array (pickle)
            save_dict[k] = np.array(v, dtype=object)

    np.savez_compressed(path.as_posix(), **save_dict)


def load_npz(
    path: str | Path,
) -> dict:
    """
    Load a site dictionary from a ``.npz`` archive written by :func:`save_npz`.

    Returns a plain dict whose values are numpy arrays (or scalars/strings
    extracted from 0-d object arrays).

    Example::

        site = load_npz("SITE.npz")
        Z = site["Z"]          # (n, 2, 2) complex
        station = site["station"]  # str
    """
    path = Path(path)
    out = {}
    with np.load(path.as_posix(), allow_pickle=True) as z:
        for k in z.files:
            arr = z[k]
            # Unwrap 0-d object arrays back to Python scalars/strings
            if arr.ndim == 0:
                val = arr.item()
                out[k] = val
            else:
                out[k] = arr
    return out


def save_list_of_dicts_npz(
    records: list[dict[str, Any]],
    path: str | Path,
    *,
    key: str = "records",
) -> None:
    """
    Save a list of dictionaries to a compressed ``.npz`` file (Option A).

    Stores the list as a NumPy object array (pickle-based).

    Notes
    -----
    Loading requires ``np.load(..., allow_pickle=True)``.
    """
    path = Path(path)
    arr = np.array(records, dtype=object)
    np.savez_compressed(path.as_posix(), **{key: arr})


def load_list_of_dicts_npz(
    path: str | Path,
    *,
    key: str = "records",
) -> list[dict[str, Any]]:
    """
    Load a list of dictionaries written by :func:`save_list_of_dicts_npz`.
    """
    path = Path(path)
    with np.load(path.as_posix(), allow_pickle=True) as z:
        arr = z[key]
    return list(arr.tolist())


def make_collection(
    edi_dir: str | Path,
    *,
    ext: str = ".edi",
    save_path: str | Path | None = None,
    manufacturer: str = "metronix",
    drop_invalid_periods: bool = True,
    freq_order: str = "inc",
    ft_correction: Optional[Dict[str, str]] = None,
    compute_invariants: bool = True,
    compute_phase_tensor: bool = False,
    use_filename_as_station: bool = True,
    station_upper: bool = False,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Build an in-memory MT station collection directly from a directory of
    EDI files, and optionally save it as the collection ``.npz`` consumed by
    :mod:`mt_get_averages` (its ``COLL_FILE``).

    This factors out the "read EDI directory → compute invariants → collect"
    portion of :mod:`mt_data_processor`'s processing loop into a single
    reusable call, without any of that script's export/plotting machinery.

    Parameters
    ----------
    edi_dir : str or pathlib.Path
        Directory containing ``.edi`` (or other ``ext``) files.
    ext : str, optional
        File extension to search for. Default ``".edi"``.
    save_path : str, pathlib.Path, or None, optional
        If given, the resulting list of station dicts is written via
        :func:`save_list_of_dicts_npz` to this path (i.e. a ``COLL_FILE``).
        If ``None`` (default), nothing is written to disk.
    manufacturer : {"metronix", "phoenix", "delta"}, optional
        Passed to :func:`load_edi`. Default ``"metronix"``.
    drop_invalid_periods : bool, optional
        Passed to :func:`load_edi`. Default ``True``.
    freq_order : {"inc", "dec", "keep"}, optional
        Passed to :func:`load_edi`. Default ``"inc"``.
    ft_correction : dict or None, optional
        If given, must supply ``{"from_convention": ..., "to_convention": ...}``
        and is passed to :func:`correct_ft_convention` for each station
        (in-place, applied right after loading). ``None`` (default) skips
        this step.
    compute_invariants : bool, optional
        If ``True`` (default), compute ``Zdet``, ``Zssq``, and ``Zavg``
        (plus their ``*_err`` companions) via :func:`compute_zdet`,
        :func:`compute_zssq`, :func:`compute_zavg` and store them in each
        station dict. These are the keys :mod:`mt_get_averages` reads.
    compute_phase_tensor : bool, optional
        If ``True``, also compute the phase tensor via :func:`compute_pt`
        and store as ``"P"``/``"P_err"``. Default ``False`` (not needed by
        :mod:`mt_get_averages`).
    use_filename_as_station : bool, optional
        If ``True`` (default), the station name stored in each record
        (``"station"`` key) is taken from the EDI filename (stem) rather
        than the EDI header — mirrors ``STAT_FILE`` in
        :mod:`mt_data_processor`.
    station_upper : bool, optional
        If ``True``, upper-case the station name. Default ``False``.
    verbose : bool, optional
        Print one line per station read, and a summary line if *save_path*
        is given. Default ``True``.

    Returns
    -------
    list[dict]
        One station dictionary per EDI file (same layout as returned by
        :func:`load_edi`, augmented with invariant/phase-tensor keys as
        requested). This is exactly the ``records`` list stored under the
        ``"records"`` key by :func:`save_list_of_dicts_npz` /
        :func:`load_list_of_dicts_npz`.

    Notes
    -----
    Only the pieces of :mod:`mt_data_processor`'s loop needed to populate
    ``Zdet``/``Zssq``/``Zavg`` are reproduced here — no error setting,
    interpolation, rotation, per-station export, or plotting. Use
    :mod:`mt_data_processor` directly for the full processing pipeline.
    """
    edi_dir = str(edi_dir)
    if not edi_dir.endswith("/"):
        edi_dir = edi_dir + "/"

    edi_files = get_data_list(edi_dir, ext=ext, sort=True, fullpath=True)

    records: List[Dict[str, Any]] = []
    for edi in edi_files:
        data_dict = load_edi(
            edi,
            drop_invalid_periods=drop_invalid_periods,
            freq_order=freq_order,
            manufacturer=manufacturer,
        )

        if ft_correction is not None:
            correct_ft_convention(data_dict, **ft_correction)

        Z = data_dict["Z"]
        Z_err = data_dict.get("Z_err")

        if compute_phase_tensor:
            P, P_err = compute_pt(Z, Z_err)
            data_dict["P"] = P
            data_dict["P_err"] = P_err

        if compute_invariants:
            Zdet, Zdet_err = compute_zdet(Z, Z_err)
            data_dict["Zdet"] = Zdet
            data_dict["Zdet_err"] = Zdet_err
            Zssq, Zssq_err = compute_zssq(Z, Z_err)
            data_dict["Zssq"] = Zssq
            data_dict["Zssq_err"] = Zssq_err
            Zavg, Zavg_err = compute_zavg(Z, Z_err)
            data_dict["Zavg"] = Zavg
            data_dict["Zavg_err"] = Zavg_err

        station = data_dict.get("station")
        if use_filename_as_station:
            station = Path(edi).stem
        if station_upper and station is not None:
            station = station.upper()
        data_dict["station"] = station

        if verbose:
            print(f" Read edi file: {edi}  ->  station '{station}'"
                  f"  ({np.size(data_dict.get('freq'))} frequencies)")

        records.append(data_dict)

    if save_path is not None:
        save_list_of_dicts_npz(records=records, path=save_path)
        if verbose:
            print(f"Wrote collection ({len(records)} stations) to {save_path}")

    return records


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (str, bytes, int, float, bool, np.number))


def _as_1d_array(x: Any) -> Optional[np.ndarray]:
    """Try to coerce x to a 1D numpy array (or return None)."""
    if isinstance(x, np.ndarray):
        if x.ndim == 1:
            return x
        # accept column/row vectors (N,1) or (1,N)
        if x.ndim == 2 and 1 in x.shape:
            return x.ravel()
        return None
    if isinstance(x, (list, tuple)):
        arr = np.asarray(x)
        if arr.ndim == 1:
            return arr
        if arr.ndim == 2 and 1 in arr.shape:
            return arr.ravel()
        return None
    return None


def _unwrap_edidict(data_dict: Mapping[str, Any]) -> Mapping[str, Any]:
    """
    Unwrap a site-style container to a flat EDI-style data dictionary.

    In parts of Py4MTX, "sites" are represented as wrapper dictionaries
    (e.g. ``{"data_dict": <edidict>, ...}``). I/O helpers such as
    :func:`_edidict_to_dataframe` expect a *flat* dictionary where keys like
    ``"freq"`` or ``"period"`` live at the top level. This helper makes the
    conversion robust by returning the inner mapping when it looks like an
    EDI-style data dictionary.

    Parameters
    ----------
    data_dict : mapping
        Either a flat EDI-style dictionary or a wrapper mapping with a
        ``"data_dict"`` entry.

    Returns
    -------
    mapping
        The unwrapped EDI-style dictionary if present; otherwise the input.
    """
    try:
        inner = data_dict.get("data_dict")  # type: ignore[call-arg]
    except Exception:
        inner = None

    if isinstance(inner, Mapping):
        # unwrap if the inner dict looks like an edidict
        if ("freq" in inner) or ("period" in inner) or ("Z" in inner) or ("Z_err" in inner):
            return inner

    return data_dict


def _flatten_meta_for_attrs(meta: Mapping[str, Any], *, sep: str = ".") -> dict[str, Any]:
    """
    Flatten nested dict-ish metadata to simple key/value attrs.

    NetCDF/HDF attrs work best with scalars and short strings.
    For non-simple types, we store a string repr.
    """
    out: dict[str, Any] = {}

    def rec(prefix: str, obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                rec(f"{prefix}{sep}{k}" if prefix else str(k), v)
            return
        if _is_scalar(obj):
            out[prefix] = obj
            return
        # numpy scalar
        if isinstance(obj, np.generic):
            out[prefix] = obj.item()
            return
        # small 1D arrays -> store as repr (attrs can't safely hold big arrays)
        if isinstance(obj, np.ndarray):
            if obj.ndim == 0:
                out[prefix] = obj.item()
            else:
                out[prefix] = repr(obj)
            return
        out[prefix] = repr(obj)

    rec("", meta)
    return out


def _sanitize_meta_for_hdf(meta: Mapping[str, Any]) -> dict[str, Any]:
    """
    Sanitize metadata for storage in an HDF5 table without PyTables pickling.

    Pandas/PyTables will pickle columns of dtype ``object`` that contain
    non-scalar Python objects (e.g. lists, dicts). This is slow and can be
    fragile across versions. This helper converts non-scalar values to strings.

    Rules
    -----
    - Scalars (str/bytes/int/float/bool/numpy scalar) are kept.
    - ``None`` is kept as ``None`` (later castable to pandas StringDtype if desired).
    - lists/tuples/dicts are JSON-serialized (fallback: ``repr``).
    - numpy arrays and other objects become ``repr`` strings.

    Parameters
    ----------
    meta : mapping
        Metadata dict.

    Returns
    -------
    dict
        Sanitized metadata dict safe to write as a single-row HDF table.
    """

    out: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            out[k] = None
            continue

        if _is_scalar(v):
            out[k] = v
            continue

        if isinstance(v, np.generic):
            out[k] = v.item()
            continue

        if isinstance(v, (list, tuple, dict)):
            try:
                s = json.dumps(v, ensure_ascii=False, default=str)
                if len(s) > 200000:
                    s = s[:200000] + " ... (truncated)"
                out[k] = s
            except Exception:
                out[k] = repr(v)
            continue

        if isinstance(v, np.ndarray):
            # arrays in attrs are usually not intended; store a compact repr
            out[k] = repr(v)
            continue

        out[k] = repr(v)

    return out


def _sanitize_meta_for_mat(meta: Mapping[str, Any]) -> dict[str, Any]:
    """
    Sanitize metadata for storage in a MATLAB .mat file.

    SciPy's ``savemat`` is fairly permissive, but some Python objects (e.g. dicts,
    sets, custom classes, or ``None``) can lead to confusing MATLAB objects.
    This helper aims to keep MATLAB consumption straightforward:

    - Scalars are kept.
    - ``None`` becomes an empty array ``[]``.
    - numpy arrays are kept (including complex arrays).
    - lists/tuples become numpy arrays where possible; mixed lists become object arrays.
    - dicts become JSON strings (fallback: ``repr``).
    - everything else becomes ``repr``.
    """

    out: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            out[k] = np.asarray([])
            continue

        if _is_scalar(v):
            out[k] = v
            continue

        if isinstance(v, np.generic):
            out[k] = v.item()
            continue

        if isinstance(v, np.ndarray):
            out[k] = v
            continue

        if isinstance(v, (list, tuple)):
            try:
                arr = np.asarray(v)
                if arr.dtype == object:
                    out[k] = np.asarray(list(v), dtype=object)
                else:
                    out[k] = arr
            except Exception:
                out[k] = np.asarray([repr(v)], dtype=object)
            continue

        if isinstance(v, dict):
            try:
                out[k] = json.dumps(v, ensure_ascii=False, default=str)
            except Exception:
                out[k] = repr(v)
            continue

        out[k] = repr(v)

    return out


def _sanitize_mapping_for_mat_struct(d: Mapping[str, Any]) -> dict[str, Any]:
    """
    Sanitize an arbitrary mapping for MATLAB struct storage.

    Similar to :func:`_sanitize_meta_for_mat`, but intended for storing a full
    EDI-style data dict (including arrays) into a MATLAB struct. Keys are kept
    as-is; values are coerced to MATLAB-friendly representations.

    - ndarrays (including complex) are kept
    - scalars/strings are kept
    - None -> empty array
    - lists/tuples -> arrays
    - dicts -> JSON strings (fallback: repr)
    - everything else -> repr
    """

    out: dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            out[str(k)] = np.asarray([])
            continue

        if isinstance(v, str):
            out[str(k)] = v
            continue

        if _is_scalar(v):
            out[str(k)] = v
            continue

        if isinstance(v, np.generic):
            out[str(k)] = v.item()
            continue

        if isinstance(v, np.ndarray):
            out[str(k)] = v
            continue

        if isinstance(v, (list, tuple)):
            try:
                arr = np.asarray(v)
                if arr.dtype == object:
                    out[str(k)] = np.asarray(list(v), dtype=object)
                else:
                    out[str(k)] = arr
            except Exception:
                out[str(k)] = np.asarray([repr(v)], dtype=object)
            continue

        if isinstance(v, dict):
            try:
                out[str(k)] = json.dumps(v, ensure_ascii=False, default=str)
            except Exception:
                out[str(k)] = repr(v)
            continue

        out[str(k)] = repr(v)

    return out


def _edidict_to_dataframe(
    data_dict: Mapping[str, Any],
    *,
    dim_preference: Tuple[str, ...] = ("period", "freq"),
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """
    Convert an data_dict to a DataFrame containing only tabular vars, plus meta.

    Rules:
    - Choose a main dimension (period or freq) if present as 1D array.
    - Include 1D arrays of length N as columns.
    - Expand arrays with shape (N, ... ) into multiple columns.
    - Complex arrays become *_re / *_im columns.
    - Everything else goes into meta.
    """
    data_dict = _unwrap_edidict(data_dict)
    # 1) choose dimension / coordinate
    dim_name = None
    coord = None
    for d in dim_preference:
        arr = _as_1d_array(data_dict.get(d))
        if arr is not None and arr.size > 0:
            dim_name = d
            coord = np.asarray(arr)
            break
    if dim_name is None:
        raise ValueError(f"data_dict must contain a 1D '{dim_preference[0]}' or '{dim_preference[1]}' array.")

    n = int(coord.size)

    cols: dict[str, np.ndarray] = {dim_name: coord}
    meta: dict[str, Any] = {}

    def add_column(name: str, arr: np.ndarray) -> None:
        cols[name] = np.asarray(arr)

    def expand(name: str, arr: np.ndarray) -> None:
        # arr has shape (n, ...)
        if np.iscomplexobj(arr):
            expand(name + "_re", np.asarray(arr.real))
            expand(name + "_im", np.asarray(arr.imag))
            return

        if arr.ndim == 1:
            add_column(name, arr)
            return

        # flatten remaining dimensions into separate columns
        tail = int(np.prod(arr.shape[1:]))
        flat = arr.reshape(n, tail)
        for j in range(tail):
            add_column(f"{name}_{j}", flat[:, j])

    # 2) populate table/meta
    for k, v in data_dict.items():
        if k == dim_name:
            continue

        if _is_scalar(v) or v is None:
            meta[k] = v
            continue

        if isinstance(v, np.ndarray):
            arr = v
        elif isinstance(v, (list, tuple)):
            arr = np.asarray(v)
        else:
            # nested dicts or custom objects -> meta
            meta[k] = v
            continue

        if arr.ndim == 1 and arr.size == n:
            expand(k, arr)
        elif arr.ndim >= 2 and arr.shape[0] == n:
            expand(k, arr)
        else:
            meta[k] = v

    df = pd.DataFrame(cols)
    df.attrs.update(meta)
    return df, meta, dim_name


# ---------------------------------------------------------------------------
# Multi-format export (HDF5, NetCDF, MATLAB)
# ---------------------------------------------------------------------------

def save_hdf(
    data_dict: Optional[Mapping[str, Any] | pd.DataFrame] = None,
    *,
    path: str | Path,
    key: str = "mt",
    mode: str = "w",
    complevel: int = 4,
    **kwargs: Any,
) -> None:
    """
    Save a site dictionary to HDF5 with each entry as a dataset.

    Can be called as either::

        save_hdf(data_dict, path="out.hdf")
        save_hdf(**data_dict, path="out.hdf")

    Arrays (including complex) are stored as HDF5 datasets::

        h5py.File("SITE.hdf")["Z"]   # → (n,2,2) complex128

    Scalars and strings are stored as HDF5 attributes on the group.

    If *data_dict* is a ``pandas.DataFrame``, it is converted to a dict
    of arrays internally (one dataset per column).

    Requires the ``h5py`` package.
    """
    if data_dict is None:
        data_dict = kwargs
    path = Path(path)

    try:
        import h5py
    except ImportError as exc:
        raise ImportError("save_hdf requires the 'h5py' package.") from exc

    # Convert DataFrame to dict
    if isinstance(data_dict, pd.DataFrame):
        dd: dict[str, Any] = {}
        for c in data_dict.columns:
            dd[c] = data_dict[c].to_numpy()
        dd.update(data_dict.attrs)
        data_dict = dd

    with h5py.File(path.as_posix(), mode) as f:
        grp = f.require_group(key)

        for k, v in data_dict.items():
            if v is None:
                grp.attrs[k] = "__NONE__"
            elif isinstance(v, np.ndarray):
                if v.dtype.kind == "U":
                    # HDF5 can't store numpy unicode directly; convert
                    grp.attrs[k] = str(v.item()) if v.ndim == 0 else str(v)
                else:
                    opts = {"compression": "gzip", "compression_opts": complevel} if v.size > 1 else {}
                    if k in grp:
                        del grp[k]
                    grp.create_dataset(k, data=v, **opts)
            elif isinstance(v, (str, bytes)):
                grp.attrs[k] = v
            elif isinstance(v, (int, float, complex, bool, np.number)):
                grp.attrs[k] = v
            elif isinstance(v, (list, tuple)):
                arr = np.asarray(v)
                if arr.dtype.kind in ("U", "O"):
                    grp.attrs[k] = str(v)
                else:
                    if k in grp:
                        del grp[k]
                    grp.create_dataset(k, data=arr)
            else:
                grp.attrs[k] = str(v)


def save_ncd(
    data_dict: Optional[Mapping[str, Any] | pd.DataFrame] = None,
    *,
    path: str | Path,
    engine: Optional[str] = None,
    dataset_name: str = "mt",
    **kwargs: Any,
) -> None:
    """
    Save a site dictionary to NetCDF with each entry as a variable.

    Can be called as either::

        save_ncd(data_dict, path="out.ncd")
        save_ncd(**data_dict, path="out.ncd")

    Arrays are stored as NetCDF variables with auto-generated dimension
    names.  Complex arrays are split into ``<key>_re`` and ``<key>_im``.
    Scalars and strings are stored as global attributes.

    Example::

        import xarray as xr
        ds = xr.open_dataset("SITE.ncd")
        Z_re = ds["Z_re"].values   # (n, 2, 2)
        Z_im = ds["Z_im"].values   # (n, 2, 2)
        freq = ds["freq"].values   # (n,)

    Requires the ``xarray`` package.
    """
    if data_dict is None:
        data_dict = kwargs
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("save_ncd requires the 'xarray' package.") from exc

    path = Path(path)

    # Convert DataFrame to dict
    if isinstance(data_dict, pd.DataFrame):
        dd: dict[str, Any] = {}
        for c in data_dict.columns:
            dd[c] = data_dict[c].to_numpy()
        dd.update(data_dict.attrs)
        data_dict = dd

    data_vars: dict[str, Any] = {}
    attrs: dict[str, Any] = {"dataset_name": dataset_name}

    for k, v in data_dict.items():
        if v is None:
            attrs[k] = "__NONE__"
            continue

        if isinstance(v, (str, bytes)):
            attrs[k] = v if isinstance(v, str) else v.decode()
            continue

        if isinstance(v, (int, float, bool, np.number)):
            # store real scalars as attrs; complex scalar as 0-d var
            if isinstance(v, (complex, np.complexfloating)):
                data_vars[f"{k}_re"] = ((), np.real(v))
                data_vars[f"{k}_im"] = ((), np.imag(v))
            else:
                attrs[k] = float(v) if isinstance(v, (float, np.floating)) else v
            continue

        arr = np.asarray(v)
        if arr.dtype.kind == "U" or arr.dtype.kind == "O":
            attrs[k] = str(v)
            continue

        # Auto-generate dimension names based on shape
        dim_names = tuple(f"{k}_d{i}" for i in range(arr.ndim))

        # Use "freq" or "period" as a shared first dimension when possible
        if arr.ndim >= 1:
            for shared_dim in ("freq", "period"):
                if shared_dim in data_dict:
                    ref = np.asarray(data_dict[shared_dim])
                    if ref.ndim == 1 and arr.shape[0] == ref.size:
                        dim_names = (shared_dim,) + dim_names[1:]
                        break

        if np.iscomplexobj(arr):
            data_vars[f"{k}_re"] = (dim_names, arr.real)
            data_vars[f"{k}_im"] = (dim_names, arr.imag)
        else:
            data_vars[k] = (dim_names, arr)

    ds = xr.Dataset(data_vars=data_vars, attrs=attrs)
    ds.to_netcdf(path.as_posix(), engine=engine)


def save_mat(
    data_dict: Optional[Mapping[str, Any] | pd.DataFrame] = None,
    *,
    path: str | Path,
    do_compression: bool = True,
    **kwargs: Any,
) -> None:
    """
    Save a site dictionary to a MATLAB ``.mat`` file with each entry as a variable.

    Can be called as either::

        save_mat(data_dict, path="out.mat")
        save_mat(**data_dict, path="out.mat")

    Arrays (including complex) are stored as MATLAB variables::

        S = load('SITE.mat');
        Z    = S.Z;        % (n,2,2) complex
        freq = S.freq;     % (n,1) double

    Scalars and strings become scalar MATLAB variables.
    Keys are sanitized for MATLAB compatibility (no dots, leading digits, etc.).

    Requires ``scipy.io.savemat``.
    """
    if data_dict is None:
        data_dict = kwargs
    from scipy.io import savemat

    path = Path(path)

    # Convert DataFrame to dict
    if isinstance(data_dict, pd.DataFrame):
        dd: dict[str, Any] = {}
        for c in data_dict.columns:
            dd[c] = data_dict[c].to_numpy()
        dd.update(data_dict.attrs)
        data_dict = dd

    out: dict[str, Any] = {}
    for k, v in data_dict.items():
        # Sanitize key for MATLAB variable names
        k_safe = re.sub(r"\W+", "_", str(k).strip())
        if not k_safe:
            k_safe = "x_unnamed"
        if k_safe[0].isdigit():
            k_safe = "x" + k_safe

        if v is None:
            out[k_safe] = np.array([])  # empty → MATLAB []
        elif isinstance(v, np.ndarray):
            out[k_safe] = v
        elif isinstance(v, (str, bytes)):
            out[k_safe] = v
        elif isinstance(v, (int, float, complex, bool, np.number)):
            out[k_safe] = v
        elif isinstance(v, (list, tuple)):
            arr = np.asarray(v)
            if arr.dtype.kind in ("U", "O"):
                out[k_safe] = np.asarray(v, dtype=object)
            else:
                out[k_safe] = arr
        else:
            out[k_safe] = str(v)

    savemat(path.as_posix(), out, do_compression=bool(do_compression))


# ---------------------------------------------------------------------------
# EMTF-XML support (experimental)
# ---------------------------------------------------------------------------

def read_emtf_xml(path: str | Path) -> Dict[str, Any]:
    """Read MT data from a (simplified) EMTF-XML file (experimental)."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(str(path))
    root = tree.getroot()

    ns_uri = ""
    if root.tag.startswith("{") and "}" in root.tag:
        ns_uri = root.tag.split("}", 1)[0].strip("{")
    ns = {"emtf": ns_uri} if ns_uri else {}

    station = root.find("emtf:Station", ns) if ns else root.find("Station")
    metadata = {}
    if station is not None:
        metadata = {
            "id": station.get("id"),
            "name": station.findtext("emtf:Name" if ns else "Name", default="", namespaces=ns),
            "latitude": float(station.findtext("emtf:Latitude" if ns else "Latitude", default="nan", namespaces=ns)),
            "longitude": float(station.findtext("emtf:Longitude" if ns else "Longitude", default="nan", namespaces=ns)),
        }

    tf_elements = root.findall("emtf:TransferFunction/emtf:Component", ns) if ns else root.findall("TransferFunction/Component")
    transfer_functions: Dict[str, np.ndarray] = {}
    for comp in tf_elements:
        cname = comp.get("name")
        values = [float(v.text) for v in comp.findall("emtf:Value" if ns else "Value", ns)]
        if cname:
            transfer_functions[cname] = np.asarray(values, dtype=float)

    return {"metadata": metadata, "transfer_functions": transfer_functions}


def write_emtf_xml(data: Dict[str, Any], path: str | Path) -> None:
    """Write MT data to a (simplified) EMTF-XML file (experimental)."""
    import xml.etree.ElementTree as ET

    ns = "http://emtf.org/schema"
    ET.register_namespace("emtf", ns)

    root = ET.Element(f"{{{ns}}}EMTF")

    metadata = data.get("metadata", {})
    tf_data = data.get("transfer_functions", {})

    station = ET.SubElement(root, f"{{{ns}}}Station", id=str(metadata.get("id", "")))
    ET.SubElement(station, f"{{{ns}}}Name").text = str(metadata.get("name", ""))
    ET.SubElement(station, f"{{{ns}}}Latitude").text = str(metadata.get("latitude", ""))
    ET.SubElement(station, f"{{{ns}}}Longitude").text = str(metadata.get("longitude", ""))

    tf = ET.SubElement(root, f"{{{ns}}}TransferFunction")
    for cname, values in tf_data.items():
        comp = ET.SubElement(tf, f"{{{ns}}}Component", name=str(cname))
        for v in np.asarray(values).ravel():
            ET.SubElement(comp, f"{{{ns}}}Value").text = str(float(v))

    tree = ET.ElementTree(root)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)


def edi_to_emtf(edi_path: str | Path, emtf_path: str | Path) -> str:
    """Convert an EDI file to the simplified EMTF-XML representation."""
    edi = load_edi(edi_path)
    meta = {
        "id": edi.get("station", ""),
        "name": edi.get("station", ""),
        "latitude": edi.get("lat_deg", edi.get("lat")),
        "longitude": edi.get("lon_deg", edi.get("lon")),
    }
    tf = {
        "freq": np.asarray(edi["freq"], dtype=float),
        "Zxx_re": np.asarray(edi["Z"][:, 0, 0].real),
        "Zxx_im": np.asarray(edi["Z"][:, 0, 0].imag),
        "Zxy_re": np.asarray(edi["Z"][:, 0, 1].real),
        "Zxy_im": np.asarray(edi["Z"][:, 0, 1].imag),
        "Zyx_re": np.asarray(edi["Z"][:, 1, 0].real),
        "Zyx_im": np.asarray(edi["Z"][:, 1, 0].imag),
        "Zyy_re": np.asarray(edi["Z"][:, 1, 1].real),
        "Zyy_im": np.asarray(edi["Z"][:, 1, 1].imag),
    }
    if edi.get("T") is not None:
        T = np.asarray(edi["T"])
        tf["Tx_re"] = T[:, 0, 0].real
        tf["Tx_im"] = T[:, 0, 0].imag
        tf["Ty_re"] = T[:, 0, 1].real
        tf["Ty_im"] = T[:, 0, 1].imag

    write_emtf_xml({"metadata": meta, "transfer_functions": tf}, emtf_path)
    return str(emtf_path)


def emtf_to_edi(emtf_path: str | Path, edi_path: str | Path) -> str:
    """Convert simplified EMTF-XML back to a classical EDI file."""
    data = read_emtf_xml(emtf_path)
    tf = data.get("transfer_functions", {})
    required = ["freq", "Zxx_re", "Zxx_im", "Zxy_re", "Zxy_im", "Zyx_re", "Zyx_im", "Zyy_re", "Zyy_im"]
    if not all(k in tf for k in required):
        raise NotImplementedError(
            "emtf_to_edi expects the simplified component names created by edi_to_emtf()."
        )

    freq = np.asarray(tf["freq"], dtype=float)
    n = freq.size
    Z = np.zeros((n, 2, 2), dtype=np.complex128)
    Z[:, 0, 0] = np.asarray(tf["Zxx_re"]) + 1j * np.asarray(tf["Zxx_im"])
    Z[:, 0, 1] = np.asarray(tf["Zxy_re"]) + 1j * np.asarray(tf["Zxy_im"])
    Z[:, 1, 0] = np.asarray(tf["Zyx_re"]) + 1j * np.asarray(tf["Zyx_im"])
    Z[:, 1, 1] = np.asarray(tf["Zyy_re"]) + 1j * np.asarray(tf["Zyy_im"])

    edi = {
        "freq": freq,
        "Z": Z,
        "T": None,
        "Z_err": None,
        "T_err": None,
        "P": None,
        "P_err": None,
        "rot": None,
        "err_kind": "var",
        "station": data.get("metadata", {}).get("name", None),
        "lat_deg": data.get("metadata", {}).get("latitude", None),
        "lon_deg": data.get("metadata", {}).get("longitude", None),
        "elev_m": None,
    }

    if "Tx_re" in tf and "Tx_im" in tf and "Ty_re" in tf and "Ty_im" in tf:
        T = np.zeros((n, 1, 2), dtype=np.complex128)
        T[:, 0, 0] = np.asarray(tf["Tx_re"]) + 1j * np.asarray(tf["Tx_im"])
        T[:, 0, 1] = np.asarray(tf["Ty_re"]) + 1j * np.asarray(tf["Ty_im"])
        edi["T"] = T

    save_edi(edi_path, edi, add_pt_blocks=False)
    return str(edi_path)


# ---------------------------------------------------------------------------
# Apparent resistivity and phase
# ---------------------------------------------------------------------------

def compute_rhophas(
    freq: np.ndarray,
    Z: np.ndarray,
    Z_err: Optional[np.ndarray] = None,
    *,
    err_kind: str = "var",
    err_method: str = "bootstrap",
    nsim: int = 200,
    mu0: float = _MU0,
    invalid_sentinel: float = 1.0e30,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute apparent resistivity and phase from impedance, optionally with errors.

    Parameters
    ----------
    freq : numpy.ndarray
        Frequencies in Hz, shape ``(n,)``.
    Z : numpy.ndarray
        Complex impedance tensor of shape ``(n, 2, 2)``.
    Z_err : numpy.ndarray or None, optional
        Impedance uncertainties with the same shape as ``Z`` (variance or
        standard deviation, see ``err_kind``).
    err_kind : {"var", "std"}, optional
        Interpretation of ``Z_err`` (variance or standard deviation of the
        complex impedance entries). Default is ``"var"``.
    err_method : {"none", "analytic", "bootstrap", "both"}, optional
        Error propagation method:

        - ``"none"``: return ``rho_err=None`` and ``phi_err=None``.
        - ``"analytic"``: first-order propagation (delta method) assuming
          independent real/imag parts with equal variance split.
        - ``"bootstrap"``: parametric bootstrap (Monte-Carlo) using ``nsim``.
        - ``"both"``: return dicts for both error estimates.

        Default is ``"analytic"`` because it is fast and often sufficient.
    nsim : int, optional
        Number of bootstrap realisations for ``err_method="bootstrap"``.
        Default is 200.
    mu0 : float, optional
        Magnetic permeability used in the resistivity conversion. Default is
        vacuum permeability ``_MU0``.
    random_state : numpy.random.Generator, optional
        Random generator to use for bootstrap.

    Returns
    -------
    rho : numpy.ndarray
        Apparent resistivity ``rho_a`` in Ω·m, shape ``(n, 2, 2)``.
    phi : numpy.ndarray
        Phase in degrees, shape ``(n, 2, 2)``.
    rho_err : numpy.ndarray or None
        Error estimate for ``rho`` with the same shape, returned as variance
        if ``err_kind="var"`` or as standard deviation if ``err_kind="std"``.
        If ``err_method="both"``, a dict is returned with keys
        ``"analytic"`` and ``"bootstrap"``.
    phi_err : numpy.ndarray or None
        Error estimate for ``phi`` with the same shape (variance/std as above),
        or dict if ``err_method="both"``.

    Notes
    -----
    Z is assumed to be in **MT field units** (mV/km per nT), the convention
    used throughout py4mt.  The apparent resistivity formula is:

        ``rho_a = |Z|^2 * mu0 * 1e6 / omega``

    which is equivalent to converting Z to SI Ohm first
    (``Z_SI = Z * mu0 * 1e3``) and applying the standard formula
    ``rho_a = |Z_SI|^2 / (mu0 * omega)``.

    Analytic error propagation uses commonly applied approximations:

    - ``std(rho_a) ≈ 2 |Z| std(Z) / (mu0 * omega)``
    - ``std(phi_rad) ≈ std(Z) / |Z|``, converted to degrees.

    Bootstrap treats ``Z_err`` as defining independent Gaussian perturbations
    on the complex entries.
    """
    freq = np.asarray(freq, dtype=float).ravel()
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.shape != (freq.size, 2, 2):
        Z.reshape((freq.size,2, 2))
        # raise ValueError("Z must have shape (n, 2, 2) matching freq.")
    omega = 2.0 * np.pi * freq
    denom = mu0 * omega[:, None, None]

    valid = _valid_Z_rows(Z, invalid_sentinel=invalid_sentinel)

    rho = (np.abs(Z) ** 2) * _Z_MT_TO_SI_SQ / denom
    phi = np.degrees(np.angle(Z))
    rho[~valid] = np.nan
    phi[~valid] = np.nan

    method = err_method.lower()
    if Z_err is None or method in ("none", "off", "false", "0"):
        return rho, phi, None, None

    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")
    if method not in ("analytic", "bootstrap", "both"):
        raise ValueError("err_method must be one of: 'none', 'analytic', 'bootstrap', 'both'.")

    sigma = _sigma_from_err(Z_err, err_kind=err_kind)
    absZ = np.abs(Z)

    # ------------- analytic approximations
    rho_err_analytic = None
    phi_err_analytic = None
    if method in ("analytic", "both"):
        with np.errstate(divide="ignore", invalid="ignore"):
            std_rho = 2.0 * sigma * absZ * _Z_MT_TO_SI_SQ / denom
            std_phi_deg = (sigma / absZ) * (180.0 / np.pi)
        if err_kind == "var":
            rho_err_analytic = std_rho ** 2
            phi_err_analytic = std_phi_deg ** 2
        else:
            rho_err_analytic = std_rho
            phi_err_analytic = std_phi_deg

    # ------------- bootstrap
    rho_err_boot = None
    phi_err_boot = None
    if method in ("bootstrap", "both"):
        rng = np.random.default_rng() if random_state is None else random_state
        rho_sims = np.full((nsim,) + rho.shape, np.nan, dtype=float)
        phi_sims = np.full((nsim,) + phi.shape, np.nan, dtype=float)

        for sidx in range(nsim):
            d_re = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            d_im = rng.standard_normal(Z.shape) * sigma / np.sqrt(2.0)
            Zs = (Z.real + d_re) + 1j * (Z.imag + d_im)
            rho_sims[sidx] = (np.abs(Zs) ** 2) * _Z_MT_TO_SI_SQ / denom
            phi_sims[sidx] = np.degrees(np.angle(Zs))

        with np.errstate(invalid="ignore"):
            var_rho = np.nanvar(rho_sims, axis=0)
            var_phi = np.nanvar(phi_sims, axis=0)
        if err_kind == "var":
            rho_err_boot = var_rho
            phi_err_boot = var_phi
        else:
            rho_err_boot = np.sqrt(var_rho)
            phi_err_boot = np.sqrt(var_phi)

    if method == "analytic":
        return rho, phi, rho_err_analytic, phi_err_analytic
    if method == "bootstrap":
        return rho, phi, rho_err_boot, phi_err_boot
    return rho, phi, {"analytic": rho_err_analytic, "bootstrap": rho_err_boot}, {"analytic": phi_err_analytic, "bootstrap": phi_err_boot}

def calc_rhoa_phas(freq: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute apparent resistivity and phase from impedance (no errors).

    This is a backward-compatible wrapper around :func:`compute_rhophas`.
    """
    rho, phi, _, _ = compute_rhophas(freq, Z, Z_err=None, err_method="none")
    return rho, phi
