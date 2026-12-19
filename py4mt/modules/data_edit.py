#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_edit.py -- edit FEMTIC or ModEM data files: delete sites, frequencies and data
types; add or remove the dummy VTF stations of a FEMTIC observe.dat.

Reads an existing FEMTIC ``observe.dat`` or ModEM data file, removes everything
that is given in lists (sites, single frequencies or periods, frequency bands,
data types) and writes the reduced file under a new name.  FEMTIC files can in
addition get dummy VTF stations (``dummy_vtf="add"``, manual slides 55-58) or lose
them (``dummy_vtf="remove"``).  The input file is never changed.

Entry points
------------
filter_data_file(path_in, path_out=None, fmt="auto", dummy_vtf=None, **kw)
    One call for both formats (format detected from the file).
filter_femtic_observe(path_in, path_out, **kw)
    FEMTIC observe.dat (uses femtic.read_observe_dat / write_observe_dat).
filter_modem_data(path_in, path_out, **kw)
    ModEM data file (text based; kept lines are copied unchanged).
edit_femtic_dummy_vtf(path_in, path_out, op="add" | "remove", **kw)
    Add / remove dummy VTF stations (engine of femtic_add_dummy_vtf.py; the numbers
    of the file are copied as text; works with APP_RES_AND_PHS / HTF blocks too).
format_report(report)
    Plain-ASCII summary of what was removed (also printed with verbose=True).
detect_format(path), default_output_path(path_in)

Common keywords
---------------
drop_sites        list of sites; names may contain the wildcards * ? [..]
                  (case-insensitive).  FEMTIC: station IDs (integers) or, with an
                  id <-> name table (the CSV of femtic.edi_list_to_observe_dat),
                  site names.  ModEM: the site code of the data lines.
drop_freq         list of frequencies [Hz] (or periods [s], see freq_unit)
drop_freq_bands   list of (low, high) bands in the same unit, limits included
freq_unit         "Hz" (default) or "s" -- unit of drop_freq and drop_freq_bands
freq_rtol         relative tolerance of the frequency comparison (default 1e-3)
drop_types        list of data types (see below)

Data types
----------
ModEM   DataType labels of the blocks (Full_Impedance, Off_Diagonal_Impedance,
        Full_Vertical_Components, Off_Diagonal_Rho_Phase, Phase_Tensor,
        Full_Interstation_TF; case and "_" ignored): the whole block is removed.
        Component codes of the data lines (ZXX, ZXY, ZYX, ZYY, TX, TY, ...,
        case-insensitive): those data lines are removed.
FEMTIC  Block types MT, VTF, PT: the whole block is removed.  A FEMTIC data row
        holds all components of a frequency, so single components cannot be cut
        out; for the impedance ZXX, ZXY, ZYX, ZYY the error of the component
        (real and imaginary part) is set to a negative number (invalid_se,
        default -1), which FEMTIC does not use ("if SE is negative, the
        corresponding component is not used").

Notes
-----
- Dummy VTF stations (FEMTIC only), done after the deletions: ``"add"`` gives every
  MT station a dummy VTF station at its place (ID = MT ID + dummy_id_offset, no
  data) -- or uses a VTF / HTF station that is already there -- sets the H-ID of the MT
  station to it and the owner types (site_type "land": MT 0 / H 1; "seafloor":
  MT 1 / H 0), for ``OWNER_ELEMENT -1`` in control.dat.  ``"remove"`` deletes the
  VTF / HTF stations without data and sets the H-IDs that pointed to them back to the
  station's own ID; ``owner_column="drop"`` also removes the owner column.
- Station IDs and H-IDs of a FEMTIC file are not renumbered by the deletions, so an existing
  id <-> name table and the results of earlier runs stay valid.
- Removing an MT station also removes its dummy VTF station (the station with
  the H-ID of the MT station and no data) unless drop_dummy_partners=False.
- FEMTIC data rows that are kept are rewritten by femtic.write_observe_dat
  (scientific notation, 8 decimals; the values are not changed).  ModEM lines that
  are kept are copied as they are; the "nPeriods nSites" line of every block is
  updated; blank lines are not kept.

Provenance
----------
Author    : Claude Sonnet 5.5 (Anthropic), for Volker Rath (DIAS)
Generated : 2026-12-02
Notice    : This code is AI-generated.  Review and test it before any
            production use.

@created:   2026-12-02 -- new module for the options of mt_data_processor.py to
            delete sites / frequencies / data types from FEMTIC or ModEM data
            files; Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
@modified:  2026-12-02 (b) -- edit_femtic_dummy_vtf and the keyword dummy_vtf of
            filter_data_file: add / remove dummy VTF stations (the engine of
            scripts/femtic/femtic_add_dummy_vtf.py, ported; same output in 512 test
            cases); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use

@modified:  2026-12-19
Changelog: data_edit_changelog.md
"""

from __future__ import annotations

import csv
import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

#: FEMTIC observe.dat block types
FEMTIC_BLOCK_TYPES = ("MT", "VTF", "PT")

#: Impedance components of an MT block -> (real, imaginary) column of data / error
FEMTIC_MT_COMPONENTS = {"ZXX": (0, 1), "ZXY": (2, 3), "ZYX": (4, 5), "ZYY": (6, 7)}

_COUNT_RE = re.compile(r"^(\s*>\s*)(\d+)(\s+)(\d+)(\s*)$")
_INT_RE = re.compile(r"^[+-]?\d+$")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _as_list(x: Any) -> list:
    """None -> [], scalar or string -> [x], iterable -> list."""
    if x is None:
        return []
    if isinstance(x, (str, bytes)):
        return [x]
    try:
        return list(x)
    except TypeError:
        return [x]


def _is_int_like(v: Any) -> bool:
    """True for an int or a string of digits (with optional sign)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, np.integer)):
        return True
    return isinstance(v, str) and _INT_RE.match(v.strip()) is not None


def _norm(name: str) -> str:
    """Lower case, without '_', ' ' and '-' (for ModEM DataType labels)."""
    return str(name).strip().lower().replace("_", "").replace(" ", "").replace("-", "")


def _line(s: str) -> str:
    """The line with a line end."""
    return s if s.endswith(("\n", "\r")) else s + "\n"


def default_output_path(path_in: str | Path, suffix: str = "_reduced") -> Path:
    """``name.ext`` -> ``name_reduced.ext`` in the folder of the input."""
    p = Path(path_in)
    return p.with_name(p.stem + suffix + p.suffix)


def _check_paths(p_in: Path, p_out: Path) -> None:
    if not p_in.is_file():
        raise FileNotFoundError(str(p_in))
    if p_out.resolve() == p_in.resolve():
        raise ValueError(
            "the output file is the input file (%s); the input is never overwritten, "
            "give another name" % p_in)


def detect_format(path: str | Path) -> str:
    """Return ``"femtic"`` or ``"modem"``, decided from the content of the file.

    A FEMTIC observe.dat has block headers (``MT n``, ``VTF n``, ``PT n``); a
    ModEM data file has ``#`` / ``>`` header lines.
    """
    modem = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, ln in enumerate(fh):
            if i > 5000:
                break
            s = ln.strip()
            if not s:
                continue
            t = s.split()
            if len(t) == 2 and t[0] in _DV_SPECS and _INT_RE.match(t[1]):
                return "femtic"
            if s[0] == ">":
                modem = True
    if modem:
        return "modem"
    raise ValueError("%s: neither a FEMTIC observe.dat (no MT/VTF/PT block header) nor "
                     "a ModEM data file (no '>' header lines)." % path)


class _FreqSelector:
    """Frequencies / bands to delete; remembers which entry found something."""

    def __init__(self, drop_freq=(), drop_bands=(), unit="Hz", rtol=1.0e-3):
        u = str(unit).strip().lower()
        if u in ("hz", "f", "freq", "frequency"):
            self.period = False
        elif u in ("s", "sec", "second", "seconds", "period", "t"):
            self.period = True
        else:
            raise ValueError("freq_unit must be 'Hz' or 's', got %r" % (unit,))
        rtol = float(rtol)
        if not (rtol >= 0.0 and np.isfinite(rtol)):
            raise ValueError("freq_rtol must be >= 0, got %r" % (rtol,))
        self.rtol = rtol

        vals = [float(v) for v in _as_list(drop_freq)]
        bands = []
        for b in _as_list(drop_bands):
            b = list(b)
            if len(b) != 2:
                raise ValueError("a band is (low, high), got %r" % (b,))
            lo, hi = float(b[0]), float(b[1])
            bands.append((min(lo, hi), max(lo, hi)))
        for v in vals + [x for b in bands for x in b]:
            if not (np.isfinite(v) and v > 0.0):
                raise ValueError("frequencies / periods must be > 0, got %g" % v)
        self.user_vals = vals
        self.user_bands = bands
        if self.period:
            self.vals = np.array([1.0 / v for v in vals], dtype=float)
            self.bands = [(1.0 / hi, 1.0 / lo) for lo, hi in bands]
        else:
            self.vals = np.array(vals, dtype=float)
            self.bands = list(bands)
        self.hit_v = np.zeros(len(vals), dtype=bool)
        self.hit_b = np.zeros(len(bands), dtype=bool)

    @property
    def active(self) -> bool:
        return bool(len(self.user_vals) or len(self.user_bands))

    def mask(self, f_hz) -> np.ndarray:
        """True where the frequency [Hz] is to be deleted."""
        f = np.asarray(f_hz, dtype=float).ravel()
        m = np.zeros(f.shape, dtype=bool)
        ok = np.isfinite(f) & (f > 0.0)
        for i, v in enumerate(self.vals):
            hit = ok & (np.abs(f - v) <= self.rtol * v)
            if hit.any():
                self.hit_v[i] = True
                m |= hit
        for j, (lo, hi) in enumerate(self.bands):
            hit = ok & (f >= lo * (1.0 - self.rtol)) & (f <= hi * (1.0 + self.rtol))
            if hit.any():
                self.hit_b[j] = True
                m |= hit
        return m

    def unmatched(self) -> list[str]:
        unit = "s" if self.period else "Hz"
        out = ["%g %s" % (v, unit) for v, h in zip(self.user_vals, self.hit_v) if not h]
        out += ["band %g - %g %s" % (lo, hi, unit)
                for (lo, hi), h in zip(self.user_bands, self.hit_b) if not h]
        return out


class _SiteSelector:
    """Site entries (names with wildcards, FEMTIC IDs); remembers which one hit."""

    def __init__(self, entries=(), ids_as_int=False):
        self.entries = [str(e).strip() for e in _as_list(entries)]
        self.ids_as_int = bool(ids_as_int)
        self.hit = np.zeros(len(self.entries), dtype=bool)

    @property
    def active(self) -> bool:
        return len(self.entries) > 0

    def _one(self, entry: str, cand: str) -> bool:
        if self.ids_as_int and _is_int_like(entry) and _is_int_like(cand):
            return int(entry) == int(cand)
        return fnmatch.fnmatchcase(cand.lower(), entry.lower())

    def matches(self, candidates: Iterable[str]) -> bool:
        cands = [str(c) for c in candidates]
        found = False
        for i, e in enumerate(self.entries):
            if any(self._one(e, c) for c in cands):
                self.hit[i] = True
                found = True
        return found

    def unmatched(self) -> list[str]:
        return [e for e, h in zip(self.entries, self.hit) if not h]


def _count_total(d: dict) -> int:
    return int(sum(d.values()))


# ---------------------------------------------------------------------------
# ModEM
# ---------------------------------------------------------------------------
def filter_modem_data(
    path_in: str | Path,
    path_out: str | Path,
    *,
    drop_sites=(),
    drop_freq=(),
    drop_freq_bands=(),
    drop_types=(),
    freq_unit: str = "Hz",
    freq_rtol: float = 1.0e-3,
    verbose: bool = True,
) -> dict[str, Any]:
    """Delete sites, frequencies / periods and data types from a ModEM data file.

    Parameters
    ----------
    path_in, path_out : str or Path
        Input and output file (full names; the output must differ from the input).
    drop_sites : list of str
        Site codes (column 2 of the data lines); wildcards ``* ? [..]``,
        case-insensitive.
    drop_freq, drop_freq_bands, freq_unit, freq_rtol
        Frequencies [Hz] or periods [s] and bands (low, high) to delete; the
        period of a data line is column 1.  Match: relative difference <= freq_rtol.
    drop_types : list of str
        DataType labels (whole block removed) and / or component codes
        (ZXX, ZXY, ZYX, ZYY, TX, TY, ...; those data lines removed).
    verbose : bool
        Print :func:`format_report`.

    Returns
    -------
    dict
        Report (see :func:`format_report`): ``format``, ``file_in``, ``file_out``,
        ``blocks`` (per block: ``dtype``, ``rows_in``, ``rows_out``, ``sites_in``,
        ``sites_out``, ``periods_in``, ``periods_out``), ``rows_in``, ``rows_out``,
        ``removed`` (rows per reason: ``type``, ``site``, ``freq``, ``component``),
        ``unmatched`` (``sites``, ``freq``, ``types``) and ``warnings``.

    Raises
    ------
    ValueError
        If nothing is to be deleted, or nothing would be left.

    Notes
    -----
    A data line is read as ``period site lat lon X Y Z component ...`` (the same
    columns for the complex and the real-valued types).  The layout of
    ``Full_Interstation_TF`` is not known here: in such a block only the
    frequency and block-type selections are applied (a warning says so).
    """
    p_in, p_out = Path(path_in), Path(path_out)
    _check_paths(p_in, p_out)

    sel_site = _SiteSelector(drop_sites)
    sel_freq = _FreqSelector(drop_freq, drop_freq_bands, freq_unit, freq_rtol)
    type_entries = [str(t).strip() for t in _as_list(drop_types) if str(t).strip()]
    if not (sel_site.active or sel_freq.active or type_entries):
        raise ValueError("nothing to delete: drop_sites, drop_freq, drop_freq_bands and "
                         "drop_types are all empty.")

    with open(p_in, encoding="utf-8", errors="surrogateescape", newline="") as fh:
        lines = fh.readlines()

    # ---- split into blocks: header lines ('#', '>') + data lines --------------
    blocks: list[dict[str, Any]] = []
    cur = None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s[0] in "#>":
            if cur is None or cur["rows"]:
                cur = {"head": [], "rows": []}
                blocks.append(cur)
            cur["head"].append(_line(ln))
        else:
            if cur is None:
                cur = {"head": [], "rows": []}
                blocks.append(cur)
            cur["rows"].append(_line(ln))
    if not blocks or not any(b["rows"] for b in blocks):
        raise ValueError("%s: no data lines found." % p_in)

    warn: list[str] = []
    n_unparsed = 0
    comps_seen: set[str] = set()
    types_seen: set[str] = set()
    for b in blocks:
        gt = [h for h in b["head"] if h.startswith(">")]
        b["dtype"] = gt[0].lstrip(">").strip() if gt else "UNKNOWN"
        b["norm"] = _norm(b["dtype"])
        types_seen.add(b["norm"])
        b["period"], b["site"], b["comp"], b["ok"] = [], [], [], []
        for r in b["rows"]:
            t = r.split()
            if len(t) >= 8:
                try:
                    per = float(t[0])
                except ValueError:
                    per = float("nan")
                b["period"].append(per)
                b["site"].append(t[1])
                b["comp"].append(t[7])
                b["ok"].append(True)
                comps_seen.add(t[7].upper())
            else:
                b["period"].append(float("nan"))
                b["site"].append("")
                b["comp"].append("")
                b["ok"].append(False)
                n_unparsed += 1
        b["period"] = np.array(b["period"], dtype=float)
        b["ok"] = np.array(b["ok"], dtype=bool)
    if n_unparsed:
        warn.append("%d data line(s) with fewer than 8 columns could not be read; they are "
                    "kept unchanged." % n_unparsed)

    # ---- classify the entries of drop_types -----------------------------------
    type_norms: set[str] = set()
    comp_names: set[str] = set()
    unmatched_types: list[str] = []
    for e in type_entries:
        if _norm(e) in types_seen:
            type_norms.add(_norm(e))
        elif e.upper() in comps_seen:
            comp_names.add(e.upper())
        else:
            unmatched_types.append(e)

    # ---- per block: what goes -------------------------------------------------
    removed = {"type": 0, "site": 0, "freq": 0, "component": 0}
    rep_blocks = []
    out_lines: list[str] = []
    rows_in = rows_out = 0
    sites_in: set[str] = set()
    sites_out: set[str] = set()
    interstation_warned = False
    for b in blocks:
        n = len(b["rows"])
        rows_in += n
        sites_in.update(s for s, ok in zip(b["site"], b["ok"]) if ok)
        keep = np.ones(n, dtype=bool)
        if b["norm"] in type_norms:
            keep[:] = False
            removed["type"] += n
        else:
            layout_ok = "interstation" not in b["norm"]
            r_site = np.zeros(n, dtype=bool)
            r_comp = np.zeros(n, dtype=bool)
            if layout_ok:
                for i in range(n):
                    if not b["ok"][i]:
                        continue
                    if sel_site.active and sel_site.matches([b["site"][i]]):
                        r_site[i] = True
                    if comp_names and b["comp"][i].upper() in comp_names:
                        r_comp[i] = True
            r_freq = np.zeros(n, dtype=bool)
            if sel_freq.active:
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = np.where(b["period"] > 0.0, 1.0 / b["period"], np.nan)
                r_freq = sel_freq.mask(f) & b["ok"]
            # one reason per line: site, then frequency, then component
            removed["site"] += int(r_site.sum())
            r_freq &= ~r_site
            removed["freq"] += int(r_freq.sum())
            r_comp &= ~(r_site | r_freq)
            removed["component"] += int(r_comp.sum())
            keep = ~(r_site | r_freq | r_comp)

        kept_rows = [r for r, k in zip(b["rows"], keep) if k]
        layout_ok = "interstation" not in b["norm"]
        if kept_rows and not layout_ok and not interstation_warned and (
                sel_site.active or comp_names or len(kept_rows) < n):
            warn.append("%s: the layout of this block is not known; sites and components are "
                        "not selected in it (only frequencies and the block type), and its "
                        "'nPeriods nSites' line is not updated." % b["dtype"])
            interstation_warned = True
        k_per = {"%.8e" % p for p, k in zip(b["period"], keep) if k and np.isfinite(p)}
        k_sit = {s for s, k, ok in zip(b["site"], keep, b["ok"]) if k and ok}
        a_per = {"%.8e" % p for p in b["period"] if np.isfinite(p)}
        a_sit = {s for s, ok in zip(b["site"], b["ok"]) if ok}
        rep_blocks.append({
            "dtype": b["dtype"], "rows_in": n, "rows_out": len(kept_rows),
            "sites_in": len(a_sit), "sites_out": len(k_sit),
            "periods_in": len(a_per), "periods_out": len(k_per),
        })
        rows_out += len(kept_rows)
        sites_out.update(k_sit)
        if not kept_rows:
            continue

        head = list(b["head"])
        gt_idx = [i for i, h in enumerate(head) if h.startswith(">")]
        if gt_idx and layout_ok:
            m = _COUNT_RE.match(head[gt_idx[-1]].rstrip("\r\n"))
            if m:
                head[gt_idx[-1]] = "%s%d%s%d%s\n" % (
                    m.group(1), len(k_per), m.group(3), len(k_sit), m.group(5))
            elif len(a_per) or len(a_sit):
                warn.append("%s: the last header line is not 'nPeriods nSites'; the counts "
                            "were not updated." % b["dtype"])
        out_lines.extend(head)
        out_lines.extend(kept_rows)

    if rows_out == 0:
        raise ValueError("nothing would be left of %s; no file written." % p_in)

    with open(p_out, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        fh.write("".join(out_lines))

    unmatched = {
        "sites": sel_site.unmatched(),
        "freq": sel_freq.unmatched(),
        "types": unmatched_types,
    }
    rep = {
        "format": "modem", "file_in": str(p_in), "file_out": str(p_out),
        "blocks": rep_blocks, "rows_in": rows_in, "rows_out": rows_out,
        "sites_in": len(sites_in), "sites_out": len(sites_out),
        "removed": removed, "unmatched": unmatched, "warnings": warn,
    }
    if verbose:
        print(format_report(rep))
    return rep


# ---------------------------------------------------------------------------
# FEMTIC
# ---------------------------------------------------------------------------
def _read_id_map(path: str | Path) -> dict[str, str]:
    """ID -> name from the CSV written by femtic.edi_list_to_observe_dat (id,name,...)."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("id") is None or row.get("name") is None:
                raise ValueError("%s: needs the columns 'id' and 'name'." % path)
            key = row["id"].strip()
            out[str(int(key)) if _is_int_like(key) else key] = row["name"].strip()
    return out


def _set_block_count(header_line: str, obs_type: str, n: int) -> str:
    """Block header line with the number of stations replaced (spacing kept)."""
    m = re.match(r"^(\s*\S+\s+)(\d+)(.*)$", header_line, re.S)
    if m:
        return _line(m.group(1) + str(n) + m.group(3))
    return "%s    %d\n" % (obs_type, n)


def _station_id(site: dict) -> str:
    """First token of the station line (ID, or the name of the legacy layout)."""
    tok = str(site["header"]["name"])
    return str(int(tok)) if _is_int_like(tok) else tok


def _dangling_hids(blocks: list[dict]) -> list[str]:
    """Stations whose H-ID is the ID of no station in the file."""
    ids = set()
    for blk in blocks:
        for s in blk["sites"]:
            if s["header"].get("layout") == "femtic":
                ids.add(int(s["header"]["name"]))
    out = []
    for blk in blocks:
        for s in blk["sites"]:
            h = s["header"]
            if h.get("layout") == "femtic" and h.get("hid") is not None and h["hid"] not in ids:
                out.append("%s %s (H-ID %d)" % (blk["obs_type"], _station_id(s), h["hid"]))
    return out


def _block_summary(blocks: list[dict]) -> list[dict]:
    return [{
        "obs_type": b["obs_type"],
        "stations": len(b["sites"]),
        "dummy": sum(1 for s in b["sites"] if int(s["nfreq"]) == 0),
        "rows": sum(int(s["nfreq"]) for s in b["sites"]),
    } for b in blocks]


def filter_femtic_observe(
    path_in: str | Path,
    path_out: str | Path,
    *,
    drop_sites=(),
    drop_freq=(),
    drop_freq_bands=(),
    drop_types=(),
    freq_unit: str = "Hz",
    freq_rtol: float = 1.0e-3,
    id_map: str | Path | dict | None = "auto",
    drop_dummy_partners: bool = True,
    drop_empty_sites: bool = True,
    invalid_se: float = -1.0,
    read_kwargs: dict | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Delete stations, frequencies and data types from a FEMTIC observe.dat.

    Parameters
    ----------
    path_in, path_out : str or Path
        Input and output file (the output must differ from the input).
    drop_sites : list
        Station IDs (integers, as in the first column of the station lines) and /
        or site names (wildcards ``* ? [..]``, case-insensitive; names need
        ``id_map``).  A station of the legacy layout ``name x y z`` is selected by
        its name.  An integer entry is always an ID.
    drop_freq, drop_freq_bands, freq_unit, freq_rtol
        Frequencies [Hz] or periods [s] and bands (low, high) to delete.
    drop_types : list of str
        ``"MT"``, ``"VTF"``, ``"PT"``: the block is removed.  ``"ZXX"``, ``"ZXY"``,
        ``"ZYX"``, ``"ZYY"``: in the MT block the errors of this component
        (real and imaginary part) are set to ``invalid_se``, so that FEMTIC does
        not use it (the rows have a fixed layout; nothing can be cut out).
    id_map : "auto", None, str, Path or dict
        id <-> name table: the CSV with the columns ``id,name`` that
        :func:`femtic.edi_list_to_observe_dat` writes (``id_map_file``), or a dict
        ``{id: name}``.  ``"auto"``: ``<stem>_ids.csv`` next to the input if it
        exists; None: no names.
    drop_dummy_partners : bool
        With a removed station, also remove the station without data that has its
        H-ID (the dummy VTF station), if no other station refers to it.
    drop_empty_sites : bool
        A station that has no frequency left is removed (with its dummy partner).
    invalid_se : float
        Error written for the removed components, must be negative.
    read_kwargs : dict, optional
        Keywords for :func:`femtic.read_observe_dat` (``site_header_layout``,
        ``owner_column``, ``elec_column``).
    verbose : bool
        Print :func:`format_report`.

    Returns
    -------
    dict
        Report: ``format``, ``file_in``, ``file_out``, ``before`` / ``after`` (per
        block: ``obs_type``, ``stations``, ``dummy``, ``rows``), ``removed_stations``
        (list of dicts ``obs_type``, ``id``, ``name``, ``reason``), ``removed_blocks``,
        ``freq_rows_removed``, ``components_flagged`` (rows), ``unmatched``
        (``sites``, ``freq``, ``types``), ``dangling_hids`` (stations whose H-ID is
        no longer in the file, new ones only) and ``warnings``.

    Raises
    ------
    ValueError
        If nothing is to be deleted, or nothing would be left.
    """
    import femtic as fem

    p_in, p_out = Path(path_in), Path(path_out)
    _check_paths(p_in, p_out)
    if not float(invalid_se) < 0.0:
        raise ValueError("invalid_se must be negative (FEMTIC does not use data with a "
                         "negative error), got %r" % (invalid_se,))

    sel_site = _SiteSelector(drop_sites, ids_as_int=True)
    sel_freq = _FreqSelector(drop_freq, drop_freq_bands, freq_unit, freq_rtol)
    type_entries = [str(t).strip() for t in _as_list(drop_types) if str(t).strip()]
    if not (sel_site.active or sel_freq.active or type_entries):
        raise ValueError("nothing to delete: drop_sites, drop_freq, drop_freq_bands and "
                         "drop_types are all empty.")

    names: dict[str, str] = {}
    if isinstance(id_map, dict):
        names = {(str(int(k)) if _is_int_like(k) else str(k)): str(v) for k, v in id_map.items()}
    elif isinstance(id_map, (str, Path)) and str(id_map) != "auto":
        names = _read_id_map(id_map)
    elif id_map == "auto":
        cand = p_in.with_name(p_in.stem + "_ids.csv")
        if cand.is_file():
            names = _read_id_map(cand)

    parsed = fem.read_observe_dat(p_in, compute_mt_derived=False, **(read_kwargs or {}))
    blocks = list(parsed["blocks"])
    warn: list[str] = []

    before = _block_summary(blocks)
    dangling_before = set(_dangling_hids(blocks))

    # ---- classify drop_types --------------------------------------------------
    present = {b["obs_type"] for b in blocks}
    drop_blocks: set[str] = set()
    comp_names: list[str] = []
    unmatched_types: list[str] = []
    for e in type_entries:
        u = e.upper()
        if u in FEMTIC_BLOCK_TYPES:
            if u in present:
                drop_blocks.add(u)
            else:
                unmatched_types.append(e)
        elif u in FEMTIC_MT_COMPONENTS:
            if "MT" in present and "MT" not in drop_blocks:
                comp_names.append(u)
            else:
                unmatched_types.append(e)
        else:
            unmatched_types.append(e)
            warn.append("data type %r: a FEMTIC file has the block types MT, VTF, PT and, "
                        "for the impedance, the components ZXX, ZXY, ZYX, ZYY." % e)

    removed: list[dict[str, Any]] = []

    def _rec(blk, site, reason):
        sid = _station_id(site)
        hid = site["header"].get("hid")
        removed.append({"obs_type": blk["obs_type"], "id": sid, "name": names.get(sid, ""),
                        "hid": hid, "reason": reason})

    # ---- 1. whole blocks ------------------------------------------------------
    removed_blocks = []
    for blk in blocks:
        if blk["obs_type"] in drop_blocks:
            removed_blocks.append(blk["obs_type"])
            for s in blk["sites"]:
                _rec(blk, s, "block removed")
    blocks = [b for b in blocks if b["obs_type"] not in drop_blocks]

    # ---- 2. stations and frequencies -------------------------------------------
    n_freq_rows = 0
    for blk in blocks:
        keep = []
        for s in blk["sites"]:
            sid = _station_id(s)
            cands = [sid] + ([names[sid]] if sid in names else [])
            if sel_site.active and sel_site.matches(cands):
                _rec(blk, s, "site")
                continue
            if sel_freq.active and int(s["nfreq"]) > 0:
                m = sel_freq.mask(s["freq"])
                if m.any():
                    kp = ~m
                    n_freq_rows += int(m.sum())
                    s["freq"] = np.asarray(s["freq"])[kp]
                    s["data"] = np.asarray(s["data"])[kp]
                    s["error"] = np.asarray(s["error"])[kp]
                    s["extras"] = [x for x, k in zip(s["extras"], kp) if k]
                    s["nfreq"] = int(kp.sum())
                    s["nfreq_line"] = "%d\n" % s["nfreq"]
                    if s["nfreq"] == 0 and drop_empty_sites:
                        _rec(blk, s, "no frequency left")
                        continue
            keep.append(s)
        blk["sites"] = keep

    # ---- 3. dummy partners ----------------------------------------------------
    if drop_dummy_partners and removed:
        cand_ids = {int(r["hid"]) for r in removed
                    if r["hid"] is not None and str(r["hid"]) != r["id"]}
        if cand_ids:
            refs: dict[int, int] = {}
            for blk in blocks:
                for s in blk["sites"]:
                    h = s["header"]
                    if h.get("layout") == "femtic" and h.get("hid") is not None:
                        refs[int(h["hid"])] = refs.get(int(h["hid"]), 0) + 1
            for blk in blocks:
                keep = []
                for s in blk["sites"]:
                    h = s["header"]
                    if (h.get("layout") == "femtic" and int(h["name"]) in cand_ids
                            and int(s["nfreq"]) == 0):
                        own = 1 if h.get("hid") == int(h["name"]) else 0
                        if refs.get(int(h["name"]), 0) - own <= 0:
                            _rec(blk, s, "dummy station of a removed station")
                            continue
                    keep.append(s)
                blk["sites"] = keep

    # ---- 4. components of the impedance (error < 0) ---------------------------
    n_comp_rows = 0
    if comp_names:
        for blk in blocks:
            if blk["obs_type"] != "MT":
                continue
            for s in blk["sites"]:
                if int(s["nfreq"]) == 0:
                    continue
                err = np.array(s["error"], dtype=float, copy=True)
                for c in comp_names:
                    for col in FEMTIC_MT_COMPONENTS[c]:
                        err[:, col] = float(invalid_se)
                s["error"] = err
                n_comp_rows += int(s["nfreq"])

    # ---- 5. blocks without stations; header counts -----------------------------
    new_blocks = []
    for blk in blocks:
        if not blk["sites"]:
            removed_blocks.append(blk["obs_type"])
            continue
        blk["n_sites_header"] = len(blk["sites"])
        blk["header_line"] = _set_block_count(blk["header_line"], blk["obs_type"],
                                              len(blk["sites"]))
        new_blocks.append(blk)
    if not new_blocks or sum(len(b["sites"]) for b in new_blocks) == 0:
        raise ValueError("nothing would be left of %s; no file written." % p_in)
    if not any(int(s["nfreq"]) > 0 for b in new_blocks for s in b["sites"]):
        raise ValueError("no data would be left of %s; no file written." % p_in)

    parsed["blocks"] = new_blocks
    dangling_new = [d for d in _dangling_hids(new_blocks) if d not in dangling_before]
    if dangling_new:
        warn.append("%d station(s) refer to an H-ID that is no longer in the file (e.g. a "
                    "removed VTF block or dummy station): %s%s. Check OWNER_ELEMENT in "
                    "control.dat." % (len(dangling_new), "; ".join(dangling_new[:5]),
                                      " ..." if len(dangling_new) > 5 else ""))

    unmatched = {
        "sites": sel_site.unmatched(),
        "freq": sel_freq.unmatched(),
        "types": unmatched_types,
    }
    if unmatched["sites"] and not names and any(not _is_int_like(e) for e in unmatched["sites"]):
        if any(s["header"].get("layout") == "femtic" for b in blocks for s in b["sites"]):
            warn.append("site names need an id <-> name table (id_map, the *_ids.csv of "
                        "femtic.edi_list_to_observe_dat); without it only station IDs match.")

    fem.write_observe_dat(parsed, p_out)

    rep = {
        "format": "femtic", "file_in": str(p_in), "file_out": str(p_out),
        "before": before, "after": _block_summary(new_blocks),
        "removed_stations": removed, "removed_blocks": removed_blocks,
        "freq_rows_removed": n_freq_rows, "components_flagged": n_comp_rows,
        "component_names": comp_names, "invalid_se": float(invalid_se),
        "unmatched": unmatched, "dangling_hids": dangling_new, "warnings": warn,
    }
    if verbose:
        print(format_report(rep))
    return rep


# ---------------------------------------------------------------------------
# FEMTIC: dummy VTF stations (add / remove)
# ---------------------------------------------------------------------------
# The "add" engine is the one of scripts/femtic/femtic_add_dummy_vtf.py (manual
# slides 55-58), ported so that the numbers of the file are copied as text and
# files with APP_RES_AND_PHS / HTF blocks work too (femtic.read_observe_dat does
# not read those).  "remove" is the reverse.
#: (owner type of the MT station, owner type of the H-field station)
DUMMY_OWNER_TYPES = {"land": (0, 1), "seafloor": (1, 0)}

# keyword -> (station line may carry the E-field type column, tokens per frequency row)
_DV_SPECS = {
    "MT": (True, 17),
    "APP_RES_AND_PHS": (True, 17),
    "VTF": (False, 9),
    "HTF": (False, 17),
    "PT": (True, 9),
}
_DV_SOURCE = ("MT", "APP_RES_AND_PHS")     # blocks whose stations get an H-field station
_DV_HBLOCKS = ("VTF", "HTF")                # magnetic-field stations
_OWNER_NAMES = {0: "downward element", 1: "upward element"}


@dataclass
class _Sta:
    sid: int
    hid: int
    owner: int
    elec: str
    x: str
    y: str
    freqs: list = field(default_factory=list)


@dataclass
class _DvPlan:
    """What the add / remove step did (summary and verification)."""
    dummies: list = field(default_factory=list)
    reused: dict = field(default_factory=dict)       # MT ID -> (block, original ID)
    final_hid: dict = field(default_factory=dict)    # MT ID -> H-ID written
    renamed: dict = field(default_factory=dict)      # (block, old ID) -> new ID
    ref_remap: dict = field(default_factory=dict)    # old ID -> new ID for other stations
    refs_updated: int = 0
    owner_set: list = field(default_factory=list)
    removed: list = field(default_factory=list)      # (block, ID) of removed dummies
    repointed: int = 0
    warnings: list = field(default_factory=list)


def _dv_split(text: str) -> tuple[list[str], list[str], list[str]]:
    """Lines before the first block header, the block lines up to END, lines after END."""
    lines = text.splitlines(keepends=True)
    first = end = None
    for i, ln in enumerate(lines):
        t = ln.split()
        if not t:
            continue
        if first is None:
            if len(t) == 2 and t[0] in _DV_SPECS and _INT_RE.match(t[1]):
                first = i
            continue
        if "END" in t:
            end = i
            break
    if first is None:
        raise ValueError("no FEMTIC data block (%s) found." % ", ".join(_DV_SPECS))
    if end is None:
        raise ValueError("keyword END is missing at the end of the file")
    return lines[:first], lines[first:end], lines[end + 1:]


def _dv_detect_columns(body: list[str]) -> tuple[bool, bool]:
    """(has owner column, has E-type column) from the first station line of each block."""
    first_ntok: dict[str, int] = {}
    for i, ln in enumerate(body):
        t = ln.split()
        if len(t) == 2 and t[0] in _DV_SPECS and _INT_RE.match(t[1]) and t[0] not in first_ntok:
            for j in range(i + 1, len(body)):
                if body[j].strip():
                    first_ntok[t[0]] = len(body[j].split())
                    break
    h = [first_ntok[k] for k in _DV_HBLOCKS if k in first_ntok]
    m = [first_ntok[k] for k in ("MT", "APP_RES_AND_PHS", "PT") if k in first_ntok]
    if h:
        if h[0] not in (4, 5):
            raise ValueError("a VTF/HTF station line has %d tokens, expected 4 or 5 "
                             "(ID H-ID [owner] X Y)." % h[0])
        has_owner = h[0] == 5
    elif m:
        has_owner = m[0] >= 5          # 5 tokens: owner (as femtic.read_observe_dat)
    else:
        has_owner = False
    has_elec = False
    if m:
        extra = m[0] - 4 - (1 if has_owner else 0)
        if extra == 1:
            has_elec = True
        elif extra != 0:
            raise ValueError("an MT/PT station line has %d tokens; expected ID H-ID "
                             "[owner] [E-type] X Y (4 to 6)." % m[0])
    return has_owner, has_elec


class _Tokens:
    def __init__(self, text: str):
        self.tok = text.split()
        self.pos = 0

    def take(self, n: int) -> list[str]:
        if self.pos + n > len(self.tok):
            raise ValueError("unexpected end of file after token %d" % self.pos)
        out = self.tok[self.pos:self.pos + n]
        self.pos += n
        return out

    def one(self) -> str:
        return self.take(1)[0]


def _dv_int(token: str, what: str) -> int:
    try:
        return int(token)
    except ValueError:
        raise ValueError("expected an integer for %s, got %r" % (what, token)) from None


def _dv_parse(text: str, has_owner: bool, has_elec: bool, default_owner: int):
    """(preamble lines, [(keyword, [stations])], tail lines).  Numbers stay text."""
    pre, body, tail = _dv_split(text)
    ts = _Tokens("".join(body))
    blocks: list[tuple[str, list[_Sta]]] = []
    seen: set[str] = set()
    while ts.pos < len(ts.tok):
        key = ts.one()
        if key not in _DV_SPECS:
            raise ValueError("unknown block keyword %r (token %d)" % (key, ts.pos))
        if key in seen:
            raise ValueError("block %s appears more than once" % key)
        seen.add(key)
        elec_possible, ntok = _DV_SPECS[key]
        nsta = _dv_int(ts.one(), key + " station count")
        stations = []
        for i in range(nsta):
            what = "%s station %d" % (key, i + 1)
            sid = _dv_int(ts.one(), what + " ID")
            hid = _dv_int(ts.one(), what + " H-field ID")
            owner = _dv_int(ts.one(), what + " owner type") if has_owner else default_owner
            elec = ts.one() if (has_elec and elec_possible) else ""
            x, y = ts.take(2)
            nf = _dv_int(ts.one(), what + " number of frequencies")
            freqs = [ts.take(ntok) for _ in range(nf)]
            stations.append(_Sta(sid, hid, owner, elec, x, y, freqs))
        blocks.append((key, stations))
    return pre, blocks, tail


def _dv_render(pre, blocks, has_elec: bool, tail, with_owner: bool = True) -> str:
    """Blocks in the OWNER_ELEMENT -1 layout (or without the owner column)."""
    lines = []
    for name, sts in blocks:
        elec_possible = _DV_SPECS[name][0]
        lines.append("%s  %d" % (name, len(sts)))
        for st in sts:
            cols = [str(st.sid), str(st.hid)]
            if with_owner:
                cols.append(str(st.owner))
            if has_elec and elec_possible:
                cols.append(st.elec)
            cols += [st.x, st.y]
            lines.append("  ".join(cols))
            lines.append(str(len(st.freqs)))
            for fr in st.freqs:
                lines.append(" ".join(fr))
    lines.append("END")
    return "".join(pre) + "\n".join(lines) + "\n" + "".join(tail)


def _dv_float(token: str) -> float:
    """float() that also accepts Fortran D exponents."""
    return float(token.replace("D", "E").replace("d", "e"))


def _dv_same_place(a: _Sta, b: _Sta, tol: float) -> bool:
    try:
        return (abs(_dv_float(a.x) - _dv_float(b.x)) <= tol
                and abs(_dv_float(a.y) - _dv_float(b.y)) <= tol)
    except ValueError:
        return a.x == b.x and a.y == b.y


def _dv_find_existing(st, blocks, reuse_blocks, tol, plan):
    """(block name, station) of an existing VTF/HTF station at the place of st, or None."""
    for want in reuse_blocks:
        for name, sts in blocks:
            if name != want:
                continue
            for cand in sts:
                if not _dv_same_place(st, cand, tol):
                    continue
                if cand.hid != cand.sid:
                    plan.warnings.append(
                        "%s station %d is at the location of %d but has H-field ID %d; "
                        "not reused." % (name, cand.sid, st.sid, cand.hid))
                    continue
                return name, cand
    return None


def _dv_add(blocks, site_type, offset, reuse_blocks=(), tol=0.0, input_has_owner=False,
            improve_all=False, renumber=False) -> _DvPlan:
    """Set up the H-field station of every MT / APP station in place.

    Per MT / APP station (H-field ID equal to its own ID): a VTF/HTF station at the
    same place is used (with ``renumber`` it gets the ID MT ID + offset, the ID a
    dummy would get, and H-field IDs of other stations that pointed to its old ID are
    updated); otherwise a dummy VTF station with that ID is created.  The H-field ID
    of the MT station is set to the ID of that station.  Existing VTF/HTF stations
    only ever change their ID (renumber) and owner type.
    """
    mt_owner, dummy_owner = DUMMY_OWNER_TYPES[site_type]
    all_sts = [st for _, sts in blocks for st in sts]
    used: set[int] = set()
    sid_count: dict[int, int] = {}
    for st in all_sts:
        used.add(st.sid)
        used.add(st.hid)
        sid_count[st.sid] = sid_count.get(st.sid, 0) + 1
    orig_sid = {id(st): st.sid for st in all_sts}
    foreign = [st for st in all_sts if st.hid != st.sid]
    source_objs = {id(st) for name, sts in blocks if name in _DV_SOURCE for st in sts}

    plan = _DvPlan()
    new_ids: set[int] = set()
    n_source = 0
    for name, sts in blocks:
        if name not in _DV_SOURCE:
            continue
        for st in sts:
            n_source += 1
            st.owner = mt_owner
            if st.hid != st.sid:
                plan.warnings.append("%s station %d uses the H field of station %d; no dummy "
                                     "created for it." % (name, st.sid, st.hid))
                plan.final_hid[st.sid] = st.hid
                continue
            target = st.sid + offset

            found = _dv_find_existing(st, blocks, reuse_blocks, tol, plan)
            if found is not None:
                bname, cand = found
                oid = orig_sid[id(cand)]
                plan.reused[st.sid] = (bname, oid)
                if renumber:
                    if cand.sid == oid and oid != target:
                        if target in used or target in new_ids:
                            raise ValueError(
                                "ID %d for %s station %d (MT station %d + offset %d) is "
                                "already in use; choose another dummy_id_offset"
                                % (target, bname, oid, st.sid, offset))
                        new_ids.add(target)
                        cand.sid = cand.hid = target
                        plan.renamed[(bname, oid)] = target
                elif oid == st.sid:
                    plan.warnings.append(
                        "%s station %d has the same ID as MT station %d; the H-field ID "
                        "cannot tell them apart (use dummy_renumber=True)." % (bname, oid, st.sid))
                st.hid = cand.sid
                plan.final_hid[st.sid] = cand.sid
                continue

            if target in used or target in new_ids:
                raise ValueError("dummy ID %d (station %d + offset %d) is already in use; "
                                 "choose another dummy_id_offset" % (target, st.sid, offset))
            new_ids.add(target)
            st.hid = target
            plan.final_hid[st.sid] = target
            plan.dummies.append(_Sta(target, target, dummy_owner, "", st.x, st.y, []))

    if n_source == 0:
        raise ValueError("no MT / APP_RES_AND_PHS stations found, nothing to do")

    for (bname, oid), new_id in plan.renamed.items():
        if sid_count.get(oid, 0) > 1:
            n_refs = sum(1 for st in foreign if st.hid == oid)
            if n_refs:
                plan.warnings.append(
                    "ID %d of a %s station is also used by another station; %d H-field ID "
                    "reference(s) to %d are left unchanged." % (oid, bname, n_refs, oid))
        else:
            plan.ref_remap[oid] = new_id
    for st in foreign:
        if st.hid in plan.ref_remap:
            st.hid = plan.ref_remap[st.hid]
            plan.refs_updated += 1
            if id(st) in source_objs:
                plan.final_hid[st.sid] = st.hid

    reused_now = {(b, plan.renamed.get((b, oid), oid)) for b, oid in plan.reused.values()}
    differs = []
    for name, sts in blocks:
        if name not in _DV_HBLOCKS:
            continue
        for st in sts:
            if not (improve_all or (name, st.sid) in reused_now):
                continue
            if not input_has_owner:
                st.owner = dummy_owner
                plan.owner_set.append(st.sid)
            elif st.owner != dummy_owner:
                differs.append(st.sid)
    if differs:
        shown = ", ".join(str(i) for i in differs[:10])
        plan.warnings.append(
            "%d existing VTF/HTF station(s) keep an owner type different from the H-field "
            "type %d for %s (IDs: %s%s)." % (len(differs), dummy_owner, site_type, shown,
                                             ", ..." if len(differs) > 10 else ""))

    if plan.dummies:
        for name, sts in blocks:
            if name == "VTF":
                sts.extend(plan.dummies)
                break
        else:
            pos = len(blocks)
            for i, (name, _) in enumerate(blocks):
                if name in ("HTF", "PT"):
                    pos = i
                    break
            blocks.insert(pos, ("VTF", list(plan.dummies)))
    return plan


def _dv_remove(blocks, owner_column: str) -> tuple[_DvPlan, int | None]:
    """Remove the dummy stations (VTF / HTF stations without data) in place.

    MT / PT / APP stations that used a removed station get their own ID as H-field ID
    again.  Returns the plan and, with ``owner_column="drop"``, the one owner type of
    all remaining stations (the value for OWNER_ELEMENT in control.dat).
    """
    plan = _DvPlan()
    removed_ids: set[int] = set()
    for name, sts in blocks:
        if name in _DV_HBLOCKS:
            keep = []
            for st in sts:
                if st.freqs:
                    keep.append(st)
                else:
                    plan.removed.append((name, st.sid))
                    removed_ids.add(st.sid)
            sts[:] = keep
    for name, sts in blocks:
        for st in sts:
            if st.hid in removed_ids and st.hid != st.sid:
                st.hid = st.sid
                plan.repointed += 1
    blocks[:] = [(n, s) for n, s in blocks if s]
    owner_value = None
    if owner_column == "drop":
        owners = {st.owner for _, sts in blocks for st in sts}
        if len(owners) > 1:
            raise ValueError("the remaining stations have different owner types (%s); the "
                             "owner column cannot be dropped (owner_column='keep')."
                             % ", ".join(str(o) for o in sorted(owners)))
        owner_value = owners.pop() if owners else 0
    return plan, owner_value


def _dv_verify_add(in_text, out_text, site_type, offset, plan, *, has_owner, has_elec,
                   default_owner, improve_all, tol) -> None:
    """Re-parse the output and compare it with the input (add)."""
    mt_owner, dummy_owner = DUMMY_OWNER_TYPES[site_type]
    orig = dict(_dv_parse(in_text, has_owner, has_elec, default_owner)[1])
    new = dict(_dv_parse(out_text, True, has_elec, default_owner)[1])
    reused_now = {(b, plan.renamed.get((b, oid), oid)) for b, oid in plan.reused.values()}

    def fail(msg):
        raise RuntimeError("verification failed: " + msg)

    for name, osts in orig.items():
        if name not in new:
            fail("block %s missing in output" % name)
        nsts = new[name]
        if len(nsts) < len(osts):
            fail("block %s lost stations" % name)
        for o, n in zip(osts, nsts):
            exp_sid = o.sid
            if name in _DV_HBLOCKS:
                exp_sid = plan.renamed.get((name, o.sid), o.sid)
            if (exp_sid, o.x, o.y, o.freqs) != (n.sid, n.x, n.y, n.freqs):
                fail("%s station %d changed" % (name, o.sid))
            if name in _DV_SOURCE:
                if n.owner != mt_owner or n.hid != plan.final_hid[o.sid]:
                    fail("%s station %d has wrong owner/H-ID" % (name, o.sid))
            else:
                exp_hid = exp_sid if o.hid == o.sid else plan.ref_remap.get(o.hid, o.hid)
                want_owner = o.owner
                if (name in _DV_HBLOCKS and not has_owner
                        and (improve_all or (name, exp_sid) in reused_now)):
                    want_owner = dummy_owner
                if (exp_hid, want_owner) != (n.hid, n.owner):
                    fail("%s station %d changed" % (name, o.sid))

    mt_orig = {st.sid: st for nm in _DV_SOURCE if nm in orig for st in orig[nm]}
    for sid, (bname, oid) in plan.reused.items():
        cands = [st for st in orig.get(bname, []) if st.sid == oid]
        if not cands or not _dv_same_place(mt_orig[sid], cands[0], tol):
            fail("station %d does not match its reused %s station %d" % (sid, bname, oid))

    h_ids = {st.sid for nm in _DV_HBLOCKS for st in new.get(nm, [])}
    for nm in _DV_SOURCE:
        for o, n in zip(orig.get(nm, []), new.get(nm, [])):
            if o.hid == o.sid and n.hid not in h_ids:
                fail("%s station %d: H-field ID %d is not a VTF/HTF station" % (nm, o.sid, n.hid))

    count: dict[int, int] = {}
    for sts in new.values():
        for st in sts:
            count[st.sid] = count.get(st.sid, 0) + 1
    for i in list(plan.renamed.values()) + [d.sid for d in plan.dummies]:
        if count.get(i, 0) != 1:
            fail("ID %d is not unique in the output" % i)

    extras = new.get("VTF", [])[len(orig.get("VTF", [])):]
    if len(extras) != len(plan.dummies):
        fail("expected %d dummy stations, found %d" % (len(plan.dummies), len(extras)))
    src = {st.sid: st for nm in _DV_SOURCE if nm in orig for st in orig[nm]}
    for e in extras:
        s0 = src.get(e.sid - offset)
        if s0 is None or (s0.x, s0.y) != (e.x, e.y):
            fail("dummy %d does not match its MT station" % e.sid)
        if e.freqs or e.hid != e.sid or e.owner != dummy_owner:
            fail("dummy %d is malformed" % e.sid)


def _dv_verify_remove(in_text, out_text, plan, *, has_owner, has_elec, default_owner,
                      out_has_owner) -> None:
    """Re-parse the output and compare it with the input (remove)."""
    orig = _dv_parse(in_text, has_owner, has_elec, default_owner)[1]
    new = dict(_dv_parse(out_text, out_has_owner, has_elec, default_owner)[1])
    gone = {(b, i) for b, i in plan.removed}
    gone_ids = {i for _, i in plan.removed}

    def fail(msg):
        raise RuntimeError("verification failed: " + msg)

    for name, osts in orig:
        kept = [o for o in osts if (name, o.sid) not in gone]
        if not kept:
            if name in new:
                fail("block %s should be gone" % name)
            continue
        if name not in new or len(new[name]) != len(kept):
            fail("block %s: wrong number of stations" % name)
        for o, n in zip(kept, new[name]):
            if (o.sid, o.x, o.y, o.freqs) != (n.sid, n.x, n.y, n.freqs):
                fail("%s station %d changed" % (name, o.sid))
            exp_hid = o.sid if (o.hid in gone_ids and o.hid != o.sid) else o.hid
            if n.hid != exp_hid:
                fail("%s station %d: wrong H-field ID %d" % (name, o.sid, n.hid))
            if out_has_owner and n.owner != o.owner:
                fail("%s station %d: owner type changed" % (name, o.sid))


def edit_femtic_dummy_vtf(
    path_in: str | Path,
    path_out: str | Path,
    *,
    op: str,
    site_type: str = "land",
    dummy_id_offset: int = 1000,
    dummy_reuse: bool = True,
    dummy_match_tol_km: float = 1.0e-3,
    dummy_renumber: bool = True,
    dummy_improve_all: bool = True,
    default_owner: int = 0,
    has_owner: bool | None = None,
    has_elec: bool | None = None,
    owner_column: str = "keep",
    verify: bool = True,
    allow_noop: bool = False,
    verbose: bool = True,
    _inplace: bool = False,
) -> dict[str, Any]:
    """Add dummy VTF stations to a FEMTIC observe.dat, or remove them.

    ``op="add"`` converts a simple file into the layout for ``OWNER_ELEMENT -1`` with a
    dummy VTF station at every MT station (FEMTIC manual slides 55-58), exactly as
    ``scripts/femtic/femtic_add_dummy_vtf.py`` does.  ``op="remove"`` deletes the dummy
    stations again.  The numbers of the file are copied as text; the input is not changed.

    Parameters
    ----------
    path_in, path_out : str or Path
        Input and output file (they must differ).
    op : {"add", "remove"}
    site_type : {"land", "seafloor"}   (add)
        Owner types: land MT 0 / H 1, seafloor MT 1 / H 0.
    dummy_id_offset : int   (add)
        ID of the dummy = ID of the MT station + offset; must be free (checked).
    dummy_reuse : bool   (add)
        A VTF / HTF station that already sits at the MT station (``dummy_match_tol_km``
        in X and Y) is used instead of adding a dummy there; False: always add.
    dummy_renumber : bool   (add)
        A reused station gets the ID MT ID + offset, and H-field IDs of other stations
        that pointed to its old ID are updated.
    dummy_improve_all : bool   (add)
        Every existing VTF / HTF station gets the H-field owner type (only if the input
        has no owner column), not only the reused ones.
    default_owner : int
        Owner type of PT stations (and of VTF / HTF stations that are not improved) if
        the input has no owner column.
    has_owner, has_elec : bool or None
        Station-line layout of the input (owner column / E-type column,
        ``OWNER_ELEMENT -1`` / ``ELEC_FIELD -1``).  None: detected.
    owner_column : {"keep", "drop"}   (remove)
        "keep": the file stays in the ``OWNER_ELEMENT -1`` layout.  "drop": the owner
        column is removed (needs one owner type for all stations; it is the value for
        ``OWNER_ELEMENT`` in control.dat).
    verify : bool
        Re-read the output and compare it with the input.
    allow_noop : bool
        If nothing changes, return instead of raising ValueError (used when the file
        has been edited before).

    Returns
    -------
    dict
        ``op``, ``file_in``, ``file_out``, ``has_owner``, ``has_elec``, ``changed``
        (False for a no-op), ``control_owner_element`` (value for control.dat),
        for "add": ``site_type``, ``mt_owner``, ``h_owner``, ``n_dummies``, ``ids``
        (first, last), ``reused`` (per block), ``renumbered``, ``refs_updated``,
        ``owner_set``; for "remove": ``removed`` (list of (block, ID)), ``repointed``,
        ``owner_dropped``; ``warnings``; ``verified``.
    """
    p_in, p_out = Path(path_in), Path(path_out)
    if _inplace:
        if not p_in.is_file():
            raise FileNotFoundError(str(p_in))
    else:
        _check_paths(p_in, p_out)
    o = str(op).strip().lower()
    if o not in ("add", "remove"):
        raise ValueError("op must be 'add' or 'remove', got %r" % (op,))
    if site_type not in DUMMY_OWNER_TYPES:
        raise ValueError("site_type must be one of %s, got %r"
                         % (sorted(DUMMY_OWNER_TYPES), site_type))
    if str(owner_column) not in ("keep", "drop"):
        raise ValueError("owner_column must be 'keep' or 'drop', got %r" % (owner_column,))
    dummy_id_offset = int(dummy_id_offset)
    if dummy_id_offset <= 0:
        raise ValueError("dummy_id_offset must be > 0, got %d" % dummy_id_offset)

    with open(p_in, encoding="utf-8", errors="surrogateescape", newline="") as fh:
        text = fh.read()
    _, body, _ = _dv_split(text)
    det_owner, det_elec = _dv_detect_columns(body)
    ho = det_owner if has_owner is None else bool(has_owner)
    he = det_elec if has_elec is None else bool(has_elec)
    pre, blocks, tail = _dv_parse(text, ho, he, int(default_owner))
    counts = {name: len(sts) for name, sts in blocks}

    rep: dict[str, Any] = {
        "format": "femtic", "op": o, "file_in": str(p_in), "file_out": str(p_out), "has_owner": ho,
        "has_elec": he, "counts_in": counts, "warnings": [], "verified": False,
        "changed": True,
    }
    out_has_owner = True
    if o == "add":
        plan = _dv_add(
            blocks, site_type, dummy_id_offset,
            reuse_blocks=("VTF", "HTF") if dummy_reuse else (),
            tol=float(dummy_match_tol_km), input_has_owner=ho,
            improve_all=bool(dummy_improve_all), renumber=bool(dummy_renumber))
        mt_o, h_o = DUMMY_OWNER_TYPES[site_type]
        by_block: dict[str, int] = {}
        for bname, _ in plan.reused.values():
            by_block[bname] = by_block.get(bname, 0) + 1
        rep.update({
            "site_type": site_type, "mt_owner": mt_o, "h_owner": h_o,
            "n_dummies": len(plan.dummies),
            "ids": (min(d.sid for d in plan.dummies), max(d.sid for d in plan.dummies))
            if plan.dummies else None,
            "reused": by_block, "renumbered": len(plan.renamed),
            "refs_updated": plan.refs_updated, "owner_set": len(plan.owner_set),
            "control_owner_element": -1,
        })
        rep["changed"] = bool(plan.dummies or plan.reused)
    else:
        plan, owner_value = _dv_remove(blocks, str(owner_column))
        out_has_owner = ho and str(owner_column) == "keep"
        dropped = ho and str(owner_column) == "drop"
        rep.update({
            "removed": list(plan.removed), "repointed": plan.repointed,
            "owner_dropped": owner_value if dropped else None,
            "control_owner_element": -1 if out_has_owner else (owner_value if dropped else None),
        })
        rep["changed"] = bool(plan.removed) or dropped
    rep["warnings"] = list(plan.warnings)

    if not rep["changed"]:
        msg = ("every MT / APP_RES_AND_PHS station already has its own H-field station or "
               "its own H-field ID; nothing to add" if o == "add"
               else "no dummy VTF station (VTF / HTF station without data) in the file; "
                    "nothing to remove")
        if allow_noop:
            rep["warnings"].append(msg + ".")
            if p_out.resolve() != p_in.resolve():
                p_out.write_text(text, encoding="utf-8", errors="surrogateescape")
            if verbose:
                print(format_report(rep))
            return rep
        raise ValueError(msg)

    with_owner = out_has_owner
    out_text = _dv_render(pre, blocks, he, tail, with_owner=with_owner)
    if verify:
        if o == "add":
            _dv_verify_add(text, out_text, site_type, dummy_id_offset, plan, has_owner=ho,
                           has_elec=he, default_owner=int(default_owner),
                           improve_all=bool(dummy_improve_all), tol=float(dummy_match_tol_km))
        else:
            _dv_verify_remove(text, out_text, plan, has_owner=ho, has_elec=he,
                              default_owner=int(default_owner), out_has_owner=with_owner)
        rep["verified"] = True
    with open(p_out, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        fh.write(out_text)
    rep["counts_out"] = {name: len(sts) for name, sts in blocks}
    if verbose:
        print(format_report(rep))
    return rep



# ---------------------------------------------------------------------------
# one call for both formats; report
# ---------------------------------------------------------------------------
#: keywords of the dummy VTF operations (femtic_add_dummy_vtf.py settings)
_DUMMY_KEYS = ("site_type", "dummy_id_offset", "dummy_reuse", "dummy_match_tol_km",
               "dummy_renumber", "dummy_improve_all", "default_owner", "has_owner",
               "has_elec", "owner_column", "verify")
_FILTER_LISTS = ("drop_sites", "drop_freq", "drop_freq_bands", "drop_types")


def filter_data_file(
    path_in: str | Path,
    path_out: str | Path | None = None,
    *,
    fmt: str = "auto",
    dummy_vtf: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Delete sites / frequencies / data types, add or remove dummy VTF stations.

    Parameters
    ----------
    path_in : str or Path
        Existing observe.dat or ModEM data file.
    path_out : str or Path, optional
        Output file; default ``<stem>_reduced<ext>`` next to the input (``_dummyVTF`` /
        ``_nodummy`` if only ``dummy_vtf`` is given).  The input file is never overwritten.
    fmt : {"auto", "femtic", "modem"}
        File format; "auto" is decided from the content (:func:`detect_format`).
    dummy_vtf : {None, "add", "remove"}
        FEMTIC only: add dummy VTF stations (one at every MT station, manual slides
        55-58) or remove them (:func:`edit_femtic_dummy_vtf`).  Done after the deletions.
    **kwargs
        The keywords of :func:`filter_femtic_observe` / :func:`filter_modem_data`
        (``drop_sites``, ``drop_freq``, ``drop_freq_bands``, ``drop_types``,
        ``freq_unit``, ``freq_rtol``, ``verbose``; FEMTIC only: ``id_map``,
        ``drop_dummy_partners``, ``drop_empty_sites``, ``invalid_se``,
        ``read_kwargs``), and, with ``dummy_vtf``, those of
        :func:`edit_femtic_dummy_vtf` (``site_type``, ``dummy_id_offset``,
        ``dummy_reuse``, ``dummy_match_tol_km``, ``dummy_renumber``,
        ``dummy_improve_all``, ``default_owner``, ``has_owner``, ``has_elec``,
        ``owner_column``, ``verify``).

    Returns
    -------
    dict
        The report of the function that did the work; with ``dummy_vtf`` it has the
        report of that step under the key ``"dummy"`` (and nothing else if no list was
        given).
    """
    f = str(fmt).strip().lower()
    if f not in ("auto", "femtic", "modem"):
        raise ValueError("fmt must be 'auto', 'femtic' or 'modem', got %r" % (fmt,))
    dv = None if dummy_vtf is None else str(dummy_vtf).strip().lower()
    if dv is not None and dv not in ("add", "remove"):
        raise ValueError("dummy_vtf must be None, 'add' or 'remove', got %r" % (dummy_vtf,))
    found = detect_format(path_in)
    if f == "auto":
        f = found
    elif f != found:
        raise ValueError("%s looks like a %s file, not a %s file (fmt=%r)."
                         % (path_in, found.upper(), f.upper(), fmt))
    lists_given = any(len(_as_list(kwargs.get(k))) > 0 for k in _FILTER_LISTS)
    if dv is None and not lists_given:
        raise ValueError("nothing to do: give drop_sites, drop_freq, drop_freq_bands or "
                         "drop_types%s." % (" (or dummy_vtf='add' / 'remove')" if f == "femtic"
                                            else ""))

    if path_out is None:
        suffix = "_reduced" if (lists_given or dv is None) else (
            "_dummyVTF" if dv == "add" else "_nodummy")
        out = default_output_path(path_in, suffix)
    else:
        out = Path(path_out)

    dkw = {k: kwargs.pop(k) for k in _DUMMY_KEYS if k in kwargs}
    if dkw and dv is None:
        raise TypeError("%s only apply with dummy_vtf='add' or 'remove'." % ", ".join(dkw))

    if f == "femtic":
        if dv is None:
            return filter_femtic_observe(path_in, out, **kwargs)
        verbose = bool(kwargs.pop("verbose", True))
        if lists_given:
            rep = filter_femtic_observe(path_in, out, verbose=False, **kwargs)
            src, inplace = out, True
        else:
            stray = [k for k in kwargs if k not in _FILTER_LISTS]
            if stray:
                raise TypeError("%s only apply to deletions; none is given." % ", ".join(stray))
            rep = {"format": "femtic", "file_in": str(path_in), "file_out": str(out),
                   "warnings": []}
            src, inplace = Path(path_in), False
        rep["dummy"] = edit_femtic_dummy_vtf(src, out, op=dv, allow_noop=lists_given,
                                             verbose=False, _inplace=inplace, **dkw)
        if verbose:
            print(format_report(rep))
        return rep

    if dv is not None:
        raise ValueError("dummy VTF stations exist only in FEMTIC files; %s is a ModEM file."
                         % path_in)
    bad = [k for k in ("id_map", "drop_dummy_partners", "drop_empty_sites", "invalid_se",
                       "read_kwargs") if k in kwargs]
    if bad:
        raise TypeError("%s only apply to FEMTIC files." % ", ".join(bad))
    return filter_modem_data(path_in, out, **kwargs)


def _format_dummy(d: dict[str, Any]) -> list[str]:
    """Report lines of a dummy VTF step."""
    L: list[str] = []
    L.append(" Dummy VTF stations: %s" % d["op"].upper())
    L.append("   layout of the input: owner column %s, E-type column %s"
             % ("yes" if d["has_owner"] else "no", "yes" if d["has_elec"] else "no"))
    if d["op"] == "add":
        L.append("   site type %s: MT owner type %d (%s), H-field owner type %d (%s)"
                 % (d["site_type"], d["mt_owner"], _OWNER_NAMES[d["mt_owner"]],
                    d["h_owner"], _OWNER_NAMES[d["h_owner"]]))
        if d["n_dummies"]:
            L.append("   new dummy VTF stations: %d (IDs %d ... %d)"
                     % (d["n_dummies"], d["ids"][0], d["ids"][1]))
        else:
            L.append("   new dummy VTF stations: none")
        nre = sum(d["reused"].values())
        L.append("   existing stations used as H-field station: %d%s"
                 % (nre, " (" + ", ".join("%s %d" % kv for kv in d["reused"].items()) + ")"
                    if nre else ""))
        if d["renumbered"]:
            L.append("   renumbered: %d, H-ID references of other stations updated: %d"
                     % (d["renumbered"], d["refs_updated"]))
        L.append("   existing VTF/HTF stations given the H-field owner type: %d" % d["owner_set"])
    elif d.get("changed", True) or d.get("removed"):
        rm = d.get("removed", [])
        L.append("   dummy stations removed: %d%s" % (len(rm), (
            " (" + ", ".join("%s %d" % r for r in rm[:6]) + (", ..." if len(rm) > 6 else "") + ")")
            if rm else ""))
        L.append("   H-field IDs set back to the station's own ID: %d" % d.get("repointed", 0))
        if d.get("owner_dropped") is not None:
            L.append("   owner column dropped (all stations had owner type %d)" % d["owner_dropped"])
    if "counts_in" in d and "counts_out" in d:
        names = list(d["counts_in"]) + [k for k in d["counts_out"] if k not in d["counts_in"]]
        L.append("   stations per block: " + ", ".join(
            "%s %d>%d" % (k, d["counts_in"].get(k, 0), d["counts_out"].get(k, 0)) for k in names))
    if d.get("verified"):
        L.append("   verification of the output: passed")
    for w in d["warnings"][:8]:
        L.append(" WARNING: %s" % w)
    if len(d["warnings"]) > 8:
        L.append(" WARNING: ... %d more" % (len(d["warnings"]) - 8))
    ce = d.get("control_owner_element")
    if ce is not None and d.get("changed", True):
        L.append(" control.dat: OWNER_ELEMENT  %d" % ce)
    return L


def format_report(rep: dict[str, Any]) -> str:
    """Plain-ASCII summary of a report returned by the filter functions."""
    L: list[str] = []
    L.append("=" * 78)
    L.append(" Data file edited (%s)" % rep["format"])
    L.append("-" * 78)
    L.append(" in : %s" % rep["file_in"])
    L.append(" out: %s" % rep["file_out"])
    L.append("-" * 78)

    if rep["format"] == "femtic" and "before" not in rep:
        pass                                     # dummy VTF step only
    elif rep["format"] == "modem":
        L.append(" %-28s %9s %9s %9s %9s" % ("block (DataType)", "lines in", "lines out",
                                             "sites", "periods"))
        for b in rep["blocks"]:
            L.append(" %-28s %9d %9d %4d>%-4d %4d>%-4d" % (
                b["dtype"][:28], b["rows_in"], b["rows_out"], b["sites_in"], b["sites_out"],
                b["periods_in"], b["periods_out"]))
        r = rep["removed"]
        L.append("-" * 78)
        L.append(" lines removed: %d (block type %d, site %d, frequency %d, component %d)"
                 % (_count_total(r), r["type"], r["site"], r["freq"], r["component"]))
        L.append(" lines: %d -> %d, sites: %d -> %d"
                 % (rep["rows_in"], rep["rows_out"], rep["sites_in"], rep["sites_out"]))
    else:
        L.append(" %-6s %16s %18s %20s" % ("block", "stations", "of them dummy", "data rows"))
        after = {b["obs_type"]: b for b in rep["after"]}
        for b in rep["before"]:
            a = after.get(b["obs_type"])
            L.append(" %-6s %6d -> %-6s %7d -> %-7s %9d -> %-8s" % (
                b["obs_type"], b["stations"], str(a["stations"]) if a else "gone",
                b["dummy"], str(a["dummy"]) if a else "gone",
                b["rows"], str(a["rows"]) if a else "gone"))
        L.append("-" * 78)
        rs = rep["removed_stations"]
        L.append(" stations removed: %d, frequencies removed: %d data rows"
                 % (len(rs), rep["freq_rows_removed"]))
        if rep["removed_blocks"]:
            L.append(" blocks removed: %s" % ", ".join(rep["removed_blocks"]))
        if rep["components_flagged"]:
            L.append(" components not used (error %g): %s, in %d rows"
                     % (rep["invalid_se"], ", ".join(rep["component_names"]),
                        rep["components_flagged"]))
        shown = [r for r in rs if r["reason"] != "block removed"]
        for r in shown[:40]:
            L.append("   %-4s %-8s %-20s %s" % (r["obs_type"], r["id"], r["name"][:20], r["reason"]))
        if len(shown) > 40:
            L.append("   ... %d more" % (len(shown) - 40))

    um = rep.get("unmatched", {})
    for key, label in (("sites", "sites"), ("freq", "frequencies"), ("types", "data types")):
        if um.get(key):
            L.append(" NOT FOUND (%s): %s" % (label, ", ".join(um[key])))
    for w in rep["warnings"]:
        L.append(" WARNING: %s" % w)
    if "dummy" in rep or "op" in rep:
        if "before" in rep:
            L.append("-" * 78)
        L.extend(_format_dummy(rep["dummy"] if "dummy" in rep else rep))
    L.append("=" * 78)
    return "\n".join(L)
