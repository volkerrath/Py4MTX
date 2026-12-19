#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot the sites of all EDI files in a directory as a KMZ file (Google Earth).

Only the file headers are read (no impedances, no dimensionality analysis).
Coordinates are taken from LAT/LONG/ELEV in >HEAD, with REFLAT/REFLONG/REFELEV
of >=DEFINEMEAS as fallback.  Angles may be decimal degrees, deg:min:sec or
deg:min, with a sign or a hemisphere letter (N, S, E, W).

@author: Claude (Claude Sonnet 5.5, Anthropic), 2026-12-17, based on
         mt_kmz_waldim.py and mt_make_sitelist.py (sb & vr)
Notice : AI-generated code; review and test it before production use.
"""

import os
import re
import sys
import inspect
from pathlib import Path

import simplekml

# =============================================================================
#  User parameters
# =============================================================================

PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import util as utl
from version import versionstrg

version, _ = versionstrg()
titstrng = utl.print_title(
    version=version, fname=inspect.getfile(inspect.currentframe()), out=False
)
print(titstrng + "\n\n")


# WORK_DIR = "/home/sbyrd/python_scripts/femticPy/projects/krafla2027/input_data/"
# EDI_DIR = WORK_DIR + "/edi_files/"
WORK_DIR = "/media/vrath/LargeBack/Ensembles/krafla2027/" 
EDI_DIR = WORK_DIR + "edi_files_orig_interp/"

SEARCH_SUBDIRS = False

KML_DIR = EDI_DIR
KML_FILE = "Sites"
SAVE_KML = True
SAVE_KMZ = True

NAME_FROM = "file"          # "file" (file name) or "dataid" (DATAID in >HEAD)
SKIP_ZERO_COORDS = True     # skip sites located at exactly lat = lon = 0

ICON_FILE = (os.environ.get("PY4MTX_ROOT", "")
             + "/py4mt/share/icons/placemark_circle.png")
SITE_ICOLOR = simplekml.Color.red
SITE_ISCALE = 1.5
SITE_TCOLOR = simplekml.Color.white
SITE_TSCALE = 1.0           # 0.0 hides the site names


# =============================================================================
#  Helpers
# =============================================================================
def dms_to_deg(text):
    """
    Convert an angle string to decimal degrees.

    Accepts e.g. "-16.3418", "-16:20:30.5", "-16:20.508", "16 20 30.5 S",
    "071d30'00\"W".  A minus sign also counts for zero degrees ("-00:30:00").
    Raises ValueError for anything else.
    """
    s = text.strip().upper()

    hemi = ""
    match = re.match(r"^([NSEW])\s*(.*)$", s) or re.match(r"^(.*?)\s*([NSEW])$", s)
    if match:
        a, b = match.groups()
        hemi, s = (a, b) if a in ("N", "S", "E", "W") else (b, a)

    s = s.strip()
    negative = s.startswith("-")
    s = s.lstrip("+-").strip()

    parts = [p for p in re.split(r"[:\s°º'\"′″D]+", s) if p]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"cannot read angle {text!r}")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"cannot read angle {text!r}") from None

    # minutes and seconds must be unsigned and <= 60 (60.00 occurs by rounding)
    if any(not 0.0 <= v <= 60.0 for v in values[1:]):
        raise ValueError(f"minutes/seconds out of range in {text!r}")

    deg = sum(abs(v) / 60.0**i for i, v in enumerate(values))
    if negative or hemi in ("S", "W"):
        deg = -deg
    return deg


def read_header(path):
    """Return the KEY=VALUE pairs of >HEAD and >=DEFINEMEAS as two dicts."""
    head, meas = {}, {}
    current = None

    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                tag = line[1:].upper()
                if tag.startswith("HEAD"):
                    current = head
                elif tag.startswith("=DEFINEMEAS"):
                    current = meas
                elif tag.startswith(("=MTSECT", "=SPECTRASECT", "FREQ")):
                    break       # data sections: nothing more to find
                else:
                    current = None
                continue
            if current is None or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip("\"'").strip()
            if value:
                current[key.strip().upper()] = value

    return head, meas


def get_site(path):
    """Read name, lat, lon [deg] and elevation [m] of one EDI file."""
    head, meas = read_header(path)

    lat = head.get("LAT") or meas.get("REFLAT")
    lon = (head.get("LONG") or head.get("LON")
           or meas.get("REFLONG") or meas.get("REFLON"))
    if lat is None or lon is None:
        raise ValueError("no LAT/LONG or REFLAT/REFLONG found")

    lat = dms_to_deg(lat)
    lon = dms_to_deg(lon)
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 360.0:
        raise ValueError(f"coordinates out of range: lat={lat}, lon={lon}")
    if lon > 180.0:
        lon -= 360.0

    # elevation is optional
    elev = head.get("ELEV") or meas.get("REFELEV")
    try:
        elev = float(elev)
    except (TypeError, ValueError):
        elev = None
    units = (head.get("UNITS") or meas.get("UNITS") or "M").upper()
    if elev is not None and units.startswith("F"):
        elev *= 0.3048

    name = os.path.splitext(os.path.basename(path))[0]
    if NAME_FROM.lower() == "dataid":
        name = head.get("DATAID", name)

    return dict(name=name, file=os.path.basename(path),
                lat=lat, lon=lon, elev=elev)


def list_edi_files(directory):
    """Sorted list of all EDI files (extension in any case), no hidden files."""
    found = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        found += [os.path.join(root, f) for f in files
                  if f.lower().endswith(".edi") and not f.startswith(".")]
        if not SEARCH_SUBDIRS:
            break
    return sorted(found)


# =============================================================================
#  Read the sites
# =============================================================================
if not os.path.isdir(EDI_DIR):
    sys.exit(f"EDI_DIR does not exist: {EDI_DIR}")

edi_files = list_edi_files(EDI_DIR)
if not edi_files:
    sys.exit(f"No EDI files found in {EDI_DIR}")

sites, skipped = [], []
for path in edi_files:
    try:
        site = get_site(path)
    except (OSError, ValueError) as err:
        skipped.append((os.path.basename(path), str(err)))
        continue
    if SKIP_ZERO_COORDS and site["lat"] == 0.0 and site["lon"] == 0.0:
        skipped.append((site["file"], "lat = lon = 0"))
        continue
    sites.append(site)
    elev = "n/a" if site["elev"] is None else f"{site['elev']:.1f}"
    print(f" {site['name']:<20s} lat {site['lat']:11.6f}  "
          f"lon {site['lon']:11.6f}  elev {elev}")

if not sites:
    for filename, reason in skipped:
        print(f" skipped {filename}: {reason}")
    sys.exit("No site with valid coordinates, nothing written.")

# =============================================================================
#  Build and save KML / KMZ
# =============================================================================
kml = simplekml.Kml(open=1)

style = simplekml.Style()
style.iconstyle.color = SITE_ICOLOR
style.iconstyle.scale = SITE_ISCALE
style.labelstyle.color = SITE_TCOLOR
style.labelstyle.scale = SITE_TSCALE
if os.path.isfile(ICON_FILE):
    style.iconstyle.icon.href = ICON_FILE
else:
    print(f" icon not found ({ICON_FILE}): using the Google Earth default")

for site in sites:
    point = kml.newpoint(name=site["name"])
    point.coords = [(site["lon"], site["lat"])]     # KML order: lon, lat
    elev = "n/a" if site["elev"] is None else f"{site['elev']:.1f} m"
    point.description = (f"File: {site['file']}<br>"
                         f"Lat: {site['lat']:.6f}<br>"
                         f"Lon: {site['lon']:.6f}<br>"
                         f"Elev: {elev}")
    point.style = style

os.makedirs(KML_DIR, exist_ok=True)
outfile = os.path.join(KML_DIR, KML_FILE)

# KML first: savekmz() rewrites the local icon path to the path inside the KMZ
if SAVE_KML:
    kml.save(outfile + ".kml")
    print(" written: " + outfile + ".kml")
if SAVE_KMZ:
    kml.savekmz(outfile + ".kmz")
    print(" written: " + outfile + ".kmz")

print(f"\n {len(sites)} of {len(edi_files)} sites plotted.")
for filename, reason in skipped:
    print(f" skipped {filename}: {reason}")
