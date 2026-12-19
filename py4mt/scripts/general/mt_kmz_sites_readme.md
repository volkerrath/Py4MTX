# mt_kmz_sites.py

Export the site positions of all EDI files in a directory as a KMZ file for
Google Earth.

## Provenance

| Field | Value |
|-------|-------|
| Script | `mt_kmz_sites.py` |
| Based on | `mt_kmz_waldim.py`, `mt_make_sitelist.py` (sb & vr) |
| Part of | **py4mt** (Python for Magnetotellurics) |
| Generated | 17 December 2026 by Claude (Claude Sonnet 5.5, Anthropic); AI-generated, review before production use |

Change history: [mt_kmz_sites_changelog.md](mt_kmz_sites_changelog.md)

## Usage

Edit the user parameters at the top of the script, then run

```
python mt_kmz_sites.py
```

## User parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `WORK_DIR` | `"/home/vrath/MT_Data/waldim/"` | Base directory |
| `EDI_DIR` | `WORK_DIR + "/edi_files/"` | Directory with the EDI files |
| `SEARCH_SUBDIRS` | `False` | Also read EDI files in subdirectories |
| `KML_DIR` | `EDI_DIR` | Output directory (created if missing) |
| `KML_FILE` | `"Sites"` | Output file name without extension |
| `SAVE_KML` | `False` | Write a `.kml` file (refers to the icon by its local path) |
| `SAVE_KMZ` | `True` | Write a `.kmz` file (icon included) |
| `NAME_FROM` | `"file"` | Site label: `"file"` (file name) or `"dataid"` (`DATAID` in `>HEAD`, file name if missing) |
| `SKIP_ZERO_COORDS` | `True` | Skip sites at exactly lat = lon = 0 |
| `ICON_FILE` | `$PY4MTX_ROOT/py4mt/share/icons/placemark_circle.png` | Marker icon; Google Earth default if the file is missing |
| `SITE_ICOLOR` | red | Marker colour |
| `SITE_ISCALE` | `1.5` | Marker size |
| `SITE_TCOLOR` | white | Label colour |
| `SITE_TSCALE` | `1.0` | Label size; `0.0` hides the names |

## Coordinates

Latitude and longitude come from `LAT` / `LONG` in `>HEAD`; if missing, from
`REFLAT` / `REFLONG` in `>=DEFINEMEAS`.  If both exist, `>HEAD` is used.

| Input | Decimal degrees |
|-------|-----------------|
| `-16.341806` | -16.341806 |
| `-16:20:30.5` | -16.341806 |
| `-16:20.508` | -16.341800 |
| `16 20 30.5 S` | -16.341806 |
| `-00:30:00` | -0.500000 |

Longitudes between 180 and 360 are converted to the range -180 to 180.
Coordinates are taken to be WGS84, as Google Earth expects; no datum
transformation is made.

Elevation (`ELEV` or `REFELEV`, converted from feet if `UNITS` starts with
`F`) is shown in the site description only.  Markers are placed on the ground.

Files without readable coordinates are skipped and listed, with the reason, at
the end of the run.

## Dependencies

`simplekml` and the Python standard library.  No py4mt modules are needed.
