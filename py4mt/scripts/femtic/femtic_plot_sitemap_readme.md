# femtic_plot_sitemap.py

Site map of a FEMTIC run, or of a whole ensemble, on a DEM background. Every
site is an icon coloured by its normalized RMS misfit (nRMS), for frequency bands
and data components, or by other measures of data fit or the strength of its
galvanic distortion (see "Measures and distortion strength"), or by the
dimensionality of the observed impedances (see "Dimensionality"), or the icons are
replaced by the phase tensors of the sites, drawn as filled ellipses for frequency
bands (see "Phase tensor ellipses"). For an ensemble (`WORK_DIR` = the ensemble root with the
member directories and `templates/`) the colour is a statistic of the member
nRMS at the site (median by default; mean, min, max, a percentile or the std).
The DEM is the Copernicus DEM GLO-30 by default (GeoTIFF tiles that are
downloaded once and cached, read with `rasterio`); GLO-90, the AWS Terrain Tiles,
tiles of your own, a DEM file or no DEM are the alternatives; a georeferenced GeoTIFF (a geological
map, an air photo) can be the basemap instead of the relief (see "Image as basemap"). Profile lines (cross-section
lines, with swath, distance ticks and the sites in the swath) and other polylines
or polygons (faults, coast lines, caldera rims, ...) can be drawn on the maps.
The list `WORKFLOW` at the start of the CONFIG says which of these blocks are made, and only
those are made (see "What is made"). One of them is a map of just the positions
of the sites, taken from the FEMTIC runs (any member, e.g. the best one) or, without FEMTIC
results, from an EDI directory or a collection of `mt_data_processor.py` (see "Sites").

Same layout as the other FEMTIC scripts: a CONFIG block of UPPERCASE settings
at the top of the script, `WORK_DIR` as the base of all relative paths,
`-w` / `-i` / `--dem` / `--basemap-image` / `--runs` / `--stat` / `--measures` / `--dim-source` /
`--sites-from` / `--activate` (`--workflow`) / `--label-slice` / `--label-sub` / `--label-case` / `--label-fontsize` / `--label-color` / `--panel-title` / `--profile` / `--line` / `--no-overlays` on the command line, `settings()` /
`run()` for use from other code. For a plot of the one nRMS per site (all bands, all components) see
also `femtic_plot_nrms.py`; this script adds the bands x components selections,
the tables and the DEM sources.

An image basemap needs `tifffile` or `Pillow` (always there with matplotlib), and `pyproj` for an image in a
projected coordinate system.

Needs in `modules/`: `femtic_misfit.py` (with the modules it imports),
`misfit_measures.py`, `util.py` (which also holds the DEM routines, see
`util_readme.md`) and `version.py`. For the dimensionality measures also `dimens.py`
(and, for EDI input, `data_proc.py`); the phase tensor ellipses do not need it.

---

## Data flow

1. **Results.** `results_iter<N>.h5` from `WORK_DIR` (`RESULTS_PATH`,
   `ITERATION` = `"best"`, `"last"` or a number), found and read with
   `femtic_misfit.resolve_run` / `femtic_misfit.build_dataset`. If `RESULTS_PATH`
   holds no results file, but sub-directories do, these are the members of an
   ensemble (or name them with `RUN_PATHS`, see "Ensemble"); every member is read
   on its own, with its own observed data.
2. **Sites.** `site.dat` (name, lat, lon, elev, sitenum, easting, northing; comma
   or blank separated, `#` comments) from `WORK_DIR/templates` (`TEMPLATES_DIR`);
   if it is not there from `WORK_DIR` itself, then from a `templates` directory
   next to `WORK_DIR` (the layout of an ensemble: `<ens>/templates` and
   `<ens>/<member>`), or the path in `SITE_DAT`.
3. **Assignment of the site ids to the sites of `site.dat`.**
   - `SITE_MATCH = "coords"`: by position, with `femtic_misfit.match_sites_by_coords`.
     The results file holds x (north), y (east) in metres relative to the model
     origin, `site.dat` the UTM easting / northing; the shift between the two is
     found from the data (`SITE_MATCH_TOL` = largest distance of a match, in km).
   - `SITE_MATCH = "id"`: `site_id = sitenum + SITE_ID_OFFSET`.
   - `"auto"` (default): by position if the results file has positions, else by id.
   - All data types of one site (MT, VTF, ...) count for the site. HTF and NMT
     rows have no station position; they only count in the global values.
   - Several ids at one position and several `site.dat` entries there (two
     stations at one place) get one entry each, in the order of the numbers.
     Several ids and one entry (MT and VTF of one station) share the entry.
4. **nRMS** for every combination of a frequency band and a component selection:

   ```
   nRMS = sqrt( mean( ((obs - cal) / err)**2 ) )
   ```

   Real and imaginary parts count separately (the imaginary part is left out
   for real-valued data types: `APP_RES_AND_PHS`, `NMT2_APP_RES_AND_PHS`, `PT`);
   non-finite values and `err <= 0` are skipped. This is the nRMS of
   `femtic_misfit.site_nrms`; the global value for all bands and all components
   is `femtic_misfit.data_rms`, i.e. the RMS of the `.cnv` file of FEMTIC.
   "Global" in the tables is the value of all rows of the selection, also of rows
   that belong to no site; "n" is the number of values (real and imaginary parts).
5. **Ensemble** (more than one member): steps 3 and 4 are done for every member
   (the sites are matched member by member, by position or number, so the site ids
   may differ between members); the nRMS of a site is the statistic `ENS_STAT`
   over the members that have a value there, and the global nRMS of a selection
   is the same statistic over the global nRMS of the members.
6. **Profiles, lines, markers and texts** (if `PROFILES` / `LINES` / `MARKERS` / `TEXTS` are set,
   see "Profiles and lines", "Markers" and "Texts"): converted to lon / lat, the sites
   projected on every profile.
7. **Basemap** (see "DEM source" below) and **figures**: one figure per page
   (`PAGE_BY`), one panel per selection, one colour scale for all pages; the
   lines, profiles, markers and texts are drawn on every panel, or only on some
   (see "Panels").
8. **Tables**: nRMS and number of values per site and selection, a summary and,
   for an ensemble, one table of the members and one of the statistics; for the
   profiles one table of the profiles and one of the sites in their swath.

---

## What is made

The first setting of the CONFIG is `WORKFLOW`, the list of the blocks that are made. **Only the blocks
in the list are made** (since 2026-12-21, as in `mt_data_processor.py`; the switches `ACTIVATE_SITES`,
`ACTIVATE_NRMS`, ... are gone, and `settings()` refuses them as unknown names). On the command line
`--workflow NAME [NAME ...]`, or `--activate`, which is the same option, replaces it: the blocks named are made, no
other.

| Block (`WORKFLOW`, `--workflow`) | What it makes | Entries of `SITE_MEASURES` |
|---|---|---|
| `"sites"` | map of the positions of the sites (see "Sites") | none needed |
| `"nrms"` | the fit measures per site (nRMS, rMAE, ..., see "Fit measures") | `nrms`, `r_mae`, ... |
| `"distortion"` | the strength of the galvanic distortion | `distortion` |
| `"waldim"` | the dimensionality of the impedances (see "Dimensionality") | `dim`, `ptdim`, `ptskew`, `ellipt`, `swift`, `bahr` |
| `"pt"` | the phase tensor ellipses | `pt` |

The list in the script as delivered is `["sites", "nrms", "distortion", "waldim"]`, which is what the
switches of that file made (all but `ACTIVATE_PT`).

- **The order of the list is not used.** The blocks are made in the order of the table, whatever the order of the
  list is: the blocks do not depend on each other. A name that is no block, a block listed twice, and a value that
  is neither `None` nor a list stop the script with a message (return code 2).
- **`WORKFLOW = None`** (or `[]`, or `--workflow none`) makes nothing. The script reads the run (the first
  member at `ITERATION`, `site.dat`, the assignment of the sites; the usual messages say what was found) and stops
  with return code 0: no figure, no table, no DEM. It is a check of the input. A `RESULTS_PATH` without results still
  gives return code 1, as for the maps. Before 2026-12-21 a run with no block switched on stopped with return code 2.
- `SITE_MEASURES` lists the detailed measures of the blocks other than `"sites"`. A block in `WORKFLOW` without an
  entry in `SITE_MEASURES` gets its default measure (`nrms`, `distortion`, `dim`, `pt`).
- An entry of a block that is not in `WORKFLOW` is not made; a note names it
  (`NOTE: dim of SITE_MEASURES is not made: 'waldim' is not in WORKFLOW.`). So
  `SITE_MEASURES = ["nrms", "dim"]` needs `"waldim"` in `WORKFLOW`.
- With only `"sites"` in `WORKFLOW`, `SITE_MEASURES` is not used.

On the command line, `--measures NAME ...` without `--workflow` / `--activate` (and without
`--sites-from`) makes exactly the blocks of the measures named (it sets `WORKFLOW`), so
`--measures pt` makes the phase tensors only. With `--workflow`, the `--measures` that
are given are the entries of `SITE_MEASURES`, and an entry of a block that is not
named in `--workflow` is dropped as above. `--sites-from`: see "Sites".

```
python femtic_plot_sitemap.py --workflow sites                # the sites map only (same: --activate sites)
python femtic_plot_sitemap.py --workflow sites nrms           # sites map and nRMS maps
python femtic_plot_sitemap.py --workflow nrms waldim --measures nrms dim ptskew
python femtic_plot_sitemap.py --workflow none                 # nothing is made; the run and site.dat are read
```

```python
import femtic_plot_sitemap as sm
cfg = sm.settings("/data/krafla", WORKFLOW=["sites"], SITES_RUN="best")
sm.run(cfg)
```

---

## Quick start

```
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26          # settings in the script
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --dem none   # without DEM, no download
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --dem copernicus30   # Copernicus GLO-30 (the default)
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --dem copernicus90   # GLO-90, for large maps
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --dem skadi  # AWS Terrain Tiles, no rasterio needed
python femtic_plot_sitemap.py -w /data/annecy --basemap-image annecy_geol50.tif   # a geological map as basemap (see "Image as basemap")
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 -i last

# other measures of fit, and the distortion strength
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --measures nrms r_mae mean
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --measures distortion

# dimensionality of the observed impedances (see "Dimensionality")
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --measures dim ptdim ptskew
python femtic_plot_sitemap.py -w /data/krafla --measures dim --dim-source ../edi

# phase tensors as filled ellipses for the frequency bands (see "Phase tensor ellipses")
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --measures pt
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --measures nrms pt   # nRMS maps and ellipses

# a whole ensemble: WORK_DIR = the root with krafla_rto_NN/ and templates/
python femtic_plot_sitemap.py -w /data/krafla --dem none                  # median of all members
python femtic_plot_sitemap.py -w /data/krafla --stat std                  # spread of the members
python femtic_plot_sitemap.py -w /data/krafla --stat p90 --runs "krafla_rto_1*"

# just the sites (see "Sites"): of the runs (SITES_RUN in the script), or from files
python femtic_plot_sitemap.py -w /data/krafla --activate sites          # sites of the first member
python femtic_plot_sitemap.py -w /data/krafla --sites-from -i best      # same, read at the best iteration
python femtic_plot_sitemap.py -w /data/krafla --activate sites nrms     # sites map and nRMS maps
python femtic_plot_sitemap.py -w /data/survey --sites-from edi                  # all edi/*.edi
python femtic_plot_sitemap.py -w /data/survey --sites-from results/all_collection.npz --dem none

# profiles and polylines (lon lat); PROFILES / LINES in the script give more options
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --profile "A-A'" -16.83 65.69 -16.73 65.73
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --line gis/faults.txt --line gis/rim.geojson
python femtic_plot_sitemap.py -w /data/krafla/krafla_rto_26 --no-overlays   # the settings are ignored
```

or set `WORK_DIR` and the other settings in the CONFIG block, or from Python:

```python
import femtic_plot_sitemap as sm
cfg = sm.settings("/data/krafla/krafla_rto_26", BANDS="all", COMPONENTS=["all"], NRMS_VMAX=3.0)
sm.run(cfg)            # 0 = ok, 1 = data problem, 2 = wrong usage
```

Return codes: 0 success, 1 data could not be read or nothing could be plotted,
2 `WORK_DIR` missing or a setting that cannot work.

For the Krafla ensemble (`krafla_ens/krafla_rto_26`, site ids = sitenum + 1) the
defaults are enough: the positions are matched (100 of 100 sites, largest distance
0.7 m); `SITE_MATCH = "id"` would need `SITE_ID_OFFSET = 1`.

---

## Sites

With the block `"sites"` of `WORKFLOW` (`--workflow sites`, or `--sites-from`) the script draws the
positions of sites on the DEM: filled icons of one colour (`SITES_COLOR`), with the site
names (`SITE_LABELS`) and the `PROFILES` / `LINES`. No measure is computed. The extent
(`MAP_EXTENT_MODE`, ...), the DEM, the overlays, fonts, `PANEL_SIZE` and `DISPLAY_COORDS`
are those of the maps of the results. `SITES_FROM` says where the positions come from:

**`SITES_FROM = None` (the default): the sites of the FEMTIC runs.** These are the entries
of `site.dat` that have data in the run chosen by `SITES_RUN`, read at `ITERATION` with
the settings of the maps of the results (`RUN_PATHS` / `RESULTS_PATH`, `TEMPLATES_DIR`,
`SITE_DAT`, `SITE_MATCH`, `DATATYPES`, ...). `SITES_RUN` is one of:

| `SITES_RUN` | Sites |
|---|---|
| `"first"` (default) | the first member that can be read |
| `"best"` | the member with the smallest nRMS at `ITERATION` (with `ITERATION = "best"`: the best iteration of each member) |
| `"all"` | every site that has data in at least one member |
| a member name | that member (the name of its directory, as in the tables), e.g. `"ann02"`; an error if it cannot be read |
| a number | that member, counted from 0 in the order of the members |

For one member the title says "10 sites (ann02, iteration 3)", for several "10 sites
(3 members)"; the `source` column of `_sites.csv` holds the results file. With a single
run `"first"`, `"best"` and `"all"` are the same.
With other blocks in `WORKFLOW` (`--workflow sites nrms`) the sites map is made in the same run as
their maps, with the same members, extent and DEM, and `SITES_RUN` chooses its sites in the
same way; the maps of the results are not changed by it.

**`SITES_FROM` = a path or a list: EDI files or a collection.** No FEMTIC results, no
`site.dat` and no measure are needed; `RESULTS_PATH`, `ITERATION`, `SITES_RUN`, the bands,
the ensemble settings and the colour scale are not used for this map. `WORK_DIR` must
exist: it is the base of the relative paths and of `OUTPUT_DIR`. If other blocks are in `WORKFLOW`
as well, their maps are made as usual, from the runs, and this map keeps its own extent
(the sites); the profile tables are those of the maps of the results.

On the command line, `--sites-from PATH ...` sets `SITES_FROM` and, unless `--workflow` / `--activate`
is given, makes the sites map only (`WORKFLOW = ["sites"]`); `--sites-from` without a
path means `SITES_FROM = None`. It is refused together with `--stat`, `--measures` and
`--dim-source`, and with `--runs` and `-i` when paths are given (they do not apply to
files); `--workflow sites nrms --sites-from edi` has no such limits. If `SITES_FROM` is
set but `"sites"` is not in `WORKFLOW`, nothing is drawn for it, and a note says so.

`SITES_FROM` is a path or a list of paths (relative to `WORK_DIR`), each one of:

| Entry | Sites |
|---|---|
| a directory | its `*.edi` files (any case of the suffix; sub-directories are not searched) |
| an EDI file | `*.edi` |
| a collection | `*_collection.npz` of `mt_data_processor.py` (`data_proc.save_list_of_dicts_npz`, key `records`: one dict per site) |
| a station file | `.npz` of `data_proc.save_npz` (one site) |
| a glob pattern | the `.edi` and `.npz` files it matches; `**` = all sub-directories, e.g. `"edi/**/*.edi"` |

Where the positions come from:

- **EDI file**: the header only (`DATAID`, `LAT`, `LONG`, `ELEV`; decimal degrees or
  `deg:min:sec`), read as `data_proc.load_edi` reads it; the data are not read, so a
  file with no or unusable data still gives a site. The name is `DATAID`, else the file name.
- **Collection / station file**: `station`, `lat`, `lon`, `elev` of every record (the
  keys `lat_deg`, `lon_deg`, `elev_m` are used where `lat`, `lon`, `elev` are missing); a
  record without `station` is named `<file>_<number>`. The file holds pickled objects:
  read only files that you trust.

Sites without a position are left out with a warning that names them: no or no finite
`LAT` / `LONG`, `|lat| > 90`, `|lon| > 360`, or exactly `lat = lon = 0` (the usual stand-in
for "not known"; it would stretch the map over half the globe). A repeat of the same
name and position (the same site in two sources) is counted once. Longitudes above
180 are used as `lon - 360`. Files that cannot be read are skipped with a warning; with
no site left the return code is 1.

The UTM coordinates that `"utm"` entries of `PROFILES` and `LINES` refer to are those of the
zone and hemisphere of the middle of the sites. `"model"` coordinates do not exist here
(no FEMTIC model): such a profile is skipped with a warning (`OVERLAY_STRICT` makes
it an error); `"lonlat"` and `"utm"` work as in the other maps. The legend
(`LEGEND_LOC`) appears if a profile or line has a label; its first entry is the
number of sites. `TITLE = "auto"` gives "10 sites (edi)" (the name of the directory or file,
or "3 sources"; for the runs see above); a text can use `{n}` and `{source}`, other fields
(`{iter}`, `{nrms}`, ...) are left as written. `None` or `""`: no title.

```
python femtic_plot_sitemap.py -w /data/krafla --activate sites                 # SITES_RUN of the script
python femtic_plot_sitemap.py -w /data/survey --sites-from edi
python femtic_plot_sitemap.py -w /data/survey --sites-from edi_2024 edi_2025 --dem copernicus90
python femtic_plot_sitemap.py -w /data/survey --sites-from "edi/**/*.edi" --profile "A-A'" 6.20 46.00 6.23 46.02
```

```python
import femtic_plot_sitemap as sm
cfg = sm.settings("/data/survey", WORKFLOW=["sites"],
                  SITES_FROM="all_collection.npz", SITES_COLOR="tab:blue",
                  SITE_LABELS=False, DEM_SOURCE="none")
sm.run(cfg)            # 0 = ok, 1 = no site / no DEM with DEM_STRICT, 2 = wrong usage
```

Files (in `OUTPUT_DIR`): `<OUTPUT_BASENAME>_sites.<fmt>` (the map), `<OUTPUT_BASENAME>_sites.csv`
(`site`, `lat`, `lon`, `elev_m`, `easting_m`, `northing_m`, `source`; the UTM values are
those of the zone above) and, with profiles, `_profiles.csv` and `_profile_sites.csv`
(without nRMS columns, if the sites map is the only one made). Sites outside the map (`MAP_EXTENT_MODE` `"box"` or `"center"`)
are listed in the table and counted in a warning.

---

## Site labels

With `SITE_LABELS = True` the site names are written next to the icons. Two settings write
only a part of them, for names with a suffix or a prefix that is the same everywhere
(`ann_rto_017a`, `ann_rto_017b`, ...), and a third writes them in upper or lower case. They change
the labels on the maps only; the tables (`_nrms.csv`, `_sites.csv`, ...) keep the names as they
are written in `site.dat`, which are the identifiers (`read_site_dat` has no options: it returns
the names as written).

| Setting | Meaning | Example (`"ann01_xyz"`) |
|---|---|---|
| `SITE_LABEL_SUB` | `None`, or `(pattern, replacement)` of `re.sub`, applied first | `(r"_[a-z]+$", "")` gives `ann01`; `(r"^ann", "")` gives `01_xyz` |
| `SITE_LABEL_SLICE` | `None`, or `(start, stop)` as in Python (`None` = open end), applied after `SITE_LABEL_SUB` | `(0, -3)` gives `ann01_`; `(3, None)` gives `01_xyz`; `(3, -4)` gives `01` |
| `SITE_LABEL_CASE` | `None` (as written), `"upper"` or `"lower"`, applied last | `"upper"` gives `ANN01_XYZ`; with `(0, -4)` before it, `ANN01` |

Size, weight and colour of the labels are `LABEL_FONTSIZE`, `LABEL_FONTWEIGHT` and
`LABEL_COLOR` (see "Fonts"; command line `--label-fontsize PT`, `--label-color COLOR`).

A name of which nothing is left keeps its full name. If different names get the same label,
a warning (once) says so, since the labels are then ambiguous. Command line:
`--label-slice START STOP` (`none` = open end, e.g. `--label-slice 0 -3`),
`--label-sub PATTERN REPL` and `--label-case upper|lower|none`. All of these apply to every map,
sites map included. The case is applied after the other two, so a pattern of `SITE_LABEL_SUB`
sees the name as written in `site.dat`; two names that differ only in their case become one
label with `"upper"` / `"lower"`, and the warning about labels that are no longer unique says so.

### Labels of one plot only

`LABEL_BY_BLOCK` gives each activated plot its own labels. It is a dict with the block as the
key (`"sites"`, `"nrms"`, `"distortion"`, `"waldim"`, `"pt"`: the blocks of `WORKFLOW`; `"sites"`
is the sites map, `"nrms"` the maps of the fit measures, `"pt"` the phase tensor maps) and a dict
of settings as the value. The settings a block may change are `SITE_LABELS`, `SITE_LABEL_SUB`,
`SITE_LABEL_SLICE`, `SITE_LABEL_CASE`, `LABEL_FONTSIZE`, `LABEL_FONTWEIGHT` and `LABEL_COLOR`:

```python
LABEL_BY_BLOCK = {
    "sites": dict(LABEL_FONTSIZE=8, LABEL_COLOR="navy", SITE_LABEL_SLICE=(3, None)),
    "nrms":  dict(SITE_LABEL_SLICE=(0, -3), SITE_LABEL_CASE="upper"),
    "pt":    dict(SITE_LABELS=False),          # the ellipses without names
}
```

What a block does not name is taken from the setting of the same name, a block without an entry
uses the settings as they are, and `{}` (the default) means the same labels everywhere. An
unknown block, an unknown setting or a wrong value stops the run with a message (return code 2).
What `LABEL_BY_BLOCK` names for a plot wins over everything else: over the global setting and
over the command line options `--label-slice`, `--label-sub`, `--label-case`, `--label-fontsize` and
`--label-color`, which replace the global setting only (and so hold for the plots that
`LABEL_BY_BLOCK` does not name them for). The warning about a label colour equal to the halo
colour names the plot if it comes from `LABEL_BY_BLOCK`.

---

## Ensemble

`WORK_DIR` is the root of the ensemble, as made by the RTO scripts:

```
<ens>/templates/site.dat
<ens>/krafla_rto_01/results_iter*.h5
<ens>/krafla_rto_02/results_iter*.h5
...
```

With `RUN_PATHS = None` the sub-directories of `RESULTS_PATH` (default: `WORK_DIR`)
that contain `ITER_PATTERN` files are the members, in alphabetical order
(`templates/`, the output directory and the like have none and are skipped). With
`RUN_PATHS` (run directories, results files or globs, relative to `WORK_DIR`, e.g.
`["krafla_rto_*"]`; all entries together form one ensemble, in the order given) the
members are named explicitly. One member is a single run: the ensemble settings
have no effect then.

| Setting | Default | Meaning |
|---|---|---|
| `RUN_PATHS` | `None` | members: run directories, results files or globs; `None` = see above |
| `ENS_STAT` | `"median"` | statistic over the members at every site: `"mean"`, `"median"`, `"min"`, `"max"`, `"std"` (sample std, `ddof = 1`) or a percentile `"pNN"` (`"p90"`; linear interpolation as `numpy.percentile`) |
| `MEMBER_NRMS_MAX` | `None` | members whose nRMS of the iteration is larger are left out (and listed in `_members.csv`) |
| `CMAP_SPREAD` | `"YlOrRd"` | colour map of `ENS_STAT = "std"` |

- `ITERATION` applies to every member (`"best"` = the best iteration of each
  member). A member that cannot be read (or has no such iteration, no rows of the
  `DATATYPES`, no site that matches) is skipped with a warning and listed with the
  reason in `_members.csv`; only if no member can be read the run stops (return
  code 1).
- The nRMS of a member is that against its **own** observed data (the perturbed
  data of an RTO member), as in the `.cnv` file of the member, not against the
  mean of the ensemble; the RMS1 of the ensemble mean (as in `femtic_ens_misfit.py`)
  is not computed here.
- A selection (band, components) that exists in only some members is computed from
  those (`M` in the summary and in `_ens_stats.csv` gives the number); a site
  without data in a member is left out of the statistic for that member. `n` and
  `n_unassigned` are the median over the members.
- Level statistics (`mean`, `median`, `min`, `max`, `pNN`) use the colour scale of
  a single run: diverging, centred on `NRMS_REFERENCE`. `"std"` uses a linear
  sequential scale from 0 (`NRMS_VMIN` = `None` gives 0) with `CMAP_SPREAD`, no
  reference line. `NRMS_VMIN` / `NRMS_VMAX` always refer to the plotted values.
- The auto title reads "FEMTIC site nRMS, median of 20 members (iterations 5-8,
  global nRMS = 1.39)"; `TITLE` may contain `{iter}`, `{nrms}`, `{M}` (members)
  and `{stat}` (the statistic in words). The second line of a panel and the colour
  bar label name the statistic and the number of members.
- The site ids listed in the tables are those of all members used.
- The messages of the selections ("no data row, dropped") are printed once, not
  once per member; every member gets a progress line (every 10th for more than 20
  members).

---

## Selections

| Setting | Values |
|---|---|
| `BANDS` | `"all"` all frequencies only; `"decades"` all, and bands of `BAND_PER_DECADE` per decade (period or frequency, `BAND_AXIS`) with at least `BAND_MIN_N` data rows (the bands of `femtic_misfit`, after Baba, 2023); or a list `["all", (0.01, 1.0), (1.0, 100.0)]` with limits in s (`"period"`) or Hz (`"frequency"`), lower limit included, upper excluded |
| `COMPONENTS` | list of selections: `"all"`, a group of `COMPONENT_GROUPS` (`Z`, `Zoff`, `Zdiag`, `T`, `rho`, `phs`, `PT`), a component name (`"Zxy"`, any case, as written in the results file) or several joined by `+` (`"Zxy+Zyx"`); a selection without data is dropped with a message (the Krafla data have no VTF, so `"T"` is dropped) |
| `DATATYPES` | `None` = all data types, or a list of names, e.g. `["MT", "VTF"]` |

---

## Measures and distortion strength

`SITE_MEASURES` (command line `--measures`) is one name or a list; every entry
gets its own maps, tables and a section of the summary. Default: `"nrms"`.

```python
SITE_MEASURES = ["nrms", "r_mae", "distortion"]
MEASURE_SCALES = {"distortion": dict(vmax=0.5), "r_mae": dict(vmax=2.5)}
```

### Fit measures

Computed per site and for the whole data set from the error-normalized residuals
`r = (obs - cal) / err` of the rows of a selection (band x components), real and
imaginary parts together (the same values that enter the nRMS;
`modules/misfit_measures.py`, as in the misfit scripts). "Expected" = value for
Gaussian errors of the stated size.

| Name (alias) | Definition | Expected | Default colour scale |
|---|---|---|---|
| `"nrms"` (`rms`) | `sqrt(mean(r^2))` | 1 | `CMAP_NRMS` about `NRMS_REFERENCE`, `NRMS_VMIN` / `NRMS_VMAX` |
| `"r_mae"` (`rmae`) | `sqrt(pi/2) mean(\|r\|)` | 1 | as nrms |
| `"r_med"` (`rmed`) | `median(\|r\|) / 0.67449` | 1 | as nrms |
| `"std"` | standard deviation of `r` (1/n) | 1 | as nrms |
| `"q95"` | 95th percentile of `\|r\|` | 1.96 | `CMAP_NRMS` about 1.96, limits from the data |
| `"mean"` (`bias`) | `mean(r)` | 0 | `"RdBu_r"` about 0, symmetric |
| `"skew"` | skewness | 0 | `"RdBu_r"` about 0, symmetric |
| `"kurt"` | excess kurtosis | 0 | `"RdBu_r"` about 0, symmetric |

- With few values per site (narrow bands, `"T"`) `q95`, `skew` and `kurt` are very
  uncertain; `skew` needs 3 values, `kurt` 4 (else the icon is open).
- For the signed measures the largest absolute values are drawn on top, and the
  panel title has 3 decimals.
- `MEASURE_SCALES = {measure: dict(cmap=, reference=, vmin=, vmax=)}` replaces any
  of the four (`reference = None` = linear scale; `vmin` / `vmax` `None` = from
  the data). An entry for `"nrms"` changes the nRMS map only.
- `ENS_STAT = "std"` (spread over the members): all measures use `CMAP_SPREAD`,
  linear from 0, and `MEASURE_SCALES` is not used. nRMS behaves as before:
  `NRMS_VMIN` / `NRMS_VMAX` apply to the spread too, so set both to `None` for
  such maps (limits meant for the nRMS itself make a small spread one flat colour).

### Distortion strength

`"distortion"` maps one number per site (no bands or components):

```
|C - I| = sqrt(C'xx^2 + C'xy^2 + C'yx^2 + C'yy^2),   C' = C - I
```

C is the galvanic distortion matrix (`Z_obs = C Z_model`); FEMTIC with the type
`ESTIMATE_DISTORTION_MATRIX_DIFFERENCE` estimates C'. 0 means no distortion was
estimated at the site.

How to read it:

- The Frobenius norm is a summary chosen here (`femtic_distcorr.py` ranks sites by
  the same norm). It does not separate gain, twist and shear; the elements of C'
  of a single run are in `_distortion.csv`.
- The estimate depends on how strongly the inversion penalizes the distortion
  (the trade-off parameter of the distortion term; see the reference below), so
  compare runs with the same settings only.

Where C' comes from, in this order:

1. the `/distortion` group of the results file (needs `h5py`); its type is checked:
   type "no distortion" and the gain / rotation types give a warning and no map;
2. without a readable group, the text file `DISTORTION_FILE`
   (`"distortion_iter{iter}.dat"`) next to the results file. **Its type cannot be
   checked** (the gain / rotation types use the same columns with another
   meaning): for such runs set `DISTORTION_FILE = None`. The console and the
   summary say which source was used.

| Setting | Default | Meaning |
|---|---|---|
| `SITE_MEASURES` | `"nrms"` | names of the table above and / or `"distortion"` (`"dist"`) |
| `DISTORTION_FILE` | `"distortion_iter{iter}.dat"` | text file next to the results file; `None` = `/distortion` group only |
| `MEASURE_SCALES` | `{}` | colour scales per measure |

- The rows are matched to the sites by their site ids (those of the data rows; also
  when `DATATYPES` leaves out MT). Ids without a site are named in a warning;
  several ids of one site give the mean of their strengths. Only sites with data
  in the selected data types are mapped.
- A matrix held fixed in the inversion is included with its value (`fixed` /
  `n_fixed` in the table).
- Panel title: single run, the median of the sites; ensemble, the statistic
  `ENS_STAT` over the members of the site median of each member. The value of a
  site is `ENS_STAT` over the members that have distortion for it.
- If no member has distortion, the other measures are still mapped; with
  `SITE_MEASURES = "distortion"` alone the return code is 1.
- The auto title keeps the nRMS of the run; `TITLE` may contain `{measure}`.

Reference: Usui, Y., Ogawa, Y., Aizawa, K., Kanda, W., Hashimoto, T., Koyama, T.,
Yamaya, Y., Kagiyama, T. (2017): Three-dimensional resistivity structure of Asama
Volcano revealed by data-space magnetotelluric inversion using unstructured
tetrahedral elements. Geophysical Journal International 208(3), 1359-1372.
https://doi.org/10.1093/gji/ggw459 (inversion with distortion matrices, penalized
with a trade-off parameter; the norm used for the maps is not from this paper).

---

## Dimensionality

Further `SITE_MEASURES` describe the impedances, not the fit. They are computed
with `modules/dimens.py` (see `dimens_readme.md` for the methods, their
thresholds and their limits) and give one value per site and frequency band.

| Measure | Map | Value of a site in a band |
|---|---|---|
| `"dim"` (`"dimensionality"`) | classes | WALDIM band class of the WAL invariants: undetermined, 1D, 2D, 3D/2D, 3D, 3D/2Ddiag, 3D/1D2D, ANIS-HINT1, ANIS-HINT2 |
| `"ptdim"` | classes | most frequent phase tensor class: undefined, 1D, 2D, 3D (the higher one in a tie) |
| `"ptskew"` | values | median \|beta\| of the phase tensor [deg] |
| `"ellipt"` | values | median ellipticity of the phase tensor |
| `"swift"` | values | median Swift skew |
| `"bahr"` | values | median Bahr phase-sensitive skew |

**Bands.** Those of `BANDS`, `BAND_AXIS`, `BAND_PER_DECADE` and `BAND_MIN_N`, made
from the frequencies of the sites; a site frequency counts as four rows for
`BAND_MIN_N` (default 20: at least 5 site frequencies). `"all bands"` uses all
frequencies of a site. `COMPONENTS` and the `DATATYPES` filter do not enter.
Only sites with data (of the chosen `DATATYPES`) in the results file are mapped.

**Data (`DIM_SOURCE`).**

- `"results"` (default): the observed impedances (data type `MT`; not `NMT2`) of
  the first used member, converted from Ohm to mV/km/nT, with the errors of the
  file (**including error floors** set for the inversion). Used are frequencies
  with all four components, finite values and errors > 0; a message counts the
  others. Rows that repeat site, frequency and component (several ids of one
  site): the first counts, with a warning.
- Ensembles with perturbed data (RTO): a warning says that members differ, and
  the maps show the data of one member. Name the original data instead:
- an EDI directory, EDI files or `.npz` collections / station files (one path or
  a list; relative to `WORK_DIR`). Station names (for EDI files: the file name)
  are matched to `site.dat` without regard to case; names that do not match are
  listed. Name, latitude and longitude are those of `site.dat`. The reader is
  `data_proc.load_edi`; give its options in
  `DIM_OPTIONS = dict(edi_options=dict(manufacturer="phoenix"))`. `.npz` files
  hold pickled objects: use only files that you trust.

**Errors.** Those of the data; `DIM_ERROR_PERCENT` replaces them by a percentage of
max(\|Re\|, \|Im\|) of each impedance element (`dimens_readme.md`);
`DIM_MISSING_ERROR_PERCENT` applies the same to input files without errors. Large
errors turn WAL classes into "undetermined" or simpler classes, small ones into
3-D classes: look at the class maps together with the errors that went in.

**Angles.** Strikes and the phase tensor azimuth are in the tables only. They refer
to the x axis of the data (for the results file: that of the observed data) and
carry the 90 degree ambiguity.

**Time convention.** The phase tensor needs phases of Zxy in the first quadrant;
`dimens` takes the convention of each site from its data (`ft_convention =
"auto"`; force it with `DIM_OPTIONS = dict(ft_convention="e-iwt")`). The
`_dimensionality.txt` and `.npz` report it (`pt_ft_convention`, `pt_ft_agreement`).

**Maps.** `DIM_PAGE = "all"` (default): one figure per measure, a panel per band
(`<OUTPUT_BASENAME>_<measure>_all`); `"band"`: one figure per measure and band.
Class maps have fixed colours (change single ones with `DIM_COLORS`) and a colour
bar with the class names (turned by 45 deg on a horizontal bar). Value maps use
`CMAP_SPREAD`, linear from 0 to 10 deg (`ptskew`) or 0.5 (others), with arrows
for larger values; `MEASURE_SCALES` changes cmap, reference, vmin, vmax. The panel
title gives the number of sites with data and the three most frequent classes, or
the median of the sites. Open icons: no data in the band. `TITLE = "auto"` gives
`Site <measure>, observed impedances` (with another `DIM_SOURCE`: `Site
<measure>`); an own title may use `{measure}`, and `{iter}`, `{nrms}` still refer
to the inversion.

**Tables.** `<OUTPUT_BASENAME>_dimensionality.txt` (sites per class and band, one
line per site and band), `.csv` and `.npz` (all band values, with errors of the
averages; written by `dimens.write_summary`); in `_summary.txt` the number of
sites per class and band and the median skews; in `_profile_sites.csv` columns
`<measure> | <band>` (classes as codes). Per-frequency results and one `.npz` per
site: script `mt_dimensionality.py`.

Without `dimens.py` the script stops with a message if one of these measures is
asked for (return code 1); all other measures do not need it. If no site has
usable impedances, a warning is given and the other maps are made.

References: Marti, A., Queralt, P., Ledo, J. (2009): WALDIM: A code for the
dimensionality analysis of magnetotelluric data using the rotational invariants of
the magnetotelluric tensor. Computers & Geosciences 35(12), 2295-2303.
https://doi.org/10.1016/j.cageo.2009.03.004. Caldwell, T.G., Bibby, H.M., Brown,
C. (2004): The magnetotelluric phase tensor. Geophysical Journal International
158(2), 457-469. https://doi.org/10.1111/j.1365-246X.2004.02281.x. Booker, J.R.
(2014): The magnetotelluric phase tensor: a critical review. Surveys in Geophysics
35(1), 7-40. https://doi.org/10.1007/s10712-013-9234-2. Bahr, K. (1991):
Geological noise in magnetotelluric data: a classification of distortion types.
Physics of the Earth and Planetary Interiors 66(1-2), 24-38.
https://doi.org/10.1016/0031-9201(91)90101-M.

---

## Phase tensor ellipses

`SITE_MEASURES = "pt"` (also `"ellipses"`, `"ptell"`, `"ptellipse"`, `"ptellipses"`) draws the phase tensor of every
site as a filled ellipse at the site, one panel per frequency band. The bands are
those of the dimensionality maps (`BANDS`, `BAND_AXIS`, `BAND_PER_DECADE`,
`BAND_MIN_N`; a site frequency counts as four rows; `COMPONENTS` and `DATATYPES` do
not enter). The WAL classes of the dimensionality maps are not offered as a fill
colour; the phase tensor class (`"ptdim"`) is.

**Phase tensor** (Caldwell et al., 2004): Phi = X^-1 Y with Z = X + iY. The
principal values are Phi_max, Phi_min; phi_max = atan(Phi_max) and phi_min =
atan(Phi_min) are the phase angles, beta is the skew angle, alpha the rotation of
the tensor, and ellipticity = (Phi_max - Phi_min) / (Phi_max + Phi_min). The ellipse is the image of the unit circle under Phi:
a circle for a 1-D response, an ellipse whose major axis points at the **azimuth**
alpha - beta (clockwise from the x axis of the data, mod 180 deg) for 2-D and 3-D.
The map's north is up (`PT_ROTATE_DEG` turns the ellipses if the x axis of the data
is not north). With `PT_NORMALIZE = True` (default) every major axis is
`PT_SIZE_KM` long and the minor axis follows the ratio of the principal values;
with `False` the axes are proportional to the principal values (a phase of 45 deg
is a circle of diameter `PT_SIZE_KM`). `PT_SIZE_KM = None` takes 0.8 x the median
distance of a site to its nearest neighbour (a message gives the value). The
ellipses are drawn in km, so they stay round on a map in lon / lat.

**Source (`PT_SOURCE`).** `"results"`: the data type `PT` (PTxx, PTxy, PTyx, PTyy)
of the results file, as they are. `"impedance"`: computed from the data type `MT`
(Zxx .. Zyy). `"auto"` (default): per site, `PT` rows if it has all four
components at a frequency, else the impedances. Only frequencies with all four
components and finite values are used; repeated rows count once (the first), and
the numbers of incomplete and repeated rows are reported. The column `source` of
the table says `PT` or `Z`. **Time convention** (impedances only; `PT_FT_CONVENTION`):
the trace of Phi is positive for exp(+i w t). `"auto"` takes the sign for which the
traces of most observed tensors are positive and reports the share (100 % for clean
data); `"e+iwt"` and `"e-iwt"` force it. Tensors of `PT` rows are not changed.

**Observed, calculated (`PT_DATA`).** `"obs"` (default), `"cal"`, or `"both"`:
filled = observed, outline = calculated (`PT_CAL_COLOR`, `PT_CAL_LW`), with a legend.
Observed tensors are those of `re_val` (and `im_val`) of the rows, calculated
ones those of `cal_re`, `cal_im`.

**Band values** are those of `dimens.summarise_band`: the mean of phi_max, phi_min and
ellipticity over the frequencies of the band, the circular mean (period 180 deg) of
the azimuth and of beta, the principal values tan(mean phi), and the class = the
most frequent class of the frequencies (3D if \|beta\| > `DIM_PT_BETA_THRESHOLD`, else
2D if ellipticity > `DIM_PT_ELLIPTICITY_THRESHOLD`, else 1D; the higher one in a
tie). A tensor that is round (axes equal to 1e-6) is drawn as a circle even if its
azimuth is undefined (the azimuths of an exact 1-D response are noise and can
cancel); the azimuth is then empty in the table. A band tensor whose azimuth or
skew is undefined for another reason is not drawn (open icon, "no data").

**Fill colour (`PT_COLOR`).** One name, or a list for one set of maps each:

| `PT_COLOR` | Fill | Default scale |
|---|---|---|
| `"phimin"` | phi_min [deg] | `"RdBu_r"`, centred at 45 deg |
| `"phimax"` | phi_max [deg] | `"RdBu_r"`, centred at 45 deg |
| `"beta"` | skew angle beta [deg] | `"RdBu_r"`, centred at 0, -10 .. 10 deg |
| `"ellipticity"` | ellipticity | `CMAP_SPREAD`, 0 .. 0.5 |
| `"ptdim"` | class 1D / 2D / 3D | fixed colours (`DIM_COLORS`), colour bar of names |

`PT_SCALES` changes the scale of a fill colour (`cmap`, `reference`, `vmin`,
`vmax`), e.g. `{"phimin": dict(vmin=20.0, vmax=70.0)}`; `"ptdim"` has no scale.
Aliases of the fill colours (`"skew"`, `"ellipt"`, `"ptclass"`, ...) are accepted. `PT_PAGE = "all"` makes one figure per colour with a panel
per band, `"band"` one figure per colour and band.

**Ensemble.** The tensors are those of the first used member (as for the
dimensionality maps). A warning is given if the observed data of other members
differ (perturbed data of an RTO ensemble), and for `PT_DATA` `"cal"` / `"both"` a
note says that the calculated tensors are those of that one member, not a
statistic over the members.

**Output** (see "Output"): the maps `<OUTPUT_BASENAME>_pt_<colour>_all.<fmt>` or
`_pt_<colour>_<tag>.<fmt>`, the table `<OUTPUT_BASENAME>_phase_tensor.csv`, a
section of `_summary.txt` (median of the band tensors and the sites per class), and
the columns `pt <colour> | <band>` of `_profile_sites.csv`.

Reference: Caldwell, T.G., Bibby, H.M., Brown, C. (2004): The magnetotelluric phase
tensor. Geophysical Journal International 158(2), 457-469.
https://doi.org/10.1111/j.1365-246X.2004.02281.x.

---

## Spyder

With `SHOW = True` the figures are saved and then shown. In Spyder (or any IPython console) they are
shown in the **Plots pane**: the script switches the console to the `inline` backend before the first
figure (`%matplotlib inline`), whatever backend the console had, including the Agg that an earlier run
with `SHOW = False` left behind in versions before 2026-12-19. Separate windows are not used unless you
ask for them: `SHOW_BACKEND = "qt"` (Spyder's "Qt" graphics backend; the windows stay open after the run,
they are not closed by the script). Run the script with F5 as before; the Plots pane lists the figures
(sites map, nRMS pages, ...), and the files are written as usual.

- `SHOW = False` draws with Agg and gives the console its backend back afterwards, so a later run with
  `SHOW = True` in the same console shows again.
- Outside IPython (a terminal) the backend in use is kept if it can show figures; otherwise the GUI
  backends are tried (`QtAgg`, `TkAgg`, `GTK4Agg`, `GTK3Agg`, `WXAgg`, `MacOSX`). If none loads, one note
  says so, the figures are only saved, and matplotlib's warning "FigureCanvasAgg is non-interactive" does
  not appear.
- The inline backend gives the figure a transparent face while a script runs; the files are saved with a
  white background anyway.
- The size of a figure on the Plots pane follows Spyder's own settings (Preferences, IPython console,
  Graphics); the saved files keep `PANEL_SIZE` and `DPI`.

---

## Settings

Everything in the CONFIG block; relative paths refer to `WORK_DIR`. The tables
list the defaults; the CONFIG block of your copy may hold other run values
(for example `SITE_LABELS`, `DPI`, `OUTPUT_FORMATS`, the colour map and limits).
Sizes of figures are in **cm**, sizes of text, lines and symbols in pt.

The CONFIG block of the file as delivered on 2026-12-19 carries these run values (taken from
your own file `ba381395-femtic_plot_sitemap.py`; the tables below keep the defaults of the code):
`ACTIVATE_SITES`, `ACTIVATE_DISTORTION`, `ACTIVATE_WALDIM`, `ACTIVATE_PT` = `True` (the switches of that file; since 2026-12-21 the list `WORKFLOW`);
`COMPONENTS = ["Z", "T"]`; `SITE_SIZE = 50.0`; `SITE_LABELS = False` with
`SITE_LABEL_SLICE = (0, -3)` and
`LABEL_BY_BLOCK = {"sites": dict(SITE_LABELS=True, LABEL_FONTSIZE=8, LABEL_COLOR="navy")}` (only
the sites map has names); `LABEL_FONTSIZE = 4.0`; `PANEL_COLS = 3`; `TITLE = ""` (no figure
title); `SHOW = True` (see "Spyder"); `OUTPUT_FORMATS = ["pdf"]`. A block whose data the run does not have
(for example the distortion strength without a `/distortion` group) gives a warning and no map; the
other blocks are made.

**Input**

| Setting | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `"./"` | base of all relative paths |
| `RESULTS_PATH` | `"."` | run directory (searched for `ITER_PATTERN`) or a results file |
| `ITERATION` | `"best"` | `"best"` (smallest nRMS), `"last"` or a number |
| `ITER_PATTERN` | `"results_iter*.h5"` | |
| `TEMPLATES_DIR` | `"templates"` | directory with `site.dat` |
| `SITE_DAT` | `"auto"` | `"auto"` (see Data flow) or a path |
| `SITE_MATCH` | `"auto"` | `"auto"`, `"coords"`, `"id"` |
| `SITE_MATCH_TOL` | `0.015` | [km] largest distance of a match by position (0.015 = 15 m); 1 or more is refused |
| `SITE_ID_OFFSET` | `0` | `site_id = sitenum + SITE_ID_OFFSET` for `"id"` |
| `DATATYPES` | `None` | see Selections |

**What is made** (see "What is made"; first in the CONFIG)

| Setting | Default | Meaning |
|---|---|---|
| `WORKFLOW` | `["sites", "nrms", "distortion", "waldim"]` | the blocks that are made, no other; `None` or `[]` = nothing is made, the run and `site.dat` are read. `"sites"`: the map of the positions of the sites; `"nrms"`: the fit measures of `SITE_MEASURES` (`nrms` if it lists none); `"distortion"`: the distortion strength; `"waldim"`: the dimensionality measures of `SITE_MEASURES` (`dim` if it lists none); `"pt"`: the phase tensor ellipses |

**Sites** (see "Sites")

| Setting | Default | Meaning |
|---|---|---|
| `SITES_FROM` | `None` | `None`: the sites of the FEMTIC runs (`SITES_RUN`); a path or a list: EDI directories / files, `.npz` collections, glob patterns |
| `SITES_RUN` | `"first"` | with `SITES_FROM = None`: `"first"`, `"best"`, `"all"`, a member name or a member number from 0 |
| `SITES_COLOR` | `"tab:red"` | fill colour of the icons (`SITE_MARKER`, `SITE_SIZE`, `SITE_EDGECOLOR`, `SITE_LW` as for the other maps) |

**nRMS selections**: `BANDS`, `BAND_AXIS`, `BAND_PER_DECADE`, `BAND_MIN_N`,
`COMPONENTS`, `COMPONENT_GROUPS` (see Selections).

**Map**

| Setting | Default | Meaning |
|---|---|---|
| `MAP_EXTENT_MODE` | `"sites"` | `"sites"` (sites plus a margin), `"box"` or `"center"` |
| `MAP_MARGIN_FRAC`, `MAP_MARGIN_MIN_KM` | `0.15`, `2.0` | margin of `"sites"`: fraction of the extent of the sites, at least this [km] |
| `MAP_BOX` | `None` | `"box"`: `(lon_min, lon_max, lat_min, lat_max)` in degrees |
| `MAP_CENTER`, `MAP_SIZE_KM` | `None`, `(50, 50)` | `"center"`: `(lon, lat)` in degrees and `(width, height)` in km |
| `DISPLAY_COORDS` | `"latlon"` | `"latlon"` (degrees, aspect 1/cos(lat)) or `"km"` (km east / north of the centre of the map) |
| `MAP_GRID`, `SCALE_BAR`, `SCALE_BAR_KM` | `False`, `True`, `None` | grid, scale bar (`None` = a round length of about 1/5 of the width) |

**DEM**

| Setting | Default | Meaning |
|---|---|---|
| `DEM_SOURCE` | `"copernicus30"` | `"copernicus30"`, `"copernicus90"`, `"skadi"` (tiles: cache, download), `"tiles"` (`DEM_URL_TEMPLATE`), `"file"` (`DEM_FILE`), `"none"`; `"srtm"` is an error (it meant `"skadi"`) |
| `DEM_URL_TEMPLATE` | `None` | `None` = the tiles of `DEM_SOURCE`; else a mirror of them, or the tiles of `"tiles"`: a URL or a path (relative: from `WORK_DIR`) with the placeholders `{name}`, `{NS}`, `{lat}`, `{EW}`, `{lon}`; `.tif` / `.tiff` (rasterio) or `.hgt`, `.hgt.gz`, `.hgt.zip` |
| `DEM_DOWNLOAD` | `True` | `False`: only the tiles in `DEM_CACHE_DIR` |
| `DEM_CACHE_DIR` | `"dem_cache"` | tiles are kept here (an absolute path shares the cache between runs) |
| `DEM_FILE` | `None` | GeoTIFF (needs `rasterio`), `.npz` (`lon`, `lat`, `z`) or one `.hgt` tile |
| `DEM_TIMEOUT`, `DEM_MAX_TILES`, `DEM_MAX_PIXELS` | `60`, `16`, `1600` | s per tile; more tiles are refused; the DEM is averaged down to about this many pixels per side |
| `DEM_FILL_MISSING` | `0.0` | elevation of tiles the server does not have (ocean); `None` = no value |
| `DEM_STRICT` | `False` | `True`: a failed download, an unreadable tile or a missing `rasterio` stops the script (else a warning and a map without relief) |
| `DEM_STYLE`, `DEM_CMAP` | `"hillshade"`, `"gist_earth"` | grey shading, or colour + shading |
| `HILLSHADE_AZIMUTH`, `HILLSHADE_ALTITUDE`, `HILLSHADE_VERT_EXAG` | `315`, `45`, `1.0` | light direction and height [deg], vertical exaggeration |
| `BASEMAP_CMAP`, `BASEMAP_ALPHA` | `"Greys"`, `0.9` | |
| `BASEMAP_IMAGE` | `None` | a georeferenced GeoTIFF (path; relative: from `WORK_DIR`) drawn instead of the DEM relief, which is then not loaded (see "Image as basemap"); `None` = the DEM relief; command line `--basemap-image FILE` (`none` = no image) |
| `BASEMAP_IMAGE_ALPHA` | `1.0` | opacity of the image, 0 to 1; below 1 the page (or the DEM, with `BASEMAP_IMAGE_DEM`) shows through |
| `BASEMAP_IMAGE_DEM` | `False` | `True`: the shaded DEM (`DEM_SOURCE`, downloaded if need be) below the image; needs a `DEM_SOURCE` other than `"none"` |
| `BASEMAP_IMAGE_MAX_PIXELS` | `1600` | the part of the image the map needs is reduced to at most this many pixels per side (every panel of a PDF embeds its own copy) |
| `BASEMAP_IMAGE_CREDIT` | `None` | text at the lower right of every map, after the DEM credit if the DEM is shown (e.g. `"Geology: BRGM, SCAN_H_GEOL50"`) |
| `DEM_CREDIT` | `"auto"` | text at the lower right of every map (wrapped to the width of the panel); `"auto"` = the notice of the source (none with `DEM_URL_TEMPLATE`, `"tiles"` or `"file"`); `None` = none |

**Icons and colours**

| Setting | Default | Meaning |
|---|---|---|
| `SITE_MARKER`, `SITE_SIZE` | `"^"`, `80` | |
| `SITE_EDGECOLOR`, `SITE_LW` | `"black"`, `0.8` | |
| `SITE_NODATA_EDGECOLOR` | `"0.35"` | open icons: sites without data in the selection |
| `SITE_LABELS` | `True` | site names (size, weight, colour: `LABEL_FONTSIZE`, `LABEL_FONTWEIGHT`, `LABEL_COLOR`, see "Fonts") |
| `SITE_LABEL_SUB` | `None` | `(pattern, replacement)` of `re.sub` applied to the names on the maps (see "Site labels") |
| `SITE_LABEL_SLICE` | `None` | `(start, stop)` as in Python, applied to the names on the maps after `SITE_LABEL_SUB` |
| `SITE_LABEL_CASE` | `None` | `"upper"` or `"lower"`: the names on the maps in that case, applied after `SITE_LABEL_SUB` and `SITE_LABEL_SLICE`; `None` = as written in `site.dat` |
| `LABEL_BY_BLOCK` | `{}` | own label settings for single plots: `{"sites": dict(LABEL_COLOR="navy"), "nrms": dict(SITE_LABEL_SLICE=(0, -3))}` (see "Labels of one plot only") |
| `CMAP_NRMS` | `"RdBu_r"` | diverging, centred on `NRMS_REFERENCE` |
| `NRMS_REFERENCE` | `1.0` | the centre colour (and a dashed line on the colour bar); `None` = linear scale |
| `CMAP_SPREAD` | `"YlOrRd"` | colour map of `ENS_STAT = "std"` (sequential, from 0) |
| `NRMS_VMIN`, `NRMS_VMAX` | `None` | colour limits; `None` = from the data (symmetric around the reference, not below 0; `"std"`: 0 and the largest value). Values beyond the limits get the end colours and an arrow on the colour bar |

One colour scale is used for all pages. If a few outliers (short periods, off-diagonal
components) stretch it, set `NRMS_VMAX` (for the Krafla data 3.0 shows the structure).

**Figures and output**

| Setting | Default | Meaning |
|---|---|---|
| `PAGE_BY` | `"band"` | `"band"` (panels = components), `"component"` (panels = bands) or `"all"` |
| `PANEL_COLS`, `PANEL_SIZE` | `3`, `(12.2, 11.2)` | the most panels per row (see `PANEL_COLS_ADAPT`); width, height of one panel in **cm** (until 2026-11-26: inch, `(4.8, 4.4)`); both below 6 cm: a note. With `PANEL_FIT` this is the size the fit starts from |
| `PANEL_COLS_ADAPT` | `True` | the columns of a page: as many rows as `PANEL_COLS` gives, but no more columns than they need (see "Layout of the pages"); `False`: `PANEL_COLS` columns, the last row may be short |
| `PANEL_FIT` | `True` | cut every figure to its maps: the figure is as large as the maps (of their aspect ratio), the titles, the axis labels and the colour bar need. `False`: the figure is `PANEL_SIZE` x panels, as before (see "Layout of the pages") |
| `PANEL_SHARE_AXES` | `True` | several panels: tick labels and axis titles only on the left column and the bottom row. `False`: on every panel, as before |
| `TITLE` | `"auto"` | `"auto"`, `None` / `""` (none) or text with `{iter}`, `{nrms}`, `{M}`, `{stat}` |
| `PANEL_TITLE` | `"auto"` | the title of each panel: `"auto"` (two lines, as before), `None` / `""` (none) or a text with `{band}`, `{comp}`, `{head}`, `{sub}`, `{nrms}`, `{n}`, `{M}`, `{stat}`, `{measure}`, `{value}` (see "Panel titles"; command line `--panel-title`) |
| `CBAR_LOCATION`, `CBAR_SHRINK` | `None` (right), `0.8` | colour bar at `"right"` (default), `"left"`, `"top"`, `"bottom"`; its length as a fraction (0 .. 1] of the panels along it |
| `CBAR_LENGTH`, `CBAR_WIDTH` | `None`, `None` | size of the colour bar in **cm**. `CBAR_LENGTH` = the whole length with the extension triangles (`extend`; the coloured part is shorter by 5 % per triangle); wins over `CBAR_SHRINK`; `None` = `CBAR_SHRINK` x the panels. `CBAR_WIDTH` = the thickness; `None` = 1/20 of the length (matplotlib's). Either alone is fine. A length that the panels cannot hold is reduced to the length of the panels, with a message. See "Size of the colour bar" |
| `DPI` | `200` | |
| `SHOW` | `False` | `True`: the figures are also shown after they are saved (see "Spyder") |
| `SHOW_BACKEND` | `None` | backend for `SHOW = True`. `None` = automatic: in IPython (Spyder, Jupyter) `"inline"`, the Plots pane; elsewhere the backend in use if it can show figures, else the first of `QtAgg`, `TkAgg`, `GTK4Agg`, `GTK3Agg`, `WXAgg`, `MacOSX` that loads. Or a name: IPython's (`"inline"`, `"qt"`, `"tk"`, `"macosx"`, `"gtk3"`, `"gtk4"`, `"wx"`) or matplotlib's (`"QtAgg"`, ...). A name that cannot be used gives a warning and the automatic choice |
| `OUTPUT_DIR`, `OUTPUT_BASENAME`, `OUTPUT_FORMATS` | `"sitemap"`, `"femtic_sitemap"`, `["png"]` | |
| `NRMS_FILE_TAG` | `"misfit"` | name of the nRMS maps in the file name: `<OUTPUT_BASENAME>_misfit_b00_all_bands.png`. `""` / `None`: no tag (`femtic_sitemap_b00_all_bands.png`, the names before 2026-12-19). Letters, digits and `_ . -`; not the name of another fit measure (`r_mae`, ...). The tables keep `_nrms.csv` and `_n.csv` |

**Dimensionality** (only for the measures of "Dimensionality")

| Setting | Default | Meaning |
|---|---|---|
| `DIM_SOURCE` | `"results"` | observed impedances of the results file, or EDI directory / files / `.npz` (path or list) |
| `DIM_PAGE` | `"all"` | `"all"`: a figure per measure; `"band"`: per measure and band |
| `DIM_ERROR_PERCENT` | `None` | percentage errors per element (see "Errors") instead of those of the data |
| `DIM_MISSING_ERROR_PERCENT` | `5.0` | the same for input files without errors; `None` = stop |
| `DIM_THRESHOLD`, `DIM_Q_THRESHOLD` | `0.15`, `0.10` | WAL thresholds (I3 - I7; Q) |
| `DIM_PT_BETA_THRESHOLD`, `DIM_PT_ELLIPTICITY_THRESHOLD` | `3.0`, `0.1` | phase tensor class: 3D if \|beta\| [deg] above the first; else 2D if the ellipticity is above the second; else 1D |
| `DIM_OPTIONS` | `{}` | further keywords of `dimens.classify_dimensionality` (`n_realizations`, `seed`, `waldim_compat`, `ft_convention`, `n_bootstrap`, `stability_thresholds`, `edi_options`, `use_filename_as_station`) |
| `DIM_COLORS` | `{}` | colours of classes by name, e.g. `{"3D": "black"}` |

**Phase tensor ellipses** (only for the measure `"pt"`, see "Phase tensor ellipses")

| Setting | Default | Meaning |
|---|---|---|
| `PT_SOURCE` | `"auto"` | `"auto"` (`PT` rows where a site has them, else impedances), `"results"` (`PT` rows only), `"impedance"` (from the `MT` rows only) |
| `PT_DATA` | `"obs"` | `"obs"`, `"cal"` or `"both"` (filled = observed, outline = calculated) |
| `PT_COLOR` | `"phimin"` | fill colour: `"phimin"`, `"phimax"`, `"beta"`, `"ellipticity"`, `"ptdim"`, or a list |
| `PT_SIZE_KM` | `None` | length of the major axis in **km**; `None` = 0.8 x the median distance of a site to its nearest neighbour |
| `PT_NORMALIZE` | `True` | all major axes `PT_SIZE_KM` long; `False`: axes proportional to the principal values |
| `PT_FT_CONVENTION` | `"auto"` | sign of tensors computed from impedances: `"auto"`, `"e+iwt"`, `"e-iwt"` |
| `PT_ROTATE_DEG` | `0.0` | the x axis of the data lies this far clockwise from north of the map |
| `PT_PAGE` | `"all"` | `"all"`: a figure per colour; `"band"`: per colour and band |
| `PT_EDGECOLOR`, `PT_LW`, `PT_ALPHA` | `"black"`, `0.6`, `1.0` | edge of the filled ellipses (colour, width in pt) and opacity of the fill |
| `PT_CAL_COLOR`, `PT_CAL_LW` | `"limegreen"`, `1.2` | outline of the calculated ellipses (`PT_DATA = "both"`) |
| `PT_SCALES` | `{}` | colour scale per fill colour: any of `cmap`, `reference`, `vmin`, `vmax` |

**Fonts**

| Setting | Default | Meaning |
|---|---|---|
| `FONT_FAMILY` | `None` | `None` = matplotlib's; `"serif"`, `"sans-serif"`, `"monospace"`, the name of an installed font, or a list in fall-back order such as `["Arial", "DejaVu Sans"]`. A name that matplotlib does not find gives a warning, and another font is used |
| `FONT_RC` | `None` | further matplotlib rcParams for the text, e.g. `{"mathtext.fontset": "stix"}` or `{"font.style": "italic"}`; an unknown key or an invalid value is refused |
| `TICK_FONTSIZE` | `8.0` | tick labels of the maps; base of the sizes that are `None` |
| `AXIS_LABEL_FONTSIZE` | `None` | axis titles; `None` = `TICK_FONTSIZE` |
| `TITLE_FONTSIZE`, `TITLE_FONTWEIGHT` | `None`, `"normal"` | figure title; `None` = `TICK_FONTSIZE + 3`. A title wider than the figure is broken into lines |
| `PANEL_TITLE_FONTSIZE` | `None` | panel titles (the text: `PANEL_TITLE`); `None` = `TICK_FONTSIZE + 1` |
| `LABEL_FONTSIZE`, `LABEL_FONTWEIGHT`, `LABEL_COLOR` | `6.0`, `"normal"`, `None` | site names: size [pt], weight, colour (any matplotlib colour, e.g. `"white"` on a dark relief; `None` = matplotlib's text colour, black). With `MAP_HALO` the names have an outline of `MAP_HALO_COLOR`; a warning says so if it is the colour of the names |
| `LEGEND_FONTSIZE` | `None` | legend; `None` = `TICK_FONTSIZE - 1` |
| `CBAR_LABEL_FONTSIZE`, `CBAR_TICK_FONTSIZE` | `None`, `None` | colour bar title and numbers; `None` = matplotlib's |
| `SCALEBAR_FONTSIZE` | `None` | scale bar; `None` = `TICK_FONTSIZE - 1` |
| `CREDIT_FONTSIZE` | `5.0` | DEM credit line |
| `MAP_HALO` | `False` | outline around the site names, the scale bar and the DEM credit (until 2026-11-27 always drawn) |
| `MAP_HALO_COLOR`, `MAP_HALO_WIDTH` | `"white"`, `1.5` | its colour and width [pt] (scale bar: 1 pt more) |
| `PROFILE_FONTSIZE`, `PROFILE_TICK_FONTSIZE` | `9.0`, `None` | texts of the profiles, see "Profiles and lines" |

---

## Layout of the pages

A map keeps its aspect ratio, so it fills the cell of a panel in one direction only; the rest
of the cell used to stay blank, and the repeated tick labels and axis titles, the two-line
panel titles and the colour bar added to the space between the maps. Two settings, both `True`
by default, take it out:

- `PANEL_SHARE_AXES`: with several panels the latitude labels are written on the left column
  and the longitude labels on the bottom row only (a panel without a panel below it keeps its
  longitude labels).
- `PANEL_FIT`: the figure is sized to its maps. `PANEL_SIZE` is the size it starts from; the
  maps then get the largest boxes of their aspect ratio that the panels hold, the blank strips
  between them are taken out (the compressed form of matplotlib's constrained layout, from
  matplotlib 3.6; with an older one the layout stays as it was), and the figure is the boxes
  plus what the texts, the gaps and the colour bar need. A tall map gives a narrow figure, a wide
  map a low one.

**Columns.** `PANEL_COLS` is the largest number of columns of a page. A page of fewer panels has fewer
columns (2 panels with `PANEL_COLS = 3` are 2 columns of one row, with no blank cell). With
`PANEL_COLS_ADAPT = True` (default) a page of more panels also gets only as many columns as the
same number of rows needs, so that the last row is not almost empty: the rows are those of
`PANEL_COLS` columns, `ceil(n / PANEL_COLS)`, the columns `ceil(n / rows)`.

| panels | `PANEL_COLS = 3` | `PANEL_COLS = 4` |
|---|---|---|
| 1 to 3 (4) | one row of n | one row of n |
| 4 | 2 x 2 (was 3 + 1) | 4 |
| 5 | 3 + 2 | 3 + 2 (was 4 + 1) |
| 6 | 3 x 2 | 3 x 2 (was 4 + 2) |
| 7 | 3 + 3 + 1 | 4 + 3 |
| 9 | 3 x 3 | 3 x 3 (was 4 + 4 + 1) |

A short last row (5 or 7 panels with `PANEL_COLS = 3`) is still short: the panel that has no panel below
it keeps its longitude labels (see `PANEL_SHARE_AXES`). `PANEL_COLS_ADAPT = False` gives `PANEL_COLS` columns
as before. A page is one figure of the pages of `PAGE_BY` (`PT_PAGE`, `DIM_PAGE`), so the number of
columns can differ from page to page.

The titles matter in one case: a panel title that is wider than its map (a tall or narrow map
with the long second title line) would run into the title of the next panel. The gap between
such panels is made as wide as the titles need (at least 0.1 inch between them), so for
narrow maps the title width, not the layout, sets the gap. The text of the panel titles is
`PANEL_TITLE`: with `"{head}"` (first line only) or `""` the gap of such maps shrinks (see
"Panel titles"). Texts that would reach out of the figure (the title, the title of the colour
bar) make the figure larger; margins that are larger than needed are cut off again.

The layout is also settled before a figure is saved (and while the colour bar is fitted to
`CBAR_LENGTH`). With fixed-aspect maps and a colour bar one layout pass is not final, and a
figure saved after one pass could have its lowest text (the longitude title) cut off at the
edge; this was so in the versions before 2026-12-19.

`PANEL_FIT = False` and `PANEL_SHARE_AXES = False` give the earlier geometry (figure =
`PANEL_SIZE` x panels, every panel labelled; with `PANEL_COLS_ADAPT = False` also the earlier number of columns), apart from the settled layout. The figure sizes
are then not those of the earlier versions for maps that are not of the shape of `PANEL_SIZE`;
the file names, the tables and the messages do not change.

---

## Panel titles

`PANEL_TITLE` is the text above each panel (size: `PANEL_TITLE_FONTSIZE`; the title of the whole
figure is `TITLE`). The default `"auto"` is what the script always wrote, two lines:

```
all bands | Z
global nRMS = 1.18 (median, M = 3), n = 1440
```

The first line is `<band> | <component>` (the label of the band for the dimensionality, the
phase tensor and the distortion maps); the second line is the global value of the measure
shown and the number of data (ensemble: its statistic and `M`, the number of members). `None`
or `""` writes no panel titles. Any other text is a template for `str.format`, as for `TITLE`:

| Field | Content |
|---|---|
| `{head}` | the first line of `"auto"` |
| `{sub}` | the second line of `"auto"` |
| `{band}`, `{comp}` | the band and the component of the panel (`{comp}` is empty for the maps that have none) |
| `{nrms}` | the global nRMS of the panel (`nan` for a map of another block) |
| `{n}` | the number of data of the panel |
| `{M}`, `{stat}` | members of an ensemble (1 for one run) and its statistic in words (`median`, `percentile 90`; empty for one run) |
| `{measure}` | the name of the measure shown: `nRMS`, `rMAE`, `phase tensor phi_min [deg]`, ... |
| `{value}` | its global value (`nan` for a map of classes) |

A new line is written `\n` (in a string of the CONFIG, or on the command line); format codes
work (`{nrms:.2f}`), a brace is written `{{` or `}}`. An unknown field or a wrong format code
stops the script before anything is drawn (return code 2) with the list of the fields.

```python
PANEL_TITLE = "auto"                          # as before
PANEL_TITLE = "{head}"                        # first line only
PANEL_TITLE = "{band} | {comp}, nRMS {nrms:.2f}"
PANEL_TITLE = "{head}\n{measure}: {value:.2f}"
PANEL_TITLE = ""                              # no panel titles
```

Command line: `--panel-title '{head}'`, `--panel-title ''`, `--panel-title '{band}\n{n}'`
(`\n` is turned into a new line).

**Narrow maps.** The second line is the long one: for a tall or narrow map it is wider than the
map and sets the gap between the panels. In the synthetic test ensemble with two panels
(figure height 4.9 in) the gap between the maps is

| Map box | `"auto"` | `"{head}"` | `""` |
|---|---|---|---|
| 0.08 x 0.14 degrees (tall) | 1.24 in | 0.28 in | 0.28 in |
| 0.05 x 0.14 degrees (narrow) | 1.80 in | 0.13 in | 0.13 in |
| default extent | 0.15 in | 0.15 in | 0.15 in |

The height of the figure stays that of `PANEL_SIZE`, so the space that is saved is shared by a
narrower figure and larger maps: the tall box gives a figure 5.94 in wide with `"auto"` and
5.65 in with `"{head}"` (maps 1.50 and 1.56 in wide); with the default extent (a map that is not
narrow) the maps grow into the free height and the figure becomes wider (9.64 in with `"auto"`,
9.97 in with `"{head}"`, 10.43 in without titles).

---

## Size of the colour bar

`CBAR_LENGTH` and `CBAR_WIDTH` [cm] fix what is drawn. The figure is laid out once without
drawing, the colour bar is made again with the length and the aspect ratio that this shows
are needed, and measured again (up to 6 passes; the size is held within 1 %, and a message says
if it is not reached). The title is set before, so the size is that of the finished figure,
also when the figure is saved.

- `CBAR_LENGTH` is the whole bar, with the extension triangles of a colour scale that has
  `NRMS_VMIN` / `NRMS_VMAX` inside the data; the coloured part alone is about 5 % (one
  triangle) or 9 % (two) shorter. It is cut to the panels if it is too long.
- `CBAR_WIDTH` is the thickness of the coloured part; without it, 1/20 of the length.
- Neither given: matplotlib's colour bar with `CBAR_SHRINK`, as before (no fit passes; the
  title is created before the bar. Compared once with the earlier script: the axes of the
  page have the same positions).

---

## Profiles and lines

`PROFILES` (cross-section lines) and `LINES` (faults, coast lines, caldera rims,
...) are lists of dicts in the CONFIG block; they are drawn on every map, on top
of the DEM and below the site icons.

```python
PROFILES = [
    dict(name="A-A'", start=(-16.83, 65.69, "A"), end=(-16.73, 65.73, "A'"),
         width_km=4.0, ticks_km=2.0, label="Section A"),
    dict(name="B-B'", center=(-16.78, 65.71), azimuth=90.0, length_km=6.0,
         width_km=1.0, ticks_km=1.0, color="tab:red"),
    dict(name="C-C'", file="gis/profile_c.txt", coords="utm", width_km=2.0),
    dict(name="D-D'", coords="utm", start=(405.0, 7291.8, "D"), end=(424.0, 7287.8, "D'"),
         width_km=4.0, ticks_km=5.0),                      # UTM km of the site.dat zone
]
LINES = [
    dict(label="Faults", file="gis/faults.txt", color="tab:red", ls="--"),
    dict(label="Caldera rim", file="gis/rim.geojson", color="tab:orange",
         fill="orange", alpha=0.15),
    dict(label="Coast", points=[(-16.9, 65.6), (-16.7, 65.65), (-16.5, 65.7)]),
]
```

**Profile keys** (exactly one way to give the geometry)

| Key | Meaning |
|---|---|
| `name` | name; the end labels follow from it (`"A-A'"` gives `A` and `A'`; a name without a hyphen `"P1"` gives `P1` and `P1'`); default `P1`, `P2`, ... |
| `points` | `[(a, b), ...]`, at least two different points (a polyline with bends is allowed) |
| `file` | text, GeoJSON, KML or KMZ file (see below); several parts in the file: the first one is the profile, with a warning |
| `start`, `end` | the two end points `(a, b)`, or `(a, b, "A")` with the label ("marker") of that end: `start=(x, y, "A")`, `end=(x, y, "A'")`. A third entry that is no text is ignored |
| `center`, `azimuth`, `length_km` | all three: centre `(a, b)`, direction in degrees clockwise from north (in the local km frame of the profile), length [km] |
| `coords` | `"lonlat"` (default), `"latlon"`, `"utm"` or `"model"` for `points`, `start`, `end`, `center` and a text `file` (see below) |
| `width_km` | width of the swath [km]; `0` / not given = no swath |
| `ticks_km` | spacing of the distance ticks along the profile [km] (a tick at 0, at every multiple, none at the end unless it is a multiple); at most 2000 ticks |
| `tick_labels` | `True` (default): the distance is written at every tick |
| `labels` | `False` = no end labels at all (also not the ones in `start` / `end`), or two texts `("A", "A'")`. The label of an end is, in this order: the text in `start` / `end`, `labels`, the half of `name` (see above) |
| `label` | legend text; without it the profile is not in the legend |
| style keys | `color`, `lw`, `ls`, `line_alpha`, `zorder`, `halo`, ... : see "Style" below |

**Line keys** (exactly one of `file`, `points`, `segments`)

| Key | Meaning |
|---|---|
| `label` | legend text; without it the line is not in the legend |
| `file` | text, GeoJSON, KML or KMZ file |
| `points` | one polyline `[(a, b), ...]` |
| `segments` | a list of polylines `[[(a, b), ...], ...]` |
| `coords` | as for the profiles (not for GeoJSON, KML, KMZ) |
| `closed` | `True` / `False` overrides the closing of all parts; default: a ring in a GeoJSON polygon or a KML `LinearRing`, or a text segment with equal first and last point (4 or more points) |
| `fill`, `alpha` | colour of the fill of closed parts and its opacity (default `LINE_FILL_ALPHA`); no fill without `fill` |
| style keys | `color`, `lw`, `ls`, `line_alpha`, `zorder`, `halo`, ... : see "Style" below |

**Style**

Every entry may set its own style. A key that is not given (or is `None`) takes
the setting of the CONFIG block, so one change there restyles all entries
without a key of their own. Aliases: `linewidth` = `lw`, `linestyle` = `ls`,
`ms` = `markersize`. A value that cannot work (colour, line style, symbol,
size, opacity, font weight) is refused before anything is read.

| Key (profile and line) | Setting `PROFILE_...` / `LINE_...` | Meaning |
|---|---|---|
| `color` | `COLOR` | colour |
| `lw` | `LW` | line width [pt] |
| `ls` | `LS` | `"-"`, `"--"`, `"-."`, `":"` or `(offset, (on, off, ...))` |
| `line_alpha` | `ALPHA` | opacity of the line |
| `zorder` | `ZORDER` | drawing order; the sites are at 5 |
| `halo`, `halo_color`, `halo_width` | `HALO`, `HALO_COLOR`, `HALO_WIDTH` | outline under the line (profiles: also under ticks and texts); width = how much wider than the line [pt] |
| `marker`, `markersize` | `MARKER`, `MARKER_SIZE` | symbol at every vertex; `None` = none |

| Key (profile only) | Setting | Meaning |
|---|---|---|
| `end_marker`, `end_marker_size` | `PROFILE_END_MARKER`, `PROFILE_END_MARKER_SIZE` | symbol at the two ends |
| `fontsize`, `fontweight` | `PROFILE_FONTSIZE`, `PROFILE_FONTWEIGHT` | end labels |
| `text_color` | `PROFILE_TEXT_COLOR` | end and distance labels; `None` = line colour |
| `label_offset` | `PROFILE_LABEL_OFFSET` | distance of an end label from the end [pt] |
| `tick_fontsize` | `PROFILE_TICK_FONTSIZE` | distance labels; `None` = end label size - 2 |
| `tick_length` | `PROFILE_TICK_LENGTH` | tick length as a fraction of the map width; `None` = 0.012 |
| `tick_lw` | `PROFILE_TICK_LW` | tick line width; `None` = 0.8 x `lw`, at least 0.8 |
| `swath_color`, `swath_alpha` | `PROFILE_SWATH_COLOR`, `PROFILE_SWATH_ALPHA` | swath; colour `None` = line colour |
| `mark_sites` | `PROFILE_MARK_SITES` | rings around the sites in the swath |
| `ring_size`, `ring_lw` | `PROFILE_RING_SIZE`, `PROFILE_RING_LW` | size of the rings (units of `SITE_SIZE`) and their line width [pt] |

```python
PROFILES = [
    dict(name="Vuache fault",
         start=(6.030869, 45.962166),      # (longitude, latitude)
         end=(6.115936, 45.910655),
         coords="lonlat", labels=False, label="Vuache fault",
         color="magenta", lw=3.0, ls="--", halo_width=2.0, zorder=5.5),   # on top of the sites
]
LINES = [dict(label="Faults", file="gis/faults.txt", color="tab:red", lw=2.0,
              marker="o", markersize=3.0)]
```

**Coordinates (`coords`)**

| Value | Meaning |
|---|---|
| `"lonlat"` | longitude, latitude in degrees (default) |
| `"latlon"` | latitude, longitude in degrees |
| `"utm"` | easting, northing in the UTM zone of `site.dat`: **km** when typed in the settings (`points`, `start`, `end`, `center`, `segments`), m in a text `file`. The zone and the hemisphere are found by comparing the easting / northing of the sites with their lat / lon (median distance of the best zone, at most 25 m; for the 100 Krafla sites 0.05 m). The transform is a Krueger series of 4th order on WGS84 (no `pyproj` needed) |
| `"model"` | x, y of the FEMTIC model: **km** when typed in the settings, m in a text `file` (as `site_x`, `site_y` of the results file); needs the sites assigned by position (`SITE_MATCH = "coords"`, or `"auto"` with site coordinates): the shift and the frame found there are used |

`"latlon"` and `"lonlat"` mean the same as the CRS tags of the slice scripts
(`femtic.py` of 2026-11-29).

**Units.** All geographic settings are in km, UTM coordinates too; coordinates read from
files (`site.dat`, the results file, text files of a profile or line) stay in
metres, as GIS programs and FEMTIC write them. A setting that looks like metres
(`"utm"`: easting above 2000 or northing above 20000; `"model"`: above 1000) is
refused; smaller values given in metres cannot be recognised and are read as km.

GeoJSON, KML and KMZ files are always lon, lat (as the formats say); `coords` is
ignored for them. Coordinates that are not on the globe (lat beyond 90, lon beyond
180) are refused: the usual cause is `lonlat` and `latlon` mixed up.

**Files**

- Text: two numbers per line (the first two columns; separated by spaces, commas
  or semicolons); a line that starts with `>` (GMT multi-segment) or a blank line
  ends a segment; `#` and `%` start comments; lines that are no numbers are
  skipped; segments of one point are dropped.
- GeoJSON (`.geojson`, `.json`): FeatureCollection, Feature, a geometry or a
  GeometryCollection; LineString, MultiLineString, Polygon (all rings, also the
  holes) and MultiPolygon are drawn, points are ignored.
- KML / KMZ (`.kml`, `.kmz`; in a KMZ the `doc.kml`, else the first `.kml`):
  every LineString and LinearRing (also the ones in a Polygon).
- Shapefiles are not read; convert them to GeoJSON (`ogr2ogr -f GeoJSON`).

**Swath and the sites**

With `width_km > 0` the swath is the strip of this width around the profile
(a polyline with bends: rectangles along the segments, round joins at the inner
vertices, no caps at the ends). A site is in the swath if its distance to the
profile is at most `width_km / 2` and its projection is not beyond the ends of the
profile (10 m tolerance). The sites in the swath are marked by a ring on the map
(`PROFILE_MARK_SITES`) and listed in `_profile_sites.csv`:

| Column | Meaning |
|---|---|
| `along_km` | distance along the profile from its start to the foot of the site |
| `offset_km` | signed distance across the profile; positive to the **right** of the direction start -> end |
| nRMS | one column per selection (as in `_nrms.csv`), empty without data |

Distances are flat-earth km on a sphere (R = 6371.0088 km; the scale of the map)
around the mean position of the profile; east-west they are about 0.3 % shorter
than on the WGS84 ellipsoid at mid latitudes. Use profiles of up to a few 100 km.

**Cut at the map box (`OVERLAY_CUT_MARGIN_KM`)**

Profiles and lines are cut at the map box (the extent of `MAP_EXTENT_MODE`, e.g. `MAP_BOX`),
made smaller by `OVERLAY_CUT_MARGIN_KM` (default **1 km**) on every side, so that both
ends of a cut profile lie inside the map, at least the margin from its edge (`None` = not cut;
the edge of the map hides what is outside, as before). For a profile cut this way:

- the line, the swath (flat at the cut) and the rings stop there; the end labels, and the
  end markers of `PROFILE_END_MARKER`, stand at the ends of what is shown;
- the ticks and their distances stay those of the whole profile, counted from its real start
  (a map that starts 7 km along the profile shows the ticks 10, 15, ...);
- a profile that leaves the box and comes back is shown in parts; one that is outside is not drawn
  (the warning names it); one that is inside is drawn as before;
- `_profiles.csv` and `_profile_sites.csv` still describe the whole profile and all its sites
  (also the ones outside the map); the console says how much was left:
  `profile 'A-A'' is cut at the map box (margin 1 km): 14.2 of 19.4 km are shown.`

Lines are cut in the same way (the outline of a polygon as a polyline, its fill as a
polygon). A margin larger than half the map is a warning, and nothing is cut. With
`MAP_EXTENT_MODE = "sites"` the map box is the box of the sites plus the map margin
(`MAP_MARGIN_FRAC`, `MAP_MARGIN_MIN_KM`), and **it does not depend on the profiles and lines**
(`MAP_INCLUDE_PROFILES = False`, the default): what goes beyond the box is cut at the box
made smaller by `OVERLAY_CUT_MARGIN_KM`. With `MAP_INCLUDE_PROFILES = True` the box is made
large enough for the profiles instead (a profile is then cut only if the map margin is
smaller than `OVERLAY_CUT_MARGIN_KM`); lines never change the box. The cut always refers to
the box that is drawn, whatever `MAP_EXTENT_MODE` is.

**Errors**

- A key that does not exist, a geometry given in two ways, a number that cannot
  be (a negative width, an azimuth that is no number), `coords` or `LEGEND_LOC`
  not in the list: `ValueError` from `settings()` (return code 2 on the command
  line), before anything is read.
- A problem with the data (a file that cannot be read or has no line, coordinates
  out of range, `"utm"` or `"model"` without a zone or frame, fewer than two
  different points): a warning and the profile or line is left out; with
  `OVERLAY_STRICT = True` the script stops with return code 1 before any output.
- A profile or line that lies outside the map is not drawn; the warning names it
  and gives its range of longitude and latitude and that of the map. If it would
  be on the map with the two exchanged, the message says so: check `coords`.

**Settings**

| Setting | Default | Meaning |
|---|---|---|
| `PROFILES`, `LINES` | `[]`, `[]` | lists of dicts, see above |
| `PROFILE_COLOR`, `PROFILE_LW`, `PROFILE_LS`, `PROFILE_ALPHA` | `"black"`, `1.8`, `"-"`, `1.0` | profile line |
| `PROFILE_ZORDER` | `4.0` | the sites are at 5 |
| `PROFILE_HALO`, `PROFILE_HALO_COLOR`, `PROFILE_HALO_WIDTH` | `False`, `"white"`, `1.6` | outline under line, ticks and texts |
| `PROFILE_MARKER`, `PROFILE_MARKER_SIZE` | `None`, `4.0` | symbol at every vertex |
| `PROFILE_END_MARKER`, `PROFILE_END_MARKER_SIZE` | `None`, `6.0` | a matplotlib marker (`"o"`, `"s"`, `"D"`, `"^"`, ...) at the two ends of every profile (of the part that is shown); `None` = none |
| `PROFILE_FONTSIZE`, `PROFILE_FONTWEIGHT` | `9.0`, `"bold"` | end labels |
| `PROFILE_TEXT_COLOR`, `PROFILE_LABEL_OFFSET` | `None`, `10.0` | colour of the labels; offset of the end labels [pt] |
| `PROFILE_TICK_FONTSIZE`, `PROFILE_TICK_LENGTH`, `PROFILE_TICK_LW` | `None`, `None`, `None` | distance labels and ticks, see "Style" |
| `PROFILE_SWATH_COLOR`, `PROFILE_SWATH_ALPHA` | `None`, `0.15` | swath (one patch, so the overlap at the bends is not darker) |
| `PROFILE_MARK_SITES` | `False` | rings around the sites in the swath |
| `PROFILE_RING_SIZE`, `PROFILE_RING_LW` | `1.9`, `1.0` | these rings |
| `LINE_COLOR`, `LINE_LW`, `LINE_LS`, `LINE_ALPHA` | `"tab:green"`, `1.2`, `"-"`, `1.0` | lines |
| `LINE_ZORDER` | `3.0` | the sites are at 5 |
| `LINE_HALO`, `LINE_HALO_COLOR`, `LINE_HALO_WIDTH` | `False`, `"white"`, `1.6` | outline under the lines |
| `LINE_MARKER`, `LINE_MARKER_SIZE`, `LINE_FILL_ALPHA` | `None`, `4.0`, `0.25` | symbol at every vertex; opacity of a fill |
| `OVERLAY_CUT_MARGIN_KM` | `1.0` | profiles and lines are cut at the map box made smaller by this [km] on every side; `None` = not cut; see "Cut at the map box" |
| `MAP_INCLUDE_PROFILES` | `False` | `MAP_EXTENT_MODE = "sites"`: `False` = the box of the map does not depend on the profiles, they are cut at it (`OVERLAY_CUT_MARGIN_KM`); `True` = the box includes the profiles (with the margin) |
| `OVERLAY_STRICT` | `False` | `True`: a profile, line, group of markers or text that cannot be made stops the script |
| `LEGEND_LOC` | `"upper left"` | legend (icon "no data" and the labelled profiles, lines and markers that are drawn in the first panel) in the first panel of a page: a matplotlib `loc` string, `None` = no legend |
| `MARKERS`, `MARKER_*`, `MAP_INCLUDE_MARKERS` | | markers, see "Markers" |
| `TEXTS`, `TEXT_*` | | texts, see "Texts" |
| `PROFILE_PANELS`, `LINE_PANELS`, `MARKER_PANELS`, `TEXT_PANELS` | `"all"` | on which panels, see "Panels" |

Command line: `--profile NAME LON1 LAT1 LON2 LAT2` (repeatable; lon / lat),
`--line FILE` (repeatable; the label is the file name) and `--marker FILE`
(repeatable; a file of points in lon / lat, the label is the file name) are added to
`PROFILES`, `LINES` and `MARKERS` of the script; `--no-overlays` ignores these three lists and `TEXTS`
(and cannot be combined with the three options). Texts have no option: they need a text, a position and a
style, which belong in `TEXTS`.

---

## Markers

`MARKERS` puts symbols on the maps: boreholes, warm springs, gravity stations, any
point. It is a list of dicts in the CONFIG block like `PROFILES` and `LINES`; **one dict is
one group of points** that share a symbol and one legend entry. A group is drawn above the
sites (`MARKER_ZORDER = 5.5`), the names of its points beside the symbols.

```python
MARKERS = [
    dict(label="Boreholes", coords="utm", marker="s", markersize=7,
         color="black", edgecolor="white",
         points=[(405.2, 7291.8, "BH-1"), (410.0, 7288.1, "BH-2")]),          # UTM km
    dict(label="Warm springs", coords="latlon", marker="^", markersize=9,
         color="orangered", points=[(45.9021, 6.1234, "Source A"),
                                    (45.8750, 6.2010, "Source B")]),           # lat, lon
    dict(label="Model points", coords="model", marker="*", markersize=12,
         color="gold", points=[(12.0, -4.5, "M1")]),                           # model x, y in km
    dict(label="Wells (file)", file="gis/wells.csv", coords="utm",
         marker="D", color="cyan", names=False),                               # a b name, in m
]
```

| Key | Meaning |
|---|---|
| `label` | legend text; without it the group is not in the legend |
| `points` | `[(a, b), (a, b, "name"), ...]`: the positions, read as `coords` says; the third entry is the name |
| `file` | instead of `points`: a text / CSV file or GeoJSON (see below) |
| `coords` | `"lonlat"` (default), `"latlon"`, `"utm"` or `"model"`, exactly as for `PROFILES` and `LINES` (see "Coordinates"): **km** for `"utm"` / `"model"` in `points`, m in a text `file`; GeoJSON is always lon, lat |

Exactly one of `points` and `file`.

**Style keys.** Every key may be left out: the setting of the same meaning is used, so one
change in the CONFIG block restyles all groups without a key of their own. A value that cannot
work (colour, symbol, size, opacity, font weight, offset) is refused before anything is read.
Aliases: `ms` = `markersize`, `mec` = `edgecolor`, `mew` = `edge_lw`, `c` = `color`.

| Key | Setting | Meaning |
|---|---|---|
| `marker` | `MARKER_SYMBOL` (`"o"`) | any matplotlib marker: `"o"`, `"s"`, `"^"`, `"v"`, `"D"`, `"*"`, `"P"`, `"X"`, `"x"`, `"+"`, ... A symbol that is not filled (`"x"`, `"+"`, `"1"`, ...) is drawn in `color`, with a line of at least 1.5 pt |
| `markersize` | `MARKER_SIZE` (`7.0`) | size [pt] |
| `color` | `MARKER_COLOR` (`"tab:red"`) | fill |
| `edgecolor`, `edge_lw` | `MARKER_EDGECOLOR` (`"black"`), `MARKER_EDGE_LW` (`0.8`) | outline of the symbol, colour and width [pt] |
| `alpha` | `MARKER_ALPHA` (`1.0`) | opacity |
| `zorder` | `MARKER_ZORDER` (`5.5`) | drawing order; the sites are at 5, their names at 6; the names of the markers are 1 above their symbols |
| `names` | `MARKER_NAMES` (`True`) | write the names of the points (the third entry, the name column of a file) beside the symbols; points without a name get no text |
| `fontsize`, `fontweight` | `MARKER_FONTSIZE` (`6.0`), `MARKER_FONTWEIGHT` (`"normal"`) | names |
| `text_color` | `MARKER_TEXT_COLOR` (`None`) | `None` = `color`, or `edgecolor` if the fill is light (e.g. `"gold"`, `"cyan"`, `"white"`) |
| `text_offset` | `MARKER_TEXT_OFFSET` (`(5.0, 5.0)`) | `(dx, dy)` [pt] of the name from the point; the text is left of / right of / below / above the point as the signs say, centred where one is `0` |
| `halo`, `halo_color`, `halo_width` | `MARKER_HALO` (`False`), `MARKER_HALO_COLOR` (`"white"`), `MARKER_HALO_WIDTH` (`2.0`) | outline of the names [pt] |

**Files.** Text or CSV: one point per line, `a b [name]` separated by blanks, or
`a,b,name` separated by commas, semicolons or tabs (further columns are ignored);
empty lines and lines that start with `#` or `>` are skipped, and so is a header line at
the top (no numbers in the first two columns). GeoJSON (`.geojson`, `.json`): `Point` and
`MultiPoint` geometries, in features or not; the name is the property `name`, `label` or
`id` (all points of a feature have it); other geometries are ignored. A text file is read in
the `coords` of its entry, in m for `"utm"` / `"model"`; GeoJSON is always lon / lat. Shapefiles
and KML are not read (`ogr2ogr -f GeoJSON`).

**Model coordinates.** `"model"` (x, y of the FEMTIC model, as `site_x`, `site_y` of the
results file) needs the sites assigned by position, as for profiles; in the map of the sites
(block `"sites"`) the frame and the shift come from the first run used. With the site ids
assigned by number (`SITE_MATCH = "id"`) the group is left out with a warning.

**Check.** `<OUTPUT_BASENAME>_markers.csv` lists every point as it is on the map: `group`,
`name`, `lon`, `lat` and, where the sites allow it, `easting_m`, `northing_m` (UTM of the
zone of `site.dat`) and `model_x_m`, `model_y_m`. Giving the same place as `"lonlat"`,
`"latlon"`, `"utm"` and `"model"` gives the same row (tested to 1e-6 degree).

**Outside the map.** Only the points inside the map box are drawn (no cut margin as for
lines). A group with points outside is named in a warning with the first five names; a group
completely outside gets the same message as a line (its range, the map's range, a note if
`"lonlat"` and `"latlon"` look mixed up). `MAP_INCLUDE_MARKERS = True` makes the box of the
map large enough for the markers (`MAP_EXTENT_MODE = "sites"`; with `"box"` or `"center"` the
box is yours and unchanged).

**Errors.** As for profiles and lines: a key that does not exist, both or neither of `points`
and `file`, a point that is not `(a, b)` or `(a, b, "name")`, numbers that are not finite,
`"utm"` / `"model"` values that look like metres, or a value that cannot work are a
`ValueError` from `settings()` (return code 2). A file that cannot be read or has no point, or
`"model"` without a frame, is a warning and the group is left out (`OVERLAY_STRICT = True`:
the script stops with return code 1).

---

## Texts

`TEXTS` writes text on the maps: names of places, faults, the lake, rock units, a
remark. It works like `MARKERS`: a list of dicts in the CONFIG block, coordinates in
`lonlat` / `latlon` / `utm` / `model`, every property a key of the dict. The text is
drawn above the markers (`TEXT_ZORDER = 6.6`).

```python
TEXTS = [
    dict(text="Lac d'Annecy", at=(6.17, 45.85), coords="lonlat",
         rotation=60, fontsize=11, fontstyle="italic", color="navy"),       # one text
    dict(coords="latlon", fontsize=7,
         points=[(45.8992, 6.1294, "Annecy"), (45.9383, 6.0883, "Epagny", 20)]),   # a group; 20 = its rotation
    dict(text="Fault of the Vuache", at=(2.0, -3.0), coords="model", rotation=-55,
         halo=True, panels="first"),                                          # model x, y in km; first map only
    dict(file="gis/names.txt", coords="utm", fontsize=7, color="dimgray"),    # a b text, in m
]
```

| Key | Meaning |
|---|---|
| `text`, `at` | one text at one position `at = (a, b)`; `text` must not be empty |
| `points` | several texts of one style: `[(a, b, "text"), (a, b, "text", rotation), ...]`; the fourth entry is the rotation of that text |
| `file` | instead of `at` / `points`: a text / CSV / GeoJSON file as for markers (see "Markers"); **the name is the text**, a point without a name is skipped |
| `coords` | `"lonlat"` (default), `"latlon"`, `"utm"` or `"model"` as for markers: **km** for `"utm"` / `"model"` in the settings, m in a text `file`; GeoJSON is lon, lat |

Exactly one of `at` (with `text`), `points` and `file`; `text` goes only with `at`.

| Key | Setting | Meaning |
|---|---|---|
| `rotation` (`rot`) | `TEXT_ROTATION` (`0.0`) | [deg] counter-clockwise **as seen on the figure** (not relative to north), about the position of the text; a rotation in `points` wins |
| `ha`, `va` | `TEXT_HA`, `TEXT_VA` (`"center"`) | which point of the text lies at the position: `"left"` / `"center"` / `"right"`, `"bottom"` / `"center"` / `"top"` / `"baseline"`. The text turns about this point |
| `fontsize` (`size`) | `TEXT_FONTSIZE` (`8.0`) | [pt] |
| `fontweight` (`weight`), `fontstyle` | `TEXT_FONTWEIGHT` (`"normal"`), `TEXT_FONTSTYLE` (`"normal"`) | `fontstyle`: `"normal"`, `"italic"`, `"oblique"` |
| `color` (`c`), `alpha` | `TEXT_COLOR` (`"black"`), `TEXT_ALPHA` (`1.0`) | |
| `halo`, `halo_color`, `halo_width` | `TEXT_HALO` (`False`), `TEXT_HALO_COLOR` (`"white"`), `TEXT_HALO_WIDTH` (`2.0`) | outline of the letters [pt], readable on a coloured map |
| `box_color`, `box_alpha` | `TEXT_BOX_COLOR` (`None`), `TEXT_BOX_ALPHA` (`0.8`) | a box behind the text; `None` = no box |
| `zorder` | `TEXT_ZORDER` (`6.6`) | drawing order |
| `panels` | `TEXT_PANELS` (`"all"`) | see "Panels" |

A key that is not given takes the setting of the same meaning; a value that cannot work (colour,
`ha`, `fontstyle`, ...) is refused before anything is read (return code 2), as for markers.

**Outside the map.** Only the texts whose position is inside the map box are drawn; a text
partly outside the box is cut at the frame of the map. A group with texts outside is named in a
warning with the first five of them; an entry completely outside gets the message of a line (its
range, the map's range, a note if `"lonlat"` and `"latlon"` look mixed up). Texts do not widen the box
of the map (there is no `MAP_INCLUDE_TEXTS`), and no table is written. A file that cannot be read, or
that holds no point with a text, leaves the entry out with a warning (`OVERLAY_STRICT = True`: the
script stops with return code 1).

**Not in the legend.** A text has no legend entry; write it on the map.

---

## Panels

A figure of the maps of results has one panel (map) per selection of the page. Profiles, lines,
markers and texts are drawn on **every** panel by default. For a figure with six maps of the same
area it is often enough to show the boreholes, the names and the legend once, in the first map.
Every entry of `PROFILES`, `LINES`, `MARKERS` and `TEXTS` has the key `panels`; the settings
`PROFILE_PANELS`, `LINE_PANELS`, `MARKER_PANELS` and `TEXT_PANELS` (default `"all"`) are used
for an entry without it.

| `panels` | Drawn on |
|---|---|
| `"all"` (default) | every panel |
| `"first"`, `"last"` | the first / the last panel of the figure |
| `1`, `2`, ... | the panel with this number, counted row by row from 1 |
| `-1`, `-2`, ... | counted from the end: -1 = last, -2 = last but one |
| `["first", 3]`, `[1, -1]` | a list of these |

```python
MARKER_PANELS = "first"                       # all markers in the first map only
TEXTS = [
    dict(text="Lac d'Annecy", at=(6.17, 45.85), rotation=60, panels="all"),          # exception: every map
    dict(text="A", at=(6.10, 45.90), panels=[1, -1]),                                # first and last
]
MARKERS = [dict(label="Boreholes", points=[(6.0534, 45.9257, "SV 108")], coords="lonlat",
                panels="all")]                                                        # exception: every map
```

A panel number that a figure does not have is not an error (the entry is drawn on the panels
that exist; a figure of one panel has only panel 1 = first = last); `0`, words other than
`"all"`, `"first"`, `"last"`, and empty lists are refused (return code 2). **The legend is in the
first panel and lists what is drawn there**: markers with `panels="last"` are not in it.
The map of the sites (block `"sites"`) is one panel: `"first"` is that one and `"all"` the same.

---

## DEM source

The DEM routines (tiles, download and cache, readers, mosaic, shading, credit)
are in `modules/util.py` and can be used by other scripts; see
"Digital elevation models (DEM)" in `modules/util_readme.md`. The settings
below are those of this script.

| `DEM_SOURCE` | Data | Tiles | Needs |
|---|---|---|---|
| `"copernicus30"` (default) | Copernicus DEM GLO-30, 1 arc second (30 m) | GeoTIFF (COG), bucket `copernicus-dem-30m` | `rasterio` |
| `"copernicus90"` | Copernicus DEM GLO-90, 3 arc seconds (90 m) | GeoTIFF (COG), bucket `copernicus-dem-90m` | `rasterio` |
| `"skadi"` | AWS Terrain Tiles (Mapzen), a composite | `.hgt.gz` | numpy only |
| `"tiles"` | your own | `.tif` or `.hgt` files, URL or path pattern | `rasterio` for `.tif` |
| `"file"` | one file | `.tif`, `.npz`, `.hgt` | `rasterio` for `.tif` |

- **Copernicus DEM** (ESA, based on TanDEM-X; the open data on AWS need no key and
  no login): 1 x 1 degree tiles,
  `https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N65_00_W017_00_DEM/Copernicus_DSM_COG_10_N65_00_W017_00_DEM.tif`
  (GLO-90: `copernicus-dem-90m`, `Copernicus_DSM_COG_30_...`). It is a **surface
  model** (buildings, vegetation) with heights above the **EGM2008 geoid**; for a
  hillshade this does not matter, but do not take the heights as ellipsoidal or as
  a bare-earth terrain. The GLO-30 tiles have fewer pixels in longitude at high
  latitudes (e.g. 1800 at 60 - 70 N); the script takes the pixel size from the
  file. There are **no tiles over the open ocean** (the server answers 403 / 404:
  the map gets `DEM_FILL_MISSING` there), and a few tiles of some countries are
  not public in GLO-30 (they are reported as failed or missing; use GLO-90 there).
- **The credit** the licence asks for is the default `DEM_CREDIT`: "produced using
  Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space
  GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights
  reserved" (WorldDEM-90 for GLO-90). Check the licence for your use.
- **"skadi"** (the former `"srtm"`): the AWS Terrain Tiles,
  `https://s3.amazonaws.com/elevation-tiles-prod/skadi/N37/N37W105.hgt.gz`, in the SRTM `.hgt`
  format. They are a **composite** of several elevation data sets (SRTM between
  about 60 N and 56 S, other sources at high latitudes, e.g. Iceland), not one model;
  the tile provider asks for attribution of the underlying sources (see
  https://registry.opendata.aws/terrain-tiles). Use it when `rasterio` is not
  installed.
- **How the tiles are read**: a tile of a URL is downloaded whole into
  `DEM_CACHE_DIR` (a `.part` file, then renamed; the file name is the last part of
  the URL) and never downloaded again; a GeoTIFF tile is then read with `rasterio`,
  only the window inside the map (plus a margin of two pixels), averaged down to
  about `DEM_MAX_PIXELS` pixels per side. A GLO-30 tile is roughly 4 - 40 MB. A
  cached file that cannot be read is downloaded again once. A path pattern
  (`"tiles"`, or `DEM_URL_TEMPLATE` with a path) is used as it is, nothing is copied.
  A raster in a projected coordinate system (a national DEM in UTM) is warped to
  lon / lat first (`WarpedVRT`); a rotated raster is refused.
- **Windows of several tiles** are put on one grid with the coarsest pixel size of
  the windows (nearest pixel); the ocean tiles are added as `DEM_FILL_MISSING`
  over the map and a margin of three pixels, not over the whole tile.
- A missing tile (HTTP 403 / 404 = ocean) is filled with `DEM_FILL_MISSING`; any
  other failure, an unreadable tile or no `rasterio` gives a warning and a map
  without relief (`DEM_STRICT = True`: an error). If all tiles are missing there is
  no DEM (a warning), so a wrong URL cannot give a flat sea-level map.
- The relief is a hillshade (`matplotlib.colors.LightSource`, spacing in metres from
  the pixel size in degrees); the map is limited to `DEM_MAX_TILES` tiles. Extents
  that cross the antimeridian are not supported.

### Examples: Copernicus GLO-30

In the CONFIG block of the script (`rasterio` has to be installed; the tiles of the
map are downloaded once; a map inside one degree square needs one tile, e.g. N65 W017):

```python
DEM_SOURCE = "copernicus30"                      # the default
DEM_CACHE_DIR = "/data/dem_cache"                # a cache shared by all runs and maps
DEM_STYLE = "terrain"; DEM_CMAP = "gist_earth"   # colour + shading instead of the grey hillshade
DEM_MAX_PIXELS = 2400                            # finer relief of a small map (default 1600)
```

Offline, with tiles that are already on the disk. Put the files under their original
names into `DEM_CACHE_DIR` (e.g. `Copernicus_DSM_COG_10_N65_00_W017_00_DEM.tif`) and stop the
download:

```python
DEM_SOURCE = "copernicus30"
DEM_DOWNLOAD = False
DEM_CACHE_DIR = "/data/dem_cache"
```

Tiles under other names or in another folder (a path pattern is used as it is, nothing
is copied; `{NS}{lat:02d}` is N65, `{EW}{lon:03d}` is W017):

```python
DEM_SOURCE = "tiles"
DEM_URL_TEMPLATE = "/data/cop30/Copernicus_DSM_COG_10_{NS}{lat:02d}_00_{EW}{lon:03d}_00_DEM.tif"
```

A mirror of the bucket, same file names: `DEM_SOURCE = "copernicus30"` with
`DEM_URL_TEMPLATE = "https://mirror.example.org/cop30/{name}.tif"`.

One GeoTIFF that you cut out yourself (e.g. `gdal_translate -projwin -17.3 65.9 -16.2 65.3 in.vrt krafla_cop30.tif`):

```python
DEM_SOURCE = "file"
DEM_FILE = "/data/krafla_cop30.tif"
```

From Python, without editing the script:

```python
import femtic_plot_sitemap as sm
cfg = sm.settings("/data/krafla/krafla_rto_26", DEM_SOURCE="copernicus30",
                  DEM_CACHE_DIR="/data/dem_cache", DEM_STYLE="terrain")
sm.run(cfg)
```

Sources: Registry of Open Data on AWS, "Copernicus Digital Elevation Model (DEM)"
(https://registry.opendata.aws/copernicus-dem/); "Terrain Tiles"
(https://registry.opendata.aws/terrain-tiles; Mapzen, "Terrain Tiles v1.1 Update",
the S3 path `elevation-tiles-prod/skadi/{N|S}{y}/{N|S}{y}{E|W}{x}.hgt.gz`).

References:

Copernicus GLO-30 Digital Elevation Model, data record of OpenTopography:
doi:10.5069/G9028PQB (data: ESA, DLR, Airbus Defence and Space).

Farr, T. G., Rosen, P. A., Caro, E., Crippen, R., Duren, R., Hensley, S., Kobrick,
M., Paller, M., Rodriguez, E., Roth, L., Seal, D., Shaffer, S., Shimada, J.,
Umland, J., Werner, M., Oskin, M., Burbank, D., Alsdorf, D. (2007): The Shuttle
Radar Topography Mission. Reviews of Geophysics 45, RG2004.
doi:10.1029/2005RG000183

---

## Image as basemap

A georeferenced image can be the basemap in place of the shaded relief of the DEM: a geological map,
an air photo, a scanned map. Set `BASEMAP_IMAGE` (or use `--basemap-image FILE`); the sites, the
profiles and all other things are drawn on top as before.

```python
BASEMAP_IMAGE = "annecy_geol50.tif"        # relative to WORK_DIR; None = the DEM relief as before
BASEMAP_IMAGE_CREDIT = "Geology: BRGM, 1:50 000 harmonised map (SCAN_H_GEOL50)"
```

The file can be the one that a WMS export makes, e.g. the harmonised 1:50 000 geological map of BRGM
(`SCAN_H_GEOL50`):

```python
from osgeo import gdal
SRC = ("WMS:https://geoservices.brgm.fr/geologie?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
       "&LAYERS=SCAN_H_GEOL50&SRS=EPSG:4326&FORMAT=image/png&BBOX=6.00,45.75,6.35,46.00")
gdal.Translate("annecy_geol50.tif", SRC, format="GTiff", width=2100, height=1500)
```

What is read: the first image of a GeoTIFF with grey, palette, RGB or RGBA pixels (8 or 16 bit). The
georeferencing comes from the GeoTIFF tags of the file itself (pixel size, corner, coordinate system),
read with `tifffile` (Pillow if `tifffile` is missing or cannot decode the file, e.g. an LZW compression
without `imagecodecs`): no GDAL and no `rasterio` is needed. The image has to be north-up. A rotated image, one that is
georeferenced by control points, one without a coordinate system or with a projected system without an
EPSG code is refused with a message that suggests `gdalwarp`; a one-band image of numbers (an elevation
model: float or 16 bit integers) is refused with the hint to use it as `DEM_FILE`.

| Coordinate system of the image | What is done |
|---|---|
| Geographic (EPSG:4326, 4258, ...: degrees) | used as it is; differences between the datums (about a metre) are ignored |
| Projected (Lambert-93 EPSG:2154, UTM, ...) | warped to lon / lat, with the resolution of the image (needs `pyproj`) |

Only the part of the image that the map needs (and two pixels more) is used. A part that has more than
`BASEMAP_IMAGE_MAX_PIXELS` pixels per side is reduced to that (averaged; images with a palette keep the
colours of the palette), so that the figures stay small: every panel of a PDF carries its own copy of the image.
The image is read as a whole; for a very large image cut out the area first
(`gdal_translate -projwin lon_min lat_max lon_max lat_min in.tif out.tif`).

- **The DEM** is not loaded when there is an image (no download, no `DEM_CREDIT`). `BASEMAP_IMAGE_DEM = True`
  draws the shaded DEM below the image; together with `BASEMAP_IMAGE_ALPHA = 0.6` the relief shows through
  the geology. `DEM_SOURCE = "none"` with `BASEMAP_IMAGE_DEM = True` is refused.
- **Transparency**: an alpha band of the image is respected, and so is the area outside the image if the map
  is larger than the image (left blank). A white background that the server painted (a WMS without
  `TRANSPARENT=TRUE`) stays white.
- **Wrong or missing files**: a file that does not exist, or is no `.tif` / `.tiff`, stops the run before anything
  is drawn (return code 2). A file that cannot be read, a projected image without `pyproj` or an image
  that does not cover the map gives a warning (with the area the image covers) and the maps are made without
  basemap; an image that covers only part of the map says how much (below 98 %).
- **The credit** line is `BASEMAP_IMAGE_CREDIT`; nothing is added automatically: check the terms of the map
  you use and name the source as they ask.

Use from Python (`read_geotiff_image` and `image_for_map` are in `util`, `load_basemap` is in the script):

```python
import femtic_plot_sitemap as sm
cfg = sm.settings("/data/annecy", BASEMAP_IMAGE="annecy_geol50.tif", BASEMAP_IMAGE_ALPHA=0.8)
sm.run(cfg)
```

---

## Output

In `OUTPUT_DIR` (default `WORK_DIR/sitemap`):

| File | Content |
|---|---|
| `<OUTPUT_BASENAME>_<NRMS_FILE_TAG>_<page>.<fmt>` | figure of a page of the nRMS maps. The page is the band for `PAGE_BY = "band"`: `b00_all_bands`, `b01_0.001_-_0.01_s`, ... (`b` + the number of the band in `BANDS`, 0 = the first, then its label); the component for `"component"`: `c00_all`, `c01_T`; `all` for `"all"`; `b00_c00` for `"none"`. Without a tag (`NRMS_FILE_TAG = ""`) the name is `<OUTPUT_BASENAME>_<page>.<fmt>` |
| `<OUTPUT_BASENAME>_nrms.csv` | nRMS per site (rows: name, lat, lon, site ids; columns: `band \| components`); for an ensemble the statistic `ENS_STAT` over the members |
| `<OUTPUT_BASENAME>_n.csv` | number of values per site and selection (ensemble: median of the members) |
| `<OUTPUT_BASENAME>_summary.txt` | per selection: n, global nRMS, number of sites, min / median / max of the site values, values of rows without a site; ensemble: also the number of members `M` and the smallest and largest global nRMS of a member (`m_min`, `m_max`), and a header with the members found / used / above the limit / not readable and the iterations |
| `<OUTPUT_BASENAME>_members.csv` | (more than one member found) one row per member in the order found: `member`, `path` (the results file), `iteration`, `nrms` (of the iteration), `used` (1 / 0), `note` (why not used), then the global nRMS of the member for every selection |
| `<OUTPUT_BASENAME>_ens_stats.csv` | (ensemble) for every selection and site: `M`, mean, median, std, min, max of the member nRMS |
| `<OUTPUT_BASENAME>_profiles.csv` | (profiles) one row per profile: `profile`, `vertices`, `length_km`, `width_km`, `n_sites` (in the swath), `lon_start`, `lat_start`, `lon_end`, `lat_end`, `source` (how the profile was given) |
| `<OUTPUT_BASENAME>_profile_sites.csv` | (profiles with a swath) the sites in the swath, sorted by `along_km` for every profile: `profile`, `site`, `lat`, `lon`, `along_km`, `offset_km`, then the nRMS for every selection |

With the block `"sites"` (see "Sites"):

| File | Content |
|---|---|
| `<OUTPUT_BASENAME>_sites.<fmt>` | the map of the sites |
| `<OUTPUT_BASENAME>_sites.csv` | one row per site: `site`, `lat`, `lon`, `elev_m`, `easting_m`, `northing_m`, `source` |
| `<OUTPUT_BASENAME>_profiles.csv`, `_profile_sites.csv` | (profiles) as above, without the nRMS columns if the sites map is the only one made; otherwise those of the maps of the results |

Further files with other `SITE_MEASURES` (`<m>` = the measure):

| File | Content |
|---|---|
| `<OUTPUT_BASENAME>_<m>_<tag>.<fmt>` | maps of the fit measure `<m>` (the nRMS maps are named by `NRMS_FILE_TAG`, `misfit` by default) |
| `<OUTPUT_BASENAME>_<m>.csv`, `_<m>_ens_stats.csv` | as `_nrms.csv` and `_ens_stats.csv` |
| `<OUTPUT_BASENAME>_distortion.<fmt>`, `_distortion.csv` | distortion map; table with `site`, `lat`, `lon`, `site_ids`, `distortion` and, single run, `cp_xx`, `cp_xy`, `cp_yx`, `cp_yy`, `fixed`; ensemble, `M`, `mean`, `median`, `std`, `min`, `max`, `n_fixed` |

`_nrms.csv`, `_n.csv` and the nRMS part of the summary are written whatever
`SITE_MEASURES` is; `_members.csv` lists the nRMS only. `_profile_sites.csv` gets
extra columns `<m> | band | components` and `distortion`, and `pt <colour> | band`
(classes as codes) for the phase tensor maps.

With dimensionality measures:

| File | Content |
|---|---|
| `<OUTPUT_BASENAME>_<measure>_all.<fmt>` or `_<measure>_<tag>.<fmt>` | maps (`DIM_PAGE`) |
| `<OUTPUT_BASENAME>_dimensionality.txt`, `.csv`, `.npz` | band summaries of all sites |

With phase tensor ellipses (`SITE_MEASURES` with `"pt"`):

| File | Content |
|---|---|
| `<OUTPUT_BASENAME>_pt_<colour>_all.<fmt>` or `_pt_<colour>_<tag>.<fmt>` | maps (`PT_PAGE`), one set per `PT_COLOR` |
| `<OUTPUT_BASENAME>_phase_tensor.csv` | one row per site and band with a tensor: `site`, `lat`, `lon`, `band`, `period_min_s`, `period_max_s`, `n_freq` (frequencies of the site in the band), `source` (`PT` or `Z`), then `obs_` (`cal_` for `PT_DATA = "cal"`) `phimax_deg`, `phimin_deg`, `azimuth_deg`, `beta_deg`, `ellipticity`, `class`, and for `"both"` the same with `cal_` |

Only sites with data are listed; sites of `site.dat` without data in the selection
are drawn as open icons (legend "no data"). The summary lists the profiles (length,
vertices, swath and number of sites in it) and the lines (parts, vertices).

Example (`_summary.txt`, Krafla RTO member, iteration 8; MT only; the ensemble
summary has the extra columns described above):

```
iteration 8, 8608 data rows, nRMS of the iteration = 1.3870
100 sites with data of 100 in .../templates/site.dat; site ids assigned by coords

band            components      n   nRMS  sites    min  median    max  n_unassigned
-----------------------------------------------------------------------------------
all bands       all         17216  1.387    100  0.989   1.321  2.019             0
all bands       Zoff         8608  1.577    100  0.940   1.456  2.388             0
all bands       Zdiag        8608  1.167    100  0.825   1.159  1.565             0
0.001 - 0.01 s  all           552  2.089     69  0.441   1.763  4.059             0
0.001 - 0.01 s  Zoff          276  2.693     69  0.548   2.280  5.702             0
```

---

## Limitations

- Sites from files: the positions are those of the files (EDI header, collection), not
  checked against a FEMTIC model or `site.dat`; no `"model"` coordinates; the elevation is
  only written to the table (the icons sit on the map, not on the DEM height).
- Sites of the runs: the positions are those of `site.dat`; "has data" means that a site id
  of the results file is assigned to the site (`DATATYPES` counts), not that the data are
  good. `"best"` compares the nRMS of the members at `ITERATION`, as the member table does.
- One iteration per member and run; use `-i` and `OUTPUT_DIR` for several.
- The member nRMS is against the member's own data; there is no RMS1 of the
  ensemble mean, and no per-site test against the ensemble mean.
- The members are read one after the other (no parallel reading); every member is
  read completely before its nRMS is computed, then dropped from memory.
- Extents that cross the antimeridian are not supported (also not by the
  overlays).
- Profiles are straight lines or polylines in a flat-earth km frame, not great
  circles or geodesics; distances differ from the ellipsoid by about 0.3 %
  east-west. The sites are projected on the nearest segment, and the swath has
  no end caps.
- No shapefiles; KML is read with `xml.etree` (no protection against hostile
  XML: do not read KML files of unknown origin); KML styles, names and
  altitudes are ignored.
- A profile in `"model"` coordinates needs the sites assigned by position; with
  `SITE_MATCH = "id"` use `"lonlat"` or `"utm"`.
- `modules/topo.py` has its own DEM download (USGS); it is not used here.
- Image basemap: north-up GeoTIFFs only (no world files, no PNG / JPEG with a `.wld`); the whole image is read
  into memory before the part of the map is cut out; the datum of a geographic image is not transformed;
  nodata values of the file are not used (use an alpha band); the relief shading of the DEM below the
  image is not changed by the image.
- The Copernicus DEM is a surface model with EGM2008 heights; GLO-30 has no tiles
  over the open ocean and lacks a few countries (use GLO-90 or your own DEM there).
- Where tiles of different pixel size meet (the latitude zones of GLO-30, or windows
  that are thinned differently) the grid has the coarsest pixel size, and the
  outermost pixel rows outside the map can be empty; the map itself is not affected.
- Only whole tiles are downloaded (no remote windows of the COG), so a map of one
  small area still costs a tile of about 4 - 40 MB the first time.
- The colour scale is common to all pages and has no robust automatic limit; set
  `NRMS_VMAX` if outliers dominate.
- Dimensionality: band values only (no map per frequency), no strike bars (the phase
  tensors have their own maps, see "Phase tensor ellipses"); the errors of the results file include the floors of the
  inversion; the values of an ensemble are those of one data set, not statistics
  over members; only data type `MT`.
- Phase tensor ellipses: band values only (no map per frequency, no pseudosections);
  the class of the WAL invariants is not a fill colour; the tensors of an ensemble are
  those of one member (the first used), not statistics over the members; the
  ellipses of neighbouring sites overlap if `PT_SIZE_KM` is larger than their
  distance (and for `PT_NORMALIZE = False` with phases far from 45 deg); the strike
  convention of the data is the one of the x axis of the data, so `PT_ROTATE_DEG` is
  needed if that is not north; tensors computed from impedances follow the time
  convention by the sign of the traces (`PT_FT_CONVENTION`), which fails for data
  whose tensors are mostly distorted beyond a positive trace.
- Layout: `PANEL_FIT` was tested with synthetic maps and matplotlib 3.11.2 only. Panel titles
  that are wider than a narrow map are not wrapped; they set the gap between the panels (see
  "Layout of the pages"). The colour bar of a wide map is as short as the panels are high.
- A horizontal colour bar below many rows of panels can have its title cut off at
  the lower edge (seen with 17 panels, also before this change); use the bar at
  the right or fewer panels per page.
- Distortion: only the matrix-difference type; the type of a text file is not
  checked; one scalar per site (no map of the single elements, gain or rotation).

---


## Provenance

Author: Volker Rath (DIAS)

Created 2026-11-21 (Claude Sonnet 5.5 (Anthropic)). AI-generated; review before use.
Change history: [femtic_plot_sitemap_changelog.md](femtic_plot_sitemap_changelog.md)
