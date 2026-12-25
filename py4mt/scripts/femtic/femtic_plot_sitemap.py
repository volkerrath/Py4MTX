#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_plot_sitemap.py
======================

Site map of a FEMTIC run, or of a whole ensemble, on a DEM (Copernicus) background:
every site is an icon (marker) coloured by its normalized RMS misfit (nRMS), for
frequency bands and data components, or by another measure of data fit, or by the
strength of its galvanic distortion (see "Measures and distortion strength"), or
by the dimensionality of its observed impedances (see "Dimensionality"), or it
is replaced by the phase tensor of the site, drawn as a filled ellipse (see
"Phase tensor ellipses"). For an
ensemble the colour of a fit or distortion measure is a statistic of the member
values at the site. Profile lines and other polylines (faults, coast lines, ...)
can be drawn on the maps.

Blocks: WORKFLOW, the first setting of the user configuration (and --workflow /
--activate), says what is made, and only that is made: "sites" (a map of the site
positions), "nrms" (nRMS and the other fit measures), "distortion", "waldim"
(dimensionality) and "pt" (phase tensors). WORKFLOW = None (or []) makes nothing: the
run and site.dat are read and reported, nothing is written. SITE_MEASURES lists the
detailed measures; a block in WORKFLOW without a measure of its own gets its default
one, a measure of a block that is not in WORKFLOW is not made. The switches ACTIVATE_*
of the versions before 2026-12-21 are gone.

Site labels: SITE_LABEL_SUB (a regular expression) and SITE_LABEL_SLICE (a Python slice) write
only a part of the site names next to the icons, e.g. without the last three characters
(0, -3); SITE_LABEL_CASE writes them in "upper" or "lower" case (after the other two); the
tables keep the names as written in site.dat (see "Site labels" in the readme). Their size,
weight and colour are LABEL_FONTSIZE, LABEL_FONTWEIGHT and LABEL_COLOR. LABEL_BY_BLOCK gives
each plot (sites, nrms, distortion, waldim, pt) its own values of these settings; what it
names for a plot wins over the settings above and over the command line.

Layout: PANEL_FIT cuts every figure to its maps (PANEL_SIZE is the size it starts from)
and PANEL_SHARE_AXES writes tick labels and axis titles on the outer panels only; the
layout is settled before the figure is saved (see "Layout of the pages" in the readme).
PANEL_COLS is the largest number of columns: a page with fewer panels has fewer columns, and
with PANEL_COLS_ADAPT (default) a page of more panels has as few columns as the same number
of rows needs (4 panels with PANEL_COLS = 3 are 2 x 2, not 3 + 1).

Sites map (block "sites" of WORKFLOW): the positions of the sites on the DEM, as icons of
one colour, with the profiles and lines. The sites are those of the FEMTIC runs
(SITES_FROM = None: the site.dat entries that have data in the run chosen with
SITES_RUN: "first", "best", "all", a member name or number), or of EDI files or
a *_collection.npz written by mt_data_processor.py (SITES_FROM = path(s);
--sites-from; no FEMTIC results needed). See "Sites" in
femtic_plot_sitemap_readme.md.

What it does
------------
1. Reads one results_iter<N>.h5 from WORK_DIR (ITERATION = "best", "last" or
   a number; as in femtic_ens_misfit.py / femtic_mod_misfit.py) with
   femtic_misfit.resolve_run, and the site list site.dat (name, lat, lon,
   elev, sitenum, easting, northing) from WORK_DIR/templates (TEMPLATES_DIR;
   if absent there, WORK_DIR itself and ../templates, next to WORK_DIR). With
   several members (see "Ensemble") every member is read on its own.
2. Assigns the site ids of the results file to the sites of site.dat, by
   position (SITE_MATCH = "coords"; the results file holds x, y in metres
   relative to the model origin, site.dat the UTM easting / northing) or by
   number (SITE_MATCH = "id"; site_id = sitenum + SITE_ID_OFFSET). All data
   types of one site (MT, VTF, ...) count for the site; HTF and NMT rows have no
   station position and are only counted in the global values. Two stations at
   one place (several ids at one position and several site.dat entries there)
   get one entry each, in the order of the numbers.
3. nRMS for every combination of a frequency band (BANDS) and a component
   selection (COMPONENTS), per site and for the whole data set ("global"):

       nRMS = sqrt( mean( ((obs - cal) / err)**2 ) )

   real and imaginary parts separately (the imaginary part is left out for
   real-valued data types), non-finite values and err <= 0 skipped; this is
   the nRMS of femtic_misfit.site_nrms, and the global value for all bands
   and all components is femtic_misfit.data_rms.
4. Basemap: the extent comes from the user parameters (MAP_EXTENT_MODE: the
   sites plus a margin, a lon / lat box, or a centre and a size in km). The
   DEM is the Copernicus DEM GLO-30 (DEM_SOURCE = "copernicus30", the default;
   "copernicus90" for large maps): its 1 x 1 degree GeoTIFF tiles are
   downloaded into DEM_CACHE_DIR if they are not there yet and read with
   rasterio. Other sources: the AWS Terrain Tiles ("skadi"), tiles of your
   own ("tiles"), one file ("file": GeoTIFF with rasterio, .npz with lon,
   lat, z, or an .hgt tile), or none ("none"). It is shown as a shaded relief.
   Instead of the relief a georeferenced image can be the basemap
   (BASEMAP_IMAGE: a geological map, an air photo; see "Image as basemap").
5. One figure per page (PAGE_BY): the panels are the maps of the selections,
   the sites drawn as icons coloured by their nRMS (colour map CMAP_NRMS,
   limits NRMS_VMIN / NRMS_VMAX, one colour scale for all pages; values
   beyond the limits get the end colours and arrows on the colour bar). Sites
   without data in a selection are drawn as open icons.
6. Tables: <OUTPUT_BASENAME>_nrms.csv and _n.csv (nRMS and number of values,
   one row per site, one column per selection) and _summary.txt (global nRMS
   and the spread of the site values per selection); for an ensemble also
   _members.csv (one row per member) and _ens_stats.csv (mean, median, std,
   min, max over the members per selection and site); for profiles
   _profiles.csv and _profile_sites.csv (see "Profiles and lines").

Measures and distortion strength
--------------------------------
SITE_MEASURES (command line --measures) lists what is mapped; each entry gets its
own maps, tables and summary section. Fit measures, of the error-normalized
residuals r = (obs - cal) / err of the rows of a selection (real and imaginary
parts together; modules/misfit_measures.py), with the value expected for
Gaussian errors of the stated size:

    "nrms"   sqrt(mean(r**2))                      1     (the default)
    "r_mae"  sqrt(pi/2) * mean(|r|)                1
    "r_med"  median(|r|) / 0.67449                 1
    "q95"    95th percentile of |r|                1.96
    "mean"   mean(r), the bias                     0
    "std"    standard deviation of r (1/n)         1
    "skew"   skewness                              0
    "kurt"   excess kurtosis                       0

Colour scales: nrms, r_mae, r_med, std use CMAP_NRMS, NRMS_REFERENCE, NRMS_VMIN
and NRMS_VMAX; q95 CMAP_NRMS centred on 1.96; mean, skew, kurt "RdBu_r" centred
on 0 (the largest absolute values drawn on top); distortion CMAP_SPREAD, linear
from 0. MEASURE_SCALES overrides cmap, reference, vmin, vmax per measure. With
ENS_STAT = "std" every measure but nRMS uses CMAP_SPREAD linear from 0 (nRMS as
before: NRMS_VMIN / NRMS_VMAX still apply to it).

"distortion": one map (no bands or components) of |C - I| = Frobenius norm
sqrt(sum C'ij**2) of the matrix difference C' = C - I that FEMTIC estimates with
the distortion type ESTIMATE_DISTORTION_MATRIX_DIFFERENCE (Z_obs = C Z_model).
0 = no distortion estimated at the site. This one number is a summary chosen
here (femtic_distcorr.py ranks sites by the same norm); it does not tell a gain
from a rotation or shear, and the estimated C' depends on the regularization of
the distortion in the inversion (see Usui et al., 2017), so compare runs with the
same settings only. C' is read from the /distortion group of the results file; if
there is none, from DISTORTION_FILE (distortion_iter<N>.dat) next to it, whose
type CANNOT be checked: do not use it for runs with gains / rotations. Runs
without distortion (or of another type) give a warning and no distortion map.
For an ensemble the value of a site is ENS_STAT over the members that have it.
Sites whose matrix was held fixed are included (C' as given) and marked in
_distortion.csv.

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

Phase tensor ellipses
---------------------
SITE_MEASURES "pt" (also "ellipses") draws the phase tensor of every site as a
filled ellipse at the site, one panel per frequency band (BANDS, BAND_AXIS,
BAND_PER_DECADE, BAND_MIN_N; a site frequency counts as four rows, as for the
dimensionality maps; COMPONENTS and the DATATYPES filter do not enter). Phase
tensor (Caldwell et al., 2004): Phi = X^-1 Y with Z = X + iY. The ellipse is the
image of the unit circle under Phi. Its major axis points at the azimuth
alpha - beta (clockwise from the x axis of the data, mod 180 deg), and its axes
are in the ratio |phi_min| / |phi_max| of the principal values (PT_NORMALIZE =
True: all major axes are PT_SIZE_KM long; False: the axes are proportional to
the principal values tan(phi)).

Source (PT_SOURCE): "results" = the data type "PT" (PTxx .. PTyy) of the results
file; "impedance" = computed from the data type "MT" (Zxx .. Zyy); "auto" (the
default) takes the PT rows of a site if it has them (all four components at a
frequency), else the impedances. Observed (PT_DATA = "obs"), calculated ("cal")
or both ("both": filled = observed, outline = calculated). The sign of a tensor
computed from impedances depends on the time convention (PT_FT_CONVENTION:
"auto" takes the sign for which most of the traces are positive; the share is
reported). Tensors of PT rows are used as they are.

Band values are those of dimens.summarise_band: the mean of phi_max, phi_min and
ellipticity, the circular mean (period 180 deg) of the azimuth and of beta over
the frequencies of the band, tan(mean phi) as principal values, and the most
frequent class (|beta| > DIM_PT_BETA_THRESHOLD: 3D, else ellipticity >
DIM_PT_ELLIPTICITY_THRESHOLD: 2D, else 1D). A band tensor that is round
(1-D response) is drawn as a circle even if its azimuth is undefined.
Fill colour (PT_COLOR, a name or a list; one set of maps each): "phimin",
"phimax" (diverging about 45 deg), "beta" (about 0), "ellipticity", or "ptdim"
(the classes, colours of DIM_COLORS). The class of the WAL invariants ("dim") is
not offered as a fill colour. PT_SCALES changes the colour scale; PT_SIZE_KM =
None gives 0.8 x the median distance of a site to its nearest neighbour;
PT_ROTATE_DEG turns the ellipses if the x axis of the data is not north.
PT_PAGE "all" = one figure per colour with a panel per band, "band" = one figure
per colour and band. Ensemble: the tensors are those of the first used member
(as for the dimensionality); a warning is given if the observed data of other
members differ (RTO), and the calculated tensors are those of that member only.
Output: <OUTPUT_BASENAME>_pt_<colour>_<band>.png etc., <OUTPUT_BASENAME>_
phase_tensor.csv (band values per site, source "PT" or "Z"), a section in
_summary.txt, and columns "pt <colour> | <band>" in _profile_sites.csv.

Ensemble
--------
WORK_DIR = the root of an ensemble: <WORK_DIR>/templates/site.dat and one
directory per member with results_iter*.h5. If RESULTS_PATH (default WORK_DIR)
holds no results file, its sub-directories that do are the members; RUN_PATHS
(run directories, results files or globs, relative to WORK_DIR) names them
explicitly. Every member gets its own site assignment and nRMS, against its own
observed data (as in its .cnv file; the RMS1 of the ensemble mean is not
computed). The value of a site is ENS_STAT over the members: "mean", "median"
(default), "min", "max", "std" (sample std; own colour map CMAP_SPREAD, linear
scale from 0) or a percentile "pNN" ("p90"). MEMBER_NRMS_MAX leaves out members
with a larger nRMS of the iteration. A member that cannot be read is skipped
with a warning (and listed in _members.csv); with one member left or only one
found, the output is that of a single run.

Profiles and lines
------------------
PROFILES (cross-section lines) and LINES (faults, coast lines, caldera rims,
...) are lists of dicts (the keys are listed at the settings and in the readme)
that are drawn on every map. Positions are given in `coords`: "lonlat" (default),
"latlon", "utm" (easting, northing in km, in the UTM zone of site.dat, which is
found by comparing the easting / northing of the sites with their lat / lon) or
"model" (x, y in km of the FEMTIC model, the frame of site_x, site_y of the results file;
needs the sites assigned by position). Lines are given by points or read from a
file: text (GMT multi-segment, two columns), GeoJSON, KML or KMZ (the last three
always lon, lat). A profile is given by points, a file, start and end, or
centre, azimuth and length_km; ticks_km marks the distance along it, width_km
gives it a swath: the sites within width / 2 of the profile (not beyond its ends)
get a ring on the map and are listed with their distance along and across the
profile and their nRMS in _profile_sites.csv. Distances are flat-earth km on a
sphere (the scale of the map), about 0.3 % less east-west than on the WGS84
ellipsoid at mid latitudes; use profiles of up to a few 100 km.
The end points may carry their label: start=(x, y, "A"), end=(x, y, "A'");
PROFILE_END_MARKER adds a symbol there.
Style: every entry may set its own colour, line width and style, opacity,
drawing order, halo and markers (profiles also texts, ticks, swath and rings);
a key that is not given takes the setting PROFILE_* / LINE_*. A profile or line
that lies outside the map is named in a warning, with a note if it would be on
the map with longitude and latitude exchanged.
Markers (MARKERS, a list of dicts like PROFILES and LINES) are symbols for boreholes,
warm springs and the like: one dict per group of points that share a symbol, with
`points` = [(a, b), (a, b, "name"), ...] or a text / GeoJSON `file`, `label` for the
legend, `coords` = "lonlat", "latlon", "utm" (km in the settings) or "model" (km), and the
symbol, size, colours, edge, opacity, drawing order and the style of the names, all as
keys of the dict (a key that is not given takes the setting MARKER_*). The converted
positions are written to <OUTPUT_BASENAME>_markers.csv (lon / lat, UTM, model x / y).
Points outside the map are not shown and are named in a warning
(MAP_INCLUDE_MARKERS = True makes the map box include them).
Texts (TEXTS, a list of dicts as MARKERS) write names of places, faults, the lake or
rock units on the map, possibly rotated: one dict is one text, `text` at `at`, or a
group of texts with one style, `points` = [(a, b, "text"), (a, b, "text", rotation)]
or a `file` (name = text); `coords` as for markers; `rotation` [deg, counter-clockwise
on the figure, about the anchor], `ha` / `va` (where the anchor lies in the text),
fontsize, weight, style, colour, opacity, halo, a box behind the text, all as keys of the
dict (a key that is not given takes the setting TEXT_*). Texts whose anchor is outside
the map are not drawn and are named in a warning.
Panels: a figure of the results has one map per selection; profiles, lines, markers and
texts are drawn on every one unless the key `panels` of their entry (or the setting
PROFILE_PANELS, LINE_PANELS, MARKER_PANELS, TEXT_PANELS) says "first", "last", a
number (1 = first, -1 = last) or a list of these, e.g. the markers and the legend in the
first map only. The legend (first panel) lists what is drawn in the first panel.
Profiles and lines are cut at the map
box made smaller by OVERLAY_CUT_MARGIN_KM (default 1 km), so that both ends of a
cut profile are inside the map; the tick distances and the tables still refer to
the whole profile (None = not cut). The map box itself does not depend on them
(MAP_INCLUDE_PROFILES = False): what goes beyond it is cut at it.

Appearance
----------
Fonts: FONT_FAMILY, FONT_RC (matplotlib rcParams) and the sizes in pt of tick
labels (TICK_FONTSIZE, also the base of the sizes that are None), axis labels,
figure and panel titles, site names, legend, colour bar, scale bar and DEM
credit; weights of the title and the site names. A figure title that is wider
than the figure is broken into lines. Sizes of figures: PANEL_SIZE (one panel),
CBAR_LENGTH and CBAR_WIDTH are in cm.

Selections
----------
BANDS      "all"      all frequencies only
           "decades"  all, and bands of BAND_PER_DECADE per decade (period or
                      frequency, BAND_AXIS), with at least BAND_MIN_N data
                      rows; the bands of femtic_misfit (after Baba, 2023)
           list       ["all", (0.01, 1.0), (1.0, 100.0)]: limits in s
                      (BAND_AXIS = "period") or Hz ("frequency"), lower limit
                      included, upper excluded; bands with fewer than
                      BAND_MIN_N rows are dropped
COMPONENTS list of selections: "all", a group of COMPONENT_GROUPS ("Z", "Zoff",
           "Zdiag", "T", ...), a component name ("Zxy"; any case, as written
           in the results file), or several joined by "+" ("Zxy+Zyx").
DATATYPES  None = all data types, or a list of names, e.g. ["MT", "VTF"].

DEM source
----------
DEM_SOURCE selects the elevation model of the relief (the routines are in
modules/util.py):

  "copernicus30"  Copernicus DEM GLO-30 (the default): global, 1 arc second
                  (30 m; coarser in longitude at high latitudes), a surface
                  model (it includes buildings and vegetation) with heights
                  above the EGM2008 geoid. Cloud Optimized GeoTIFF tiles of
                  the open data bucket copernicus-dem-30m on AWS (no key, no
                  login), one file per 1 x 1 degree: https://copernicus-dem-30m
                  .s3.amazonaws.com/Copernicus_DSM_COG_10_N65_00_W017_00_DEM/
                  Copernicus_DSM_COG_10_N65_00_W017_00_DEM.tif. There are no
                  tiles over the open ocean (the maps get DEM_FILL_MISSING
                  there), and a few tiles of some countries are not public.
  "copernicus90"  GLO-90 (3 arc seconds), bucket copernicus-dem-90m: for maps
                  of a few 100 km, where GLO-30 needs more tiles than
                  DEM_MAX_TILES.
  "skadi"         The AWS Terrain Tiles (Mapzen), .hgt tiles of 1 arc second:
                  a composite of several elevation data sets, not one model
                  (the SRTM is the main source between about 60 N and 56 S,
                  other sources are used at high latitudes, and coarse sources
                  are interpolated). The former "srtm" setting. No rasterio.
  "tiles"         Your own tiles: DEM_URL_TEMPLATE = a URL or a path (relative
                  paths: from WORK_DIR) with the placeholders {name} (N65W017),
                  {NS}, {lat}, {EW}, {lon}; GeoTIFF (.tif) or .hgt tiles.
                  A path is used as it is (nothing is copied to the cache).
  "file"          One file (DEM_FILE): GeoTIFF, .npz or an .hgt tile.
  "none"          No relief.

The tiles of a URL are downloaded once into DEM_CACHE_DIR and never again
(tiles can also be put there by hand); DEM_DOWNLOAD = False uses only those.
DEM_URL_TEMPLATE replaces the URL of the source (a mirror of the bucket).
GeoTIFF files are read with rasterio, only the part inside the map, averaged
down to about DEM_MAX_PIXELS pixels per side; a raster in a projected
coordinate system (a national DEM, UTM) is warped to lon / lat first. The credit
line of the maps (DEM_CREDIT = "auto") is the notice that the Copernicus
licence asks for, or a note on the AWS Terrain Tiles; check the terms of any
other source you use.

Image as basemap
----------------
BASEMAP_IMAGE = "annecy_geol50.tif" draws a georeferenced image instead of the shaded
relief: a geological map (e.g. the WMS export of BRGM's 1:50 000 map), an air photo or a
scanned map. The DEM is then not loaded (no download); BASEMAP_IMAGE_DEM = True draws it
below the image, which is useful with BASEMAP_IMAGE_ALPHA < 1. The file is a north-up GeoTIFF
with grey, palette, RGB or RGBA pixels (an alpha band makes parts of it transparent; 8 and
16 bit). Any geographic coordinate system (lon, lat; EPSG:4326, 4258, ...) is used as it is,
an image in a projected one (Lambert-93, UTM, ...) is warped to lon / lat (needs pyproj); the
georeferencing is read from the file's own GeoTIFF tags (tifffile, or Pillow if tifffile is
missing or cannot decode the file), so no GDAL or rasterio is needed. Only the part that the
map needs is used, reduced to at most BASEMAP_IMAGE_MAX_PIXELS pixels per side (every panel of
a PDF carries its own copy of the image: a lower value makes smaller files). A file that cannot
be read, or does not cover the map, gives a warning and a map without basemap; a map larger than
the image leaves the rest blank. The credit line is BASEMAP_IMAGE_CREDIT (the DEM credit is shown
only if the DEM is). A 1:50 000 map of the Annecy area as in the example below, made with
gdal.Translate from the BRGM WMS, is read as it is:

    python femtic_plot_sitemap.py -w /data/annecy --basemap-image annecy_geol50.tif

Copernicus GLO-30 from Python (rasterio needed; the tiles of the map are
downloaded once into DEM_CACHE_DIR):

    import femtic_plot_sitemap as sm
    cfg = sm.settings("/data/krafla/krafla_rto_26", DEM_SOURCE="copernicus30",
                      DEM_CACHE_DIR="/data/dem_cache", DEM_STYLE="terrain")
    sm.run(cfg)

Usage
-----
    python femtic_plot_sitemap.py                  # settings below
    python femtic_plot_sitemap.py -w /data/run01   # another WORK_DIR
    python femtic_plot_sitemap.py --dem copernicus30   # Copernicus DEM GLO-30 (the default)
    python femtic_plot_sitemap.py --dem copernicus90   # GLO-90, for large maps
    python femtic_plot_sitemap.py --dem none       # no DEM (no download)
    python femtic_plot_sitemap.py --basemap-image geol.tif   # a georeferenced GeoTIFF instead of the relief
    python femtic_plot_sitemap.py -i last          # last iteration
    python femtic_plot_sitemap.py -w /data/ens     # ensemble root: median of the members
    python femtic_plot_sitemap.py -w /data/ens --stat std   # spread of the members
    python femtic_plot_sitemap.py --runs "kra*/" --stat p90 # members by glob, 90th percentile
    python femtic_plot_sitemap.py --profile "A-A'" -16.82 65.70 -16.74 65.74   # profile line
    python femtic_plot_sitemap.py --line gis/faults.txt    # polylines (text, GeoJSON, KML)
    python femtic_plot_sitemap.py --marker gis/boreholes.txt   # points "lon lat [name]" (text, GeoJSON)
    python femtic_plot_sitemap.py --measures nrms r_mae distortion  # replaces SITE_MEASURES
    python femtic_plot_sitemap.py --measures pt    # phase tensor ellipses for the bands
    python femtic_plot_sitemap.py --activate sites          # sites of the runs (SITES_RUN), nothing else
    python femtic_plot_sitemap.py --activate sites nrms     # sites map and the nRMS maps (replaces WORKFLOW)
    python femtic_plot_sitemap.py --workflow nrms pt        # the same option under the name of the setting
    python femtic_plot_sitemap.py --workflow none           # nothing is made: the run and site.dat are read
    python femtic_plot_sitemap.py --sites-from              # same as --activate sites
    python femtic_plot_sitemap.py --label-slice 0 -3        # labels without the last three characters
    python femtic_plot_sitemap.py --label-sub "_[0-9]+$" "" # labels without a trailing _12
    python femtic_plot_sitemap.py --label-case upper        # labels in upper case (ANN01)
    python femtic_plot_sitemap.py --label-fontsize 8 --label-color white   # size and colour of the labels
    python femtic_plot_sitemap.py --panel-title "{head}"     # panel titles: first line only (PANEL_TITLE)
    python femtic_plot_sitemap.py --sites-from edi/         # sites only: EDI directory
    python femtic_plot_sitemap.py --sites-from my_collection.npz --dem none   # sites only: collection

All relative paths of the settings refer to WORK_DIR. Return code 0 on
success, 1 if the data could not be read or nothing could be plotted, 2 for a
wrong usage (WORK_DIR missing).

@author vrath
@project py4mt
@created 2026-11-21
@modified 2026-12-21

AI-GENERATED CODE NOTICE
-------------------------
Author      : Claude Sonnet 5.5 (Anthropic)
Generated   : 2026-11-21
Notice      : This code is AI-generated. Review and test it before any
              production use. The ensemble reading (2026-11-21, later the same
              day) was tested with synthetic ensembles (statistics against
              numpy and a brute-force nRMS per member and site) and with a
              pseudo-ensemble of three real Krafla iterations (1, 7, 8 as three
              members); it has NOT been run on a real RTO ensemble. The
              single-run part was tested with synthetic results files
              (the HDF5 reader replaced by a stand-in; h5py was not
              available) and with synthetic tiles, and run on a real FEMTIC
              results file (Krafla RTO member, iteration 8, read with a
              libhdf5 reader written for the test; the global nRMS agrees
              with the RMS of the .cnv file, and the 100 site ids agree with
              the site.dat by position and by number), but without a DEM
              there. The download from the server has NOT been run (no
              network where it was written; the URL pattern is the one of
              the AWS documentation), nor has the GeoTIFF reader.
              The profiles and lines (2026-11-22) were tested with synthetic
              data (UTM transform against a numerical meridian arc and the
              100 real Krafla site.dat positions; projection of the sites
              against a plain loop; readers with hand-made text, GeoJSON,
              KML and KMZ files) and run on the real Krafla results; the
              readers have NOT been tried on files from GIS programs.
              The GeoTIFF tiles of the Copernicus DEM (2026-11-22, later the
              same day) are read with rasterio, which was NOT installed where
              this was written: the code was tested with a stand-in module that
              imitates the few rasterio calls it makes (open, transform, read
              of a window, WarpedVRT), not with rasterio itself, and the
              download from the AWS bucket has NOT been run (the file names
              are those of the bucket documentation and of listings of it),
              and the warping of a raster in a projected system has not been
              tried on a real file.
              The phase tensor ellipses (2026-12-05) were tested with synthetic
              impedances (1-D, 2-D and 3-D sites; tensor, azimuth and ellipse
              polygons against an SVD and the image of the unit circle; the
              band averages against dimens.summarise_band; PT rows against
              the impedance path; the sign for exp(-iwt) data) and whole runs
              through a stand-in for the HDF5 results reader (h5py and pyproj
              were not installed); they have NOT been run on a real results
              file, and no results file with PT rows was available.
              The sites-only mode (2026-12-19) was tested with synthetic EDI
              files and a synthetic collection.
              The ACTIVATE_* blocks and the sites of the runs (2026-12-19,
              later the same day) were tested against synthetic ensembles with
              the real modules of py4mt (femtic_misfit, femtic, util,
              data_proc, dimens), the HDF5 reader and pyproj replaced by
              stand-ins: the logic of the blocks and the command line (75 checks),
              SITES_RUN = first / best / all / name / number, alone and
              together with the maps of the results (the member of "best"
              against femtic_misfit.resolve_run), the sites map with EDI
              sites and with a profile; the files of the
              results mode are identical to those of the version before the
              change (tables byte for byte, PNG pixel for pixel). The
              blocks ACTIVATE_WALDIM and ACTIVATE_PT ran on synthetic
              impedances only. NOT run: real HDF5 results files (h5py), a
              downloaded DEM, real EDI files and collections of
              mt_data_processor.py, and the block ACTIVATE_DISTORTION (the
              stand-in could not read the /distortion group).
              The site labels (SITE_LABEL_SUB, SITE_LABEL_SLICE; 2026-12-19,
              later) were tested the same way (the cut, bad settings, the
              labels given to matplotlib on the sites map and on the maps of
              the results, the tables, the command line; 48 checks); the
              figure was looked at for the sites map only. The same holds
              for LABEL_COLOR and LABEL_FONTSIZE (17 checks).
              The layout (PANEL_FIT, PANEL_SHARE_AXES, the settled layout;
              2026-12-19, later) was tested on synthetic maps of four
              shapes (matplotlib 3.11.2 only): figure size against the old
              layout, nothing outside the figure, titles apart, the labels of
              the outer panels, other colour bar places, CBAR_LENGTH, the
              sites map, the other measure blocks (50 checks); the figures
              were looked at for three shapes. With both settings off and
              without settling the files are still identical to those of
              the version before the layout change. LABEL_BY_BLOCK (30
              checks) ran for the blocks sites, nrms, waldim and pt, and for
              wrong values; ACTIVATE_DISTORTION was not run (stand-in).
              NRMS_FILE_TAG (the name of the nRMS maps in the file name,
              "misfit"; 15 checks) ran the same way.
              PANEL_TITLE (the text of the panel titles; "auto" = the
              earlier two lines, templates, no title; 70 checks) was
              compared with the earlier text for the nRMS, fit-measure
              and phase tensor selections and ran on the synthetic
              ensemble, on the command line and on tall and narrow maps.
              The values of the user's own file (2026-12-19; 27 checks) ran
              as shipped on the synthetic ensemble; the older suites run on
              the values of the version before (harness.BASELINE).
              SHOW = True without an interactive backend (note instead of
              matplotlib's warning; 19 checks) ran with Agg, with simulated
              GUI backends and with matplotlib's own show; a real GUI
              backend was not available, so no window was opened.
              SHOW in IPython (Spyder: the inline backend / Plots pane,
              SHOW_BACKEND, the console's backend kept after SHOW = False;
              35 checks) ran with a fake IPython shell and fake backends;
              real IPython and Spyder were not available.
              SITE_LABEL_CASE (names on the maps in upper / lower case;
              36 checks) ran for the sites, nRMS and dimensionality maps,
              LABEL_BY_BLOCK, the command line and wrong values.
              BASEMAP_IMAGE (a GeoTIFF as basemap; 154 checks) ran on the
              Annecy file of the user (read, cut out, drawn: the lake lies
              where it should) and on synthetic GeoTIFFs of every pixel kind
              (tifffile and Pillow), in geographic and, with a fake pyproj
              built on the script's own UTM functions, in projected
              coordinates; the real pyproj, rasterio and a real WMS download
              were not available and not used (nothing is downloaded).
              MARKERS (2026-12-20) were tested through main() with the HDF5
              reader replaced by a stand-in and 18 synthetic sites: the same
              places given as lonlat, latlon, utm and model coordinates land on
              the same lon / lat (1e-6 degree), files (text, CSV, GeoJSON), 29
              cases of wrong settings, outside points and warnings, the map on
              the Annecy GeoTIFF with the faults; without markers the sites map
              and the tables are identical to those of the version before. The
              map of the results (run_maps path) has the same edit but was NOT
              run with markers; no real FEMTIC results were used.
              TEXTS and the `panels` key (2026-12-21): the same places as
              lonlat, latlon, utm and model coordinates give the same anchor
              (2e-6 m); text, CSV file input, rotation, ha / va, halo and box
              were drawn on the sites map and looked at; 38 cases of wrong
              settings, files and outside anchors; `panels` was tested by
              calling plot_page() with synthetic pages of 3 and 4 panels (first,
              last, numbers, lists, per entry and by the PANELS settings; the
              legend follows the first panel) for markers, texts, profiles and
              lines. The call of plot_page() from the real run (results of
              FEMTIC) was NOT run: it passes `panel=k, n_panels=n` to the same
              functions. With no markers, texts and lines the sites map and
              its tables are identical to those of the version before
              (byte for byte, with a profile).
              PANEL_COLS_ADAPT (2026-12-21, later): panel_grid() was checked for
              1 to 12 panels and 1 to 5 columns; plot_page() was called with 2,
              4, 5 and 6 panels (columns adapted or not) and drawn on a
              synthetic page and on the geological map; the real run with
              FEMTIC results was NOT run.
              WORKFLOW (2026-12-21, last) replaces the ACTIVATE_* switches: the
              blocks, measures and dropped measures of all 32 switch settings
              (x 7 SITE_MEASURES) agree with those of the equivalent list, the
              command line (--activate / --workflow / --sites-from / --measures,
              13 argument lists) gives the same blocks as before, and the sites
              map from EDI files is identical to that of the version before
              (tables byte for byte, PNG pixel for pixel). WORKFLOW = None / []
              was run through _run() with a stand-in for the HDF5 reader and
              site.dat: the run is read, the script returns 0, nothing is
              written; a list goes on to the measures. NOT run: real FEMTIC
              results (h5py was not available), the maps of the results after
              the change (nRMS, distortion, dimensionality, phase tensors) and
              a DEM; the code of those parts is unchanged.

Reference
---------
Usui, Y., Ogawa, Y., Aizawa, K., Kanda, W., Hashimoto, T., Koyama, T.,
Yamaya, Y., Kagiyama, T. (2017): Three-dimensional resistivity structure of
Asama Volcano revealed by data-space magnetotelluric inversion using
unstructured tetrahedral elements. Geophysical Journal International 208(3),
1359-1372. doi:10.1093/gji/ggw459

Copernicus GLO-30 Digital Elevation Model, data record of OpenTopography:
doi:10.5069/G9028PQB (data: ESA, DLR, Airbus Defence and Space; the notice of
the licence is the default credit line of the maps).

Farr, T. G., Rosen, P. A., Caro, E., Crippen, R., Duren, R., Hensley, S.,
Kobrick, M., Paller, M., Rodriguez, E., Roth, L., Seal, D., Shaffer, S.,
Shimada, J., Umland, J., Werner, M., Oskin, M., Burbank, D., Alsdorf, D.
(2007): The Shuttle Radar Topography Mission. Reviews of Geophysics 45,
RG2004. doi:10.1029/2005RG000183

Changelog: femtic_plot_sitemap_changelog.md
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import io
import math
import os
import re
import sys
import inspect
import warnings
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# py4mt environment: make the modules importable (femtic_misfit.py, femtic.py)
# ---------------------------------------------------------------------------
PY4MTX_ROOT = os.environ.get("PY4MTX_ROOT", "")
if PY4MTX_ROOT:
    for _pth in (os.path.join(PY4MTX_ROOT, "py4mt", "modules"),
                 os.path.join(PY4MTX_ROOT, "py4mt", "scripts")):
        if os.path.isdir(_pth) and _pth not in sys.path:
            sys.path.insert(0, _pth)

import femtic_misfit as fm  # noqa: E402
import misfit_measures as mm  # noqa: E402
import util as utl
from femtic_misfit import (assign_sites, find_site_dat, nrms_per_site, nrms_pooled,  # noqa: E402
                           row_residuals, spread_colocated)
from util import (DEM_SOURCES, DEM_STYLES, EARTH_RADIUS_M, add_sized_colorbar, clip_polygon,  # noqa: E402
                  clip_polyline, dem_credit, dem_extent, dem_template, image_for_map, is_url,
                  layout_pass, load_dem, make_norm, missing_fonts, nice_length,
                  read_geojson_polylines, read_geometry_file, read_geotiff_image,
                  read_kml_polylines, read_text_polylines, save_figure, settle_layout, shade_dem,
                  tile_kind, wrap_credit)
from version import versionstrg

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
version, _ = versionstrg()
fname = inspect.getfile(inspect.currentframe())
titstrng = utl.print_title(version=version, fname=fname, out=False)
print(titstrng + "\n\n")

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
# --- what to make: WORKFLOW ---
# WORKFLOW alone decides what is made: a block is made if its name is in the list, and not
# otherwise (there are no switches for the blocks; the ACTIVATE_* settings of the versions
# before 2026-12-21 are gone). The settings of a block that is not in the list are not used.
# None : nothing is made. The run (RESULTS_PATH / RUN_PATHS, ITERATION) and site.dat are read
#        and the sites assigned, as for the maps, and the messages say what would be used;
#        then the script stops. Nothing is written (no figure, no table). [] means the same.
# list : the blocks of the list are made. They are made in the fixed order sites, nrms,
#        distortion, waldim, pt, whatever the order of the list is (the blocks do not depend
#        on each other); a block must not be listed twice. Command line: --workflow NAME ...
#        (or --activate NAME ...; "none" for None).
#   "sites"       map of the positions of the sites, icons of one colour (settings SITES_FROM,
#                 SITES_RUN, SITES_COLOR below); no measure is needed
#   "nrms"        fit measures per site: nRMS, r_mae, ... (the fit measures of SITE_MEASURES;
#                 "nrms" if it lists none)
#   "distortion"  strength of the galvanic distortion (SITE_MEASURES "distortion")
#   "waldim"      dimensionality of the impedances: dim, ptdim, ptskew, ellipt, swift, bahr
#                 (the entries of SITE_MEASURES; "dim" if it lists none)
#   "pt"          phase tensor ellipses (SITE_MEASURES "pt")
# An entry of SITE_MEASURES whose block is not in WORKFLOW is not made (a note says so).
# Examples:
#       WORKFLOW = ["sites"]                    only the map of the sites
#       WORKFLOW = ["nrms", "pt"]               the fit maps and the phase tensor ellipses
#       WORKFLOW = None                         nothing is made; the run and site.dat are read
# The list below is what the former switches made: ACTIVATE_PT was False, the others True.
WORKFLOW: Optional[Sequence[str]] = ["sites", "nrms", "distortion", "waldim"]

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

# --- sites (block "sites" of WORKFLOW): where the positions come from ---
# SITES_FROM None: the sites of the FEMTIC runs, i.e. the site.dat entries that have data in
# the run chosen by SITES_RUN, at ITERATION (RUN_PATHS / RESULTS_PATH, TEMPLATES_DIR, SITE_DAT,
# SITE_MATCH ... as for the maps of the results; DATATYPES counts). Only the positions are
# drawn (on the DEM, with PROFILES and LINES), no measure is computed.
# SITES_FROM set: the positions of EDI files or of a collection of mt_data_processor.py; the
# results and site.dat are not used. A path, or a list of paths (relative to WORK_DIR), each one of:
#   a directory      its *.edi files (not those of sub-directories)
#   an EDI file      *.edi
#   a collection     *_collection.npz (data_proc.save_list_of_dicts_npz), or a station .npz
#   a glob pattern   e.g. "edi/**/*.edi" (** = all sub-directories)
# Only the header of an EDI file (DATAID, LAT, LONG, ELEV) is read.
SITES_FROM: Union[None, str, Sequence[str]] = None   # None = the sites of the FEMTIC runs
SITES_RUN: Union[str, int] = "first"  # SITES_FROM None, which run: "first" (first member that can be
                                      # read), "best" (member with the smallest nRMS at ITERATION),
                                      # "all" (every site that has data in any member), a member name
                                      # (directory name, as in the tables) or its number (from 0)
SITES_COLOR: str = "tab:red"          # fill colour of the icons (SITE_MARKER, SITE_SIZE, ... as below)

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

# --- what the maps show ---
# One name or a list; each gets its own maps, tables and summary section:
#   "nrms", "r_mae", "r_med", "q95", "mean", "std", "skew", "kurt"
#                  fit measures of (obs - cal) / err (modules/misfit_measures.py)
#   "distortion"   strength of the galvanic distortion of a site, |C - I| (Frobenius
#                  norm of the matrix difference C' that FEMTIC estimates); one map,
#                  if the run has distortion estimates
#   "dim", "ptdim", "ptskew", "ellipt", "swift", "bahr"
#                  dimensionality of the impedances per band (block "dimensionality" below)
#   "pt"           phase tensors as filled ellipses per band (block "phase tensor ellipses" below)
SITE_MEASURES: Union[str, Sequence[str]] = "nrms"   # e.g. ["nrms", "r_mae", "distortion", "pt"]
# "distortion" of a run whose results file has no /distortion group: this text file
# next to the results file ({iter} = iteration; its type cannot be checked); None = no
DISTORTION_FILE: Optional[str] = "distortion_iter{iter}.dat"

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
DIM_ERROR_PERCENT: Optional[float] = None   # percent errors per element instead of the data errors
DIM_MISSING_ERROR_PERCENT: Optional[float] = 5.0   # DIM_SOURCE files without errors; None = stop
DIM_THRESHOLD: float = 0.15           # WAL invariants I3 - I7
DIM_Q_THRESHOLD: float = 0.10         # WAL invariant Q
DIM_PT_BETA_THRESHOLD: float = 3.0    # [deg] phase tensor: |beta| above it = 3D
DIM_PT_ELLIPTICITY_THRESHOLD: float = 0.1   # phase tensor: ellipticity above it = 2D, else 1D
DIM_OPTIONS: Dict[str, Any] = {}      # further keywords of dimens.classify_dimensionality, e.g.
                                      # dict(n_realizations=200, ft_convention="e-iwt",
                                      # edi_options=dict(manufacturer="phoenix"))
DIM_COLORS: Dict[str, str] = {}       # colours of classes, e.g. {"3D": "black"}

# --- phase tensor ellipses (SITE_MEASURES "pt") ---
# The phase tensor of every site, drawn as a filled ellipse on the site, one map per
# frequency band (BANDS, BAND_AXIS, BAND_PER_DECADE, BAND_MIN_N as for the dimensionality
# maps; COMPONENTS does not enter). The data are those of the results file: the rows of
# the data type "PT" are read, or the tensor is computed from the impedances (data type
# "MT"), Phi = X^-1 Y with Z = X + iY.
PT_SOURCE: str = "auto"               # "auto": PT rows where a site has them, else computed from its
                                      # impedances; "results": PT rows only; "impedance": from the MT rows only
PT_DATA: str = "obs"                  # "obs" (observed), "cal" (calculated) or "both": filled = observed,
                                      # outline = calculated
PT_COLOR: Union[str, Sequence[str]] = "phimin"   # fill colour: "phimin", "phimax" [deg], "beta" [deg],
                                      # "ellipticity" or "ptdim" (class 1D / 2D / 3D); a list = one set of maps each
PT_SIZE_KM: Optional[float] = None    # [km] length of the major axis; None = 0.8 x the median distance of a site
                                      # to its nearest neighbour
PT_NORMALIZE: bool = True             # True: all major axes are PT_SIZE_KM long (the shape only);
                                      # False: the axes are proportional to the principal values of the tensor
                                      # (phase 45 deg = a circle of diameter PT_SIZE_KM)
PT_FT_CONVENTION: str = "auto"        # "auto" (sign of the trace of the phase tensors of all sites), "e+iwt", "e-iwt"
PT_ROTATE_DEG: float = 0.0            # [deg] the x axis of the data lies this far clockwise from north of the map
PT_PAGE: str = "all"                  # one figure per colour with a panel per band ("all"), or one per colour and band ("band")
PT_EDGECOLOR: str = "black"           # edge of the filled ellipses
PT_LW: float = 0.6                    # [pt]
PT_ALPHA: float = 1.0                 # opacity of the fill
PT_CAL_COLOR: str = "limegreen"       # PT_DATA "both": outline of the calculated ellipses
PT_CAL_LW: float = 1.2                # [pt]
PT_SCALES: Dict[str, Dict[str, Any]] = {}   # colour scale per fill colour, any of cmap, reference, vmin, vmax (None =
                                      # from the data), e.g. {"phimin": dict(vmin=20.0, vmax=70.0)}. Defaults:
                                      # phimin, phimax "RdBu_r" about 45 deg; beta "RdBu_r" about 0 from -10 to 10
                                      # deg; ellipticity CMAP_SPREAD from 0 to 0.5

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
# The labels of one plot only. LABEL_BY_BLOCK = {block: {setting: value}}: the block is one of the
# blocks of WORKFLOW "sites", "nrms", "distortion", "waldim", "pt" (the maps of a measure of the
# block; "sites" is the map of the sites); the settings that a block may change are SITE_LABELS,
# SITE_LABEL_SUB, SITE_LABEL_SLICE, SITE_LABEL_CASE, LABEL_FONTSIZE, LABEL_FONTWEIGHT and LABEL_COLOR. What a block
# does not name is taken from the settings of the same name. Empty = every plot has the same labels.
#   LABEL_BY_BLOCK = {"sites": dict(LABEL_FONTSIZE=8, LABEL_COLOR="navy"),
#                     "nrms": dict(SITE_LABEL_SLICE=(0, -3)),
#                     "pt": dict(SITE_LABELS=False)}
LABEL_BY_BLOCK: Dict[str, Dict[str, Any]] = {
    "sites": dict(SITE_LABELS=True, LABEL_FONTSIZE=5., LABEL_COLOR="black")
    }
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
TITLE: Optional[str] = ""             # "auto", None / "" (none) or text with {iter}, {nrms}, {M}, {stat}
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

_TAG = "femtic_plot_sitemap:"
_USER_AGENT = "py4mt-femtic_plot_sitemap"    # of the DEM tile downloads
_KM_PER_DEG = EARTH_RADIUS_M * math.pi / 180.0 / 1000.0     # one degree of latitude [km]
_PAGE_BY = ("band", "component", "none", "all")
_DISTORTION = "distortion"           # the measure that is no fit measure
_DISTORTION_NAMES = ("distortion", "dist", "distortion_strength")
_DISTORTION_LABEL = "distortion strength |C - I|"
_SCALE_KEYS = ("cmap", "reference", "vmin", "vmax")
_DIM_CLASS_MEASURES = ("dim", "ptdim")            # categorical maps
_DIM_VALUES = {                                    # measure: band value, scale maximum
    "ptskew": ("pt_abs_beta_deg", 10.0),
    "ellipt": ("pt_ellipticity_median", 0.5),
    "swift": ("swift_skew", 0.5),
    "bahr": ("bahr_skew", 0.5),
}
_DIM_MEASURES = _DIM_CLASS_MEASURES + tuple(_DIM_VALUES)
_DIM_ALIASES = {"dimensionality": "dim", "waldim": "dim"}
_DIM_LABELS = {
    "dim": "dimensionality (WAL class)",
    "ptdim": "phase tensor dimensionality",
    "ptskew": "median |beta| [deg]",
    "ellipt": "median phase tensor ellipticity",
    "swift": "median Swift skew",
    "bahr": "median Bahr skew",
}
_DIM_CODES = {                                     # classes on the colour bar
    "dim": (0, 1, 2, 4, 5, 6, 7, 8, 9),            # 3D/2Dtw counts as 3D/2D in a band
    "ptdim": (0, 1, 2, 3),
}
_DIM_CLASS_COLORS = {
    "undetermined": "#bdbdbd", "undefined": "#bdbdbd", "1D": "#2c7bb6", "2D": "#1a9641",
    "3D/2D": "#fee08b", "3D": "#d7191c", "3D/2Ddiag": "#fdae61", "3D/1D2D": "#7b3294",
    "ANIS-HINT1": "#a6611a", "ANIS-HINT2": "#f781bf",
}
_DIM_SETTINGS = {                                  # setting: keyword of classify_dimensionality
    "DIM_ERROR_PERCENT": "error_percent",
    "DIM_MISSING_ERROR_PERCENT": "missing_error_percent",
    "DIM_THRESHOLD": "threshold",
    "DIM_Q_THRESHOLD": "q_threshold",
    "DIM_PT_BETA_THRESHOLD": "pt_beta_threshold",
    "DIM_PT_ELLIPTICITY_THRESHOLD": "pt_ellipticity_threshold",
}
_DIM_NO_OPTIONS = ("bands", "bands_per_decade", "band_edges", "band_domain")   # BANDS counts
_PT = "pt"                                         # the measure: phase tensor ellipses
_PT_ALIASES = ("pt", "ptell", "ptellipse", "ptellipses", "ellipses")
_PT_SOURCES = ("auto", "results", "impedance")
_PT_DATA = ("obs", "cal", "both")
_PT_DATA_WORDS = {"obs": "observed", "cal": "calculated",
                  "both": "observed (filled) and calculated (outline)"}
_PT_FT = ("auto", "e+iwt", "e-iwt")
_PT_PAGES = ("all", "band")
_PT_QUANTITIES = ("phimin", "phimax", "beta", "ellipticity", "ptdim")   # fill colours
_PT_QUANTITY_ALIASES = {"skew": "beta", "ellipt": "ellipticity", "ptclass": "ptdim",
                        "class": "ptdim"}
_PT_LABELS = {
    "phimin": "phase tensor phi_min [deg]",
    "phimax": "phase tensor phi_max [deg]",
    "beta": "phase tensor skew angle beta [deg]",
    "ellipticity": "phase tensor ellipticity",
    "ptdim": "phase tensor dimensionality",
}
_PT_CLASS_NAMES = {0: "undefined", 1: "1D", 2: "2D", 3: "3D"}   # as dimens.PT_CLASS_NAMES
_PT_CODES = (0, 1, 2, 3)                           # classes on the colour bar
_PT_Z_COMPONENTS = ("Zxx", "Zxy", "Zyx", "Zyy")
_PT_P_COMPONENTS = ("PTxx", "PTxy", "PTyx", "PTyy")
_PT_FIELDS = ("phimax", "phimin", "pmax", "pmin", "azimuth", "beta", "ellipticity", "cls", "n_freq")
_PT_SIZE_FRACTION = 0.8                            # PT_SIZE_KM None: x median nearest-site distance
_PT_ELLIPSE_POINTS = 60                            # vertices of an ellipse
_PT_ROUND = 1e-6                                   # |pmax - pmin| / pmax below this: a circle
_OHM_PER_FIELD_UNIT = 4.0e-7 * math.pi * 1.0e3     # Z [Ohm] = this x Z [mV/km/nT]
_CBAR_LOCATIONS = (None, "right", "left", "top", "bottom")


def _say(msg: str) -> None:
    print(f"{_TAG} {msg}")


# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
def resolve_work_dir(work_dir: Optional[str]) -> str:
    """Absolute WORK_DIR; None or "" = the current directory; ~ is expanded."""
    return os.path.abspath(os.path.expanduser(str(work_dir or ".")))


def anchor(path: str, work_dir: str) -> str:
    """`path` with ~ expanded; a relative path is joined to `work_dir`."""
    p = os.path.expanduser(str(path))
    return p if os.path.isabs(p) else os.path.join(work_dir, p)


def settings(work_dir: Optional[str] = None, **overrides: Any) -> Dict[str, Any]:
    """
    The settings of this script as a dict (uppercase names), with `overrides`
    applied and the paths anchored at WORK_DIR (`work_dir`, else the setting).
    A name that is no setting is an error (typo).
    """
    cfg = {k: globals()[k] for k in _SETTING_NAMES}
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError(f"{_TAG} unknown setting {k!r}")
        cfg[k] = v
    wd = resolve_work_dir(cfg["WORK_DIR"] if work_dir is None else work_dir)
    cfg["WORK_DIR"] = wd
    for key in ("RESULTS_PATH", "TEMPLATES_DIR", "DEM_CACHE_DIR", "OUTPUT_DIR"):
        cfg[key] = anchor(cfg[key], wd)
    if not cfg["BASEMAP_IMAGE"]:
        cfg["BASEMAP_IMAGE"] = None                   # "" = none
    for key in ("DEM_FILE", "BASEMAP_IMAGE"):
        if cfg[key]:
            cfg[key] = anchor(cfg[key], wd)
    if cfg["DEM_URL_TEMPLATE"] and not is_url(cfg["DEM_URL_TEMPLATE"]):
        cfg["DEM_URL_TEMPLATE"] = anchor(cfg["DEM_URL_TEMPLATE"], wd)        # path pattern
    if cfg["SITE_DAT"] and cfg["SITE_DAT"] != "auto":
        cfg["SITE_DAT"] = anchor(cfg["SITE_DAT"], wd)
    src = cfg["SITES_FROM"]                           # None or a list of paths / patterns
    if src is None or (not isinstance(src, (str, os.PathLike)) and len(src) == 0) or src == "":
        cfg["SITES_FROM"] = None
    else:
        src = [src] if isinstance(src, (str, os.PathLike)) else list(src)
        cfg["SITES_FROM"] = [anchor(p, wd) if isinstance(p, (str, os.PathLike)) else p
                             for p in src]
    src = cfg["DIM_SOURCE"]
    if src != "results" and src:
        if isinstance(src, (str, os.PathLike)):
            cfg["DIM_SOURCE"] = anchor(src, wd)
        else:
            cfg["DIM_SOURCE"] = [anchor(p, wd) for p in src]
    runs = cfg["RUN_PATHS"]
    if runs:
        cfg["RUN_PATHS"] = [anchor(p, wd) for p in ([runs] if isinstance(runs, str) else runs)]
    else:
        cfg["RUN_PATHS"] = None
    for key in ("PROFILES", "LINES", "MARKERS", "TEXTS"):   # copies, with the files anchored
        items = cfg[key]
        items = [items] if isinstance(items, dict) else (list(items) if items else [])
        cfg[key] = [dict(it, file=anchor(it["file"], wd)) if isinstance(it, dict) and it.get("file")
                    else (dict(it) if isinstance(it, dict) else it) for it in items]
    return cfg


def check_settings(cfg: Dict[str, Any]) -> None:
    """Raise ValueError for a setting that cannot work (before any data is read)."""
    def one_of(key: str, allowed: Sequence[Any]) -> None:
        if cfg[key] not in allowed:
            raise ValueError(f"{key} = {cfg[key]!r}: must be one of {list(allowed)}")
    one_of("SITE_MATCH", ("auto", "coords", "id"))
    tol = cfg["SITE_MATCH_TOL"]
    if isinstance(tol, (int, float)) and tol >= 1.0:
        raise ValueError(f"SITE_MATCH_TOL = {tol!r}: given in km (0.015 = 15 m); this "
                         "looks like metres")
    one_of("BAND_AXIS", ("period", "frequency"))
    one_of("MAP_EXTENT_MODE", ("sites", "box", "center"))
    one_of("DISPLAY_COORDS", ("latlon", "km"))
    if cfg["DEM_SOURCE"] == "srtm":
        raise ValueError("DEM_SOURCE = 'srtm' does not exist any more: use 'copernicus30' (the "
                         "default), 'copernicus90', or 'skadi' (the AWS Terrain Tiles that 'srtm' "
                         "meant)")
    one_of("DEM_SOURCE", DEM_SOURCES)
    one_of("DEM_STYLE", DEM_STYLES)
    one_of("PAGE_BY", _PAGE_BY)
    one_of("CBAR_LOCATION", _CBAR_LOCATIONS)
    for key in ("CBAR_LENGTH", "CBAR_WIDTH"):
        v = cfg[key]
        if v is not None and not (isinstance(v, (int, float, np.integer, np.floating))
                                  and not isinstance(v, bool) and np.isfinite(v) and v > 0):
            raise ValueError(f"{key} = {v!r}: must be None or a number > 0 (cm)")
    check_appearance(cfg)
    check_label_settings(cfg)
    check_label_blocks(cfg)
    check_file_tag(cfg)
    check_panel_title(cfg)
    check_show_backend(cfg)
    check_basemap_image(cfg)
    mg = cfg["OVERLAY_CUT_MARGIN_KM"]
    if mg is not None and not (isinstance(mg, (int, float, np.integer, np.floating))
                               and not isinstance(mg, bool) and np.isfinite(mg) and mg >= 0):
        raise ValueError(f"OVERLAY_CUT_MARGIN_KM = {mg!r}: must be None or a number >= 0 (km)")
    sh = cfg["CBAR_SHRINK"]
    if not (isinstance(sh, (int, float, np.integer, np.floating)) and not isinstance(sh, bool)
            and 0.0 < sh <= 1.0):
        raise ValueError(f"CBAR_SHRINK = {sh!r}: must be a number in (0, 1]")
    if cfg["MAP_EXTENT_MODE"] == "box":
        b = cfg["MAP_BOX"]
        if b is None or len(b) != 4 or not (b[0] < b[1] and b[2] < b[3]):
            raise ValueError("MAP_BOX must be (lon_min, lon_max, lat_min, lat_max) "
                             "with lon_min < lon_max and lat_min < lat_max")
    if cfg["MAP_EXTENT_MODE"] == "center":
        c, s = cfg["MAP_CENTER"], cfg["MAP_SIZE_KM"]
        if c is None or len(c) != 2:
            raise ValueError("MAP_CENTER must be (lon, lat) for MAP_EXTENT_MODE = \"center\"")
        if len(s) != 2 or not (s[0] > 0 and s[1] > 0):
            raise ValueError("MAP_SIZE_KM must be (width, height) in km, both > 0")
    if cfg["DEM_SOURCE"] == "file" and not cfg["DEM_FILE"]:
        raise ValueError("DEM_SOURCE = \"file\" needs DEM_FILE")
    if cfg["DEM_SOURCE"] == "tiles" and not cfg["DEM_URL_TEMPLATE"]:
        raise ValueError("DEM_SOURCE = \"tiles\" needs DEM_URL_TEMPLATE")
    if cfg["DEM_SOURCE"] not in ("file", "none"):
        tile_kind(dem_template(cfg["DEM_SOURCE"], cfg["DEM_URL_TEMPLATE"]))      # ValueError
    if int(cfg["PANEL_COLS"]) < 1:
        raise ValueError("PANEL_COLS must be >= 1")
    if int(cfg["DEM_MAX_PIXELS"]) < 2:
        raise ValueError("DEM_MAX_PIXELS must be >= 2")
    parse_stat(cfg["ENS_STAT"])
    if cfg["MEMBER_NRMS_MAX"] is not None and not float(cfg["MEMBER_NRMS_MAX"]) > 0:
        raise ValueError("MEMBER_NRMS_MAX must be > 0 (or None)")
    one_of("LEGEND_LOC", _LEGEND_LOCS)
    check_workflow(cfg)
    check_measure_settings(cfg)
    check_dim_settings(cfg)
    check_pt_settings(cfg)
    check_overlay_specs(cfg)
    check_sites_settings(cfg)


# ---------------------------------------------------------------------------
# Measures: what the maps show, and their colour scales
# ---------------------------------------------------------------------------
def parse_measures(spec: Any) -> Tuple[str, ...]:
    """
    SITE_MEASURES as a tuple of names, in the order given and without repeats: the
    fit measures of misfit_measures (aliases "rms", "rmae", "rmed", "bias"),
    "distortion" (also "dist"), the dimensionality measures "dim" (also
    "dimensionality"), "ptdim", "ptskew", "ellipt", "swift", "bahr", and the phase
    tensor ellipses "pt" (also "ptell", "ptellipse", "ptellipses", "ellipses"). A
    name, "a, b" or a list; None = ("nrms",).
    ValueError for an unknown name or an empty list.
    """
    if spec is None:
        return ("nrms",)
    names = [t for t in re.split(r"[,;\s]+", spec.strip()) if t] if isinstance(spec, str) else spec
    allowed = ", ".join(mm.FIT_MEASURE_NAMES + (_DISTORTION,) + _DIM_MEASURES + (_PT,))
    bad = f"SITE_MEASURES = {spec!r}: one or more of {allowed}"
    try:
        names = [str(t).strip().lower() for t in names]
    except TypeError:
        raise ValueError(bad) from None
    out: List[str] = []
    for t in names:
        t = _DIM_ALIASES.get(t, t)
        if t in _PT_ALIASES:
            t = _PT
        if t in _DISTORTION_NAMES:
            t = _DISTORTION
        elif t not in _DIM_MEASURES and t != _PT:
            try:
                t = mm.site_measures([t])[0]
            except ValueError:
                raise ValueError(bad) from None
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError(bad)
    return tuple(out)


# ---------------------------------------------------------------------------
# The blocks (WORKFLOW)
# ---------------------------------------------------------------------------
_BLOCKS = ("sites", "nrms", "distortion", "waldim", "pt")
_BLOCK_DEFAULT = {"nrms": "nrms", "distortion": _DISTORTION, "waldim": "dim", "pt": _PT}


def measure_block(measure: str) -> str:
    """The block of a measure (canonical name): "distortion", "waldim", "pt", else "nrms" (fit measures)."""
    if measure == _DISTORTION:
        return "distortion"
    if measure in _DIM_MEASURES:
        return "waldim"
    if measure == _PT or measure.startswith(_PT + ":"):      # "pt:phimin": a fill quantity of the ellipses
        return "pt"
    return "nrms"


def workflow_blocks(workflow: Any) -> Tuple[str, ...]:
    """
    The blocks of a WORKFLOW setting, in the fixed order of _BLOCKS (the order of the list is not
    used). None and [] give (). ValueError for a value that is neither None nor a list / tuple, for a
    name that is no block and for a block that is listed twice.
    """
    if workflow is None:
        return ()
    if isinstance(workflow, (str, bytes)) or not isinstance(workflow, (list, tuple)):
        raise ValueError(f"WORKFLOW = {workflow!r}: must be None or a list of blocks ("
                         + ", ".join(_BLOCKS) + ")")
    listed: List[str] = []
    for item in workflow:
        if not isinstance(item, str) or item not in _BLOCKS:
            raise ValueError(f"WORKFLOW: unknown block {item!r}; use one of: " + ", ".join(_BLOCKS))
        if item in listed:
            raise ValueError(f"WORKFLOW: the block {item!r} is listed twice")
        listed.append(item)
    return tuple(b for b in _BLOCKS if b in listed)


def activated(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """The blocks of WORKFLOW (made), in the order of _BLOCKS; () for None and []."""
    return workflow_blocks(cfg["WORKFLOW"])


def active_measures(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """
    The measures that are made: the entries of SITE_MEASURES (parse_measures) whose block is
    switched on, then the default measure ("nrms", "distortion", "dim", "pt") of every
    measure block that is in WORKFLOW and has no entry. Empty if only "sites" (or nothing) is in it.
    """
    on = activated(cfg)
    out = [m for m in parse_measures(cfg["SITE_MEASURES"]) if measure_block(m) in on]
    for block, default in _BLOCK_DEFAULT.items():
        if block in on and not any(measure_block(m) == block for m in out):
            out.append(default)
    return tuple(out)


def dropped_measures(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """The entries of SITE_MEASURES that are not made, because their block is not in WORKFLOW."""
    on = activated(cfg)
    return tuple(m for m in parse_measures(cfg["SITE_MEASURES"]) if measure_block(m) not in on)


def check_workflow(cfg: Dict[str, Any]) -> None:
    """ValueError for a WORKFLOW that is not None or a list of different block names (an empty list is allowed)."""
    workflow_blocks(cfg["WORKFLOW"])


def fit_names(measures: Sequence[str]) -> Tuple[str, ...]:
    """The fit measures of `measures` that are computed besides nRMS."""
    return tuple(m for m in measures if m not in ("nrms", _DISTORTION, _PT) + _DIM_MEASURES)


def dim_names(measures: Sequence[str]) -> Tuple[str, ...]:
    """The dimensionality measures of `measures`."""
    return tuple(m for m in measures if m in _DIM_MEASURES)


def measure_label(measure: str) -> str:
    """"nRMS", "rMAE", ..., "distortion strength |C - I|", "median Swift skew", ..."""
    if measure in _DIM_MEASURES:
        return _DIM_LABELS[measure]
    if measure == _PT:
        return "phase tensor ellipses"
    return _DISTORTION_LABEL if measure == _DISTORTION else mm.MEASURE_LABELS[measure]


def measure_text(value: float, measure: str) -> str:
    """A value for a panel title: 2 decimals, 3 for mean, skew and kurt (never "-0.000")."""
    text = f"{value:.{3 if measure in mm.SIGNED_MEASURES else 2}f}"
    return text.lstrip("-") if float(text) == 0.0 else text


def sel_values(s: dict, measure: str = "nrms") -> Tuple[float, np.ndarray]:
    """(global value, value per site) of `measure` in the selection `s`."""
    if measure == "nrms":
        return s["nrms"], s["nrms_site"]
    return s["glob_m"][measure], s["site_m"][measure]


def _scales_of(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """MEASURE_SCALES with canonical measure names; ValueError if it is malformed."""
    spec = cfg["MEASURE_SCALES"] or {}
    if not isinstance(spec, dict):
        raise ValueError("MEASURE_SCALES must be a dict {measure: dict(cmap, reference, vmin, vmax)}")
    out: Dict[str, Dict[str, Any]] = {}
    for key, val in spec.items():
        try:
            name = parse_measures([key])[0]
        except ValueError:
            raise ValueError(f"MEASURE_SCALES: unknown measure {key!r}") from None
        if name in _DIM_CLASS_MEASURES:
            raise ValueError(f"MEASURE_SCALES[{key!r}]: a map of classes has no colour "
                             "scale; set colours with DIM_COLORS")
        if name == _PT:
            raise ValueError(f"MEASURE_SCALES[{key!r}]: the colour scales of the phase tensor "
                             "ellipses are PT_SCALES (one per fill colour)")
        if not isinstance(val, dict) or any(k not in _SCALE_KEYS for k in val):
            raise ValueError(f"MEASURE_SCALES[{key!r}] must be a dict with keys of "
                             f"{list(_SCALE_KEYS)}")
        out[name] = dict(val)
    return out


def check_measure_settings(cfg: Dict[str, Any]) -> None:
    """ValueError for a SITE_MEASURES, MEASURE_SCALES or DISTORTION_FILE that cannot work."""
    parse_measures(cfg["SITE_MEASURES"])
    scales = _scales_of(cfg)
    if scales:
        import matplotlib
        for name, val in scales.items():
            what = f"MEASURE_SCALES[{name!r}]"
            cmap = val.get("cmap")
            if "cmap" in val and not (isinstance(cmap, matplotlib.colors.Colormap)
                                      or cmap in matplotlib.colormaps):
                raise ValueError(f"{what}: cmap {cmap!r} is no matplotlib colour map")
            for k in ("reference", "vmin", "vmax"):
                v = val.get(k)
                if v is not None and not (isinstance(v, (int, float, np.integer, np.floating))
                                          and not isinstance(v, bool) and np.isfinite(v)):
                    raise ValueError(f"{what}: {k} = {v!r} must be None or a number")
    tpl = cfg["DISTORTION_FILE"]
    if tpl is not None:
        try:
            ok = isinstance(tpl, str) and bool(tpl.format(iter=1))
        except (KeyError, IndexError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"DISTORTION_FILE = {tpl!r}: None or a file name, {{iter}} = "
                             "iteration")


def measure_scale(measure: str, cfg: Dict[str, Any], *, spread: bool = False) -> Dict[str, Any]:
    """
    dict(cmap, reference, vmin, vmax) of the colour scale of `measure`. `spread` =
    ENS_STAT "std": CMAP_SPREAD, linear from 0 (nRMS keeps NRMS_VMIN / NRMS_VMAX).
    Else the default of the measure (see MEASURE_SCALES) updated by MEASURE_SCALES.
    """
    nrms = dict(cmap=cfg["CMAP_NRMS"], reference=cfg["NRMS_REFERENCE"], vmin=cfg["NRMS_VMIN"],
                vmax=cfg["NRMS_VMAX"])
    if measure in _DIM_VALUES:        # from the observed data: no ensemble spread
        out = dict(cmap=cfg["CMAP_SPREAD"], reference=None, vmin=0.0,
                   vmax=_DIM_VALUES[measure][1])
        out.update(_scales_of(cfg).get(measure, {}))
        return out
    if spread:
        if measure != "nrms":
            return dict(cmap=cfg["CMAP_SPREAD"], reference=None, vmin=0.0, vmax=None)
        return dict(nrms, cmap=cfg["CMAP_SPREAD"], reference=None,
                    vmin=0.0 if nrms["vmin"] is None else nrms["vmin"])
    if measure in ("nrms", "r_mae", "r_med", "std"):          # all expected to be 1
        out = nrms
    elif measure == "q95":
        out = dict(cmap=cfg["CMAP_NRMS"], reference=1.96, vmin=None, vmax=None)
    elif measure in mm.SIGNED_MEASURES:
        out = dict(cmap="RdBu_r", reference=0.0, vmin=None, vmax=None)
    else:                                                      # distortion strength
        out = dict(cmap=cfg["CMAP_SPREAD"], reference=None, vmin=0.0, vmax=None)
    out.update(_scales_of(cfg).get(measure, {}))
    return out


# ---------------------------------------------------------------------------
# Distortion strength
# ---------------------------------------------------------------------------
def distortion_strength(c_prime: Any) -> np.ndarray:
    """
    Strength of galvanic distortion |C - I|: the Frobenius norm of the matrix
    difference C' = C - I, for an array [..., 2, 2]; 0 = no distortion.
    """
    c = np.asarray(c_prime, float)
    return np.sqrt(np.sum(c * c, axis=(-2, -1)))


def read_distortion_text(path: str) -> Dict[int, Tuple[np.ndarray, bool]]:
    """
    {site id: (C' (2, 2), fixed)} of a distortion_iter<N>.dat (first line the
    number of sites, then: site id, C'xx, C'xy, C'yx, C'yy and, if there, the
    flag "fixed"); the matrices as femtic.read_distortion_file reads them.
    """
    _, c_prime = fm.fem.read_distortion_file(path)
    with open(path, "r", errors="replace") as fh:
        rows = [ln.split() for ln in fh.read().strip().splitlines()[1:]]
    if len(rows) != len(c_prime):
        raise ValueError(f"{len(rows)} lines but {len(c_prime)} matrices")
    return {int(p[0]): (np.asarray(c_prime[k], float),
                        len(p) > 5 and int(float(p[5])) != 0) for k, p in enumerate(rows)}


def read_run_distortion(results_path: str, iteration: int, *, file_template: Optional[str]
                        ) -> Tuple[Optional[Dict[int, Tuple[np.ndarray, bool]]], str]:
    """
    The distortion of one run: ({site id: (C' (2, 2), fixed)}, source) or (None, why
    there is none). First the /distortion group of the results file; without it the
    text file `file_template` ({iter} = `iteration`) next to the results file, whose
    type cannot be checked. Only the type "matrix difference" is used.
    """
    note = ""
    try:
        res = fm.fem.read_results_distortion(results_path, out=False)
    except Exception as exc:              # no h5py, damaged group, ...: try the text file
        res = None
        note = f" (/distortion of {os.path.basename(results_path)} not readable: {exc})"
    if res is not None:
        kind = int(res["type"])
        if kind == 0:
            return None, "the run has no distortion estimation"
        if kind != 1:
            return None, (f"distortion type {res['type_name']} is not implemented (only "
                          "ESTIMATE_DISTORTION_MATRIX_DIFFERENCE)")
        out = {int(r["site_id"]): (np.array([[r["param1"], r["param2"]],
                                             [r["param3"], r["param4"]]], float),
                                   bool(r["isFixed"])) for r in res["rows"]}
        if not out:
            return None, "the /distortion group of the results file is empty"
        return out, "/distortion of the results file"
    if not file_template:
        return None, "no /distortion group in the results file (DISTORTION_FILE = None)" + note
    p = os.path.join(os.path.dirname(os.path.abspath(results_path)),
                     file_template.format(iter=iteration))
    if not os.path.isfile(p):
        return None, (f"no /distortion group in the results file and no {os.path.basename(p)}"
                      + note)
    try:
        out = read_distortion_text(p)
    except Exception as exc:
        return None, f"{os.path.basename(p)} not readable: {exc}"
    if not out:
        return None, f"{os.path.basename(p)} holds no site"
    shown = file_template.replace("{iter}", "<N>")
    return out, f"text file {shown}, type not checked" + note


def distortion_per_site(dist: Dict[int, Tuple[np.ndarray, bool]], id_to_site: Dict[int, int],
                        n_sites: int) -> dict:
    """
    The distortion of the site ids on the sites: dict(strength (n_sites, NaN = none),
    cprime (n_sites, 2, 2), fixed (n_sites, bool), unmatched (ids without a site),
    n_multi (sites with several ids: their mean is taken)).
    """
    found: Dict[int, List[Tuple[np.ndarray, bool]]] = {}
    unmatched: List[int] = []
    for sid_, (cp, fixed) in dist.items():
        j = id_to_site.get(sid_)
        if j is None:
            unmatched.append(sid_)
        elif np.isfinite(cp).all():
            found.setdefault(j, []).append((cp, fixed))
    strength = np.full(n_sites, np.nan)
    cprime = np.full((n_sites, 2, 2), np.nan)
    is_fixed = np.zeros(n_sites, dtype=bool)
    for j, items in found.items():
        stack = np.array([cp for cp, _ in items])
        strength[j] = float(np.mean(distortion_strength(stack)))
        cprime[j] = stack.mean(axis=0)
        is_fixed[j] = all(f for _, f in items)
    return dict(strength=strength, cprime=cprime, fixed=is_fixed, unmatched=sorted(unmatched),
                n_multi=sum(1 for v in found.values() if len(v) > 1))


def distortion_selection(members: Sequence[dict], stat: str, used: np.ndarray, *,
                         ens: bool) -> Optional[dict]:
    """
    The distortion strength as a selection for plot_page and the tables, from the
    members with "dist" (distortion_per_site); None if no site in `used` has a value.
    Single run: the strength per site, global = median of the sites. Ensemble: `stat`
    over the members per site; global = `stat` over the members of the site median
    of each member (not the median of the mapped values). X (members x sites), M
    (members with distortion).
    """
    have = [m for m in members if m.get("dist") is not None]
    if not have:
        return None
    x = np.vstack([m["dist"]["strength"] for m in have])
    n_sites = x.shape[1]
    med = np.array([np.median(r[used][np.isfinite(r[used])]) if np.isfinite(r[used]).any()
                    else np.nan for r in x])
    if ens:
        value, glob = ens_statistic(x, stat), float(ens_statistic(med, stat))
    else:
        value, glob = x[0], float(med[0])
    n = int(np.isfinite(x[:, used]).any(axis=0).sum())
    if n == 0:
        return None
    if not ens:
        sub = f"median of the sites = {glob:.3f}, {n} sites"
    elif parse_stat(stat)[0] == "std":
        sub = f"std of the site median = {glob:.3f} (M = {len(have)}), {n} sites"
    else:
        sub = (f"site median = {glob:.3f} ({stat_words(stat)} of M = {len(have)} members), "
               f"{n} sites")
    return dict(band="distortion", comp="strength", head=_DISTORTION_LABEL, n=n,
                nrms=float("nan"), nrms_site=np.full(n_sites, np.nan),
                glob_m={_DISTORTION: glob}, site_m={_DISTORTION: value},
                sub_m={_DISTORTION: sub}, X=x, M=len(have))


def format_distortion(sel: dict, used: np.ndarray, *, ens: bool, stat: str,
                      members: Sequence[dict]) -> str:
    """Plain-text section of the summary about the distortion strength."""
    v = sel["site_m"][_DISTORTION][used]
    v = v[np.isfinite(v)]
    have = [m for m in members if m.get("dist") is not None]
    fixed = np.all([m["dist"]["fixed"] | ~np.isfinite(m["dist"]["strength"]) for m in have],
                   axis=0) & np.isfinite(sel["X"]).any(axis=0)
    cols = ("sites", "min", "median", "max", "fixed")
    row = (str(v.size), _fmt(float(v.min()), 3) if v.size else "",
           _fmt(float(np.median(v)), 3) if v.size else "",
           _fmt(float(v.max()), 3) if v.size else "", str(int(fixed[used].sum())))
    w = [max(len(c), len(r)) for c, r in zip(cols, row)]
    line = "-" * (sum(w) + 2 * (len(w) - 1))
    head = ["distortion strength |C - I| of the sites (Frobenius norm of the estimated matrix "
            "difference C')",
            "source: " + "; ".join(sorted({m["dist_source"] for m in have}))
            + (f"; {len(have)} of {len(members)} members, statistic: {stat_words(stat)}"
               if ens else "")]
    if ens:
        head.append(f"site median of each member, {stat_words(stat)} over the members: "
                    f"{_fmt(sel['glob_m'][_DISTORTION], 3)}; table below: the mapped site values")
    out = head + ["", "=" * len(line), "  ".join(c.rjust(w[i]) for i, c in enumerate(cols)), line,
                  "  ".join(c.rjust(w[i]) for i, c in enumerate(row)), line,
                  "fixed = sites whose matrix was held fixed (not estimated) in the inversion"
                  + (", in every member that has them." if ens else ".")]
    return "\n".join(out) + "\n"


def write_distortion_table(stem: str, rows: Sequence[dict], sel: dict, used: np.ndarray,
                           members: Sequence[dict], *, ens: bool) -> str:
    """
    <stem>_distortion.csv: one row per site with a value: site, lat, lon, site_ids,
    distortion (the mapped value). Single run: also C' (cp_xx ... cp_yy) and fixed
    (1 / 0). Ensemble: also M, mean, median, std (ddof = 1), min, max of the member
    strengths and n_fixed (members in which the matrix was fixed).
    """
    p = f"{stem}_distortion.csv"
    kinds = ("mean", "median", "std", "min", "max")
    have = [m for m in members if m.get("dist") is not None]
    x = sel["X"]
    cnt = np.sum(np.isfinite(x), axis=0)
    stats_ = {k: ens_statistic(x, k) for k in kinds} if ens else {}
    n_fixed = np.sum([m["dist"]["fixed"] for m in have], axis=0)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "lat", "lon", "site_ids", "distortion"]
                   + (["M"] + list(kinds) + ["n_fixed"] if ens else
                      ["cp_xx", "cp_xy", "cp_yx", "cp_yy", "fixed"]))
        for j in used:
            if cnt[j] == 0:
                continue
            r = rows[j]
            out = [r["name"], f"{r['lat']:.6f}", f"{r['lon']:.6f}",
                   " ".join(str(i) for i in r.get("ids", [])),
                   _fmt(sel["site_m"][_DISTORTION][j])]
            if ens:
                out += [int(cnt[j])] + [_fmt(stats_[k][j]) for k in kinds] + [int(n_fixed[j])]
            else:
                d = have[0]["dist"]
                out += [_fmt(float(c)) for c in d["cprime"][j].ravel()] + [int(d["fixed"][j])]
            w.writerow(out)
    return p


# ---------------------------------------------------------------------------
# Sites: site.dat and the assignment of the site ids
# ---------------------------------------------------------------------------
def read_site_dat(path: str) -> List[Dict[str, Any]]:
    """
    Sites of a site.dat of mt_make_sitelist.py: columns name, lat, lon, elev,
    sitenum, easting, northing (comma or white-space separated; lines that
    do not fit, and comments, are skipped). Returns a list of dicts with these
    keys. ValueError if there is no site, or lat / lon are out of range.
    """
    out: List[Dict[str, Any]] = []
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = [x.strip() for x in (ln.split(",") if "," in ln else ln.split())]
            if len(p) < 7:
                continue
            try:
                out.append(dict(name=p[0], lat=float(p[1]), lon=float(p[2]),
                                elev=float(p[3]), sitenum=int(float(p[4])),
                                easting=float(p[5]), northing=float(p[6])))
            except ValueError:
                continue
    if not out:
        raise ValueError(f"no site (name, lat, lon, elev, sitenum, easting, northing) in {path}")
    lat = np.array([s["lat"] for s in out])
    lon = np.array([s["lon"] for s in out])
    if np.any(np.abs(lat) > 90.0) or np.any(np.abs(lon) > 180.0):
        raise ValueError(f"{path}: lat / lon out of range (columns name, lat, lon, ... "
                         "expected, in degrees)")
    return out


def site_search_dirs(templates_dir: str, work_dir: str) -> List[str]:
    """
    Directories searched for site.dat: TEMPLATES_DIR (inside WORK_DIR), WORK_DIR
    itself, and a directory of the same name next to WORK_DIR (the layout of an
    ensemble: <ensemble>/templates and <ensemble>/<member>).
    """
    wd = os.path.abspath(work_dir)
    sibling = os.path.join(os.path.dirname(wd), os.path.basename(os.path.normpath(templates_dir)))
    out: List[str] = []
    for d in (templates_dir, wd, sibling):
        if d not in out:
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# nRMS: residuals, selections, reduction
# ---------------------------------------------------------------------------


def _num(x: float) -> str:
    """Number for a label: 1000 (not 1e+03), 0.1, 3.16."""
    return f"{int(round(x))}" if x >= 1.0 and abs(x - round(x)) < 1e-9 * x else f"{x:.3g}"


def _band_label(k: int, per_decade: int, axis: str) -> str:
    """Label of band k for femtic_misfit.select_bands: "1 - 10 s", "100 - 1000 s" (not 1e+03)."""
    lo, hi = 10.0 ** (k / per_decade), 10.0 ** ((k + 1) / per_decade)
    return f"{_num(lo)} - {_num(hi)} {'s' if axis == 'period' else 'Hz'}"


def decade_bands(freq: np.ndarray, *, axis: str = "period", per_decade: int = 1,
                 min_n: int = 1) -> List[Tuple[str, np.ndarray]]:
    """
    [("all bands", mask), (label, mask), ...]: bands of `per_decade` per decade,
    anchored at whole decades, from short to long period (for axis "frequency":
    decreasing frequency); bands with fewer than `min_n` rows are dropped. The
    bands of femtic_misfit.select_bands, with labels like "1 - 10 s".
    """
    return fm.select_bands(np.asarray(freq, float), per_decade=per_decade, axis=axis,
                           min_n=int(min_n), label=_band_label)


def band_selections(freq: np.ndarray, spec: Union[str, Sequence[Any]], *, axis: str = "period",
                    per_decade: int = 1, min_n: int = 1) -> List[Tuple[str, np.ndarray]]:
    """
    [(label, row mask), ...] of the frequency bands. spec "all"; "decades" (all,
    then the bands of femtic_misfit.select_bands); or a list of "all" and
    (lo, hi) pairs, in s for axis "period", in Hz for "frequency" (lo <= x < hi).
    Bands with fewer than `min_n` rows are dropped ("all" is kept).
    """
    freq = np.asarray(freq, float)
    n = freq.size
    all_sel = ("all bands", np.ones(n, bool))
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s == "all":
            return [all_sel]
        if s in ("decades", "auto"):
            return decade_bands(freq, axis=axis, per_decade=int(per_decade), min_n=int(min_n))
        raise ValueError(f"BANDS = {spec!r}: \"all\", \"decades\" or a list")
    x = 1.0 / freq if axis == "period" else freq
    unit = "s" if axis == "period" else "Hz"
    out: List[Tuple[str, np.ndarray]] = []
    for item in spec:
        if isinstance(item, str):
            if item.strip().lower() != "all":
                raise ValueError(f"BANDS: {item!r} is not \"all\" or a (lo, hi) pair")
            out.append(all_sel)
            continue
        lo, hi = float(item[0]), float(item[1])
        if not (0.0 < lo < hi):
            raise ValueError(f"BANDS: ({lo}, {hi}) needs 0 < lo < hi")
        m = (x >= lo * (1.0 - 1e-9)) & (x < hi * (1.0 - 1e-9))
        label = f"{_num(lo)} - {_num(hi)} {unit}"
        if np.count_nonzero(m) < int(min_n):
            _say(f"band {label}: {int(np.count_nonzero(m))} data rows (BAND_MIN_N = "
                 f"{int(min_n)}), dropped.")
            continue
        out.append((label, m))
    return out


def component_selections(comp_names: np.ndarray, specs: Sequence[str],
                         groups: Dict[str, Sequence[str]]) -> List[Tuple[str, np.ndarray]]:
    """
    [(label, row mask), ...]. A spec is "all", a group of `groups`, a component
    name, or several joined by "+"; names and groups are not case sensitive.
    Selections that match no row are dropped (with a message).
    """
    names = np.char.lower(np.asarray(comp_names, dtype=str))
    glow = {str(k).lower(): [str(w).lower() for w in v] for k, v in groups.items()}
    out: List[Tuple[str, np.ndarray]] = []
    for spec in specs:
        sp = str(spec).strip()
        if sp.lower() == "all":
            out.append(("all", np.ones(names.size, bool)))
            continue
        m = np.zeros(names.size, bool)
        for tok in [t.strip() for t in sp.split("+") if t.strip()]:
            m |= np.isin(names, glow.get(tok.lower(), [tok.lower()]))
        if not m.any():
            _say(f"component selection {sp!r}: no data row, dropped.")
            continue
        out.append((sp, m))
    return out


def measures_pooled(r_re: np.ndarray, r_im: np.ndarray, mask: np.ndarray,
                    names: Sequence[str]) -> Dict[str, float]:
    """{name: value} of the fit measures `names` of the residuals of the rows in `mask`."""
    f = mm.fit_measures(np.concatenate([r_re[mask], r_im[mask]]))
    return {k: float(f[k]) for k in names}


def measures_per_site(r_re: np.ndarray, r_im: np.ndarray, mask: np.ndarray,
                      site_index: np.ndarray, n_sites: int,
                      names: Sequence[str]) -> Dict[str, np.ndarray]:
    """{name: value per site index} of the fit measures `names`; NaN where a site has no value."""
    out = {k: np.full(n_sites, np.nan) for k in names}
    rows = np.flatnonzero(mask & (site_index >= 0))
    if not names or rows.size == 0:
        return out
    rows = rows[np.argsort(site_index[rows], kind="stable")]
    for group in np.split(rows, np.flatnonzero(np.diff(site_index[rows])) + 1):
        r = np.concatenate([r_re[group], r_im[group]])
        r = r[np.isfinite(r)]
        if r.size == 0:
            continue
        f = mm.fit_measures(r)
        j = site_index[group[0]]
        for k in names:
            out[k][j] = f[k]
    return out


def compute_nrms(ds: dict, site_index: np.ndarray, n_sites: int,
                 bands: Sequence[Tuple[str, np.ndarray]],
                 comps: Sequence[Tuple[str, np.ndarray]], *,
                 base: Optional[np.ndarray] = None,
                 measures: Sequence[str] = ()) -> List[dict]:
    """
    One dict per (band, component selection) that has data: ib, ic, band, comp,
    n and nrms (global: all rows of the selection, assigned to a site or not),
    n_site and nrms_site (arrays per site index), n_unassigned (values of rows
    that belong to no site). `base` = rows to use at all (data types). `measures`
    = further fit measures (misfit_measures): glob_m {name: value} and site_m
    {name: array per site index}, from the same residuals (empty dicts without).
    """
    r_re, r_im = row_residuals(ds)
    if base is None:
        base = np.ones(r_re.size, bool)
    out: List[dict] = []
    for ib, (bl, bm) in enumerate(bands):
        for ic, (cl, cm) in enumerate(comps):
            m = bm & cm & base
            n_all, nr_all = nrms_pooled(r_re, r_im, m)
            if n_all == 0:
                _say(f"selection {bl} | {cl}: no usable value, skipped.")
                continue
            n_s, nr_s = nrms_per_site(r_re, r_im, m, site_index, n_sites)
            out.append(dict(ib=ib, ic=ic, band=bl, comp=cl, n=n_all, nrms=nr_all,
                            n_site=n_s, nrms_site=nr_s,
                            glob_m=measures_pooled(r_re, r_im, m, measures) if measures else {},
                            site_m=measures_per_site(r_re, r_im, m, site_index, n_sites,
                                                     measures),
                            n_unassigned=int(n_all - int(n_s.sum()))))
    return out


# ---------------------------------------------------------------------------
# Dimensionality of the observed impedances (modules/dimens.py)
# ---------------------------------------------------------------------------
def check_dim_settings(cfg: Dict[str, Any]) -> None:
    """ValueError for a DIM_* setting that cannot work."""
    if cfg["DIM_PAGE"] not in ("all", "band"):
        raise ValueError(f"DIM_PAGE = {cfg['DIM_PAGE']!r}: \"all\" or \"band\"")
    src = cfg["DIM_SOURCE"]
    items = [src] if isinstance(src, (str, os.PathLike)) else src
    if not (isinstance(items, (list, tuple)) and items
            and all(isinstance(p, (str, os.PathLike)) and str(p) for p in items)):
        raise ValueError(f"DIM_SOURCE = {src!r}: \"results\", a path or a list of paths")
    for key in _DIM_SETTINGS:
        v = cfg[key]
        if v is None and key in ("DIM_ERROR_PERCENT", "DIM_MISSING_ERROR_PERCENT"):
            continue
        if not (isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, bool) and np.isfinite(v) and v >= 0):
            raise ValueError(f"{key} = {v!r}: must be a number >= 0")
    opts = cfg["DIM_OPTIONS"]
    if not isinstance(opts, dict):
        raise ValueError("DIM_OPTIONS must be a dict of keywords")
    for key in opts:
        if key in _DIM_NO_OPTIONS:
            raise ValueError(f"DIM_OPTIONS[{key!r}]: the bands are those of BANDS")
        if key in _DIM_SETTINGS.values():
            raise ValueError(f"DIM_OPTIONS[{key!r}]: use the setting DIM_...")
    colors = cfg["DIM_COLORS"]
    if not isinstance(colors, dict):
        raise ValueError("DIM_COLORS must be a dict {class name: colour}")
    if colors:
        from matplotlib.colors import is_color_like
        for key, value in colors.items():
            if key not in _DIM_CLASS_COLORS:
                raise ValueError(f"DIM_COLORS: unknown class {key!r} (one of "
                                 f"{', '.join(_DIM_CLASS_COLORS)})")
            if not is_color_like(value):
                raise ValueError(f"DIM_COLORS[{key!r}] = {value!r} is no colour")


def mt_rows(ds: dict) -> dict:
    """The impedance rows (data type MT) of a dataset, own observed data."""
    keep = np.asarray(ds["datatype_name"]) == "MT"
    keys = ("freq", "site_id", "component_name", "obs_re", "obs_im", "err_re", "err_im")
    return {k: np.asarray(ds[k])[keep] for k in keys}


def impedance_per_site(rows: dict, id_to_site: Dict[int, int]) -> Tuple[Dict[int, dict], dict]:
    """
    ({site index: data dict}, stats) from the impedance rows `rows` (mt_rows) of a
    results file, for dimens.classify_dimensionality: freq (descending), Z in
    mV/km/nT (the results file holds Ohm), Z_err = variance of the real and the
    imaginary part each (mean of the two squared errors), err_kind "var". Only
    frequencies with all four components, finite values and errors > 0 (as in
    the misfit). A row that repeats site, frequency and component is ignored (the
    first one counts). stats = n_repeated (rows), n_incomplete (frequencies).
    """
    comps = ("Zxx", "Zxy", "Zyx", "Zyy")
    ids = np.asarray(rows["site_id"]).astype(np.int64)
    uniq, inv = np.unique(ids, return_inverse=True)
    lut = np.array([id_to_site.get(int(u), -1) for u in uniq], dtype=np.int64)
    site = lut[inv] if ids.size else ids
    freq = np.asarray(rows["freq"], float)
    code = np.full(ids.size, -1)
    for k, name in enumerate(comps):
        code[np.asarray(rows["component_name"]) == name] = k
    vals = [np.asarray(rows[k], float) for k in ("obs_re", "obs_im", "err_re", "err_im")]
    ok = (site >= 0) & (code >= 0) & np.isfinite(freq) & (freq > 0.0)
    for v in vals:
        ok &= np.isfinite(v)
    ok &= (vals[2] > 0.0) & (vals[3] > 0.0)
    # every frequency that occurs at a site, usable or not: to count the incomplete
    seen = (site >= 0) & (code >= 0)
    n_seen = len(set(zip(site[seen].tolist(), freq[seen].tolist())))
    rows_ok = np.flatnonzero(ok)
    order = rows_ok[np.lexsort((code[rows_ok], -freq[rows_ok], site[rows_ok]))]  # stable
    first = np.ones(order.size, bool)
    if order.size > 1:
        first[1:] = ((np.diff(site[order]) != 0) | (np.diff(freq[order]) != 0)
                     | (np.diff(code[order]) != 0))
    n_repeated = int(order.size - first.sum())
    order = order[first]
    out: Dict[int, dict] = {}
    n_full = 0
    groups = np.split(order, np.flatnonzero(np.diff(site[order])) + 1) if order.size else []
    for g in groups:
        f, pos = np.unique(-freq[g], return_inverse=True)
        z = np.full((f.size, 4), np.nan, dtype=complex)
        var = np.full((f.size, 4), np.nan)
        z[pos, code[g]] = (vals[0][g] + 1j * vals[1][g]) / _OHM_PER_FIELD_UNIT
        var[pos, code[g]] = 0.5 * (vals[2][g] ** 2 + vals[3][g] ** 2) / _OHM_PER_FIELD_UNIT ** 2
        full = np.all(np.isfinite(var), axis=1)
        if full.any():
            out[int(site[g[0]])] = dict(freq=-f[full], Z=z[full].reshape(-1, 2, 2),
                                        Z_err=var[full].reshape(-1, 2, 2), err_kind="var",
                                        rot=0.0, Z_units="mV/km/nT")
            n_full += int(full.sum())
    return out, dict(n_repeated=n_repeated, n_incomplete=int(n_seen - n_full))


def same_impedances(a: Dict[int, dict], b: Dict[int, dict]) -> bool:
    """True if two results of impedance_per_site hold the same data (values, not errors)."""
    if set(a) != set(b):
        return False
    return all(a[j]["freq"].shape == b[j]["freq"].shape
               and np.allclose(a[j]["freq"], b[j]["freq"], rtol=1e-6, atol=0.0)
               and np.allclose(a[j]["Z"], b[j]["Z"], rtol=1e-6, atol=0.0) for j in a)


def classify_sites(cfg: Dict[str, Any], sites: Sequence[Dict[str, Any]],
                   data: Optional[Dict[int, dict]] = None) -> Tuple[Dict[int, dict], List[str]]:
    """
    ({site index: result of dimens.classify_dimensionality}, messages). `data` =
    impedance_per_site of the results file; None: the files of DIM_SOURCE, whose
    station names are matched to the names of site.dat (case and outer blanks
    ignored). Station name, lat and lon of the results are those of site.dat.
    Sites without a usable frequency are left out. OSError, ValueError,
    KeyError, ImportError of the reading and the analysis are passed on.
    """
    import dimens                      # only needed for these measures
    kw = {word: cfg[key] for key, word in _DIM_SETTINGS.items()}
    kw.update(cfg["DIM_OPTIONS"])
    notes: List[str] = []
    found: Dict[int, dict] = {}
    if data is not None:
        keys: Dict[str, int] = {}
        for j in sorted(data):
            name = str(sites[j]["name"]).strip() or f"site{j}"
            keys[name if name not in keys else f"{name}#{j}"] = j
        records = [dict(data[j], station=name) for name, j in keys.items()]
        if records:
            res = dimens.classify_dimensionality(records, **kw)
            found = {keys[name]: r for name, r in res.items()}
    else:
        res = dimens.classify_dimensionality(cfg["DIM_SOURCE"], **kw)
        by_name: Dict[str, int] = {}
        for j, st_ in enumerate(sites):
            by_name.setdefault(str(st_["name"]).strip().casefold(), j)
        lost = []
        for name, r in res.items():
            j = by_name.get(str(name).strip().casefold())
            if j is None:
                lost.append(name)
            elif j in found:
                notes.append(f"WARNING: DIM_SOURCE: {name!r} is a second data set of site "
                             f"{sites[j]['name']}; ignored.")
            else:
                found[j] = r
        if lost:
            notes.append(f"DIM_SOURCE: {len(lost)} of {len(res)} stations are not in site.dat: "
                         f"{', '.join(map(str, lost[:10]))}{' ...' if len(lost) > 10 else ''}.")
    out = {j: dict(r, station=sites[j]["name"], lat_deg=sites[j]["lat"],
                   lon_deg=sites[j]["lon"]) for j, r in sorted(found.items())
           if r["freq"].size}
    return out, notes


def dim_selections(results: Dict[int, dict], used: np.ndarray, n_sites: int,
                   measures: Sequence[str], cfg: Dict[str, Any]) -> Tuple[List[dict], dict]:
    """
    (selections, banded results) of the sites `used` that have a result. One
    selection per frequency band of BANDS (made as for nRMS, from the
    frequencies of these sites, a site frequency counting as four rows for
    BAND_MIN_N): ib, band, comp "", head, n (sites with data in the band),
    site_m {measure: array per site index; classes as positions on the colour
    bar}, codes {class measure: class codes}, glob_m, sub_m. Banded results =
    {name: result with "bands"} for dimens.write_summary.
    """
    import dimens
    have = [int(j) for j in used if int(j) in results]
    if not have:
        return [], {}
    freq = np.concatenate([results[j]["freq"] for j in have])
    bounds = np.cumsum([0] + [results[j]["freq"].size for j in have])
    bands = band_selections(np.repeat(freq, 4), cfg["BANDS"], axis=cfg["BAND_AXIS"],
                            per_decade=cfg["BAND_PER_DECADE"], min_n=cfg["BAND_MIN_N"])
    per_site: Dict[int, List[dict]] = {j: [] for j in have}
    sels: List[dict] = []
    for ib, (label, mask4) in enumerate(bands):
        mask = mask4[::4]
        if not mask.any():
            continue
        tmin, tmax = float(1.0 / freq[mask].max()), float(1.0 / freq[mask].min())
        values = {m: np.full(n_sites, np.nan) for m in measures}
        codes = {m: np.full(n_sites, np.nan) for m in measures if m in _DIM_CLASS_MEASURES}
        n = 0
        for k, j in enumerate(have):
            members = np.flatnonzero(mask[bounds[k]:bounds[k + 1]])
            summary = dimens.summarise_band(results[j], members)
            summary.update(label=label, period_min=tmin, period_max=tmax,
                           freq_min=1.0 / tmax, freq_max=1.0 / tmin)
            per_site[j].append(summary)
            if not members.size:
                continue
            n += 1
            for m in measures:
                if m in _DIM_CLASS_MEASURES:
                    code = summary["class_id" if m == "dim" else "pt_class"]
                    codes[m][j] = code
                    values[m][j] = _DIM_CODES[m].index(code)
                else:
                    values[m][j] = summary[_DIM_VALUES[m][0]]
        glob_m, sub_m = {}, {}
        for m in measures:
            v = values[m][used]
            v = v[np.isfinite(v)]
            if m in _DIM_CLASS_MEASURES:
                names = dimens.CLASS_NAMES if m == "dim" else dimens.PT_CLASS_NAMES
                c = codes[m][used]
                c = c[np.isfinite(c)].astype(int)
                found = sorted(((int(np.sum(c == k)), -k) for k in np.unique(c)), reverse=True)
                text = ", ".join(f"{names[-k]} {num}" for num, k in found[:3])
                glob_m[m] = float("nan")
                sub_m[m] = f"n = {n}: {text}" + (", ..." if len(found) > 3 else "")
            else:
                glob_m[m] = float(np.median(v)) if v.size else float("nan")
                shown = f"{glob_m[m]:.2f}" if v.size else "-"
                sub_m[m] = f"median of the sites = {shown}, n = {n}"
        sels.append(dict(ib=ib, ic=0, band=label, comp="", head=label, n=n, site_m=values,
                         codes=codes, glob_m=glob_m, sub_m=sub_m))
    banded: Dict[str, dict] = {}
    for j in have:
        name = str(results[j]["station"])
        banded[name if name not in banded else f"{name}#{j}"] = dict(results[j],
                                                                    bands=per_site[j])
    return sels, banded


def dim_style(measure: str, sels: Sequence[dict], used: np.ndarray,
              cfg: Dict[str, Any]) -> dict:
    """dict(cmap, norm, extend, ticks, reference) of the maps of a dimensionality measure."""
    if measure in _DIM_CLASS_MEASURES:
        import dimens
        from matplotlib.colors import BoundaryNorm, ListedColormap
        table = dimens.CLASS_NAMES if measure == "dim" else dimens.PT_CLASS_NAMES
        names = [table[k] for k in _DIM_CODES[measure]]
        colors = dict(_DIM_CLASS_COLORS, **cfg["DIM_COLORS"])
        cmap = ListedColormap([colors[t] for t in names])
        norm = BoundaryNorm(np.arange(len(names) + 1) - 0.5, cmap.N)
        return dict(cmap=cmap, norm=norm, extend="neither", reference=None,
                    ticks=(list(range(len(names))), names))
    scale = measure_scale(measure, cfg)
    allv = np.concatenate([s["site_m"][measure][used] for s in sels] or [[]])
    norm, extend = make_norm(allv, vmin=scale["vmin"], vmax=scale["vmax"],
                             reference=scale["reference"], floor=0.0,
                             name=f"the reference of {measure}", say=_say)
    return dict(cmap=scale["cmap"], norm=norm, extend=extend, reference=scale["reference"],
                ticks=None)


def format_dimensionality(sels: Sequence[dict], banded: dict, *,
                          header: Sequence[str]) -> str:
    """Plain-text tables for the summary: sites per class and band, medians of the sites."""
    import dimens
    table = dimens.survey_summary(banded)
    labels = [str(v) for v in table["band_label"]]
    wide = max([len(v) for v in labels] + [4])
    short = {"undetermined": "undet", "3D/2Dtw": "3/2tw", "3D/2D": "3/2D",
             "3D/2Ddiag": "3/2dg", "3D/1D2D": "3/12D", "ANIS-HINT1": "ANIS1",
             "ANIS-HINT2": "ANIS2", "undefined": "undef"}
    out = list(header)
    for title, prefix, codes in (("WAL class", "class", _DIM_CODES["dim"]),
                                 ("phase tensor class", "pt_class", _DIM_CODES["ptdim"])):
        names = [str(table[prefix + "_names"][k]) for k in codes]
        head = f"{'band':<{wide}s} {'sites':>5s}" + "".join(
            f" {short.get(t, t):>6s}" for t in names)
        out += ["", f"number of sites per band: {title}", "=" * len(head), head, "-" * len(head)]
        for i, label in enumerate(labels):
            counts = table[prefix + "_site_counts"][i]
            out.append(f"{label:<{wide}s} {int(counts.sum()):5d}" + "".join(
                f" {int(counts[k]):6d}" for k in codes))
        out.append("-" * len(head))
    keys = [("pt_abs_beta_deg", "|beta|"), ("pt_ellipticity_median", "ellip"),
            ("swift_skew", "swift"), ("bahr_skew", "bahr")]
    head = f"{'band':<{wide}s}" + "".join(f" {t:>7s}" for _, t in keys)
    out += ["", "median over the sites of the band values (|beta| in deg)", "=" * len(head),
            head, "-" * len(head)]
    for i, label in enumerate(labels):
        line = f"{label:<{wide}s}"
        for key, _ in keys:
            v = table[key][:, i]
            v = v[np.isfinite(v)]
            line += f" {np.median(v):7.3g}" if v.size else f" {'-':>7s}"
        out.append(line)
    out.append("-" * len(head))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Phase tensor ellipses (SITE_MEASURES "pt")
# ---------------------------------------------------------------------------
def _is_real(v: Any) -> bool:
    """True for a finite int or float (not a bool)."""
    return (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            and bool(np.isfinite(v)))


def pt_quantities(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """
    PT_COLOR as a tuple of fill colours: "phimin", "phimax", "beta" (also "skew"),
    "ellipticity" (also "ellipt") and "ptdim" (also "ptclass", "class"), in the
    order given, without repeats. A name, "a, b" or a list. ValueError otherwise.
    """
    spec = cfg["PT_COLOR"]
    bad = f"PT_COLOR = {spec!r}: one or more of {', '.join(_PT_QUANTITIES)}"
    names = [t for t in re.split(r"[,;\s]+", spec.strip()) if t] if isinstance(spec, str) else spec
    try:
        names = [str(t).strip().lower() for t in names]
    except TypeError:
        raise ValueError(bad) from None
    out: List[str] = []
    for t in names:
        t = _PT_QUANTITY_ALIASES.get(t, t)
        if t not in _PT_QUANTITIES:
            raise ValueError(bad)
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError(bad)
    return tuple(out)


def check_pt_settings(cfg: Dict[str, Any]) -> None:
    """ValueError for a PT_* setting that cannot work."""
    def one_of(key: str, allowed: Sequence[Any]) -> None:
        if cfg[key] not in allowed:
            raise ValueError(f"{key} = {cfg[key]!r}: must be one of {list(allowed)}")
    one_of("PT_SOURCE", _PT_SOURCES)
    one_of("PT_DATA", _PT_DATA)
    one_of("PT_FT_CONVENTION", _PT_FT)
    one_of("PT_PAGE", _PT_PAGES)
    pt_quantities(cfg)
    size = cfg["PT_SIZE_KM"]
    if size is not None and not (_is_real(size) and size > 0):
        raise ValueError(f"PT_SIZE_KM = {size!r}: must be None or a number > 0 (km)")
    if not isinstance(cfg["PT_NORMALIZE"], (bool, np.bool_)):
        raise ValueError(f"PT_NORMALIZE = {cfg['PT_NORMALIZE']!r}: must be True or False")
    if not _is_real(cfg["PT_ROTATE_DEG"]):
        raise ValueError(f"PT_ROTATE_DEG = {cfg['PT_ROTATE_DEG']!r}: must be a number (deg)")
    for key in ("PT_LW", "PT_CAL_LW"):
        if not (_is_real(cfg[key]) and cfg[key] >= 0):
            raise ValueError(f"{key} = {cfg[key]!r}: must be a number >= 0 (pt)")
    if not (_is_real(cfg["PT_ALPHA"]) and 0.0 <= cfg["PT_ALPHA"] <= 1.0):
        raise ValueError(f"PT_ALPHA = {cfg['PT_ALPHA']!r}: must be a number in [0, 1]")
    from matplotlib.colors import is_color_like
    for key in ("PT_EDGECOLOR", "PT_CAL_COLOR"):
        if not is_color_like(cfg[key]):
            raise ValueError(f"{key} = {cfg[key]!r} is no colour")
    scales = cfg["PT_SCALES"]
    if not isinstance(scales, dict):
        raise ValueError("PT_SCALES must be a dict {fill colour: dict(cmap, reference, vmin, vmax)}")
    import matplotlib
    for key, val in scales.items():
        what = f"PT_SCALES[{key!r}]"
        name = _PT_QUANTITY_ALIASES.get(str(key).lower(), str(key).lower())
        if name not in _PT_QUANTITIES:
            raise ValueError(f"{what}: unknown fill colour (one of {', '.join(_PT_QUANTITIES)})")
        if name == "ptdim":
            raise ValueError(f"{what}: a map of classes has no colour scale; set colours with "
                             "DIM_COLORS")
        if not isinstance(val, dict) or any(k not in _SCALE_KEYS for k in val):
            raise ValueError(f"{what} must be a dict with keys of {list(_SCALE_KEYS)}")
        cmap = val.get("cmap")
        if "cmap" in val and not (isinstance(cmap, matplotlib.colors.Colormap)
                                  or cmap in matplotlib.colormaps):
            raise ValueError(f"{what}: cmap {cmap!r} is no matplotlib colour map")
        for k in ("reference", "vmin", "vmax"):
            if val.get(k) is not None and not _is_real(val[k]):
                raise ValueError(f"{what}: {k} = {val[k]!r} must be None or a number")


def pt_rows(ds: dict) -> dict:
    """
    The rows of the data types MT and PT of a dataset, with observed and calculated
    values and errors (own data of the member; the DATATYPES filter does not enter).
    """
    keep = np.isin(np.asarray(ds["datatype_name"]), ("MT", "PT"))
    keys = ("freq", "site_id", "datatype_name", "component_name", "obs_re", "obs_im",
            "cal_re", "cal_im", "err_re", "err_im")
    return {k: np.asarray(ds[k])[keep] for k in keys}


def phase_tensor(z: np.ndarray) -> np.ndarray:
    """
    Phase tensors Phi = X^-1 Y (..., 2, 2) of impedances z = X + iY (..., 2, 2)
    (Caldwell et al., 2004), for the time convention exp(+i w t); NaN where X is
    singular. The units of z do not matter.
    """
    x, y = np.real(z), np.imag(z)
    a, b, c, d = x[..., 0, 0], x[..., 0, 1], x[..., 1, 0], x[..., 1, 1]
    e, f, g, h = y[..., 0, 0], y[..., 0, 1], y[..., 1, 0], y[..., 1, 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        det = a * d - b * c
        det = np.where(det == 0.0, np.nan, det)
        rows = [np.stack([d * e - b * g, d * f - b * h], axis=-1),
                np.stack([a * g - c * e, a * h - c * f], axis=-1)]
        return np.stack(rows, axis=-2) / det[..., None, None]


def pt_parameters(pt: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Parameters of phase tensors `pt` (..., 2, 2) after Caldwell et al. (2004), as in
    dimens: phimax, phimin [deg] = arctan of the principal values pmax, pmin (pmin
    < 0 if det < 0); alpha, beta [deg]; azimuth [deg, 0 .. 180) = alpha - beta, the
    direction of the major axis of the ellipse of the tensor, clockwise from the x
    axis of the data; ellipticity = (pmax - pmin) / (pmax + pmin).
    """
    p11, p12 = pt[..., 0, 0], pt[..., 0, 1]
    p21, p22 = pt[..., 1, 0], pt[..., 1, 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        beta = 0.5 * np.rad2deg(np.arctan2(p12 - p21, p11 + p22))
        alpha = 0.5 * np.rad2deg(np.arctan2(p12 + p21, p11 - p22))
        half_diff = 0.5 * np.hypot(p11 - p22, p12 + p21)
        half_sum = 0.5 * np.hypot(p11 + p22, p12 - p21)
        pmax, pmin = half_sum + half_diff, half_sum - half_diff
        return dict(phimax=np.rad2deg(np.arctan(pmax)), phimin=np.rad2deg(np.arctan(pmin)),
                    pmax=pmax, pmin=pmin, alpha=alpha, beta=beta,
                    azimuth=np.mod(alpha - beta, 180.0), ellipticity=half_diff / half_sum)


def circular_mean(angle: Any, period: float = 180.0) -> float:
    """
    Mean of angles [deg] that repeat after `period` (180 for the direction of an
    axis): the angle of the mean of the unit vectors at `period` / 360 x the
    angle, in (-period / 2, period / 2]; NaN without a finite value or if they cancel.
    """
    a = np.asarray(angle, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    m = np.mean(np.exp(2j * np.pi * a / period))
    if abs(m) < 1e-9:
        return float("nan")
    return float(np.angle(m) * period / (2.0 * np.pi))


def ft_sign(tensors: Sequence[np.ndarray], convention: str) -> Tuple[float, float, int]:
    """
    (sign, agreement, n): the factor for phase tensors so that they follow the time
    convention exp(+i w t), the share of the n tensors whose trace has the sign
    that this convention gives (positive), NaN without a finite trace. "auto" = -1
    if more traces are negative than positive; "e+iwt" = +1, "e-iwt" = -1 (a
    tensor changes its sign with the conjugate of Z).
    """
    parts = [np.asarray(t)[..., 0, 0] + np.asarray(t)[..., 1, 1] for t in tensors]
    trace = np.concatenate(parts) if parts else np.zeros(0)
    trace = trace[np.isfinite(trace)]
    pos, neg = int(np.sum(trace > 0)), int(np.sum(trace < 0))
    if convention == "auto":
        sign = -1.0 if neg > pos else 1.0
    else:
        sign = 1.0 if convention == "e+iwt" else -1.0
    share = (pos if sign > 0 else neg) / trace.size if trace.size else float("nan")
    return sign, float(share), int(trace.size)


def tensors_per_site(rows: dict, id_to_site: Dict[int, int],
                     kind: str) -> Tuple[Dict[int, dict], dict]:
    """
    ({site index: dict(freq, obs, cal, how)}, stats) of the rows `rows` (pt_rows).
    kind "Z": data type MT, the phase tensors are computed from the observed and
    the calculated impedances; "PT": data type PT, the rows are the tensors. freq
    is descending; obs and cal (n, 2, 2) are the tensors as they are (no time
    convention applied); how = kind. Used are frequencies with all four components,
    finite observed and calculated values and observed errors > 0 (as in the
    misfit); a row that repeats site, frequency and component is ignored (the
    first one counts). stats = n_repeated (rows), n_incomplete (frequencies).
    """
    datatype, comps = ("MT", _PT_Z_COMPONENTS) if kind == "Z" else ("PT", _PT_P_COMPONENTS)
    sel = np.asarray(rows["datatype_name"]) == datatype
    if not sel.any():
        return {}, dict(n_repeated=0, n_incomplete=0)
    r = {k: np.asarray(v)[sel] for k, v in rows.items()}
    ids = np.asarray(r["site_id"]).astype(np.int64)
    uniq, inv = np.unique(ids, return_inverse=True)
    lut = np.array([id_to_site.get(int(u), -1) for u in uniq], dtype=np.int64)
    site = lut[inv]
    freq = np.asarray(r["freq"], float)
    code = np.full(ids.size, -1)
    for k, name in enumerate(comps):
        code[np.asarray(r["component_name"]) == name] = k
    cols = ["obs_re", "cal_re", "err_re"] + (["obs_im", "cal_im", "err_im"] if kind == "Z" else [])
    vals = {k: np.asarray(r[k], float) for k in cols}
    ok = (site >= 0) & (code >= 0) & np.isfinite(freq) & (freq > 0.0)
    for k in cols:
        ok &= np.isfinite(vals[k])
    ok &= vals["err_re"] > 0.0
    if kind == "Z":
        ok &= vals["err_im"] > 0.0
    seen = (site >= 0) & (code >= 0)       # every frequency of a site, usable or not
    n_seen = len(set(zip(site[seen].tolist(), freq[seen].tolist())))
    rows_ok = np.flatnonzero(ok)
    order = rows_ok[np.lexsort((code[rows_ok], -freq[rows_ok], site[rows_ok]))]   # stable
    first = np.ones(order.size, bool)
    if order.size > 1:
        first[1:] = ((np.diff(site[order]) != 0) | (np.diff(freq[order]) != 0)
                     | (np.diff(code[order]) != 0))
    n_repeated = int(order.size - first.sum())
    order = order[first]
    out: Dict[int, dict] = {}
    n_full = 0
    groups = np.split(order, np.flatnonzero(np.diff(site[order])) + 1) if order.size else []
    for g in groups:
        f, pos = np.unique(-freq[g], return_inverse=True)
        dtype = complex if kind == "Z" else float
        obs = np.full((f.size, 4), np.nan, dtype=dtype)
        cal = np.full((f.size, 4), np.nan, dtype=dtype)
        if kind == "Z":
            obs[pos, code[g]] = vals["obs_re"][g] + 1j * vals["obs_im"][g]
            cal[pos, code[g]] = vals["cal_re"][g] + 1j * vals["cal_im"][g]
        else:
            obs[pos, code[g]] = vals["obs_re"][g]
            cal[pos, code[g]] = vals["cal_re"][g]
        full = np.all(np.isfinite(obs), axis=1) & np.all(np.isfinite(cal), axis=1)
        if full.any():
            o, c = obs[full].reshape(-1, 2, 2), cal[full].reshape(-1, 2, 2)
            if kind == "Z":
                o, c = phase_tensor(o), phase_tensor(c)
            out[int(site[g[0]])] = dict(freq=-f[full], obs=o, cal=c, how=kind)
            n_full += int(full.sum())
    return out, dict(n_repeated=n_repeated, n_incomplete=int(n_seen - n_full))


def build_pt_sites(rows: dict, id_to_site: Dict[int, int],
                   cfg: Dict[str, Any]) -> Tuple[Dict[int, dict], dict]:
    """
    ({site index: dict(freq, obs, cal, how, par_obs, par_cal)}, stats) of the rows
    `rows` (pt_rows) of a member, as PT_SOURCE says: "auto" = the PT rows of a site if
    it has them, else its tensors computed from the impedances. The time convention
    (PT_FT_CONVENTION) is applied to the tensors of all sites together; par_obs and
    par_cal = pt_parameters of the observed and the calculated tensors. stats =
    n_pt, n_z (sites from PT rows / from impedances), n_repeated, n_incomplete,
    sign, agreement, n_trace (see ft_sign).
    """
    src = cfg["PT_SOURCE"]
    from_z, st_z = tensors_per_site(rows, id_to_site, "Z") if src in ("auto", "impedance") \
        else ({}, dict(n_repeated=0, n_incomplete=0))
    from_p, st_p = tensors_per_site(rows, id_to_site, "PT") if src in ("auto", "results") \
        else ({}, dict(n_repeated=0, n_incomplete=0))
    merged = dict(from_z)
    merged.update(from_p)                                  # PT rows win in "auto"
    sign, agree, n_trace = ft_sign([s["obs"] for s in merged.values()], cfg["PT_FT_CONVENTION"])
    sites: Dict[int, dict] = {}
    for j in sorted(merged):
        s = merged[j]
        obs, cal = sign * s["obs"], sign * s["cal"]
        sites[j] = dict(freq=s["freq"], obs=obs, cal=cal, how=s["how"],
                        par_obs=pt_parameters(obs), par_cal=pt_parameters(cal))
    stats = dict(n_pt=sum(1 for s in sites.values() if s["how"] == "PT"),
                 n_z=sum(1 for s in sites.values() if s["how"] == "Z"),
                 n_repeated=st_z["n_repeated"] + st_p["n_repeated"],
                 n_incomplete=st_z["n_incomplete"] + st_p["n_incomplete"],
                 sign=sign, agreement=agree, n_trace=n_trace)
    return sites, stats


def same_tensors(a: Dict[int, dict], b: Dict[int, dict]) -> bool:
    """True if two results of build_pt_sites hold the same observed tensors (not the calculated ones)."""
    if set(a) != set(b):
        return False
    return all(a[j]["freq"].shape == b[j]["freq"].shape
               and np.allclose(a[j]["freq"], b[j]["freq"], rtol=1e-6, atol=0.0)
               and np.allclose(a[j]["obs"], b[j]["obs"], rtol=1e-6, atol=1e-12, equal_nan=True)
               for j in a)


def pt_class_codes(beta: np.ndarray, ellipticity: np.ndarray, beta_threshold: float,
                   ellipticity_threshold: float) -> np.ndarray:
    """Phase tensor class per frequency (_PT_CLASS_NAMES), as dimens: |beta| above the threshold 3D, else
    ellipticity above its threshold 2D, else 1D; 0 where a value is not finite."""
    beta = np.asarray(beta, float)
    ell = np.asarray(ellipticity, float)
    code = np.where(np.abs(beta) > beta_threshold, 3, np.where(ell > ellipticity_threshold, 2, 1))
    return np.where(np.isfinite(beta) & np.isfinite(ell), code, 0).astype(int)


def band_average(par: Dict[str, np.ndarray], members: np.ndarray, *, beta_threshold: float,
                 ellipticity_threshold: float) -> Dict[str, float]:
    """
    The tensor of a site in a band, from the parameters `par` (pt_parameters of its
    frequencies) of the rows `members`, the averages of dimens.summarise_band: the
    mean of phimax, phimin and ellipticity; the circular mean (period 180 deg) of the
    azimuth (returned in 0 .. 180) and of beta; pmax, pmin = tan(phimax), tan(phimin);
    cls = the most frequent class of the frequencies (the higher one in a tie; 0 if
    none is defined, -1 without a frequency); n_freq = number of frequencies.
    """
    out: Dict[str, float] = {}
    for k in ("phimax", "phimin", "ellipticity"):
        v = np.asarray(par[k])[members]
        v = v[np.isfinite(v)]
        out[k] = float(v.mean()) if v.size else float("nan")
    az = circular_mean(np.asarray(par["azimuth"])[members], 180.0)
    out["azimuth"] = float(np.mod(az, 180.0)) if np.isfinite(az) else float("nan")
    out["beta"] = circular_mean(np.asarray(par["beta"])[members], 180.0)
    with np.errstate(invalid="ignore", over="ignore"):
        out["pmax"] = float(np.tan(np.deg2rad(out["phimax"])))
        out["pmin"] = float(np.tan(np.deg2rad(out["phimin"])))
    codes = pt_class_codes(np.asarray(par["beta"])[members], np.asarray(par["ellipticity"])[members],
                           beta_threshold, ellipticity_threshold)
    number = np.bincount(codes, minlength=len(_PT_CLASS_NAMES))
    if not members.size:
        out["cls"] = -1.0
    elif not number[1:].any():
        out["cls"] = 0.0
    else:                                   # the last of the largest counts: the higher class in a tie
        out["cls"] = float(number.size - 1 - np.argmax(number[:0:-1]))
    out["n_freq"] = float(members.size)
    return out


def _pt_drawable(a: Dict[str, float]) -> bool:
    """
    True if a band average can be drawn and coloured. The azimuth may be undefined
    (the circular mean of the frequencies cancels) if the tensor is round, e.g. the
    response of a 1-D model: a circle has no direction.
    """
    if not all(np.isfinite(a[k]) for k in ("phimax", "phimin", "pmax", "pmin", "beta",
                                           "ellipticity")):
        return False
    if np.isfinite(a["azimuth"]):
        return True
    big = max(abs(a["pmax"]), abs(a["pmin"]))
    return bool(abs(a["pmax"] - a["pmin"]) <= _PT_ROUND * big)


def _pt_blank(n_sites: int) -> Dict[str, np.ndarray]:
    return {k: np.full(n_sites, np.nan) for k in _PT_FIELDS}


def pt_selections(data: Dict[int, dict], used: np.ndarray, n_sites: int,
                  cfg: Dict[str, Any]) -> List[dict]:
    """
    One selection per frequency band of BANDS for the sites `used` that have data in
    `data` (build_pt_sites), the bands made as for the dimensionality (from the
    frequencies of these sites, a site frequency counting as four rows for
    BAND_MIN_N): ib, band, comp "", head, n (sites with a tensor in the band),
    period (shortest, longest period of the data in the band), site_m {"pt:<colour>":
    value per site index; a class as its position on the colour bar}, codes {"pt:ptdim":
    class codes}, glob_m, sub_m, and pt = dict(fill, outline, how): the band tensors of
    every site as arrays per site index (fill = what is filled and coloured: observed,
    or calculated for PT_DATA "cal"; outline = the calculated ones for "both", else
    None) with the keys of _PT_FIELDS, and how = "PT" / "Z" per site. Sites without a
    drawable tensor in a band are NaN there.
    """
    have = [int(j) for j in used if int(j) in data]
    if not have:
        return []
    quantities = pt_quantities(cfg)
    freq = np.concatenate([data[j]["freq"] for j in have])
    bounds = np.cumsum([0] + [data[j]["freq"].size for j in have])
    bands = band_selections(np.repeat(freq, 4), cfg["BANDS"], axis=cfg["BAND_AXIS"],
                            per_decade=cfg["BAND_PER_DECADE"], min_n=cfg["BAND_MIN_N"])
    fill_key = "par_cal" if cfg["PT_DATA"] == "cal" else "par_obs"
    line_key = "par_cal" if cfg["PT_DATA"] == "both" else None
    kw = dict(beta_threshold=float(cfg["DIM_PT_BETA_THRESHOLD"]),
              ellipticity_threshold=float(cfg["DIM_PT_ELLIPTICITY_THRESHOLD"]))
    sels: List[dict] = []
    for ib, (label, mask4) in enumerate(bands):
        mask = mask4[::4]
        if not mask.any():
            continue
        tmin, tmax = float(1.0 / freq[mask].max()), float(1.0 / freq[mask].min())
        fill = _pt_blank(n_sites)
        line = _pt_blank(n_sites) if line_key else None
        how = np.full(n_sites, "", dtype="U4")
        n = 0
        for k, j in enumerate(have):
            members = np.flatnonzero(mask[bounds[k]:bounds[k + 1]])
            if not members.size:
                continue
            a = band_average(data[j][fill_key], members, **kw)
            if not _pt_drawable(a):
                continue
            for key in _PT_FIELDS:
                fill[key][j] = a[key]
            how[j] = data[j]["how"]
            n += 1
            if line is not None:
                c = band_average(data[j][line_key], members, **kw)
                if _pt_drawable(c):
                    for key in _PT_FIELDS:
                        line[key][j] = c[key]
        site_m, codes, glob_m, sub_m = {}, {}, {}, {}
        for q in quantities:
            key = f"pt:{q}"
            if q == "ptdim":
                cls = fill["cls"]
                codes[key] = cls
                site_m[key] = np.array([_PT_CODES.index(int(c)) if np.isfinite(c) else np.nan
                                        for c in cls])
                c = cls[used]
                c = c[np.isfinite(c)].astype(int)
                found = sorted(((int(np.sum(c == t)), -t) for t in np.unique(c)), reverse=True)
                text = ", ".join(f"{_PT_CLASS_NAMES[-t]} {num}" for num, t in found[:3])
                glob_m[key] = float("nan")
                sub_m[key] = f"n = {n}: {text}" + (", ..." if len(found) > 3 else "")
            else:
                site_m[key] = fill[q].copy()      # q is also the name of the parameter
                v = site_m[key][used]
                v = v[np.isfinite(v)]
                glob_m[key] = float(np.median(v)) if v.size else float("nan")
                shown = f"{glob_m[key]:.2f}" if v.size else "-"
                sub_m[key] = f"median of the sites = {shown}, n = {n}"
        sels.append(dict(ib=ib, ic=0, band=label, comp="", head=label, n=n, period=(tmin, tmax),
                         site_m=site_m, codes=codes, glob_m=glob_m, sub_m=sub_m,
                         pt=dict(fill=fill, outline=line, how=how)))
    return sels


def slice_pt_selection(s: dict, used: np.ndarray) -> dict:
    """The selection `s` of pt_selections with the arrays per site index cut to the sites `used`."""
    def cut(d: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
        return None if d is None else {k: v[used] for k, v in d.items()}
    pt = s["pt"]
    return dict(s, site_m={q: v[used] for q, v in s["site_m"].items()},
                pt=dict(fill=cut(pt["fill"]), outline=cut(pt["outline"]), how=pt["how"][used]))


def pt_scale(quantity: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """dict(cmap, reference, vmin, vmax) of the fill colour `quantity`, updated by PT_SCALES."""
    if quantity in ("phimin", "phimax"):
        out = dict(cmap="RdBu_r", reference=45.0, vmin=None, vmax=None)
    elif quantity == "beta":
        out = dict(cmap="RdBu_r", reference=0.0, vmin=-10.0, vmax=10.0)
    else:
        out = dict(cmap=cfg["CMAP_SPREAD"], reference=None, vmin=0.0, vmax=0.5)
    for key, val in (cfg["PT_SCALES"] or {}).items():
        if _PT_QUANTITY_ALIASES.get(str(key).lower(), str(key).lower()) == quantity:
            out.update(val)
    return out


def pt_style(quantity: str, sels: Sequence[dict], used: np.ndarray, cfg: Dict[str, Any]) -> dict:
    """dict(cmap, norm, extend, ticks, reference) of the maps of the fill colour `quantity`."""
    if quantity == "ptdim":
        from matplotlib.colors import BoundaryNorm, ListedColormap
        names = [_PT_CLASS_NAMES[k] for k in _PT_CODES]
        colors = dict(_DIM_CLASS_COLORS, **cfg["DIM_COLORS"])
        cmap = ListedColormap([colors[t] for t in names])
        norm = BoundaryNorm(np.arange(len(names) + 1) - 0.5, cmap.N)
        return dict(cmap=cmap, norm=norm, extend="neither", reference=None,
                    ticks=(list(range(len(names))), names))
    scale = pt_scale(quantity, cfg)
    allv = np.concatenate([s["site_m"][f"pt:{quantity}"][used] for s in sels] or [[]])
    norm, extend = make_norm(allv, vmin=scale["vmin"], vmax=scale["vmax"],
                             reference=scale["reference"],
                             floor=None if quantity == "beta" else 0.0,
                             name=f"the reference of the PT_SCALES of {quantity}")
    return dict(cmap=scale["cmap"], norm=norm, extend=extend, reference=scale["reference"],
                ticks=None)


def auto_pt_size_km(lon: np.ndarray, lat: np.ndarray, fallback_km: float) -> float:
    """
    _PT_SIZE_FRACTION x the median distance [km] of a site to its nearest neighbour
    (flat earth), for PT_SIZE_KM = None; `fallback_km` if there are fewer than two
    sites at different places.
    """
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    if lon.size < 2:
        return float(fallback_km)
    x, y = local_km(lon, lat, float(lon.mean()), float(lat.mean()))
    nn = np.empty(x.size)
    for i0 in range(0, x.size, 512):                    # in chunks: no n x n matrix for large n
        i1 = min(i0 + 512, x.size)
        d = np.hypot(x[i0:i1, None] - x[None, :], y[i0:i1, None] - y[None, :])
        d[np.arange(i1 - i0), np.arange(i0, i1)] = np.inf
        nn[i0:i1] = d.min(axis=1)
    nn = nn[np.isfinite(nn) & (nn > 0.0)]
    return _PT_SIZE_FRACTION * float(np.median(nn)) if nn.size else float(fallback_km)


def ellipse_polygons(x: np.ndarray, y: np.ndarray, par: Dict[str, np.ndarray], *,
                     size_km: float, normalize: bool, frame: dict,
                     rotate_deg: float = 0.0, n: int = _PT_ELLIPSE_POINTS) -> np.ndarray:
    """
    The ellipses of the tensors `par` (arrays of pmax, pmin, azimuth; _PT_FIELDS) as
    polygons (m, n, 2) in plot coordinates, centred on (x, y). The semi-axes in km are
    size_km / 2 and size_km / 2 x |pmin| / |pmax| (`normalize`), or size_km / 2 x |pmax|
    and size_km / 2 x |pmin|. The major axis points at the azimuth + rotate_deg,
    clockwise from north (the map's north is up, east to the right), the km are
    converted to the plot coordinates of `frame`.
    """
    pmax = np.abs(np.asarray(par["pmax"], float))
    pmin = np.abs(np.asarray(par["pmin"], float))
    half = 0.5 * float(size_km)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.full(pmax.shape, half) if normalize else half * pmax
        b = half * pmin / pmax if normalize else half * pmin
    az = np.asarray(par["azimuth"], float)
    az = np.deg2rad(np.where(np.isfinite(az), az, 0.0) + float(rotate_deg))   # NaN: round tensor
    t = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)[None, :]
    ca, sa = np.cos(az)[:, None], np.sin(az)[:, None]
    major_e, major_n = sa, ca                          # (east, north) of the major axis
    minor_e, minor_n = ca, -sa                         # of the minor axis
    east = a[:, None] * np.cos(t) * major_e + b[:, None] * np.sin(t) * minor_e
    north = a[:, None] * np.cos(t) * major_n + b[:, None] * np.sin(t) * minor_n
    if frame["display"] == "latlon":
        east, north = east / frame["kx"], north / frame["ky"]
    xs = np.asarray(x, float)[:, None] + east
    ys = np.asarray(y, float)[:, None] + north
    return np.stack([xs, ys], axis=-1)


def draw_ellipses(ax, *, frame: dict, x: np.ndarray, y: np.ndarray, ok: np.ndarray,
                  values: np.ndarray, ellipses: dict, cmap, norm):
    """
    The filled ellipses of the sites `ok` (mask) at plot coordinates (x, y), coloured by
    `values` (cmap, norm); the outlines of ellipses["outline"] (PT_DATA "both") on top.
    `ellipses` = dict(fill, outline, size_km, normalize, rotate_deg, edgecolor, lw,
    alpha, cal_color, cal_lw). Returns the collection of the filled ellipses.
    """
    from matplotlib.collections import PolyCollection
    idx = np.flatnonzero(ok)
    common = dict(size_km=ellipses["size_km"], normalize=ellipses["normalize"], frame=frame,
                  rotate_deg=ellipses["rotate_deg"])
    fill = {k: np.asarray(v)[idx] for k, v in ellipses["fill"].items()}
    pc = PolyCollection(ellipse_polygons(x[idx], y[idx], fill, **common), cmap=cmap, norm=norm,
                        edgecolors=ellipses["edgecolor"], linewidths=float(ellipses["lw"]),
                        alpha=float(ellipses["alpha"]), zorder=5)
    pc.set_array(np.asarray(values, float)[idx])
    ax.add_collection(pc)
    line = ellipses.get("outline")
    if line is not None:
        sel = np.isfinite(np.asarray(line["pmax"], float)[idx])
        if sel.any():
            part = {k: np.asarray(v)[idx][sel] for k, v in line.items()}
            ax.add_collection(PolyCollection(
                ellipse_polygons(x[idx][sel], y[idx][sel], part, **common), facecolors="none",
                edgecolors=ellipses["cal_color"], linewidths=float(ellipses["cal_lw"]), zorder=5.2))
    return pc


def pt_legend_handles(cfg: Dict[str, Any]) -> list:
    """Legend entries of PT_DATA "both": filled = observed, outline = calculated."""
    if cfg["PT_DATA"] != "both":
        return []
    from matplotlib.patches import Patch
    return [Patch(facecolor="0.75", edgecolor=cfg["PT_EDGECOLOR"], linewidth=float(cfg["PT_LW"]),
                  label="observed"),
            Patch(facecolor="none", edgecolor=cfg["PT_CAL_COLOR"], linewidth=float(cfg["PT_CAL_LW"]),
                  label="calculated")]


def _pt_site_columns(d: Dict[str, np.ndarray], j: int) -> List[str]:
    """Table cells of site j: phimax, phimin, azimuth, beta, ellipticity, class name."""
    names = ("phimax", "phimin", "azimuth", "beta", "ellipticity")
    out = [_fmt(float(d[k][j]), 3) for k in names]
    c = d["cls"][j]
    return out + [_PT_CLASS_NAMES[int(c)] if np.isfinite(c) else ""]


def write_pt_table(stem: str, rows: Sequence[dict], sels: Sequence[dict], used: np.ndarray,
                   cfg: Dict[str, Any]) -> str:
    """
    <stem>_phase_tensor.csv: one row per site with a tensor and band: site, lat, lon,
    band, period_min_s, period_max_s (of the data in the band over all sites), n_freq
    (frequencies of the site in the band), source ("PT" rows or "Z"), then phimax_deg,
    phimin_deg, azimuth_deg, beta_deg, ellipticity and class of the filled tensors
    (prefix obs_ or cal_), and, for PT_DATA "both", the same of the calculated ones
    (prefix cal_). azimuth = direction of the major axis, clockwise from the x axis of
    the data; it is empty for a round tensor whose azimuths cancel (a 1-D response).
    """
    p = f"{stem}_phase_tensor.csv"
    names = ("phimax_deg", "phimin_deg", "azimuth_deg", "beta_deg", "ellipticity", "class")
    first = "cal" if cfg["PT_DATA"] == "cal" else "obs"
    head = ["site", "lat", "lon", "band", "period_min_s", "period_max_s", "n_freq", "source"]
    head += [f"{first}_{n}" for n in names]
    if cfg["PT_DATA"] == "both":
        head += [f"cal_{n}" for n in names]
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for s in sels:
            fill, line, how = s["pt"]["fill"], s["pt"]["outline"], s["pt"]["how"]
            for j in used:
                if not np.isfinite(fill["pmax"][j]):
                    continue
                r = rows[j]
                row = [r["name"], f"{r['lat']:.6f}", f"{r['lon']:.6f}", s["band"],
                       f"{s['period'][0]:.6g}", f"{s['period'][1]:.6g}",
                       str(int(fill["n_freq"][j])), str(how[j])]
                row += _pt_site_columns(fill, j)
                if line is not None:
                    row += (_pt_site_columns(line, j) if np.isfinite(line["pmax"][j])
                            else [""] * len(names))
                w.writerow(row)
    return p


def format_pt(sels: Sequence[dict], used: np.ndarray, *, header: Sequence[str]) -> str:
    """Plain-text table for the summary: per band the sites with a tensor, the median of their
    phi_min, phi_max, |beta| and ellipticity, and the sites per class."""
    cols = ("band", "sites", "phi_min", "phi_max", "|beta|", "ellipt", "1D", "2D", "3D")
    body = []
    for s in sels:
        f = s["pt"]["fill"]
        have = used[np.isfinite(f["pmax"][used])]
        def med(v: np.ndarray, absolute: bool = False) -> str:
            v = np.abs(v[have]) if absolute else v[have]
            v = v[np.isfinite(v)]
            return f"{float(np.median(v)):.3g}" if v.size else "-"
        cls = f["cls"][have]
        body.append((s["band"], str(have.size), med(f["phimin"]), med(f["phimax"]),
                     med(f["beta"], True), med(f["ellipticity"]),
                     *[str(int(np.sum(cls == k))) for k in (1, 2, 3)]))
    w = [max(len(c), *(len(r[i]) for r in body)) if body else len(c) for i, c in enumerate(cols)]
    line = "-" * (sum(w) + 2 * (len(w) - 1))
    fmtrow = lambda r: "  ".join(                                    # noqa: E731
        (str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i])) for i, x in enumerate(r))
    out = list(header) + ["", "median over the sites of the band tensors (angles in deg), sites "
                          "per phase tensor class", "=" * len(line), fmtrow(cols), line]
    out += [fmtrow(r) for r in body]
    out += [line]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Ensemble: members and statistics over the members
# ---------------------------------------------------------------------------
class DataTypeError(ValueError):
    """No row of the requested data types (DATATYPES) in a results file."""


_STAT_WORDS = {"mean": "mean", "median": "median", "min": "minimum", "max": "maximum",
               "std": "std"}


def parse_stat(stat: str) -> Tuple[str, Optional[float]]:
    """
    ENS_STAT -> (kind, q): kind "mean", "median", "min", "max", "std" or
    "percentile" (q = 0..100 for "pNN", e.g. "p90"; else None). ValueError for
    anything else.
    """
    s = str(stat).strip().lower()
    if s in _STAT_WORDS:
        return s, None
    m = re.fullmatch(r"p(\d+(?:\.\d+)?)", s)
    if m and 0.0 <= float(m.group(1)) <= 100.0:
        return "percentile", float(m.group(1))
    raise ValueError(f"ENS_STAT = {stat!r}: must be one of mean, median, min, max, std, or "
                     "pNN (a percentile, e.g. p90)")


def stat_words(stat: str) -> str:
    """The statistic in words: "median", "std", "percentile 90", ..."""
    kind, q = parse_stat(stat)
    return f"percentile {q:g}" if kind == "percentile" else _STAT_WORDS[kind]


def ens_statistic(x: Any, stat: str, axis: int = 0) -> np.ndarray:
    """
    Statistic of `x` over `axis` (the members), ignoring NaN; NaN where there is
    no value (std: fewer than two; it is the sample std, ddof = 1).
    """
    kind, q = parse_stat(stat)
    a = np.asarray(x, float)
    a = np.where(np.isfinite(a), a, np.nan)
    cnt = np.sum(np.isfinite(a), axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if kind == "mean":
            out = np.nanmean(a, axis=axis)
        elif kind == "median":
            out = np.nanmedian(a, axis=axis)
        elif kind == "min":
            out = np.nanmin(a, axis=axis)
        elif kind == "max":
            out = np.nanmax(a, axis=axis)
        elif kind == "std":
            out = np.nanstd(a, axis=axis, ddof=1)
        else:
            out = np.nanpercentile(a, q, axis=axis)
    return np.where(cnt >= (2 if kind == "std" else 1), out, np.nan)


def member_paths(cfg: Dict[str, Any]) -> Tuple[List[str], str]:
    """
    (paths of the members, where they came from): RUN_PATHS (globs expanded); else
    the sub-directories of RESULTS_PATH that contain ITER_PATTERN files, if
    RESULTS_PATH itself contains none; else RESULTS_PATH (one member).
    """
    runs = cfg.get("RUN_PATHS")
    if runs:
        return fm.expand_paths([runs] if isinstance(runs, str) else list(runs)), "RUN_PATHS"
    top, pat = os.path.normpath(cfg["RESULTS_PATH"]), cfg["ITER_PATTERN"]
    if os.path.isdir(top) and not glob.glob(os.path.join(glob.escape(top), pat)):
        subs = [d for d in sorted(glob.glob(os.path.join(glob.escape(top), "*")))
                if os.path.isdir(d) and glob.glob(os.path.join(glob.escape(d), pat))]
        if subs:
            return subs, "sub-directories of RESULTS_PATH"
    return [top], "RESULTS_PATH"


def member_names(paths: Sequence[str]) -> List[str]:
    """Short unique names: the directory name (of the file, for a results file); repeats get #2, #3, ..."""
    out: List[str] = []
    count: Dict[str, int] = {}
    for p in paths:
        q = os.path.normpath(p)
        if os.path.isfile(q):
            q = os.path.dirname(os.path.abspath(q))
        nm = os.path.basename(q) or q
        count[nm] = count.get(nm, 0) + 1
        out.append(nm if count[nm] == 1 else f"{nm}#{count[nm]}")
    return out


def apply_datatypes(ds: dict, datatypes: Optional[Sequence[str]]) -> Tuple[dict, np.ndarray]:
    """
    (dataset, base): the rows of the data types `datatypes` (None = all). DataTypeError
    if there is none.
    """
    base = np.ones(int(np.asarray(ds["freq"]).size), bool)
    if datatypes:
        base = np.isin(ds["datatype_name"], list(datatypes))
        if not base.any():
            raise DataTypeError(f"no row of the data types {list(datatypes)} "
                                f"(found: {sorted(set(map(str, ds['datatype_name'])))}).")
        ds = {k: (v[base] if isinstance(v, np.ndarray) and v.shape[:1] == base.shape else v)
              for k, v in ds.items() if k not in ("cal_re_m", "cal_im_m")}
        base = np.ones(int(np.asarray(ds["freq"]).size), bool)
    return ds, base


def load_member(path: str, cfg: Dict[str, Any]) -> dict:
    """
    Read one member: dict(res, ds, base, n_rows) with the resolve_run result `res`
    (without its data), the dataset of the member (own observed data) restricted
    to DATATYPES, and the number of rows of the file; mt = the impedance rows (for
    the dimensionality measures with DIM_SOURCE "results", else None), pt = the
    rows of the data types MT and PT with observed and calculated values (for the
    phase tensor ellipses, else None), all_ids = the ids of all rows if they are
    needed besides the filtered ones. OSError, ValueError, KeyError (DataTypeError)
    if it cannot be read.
    """
    res = fm.resolve_run(path, iteration=cfg["ITERATION"], pattern=cfg["ITER_PATTERN"])
    ds = fm.build_dataset([res["data"]])
    n_rows = int(np.asarray(ds["freq"]).size)
    res = {k: v for k, v in res.items() if k != "data"}
    measures = active_measures(cfg)
    dim_here = bool(dim_names(measures)) and cfg["DIM_SOURCE"] == "results"
    pt_here = _PT in measures
    all_ids = None             # distortion and impedances are of MT ids, also if DATATYPES leaves MT out
    if cfg["DATATYPES"] and (_DISTORTION in measures or dim_here or pt_here):
        all_ids = {k: ds[k] for k in ("freq", "site_id", "datatype_name", "site_x", "site_y")}
    mt = mt_rows(ds) if dim_here else None
    pt = pt_rows(ds) if pt_here else None
    ds, base = apply_datatypes(ds, cfg["DATATYPES"])
    return dict(res=res, ds=ds, base=base, n_rows=n_rows, all_ids=all_ids, mt=mt, pt=pt)


def member_selections(lm: dict, site_index: np.ndarray, n_sites: int,
                      cfg: Dict[str, Any]) -> List[dict]:
    """compute_nrms of a loaded member for the BANDS, COMPONENTS and SITE_MEASURES of `cfg` (ValueError
    for a bad setting)."""
    ds = lm["ds"]
    bands = band_selections(ds["freq"], cfg["BANDS"], axis=cfg["BAND_AXIS"],
                            per_decade=cfg["BAND_PER_DECADE"], min_n=cfg["BAND_MIN_N"])
    comps = component_selections(ds["component_name"], cfg["COMPONENTS"], cfg["COMPONENT_GROUPS"])
    return compute_nrms(ds, site_index, n_sites, bands, comps, base=lm["base"],
                        measures=fit_names(active_measures(cfg)))


@contextlib.contextmanager
def _print_once(seen: set):
    """Lines printed in the block appear once: not again if they are in `seen` (which is updated)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield
    finally:
        for ln in buf.getvalue().splitlines():
            if ln not in seen:
                seen.add(ln)
                print(ln)


def aggregate_members(members: Sequence[dict], stat: str, n_sites: int) -> List[dict]:
    """
    Selections of an ensemble: one dict per (band, components) found in any member,
    in the keys of compute_nrms. nrms_site = the statistic `stat` over the members
    of their nRMS at the site, nrms = the same for the global nRMS of the members;
    n, n_site, n_unassigned = median of the members (rounded). Further keys: M
    (members with a value), G (global nRMS per member), X (members x sites), stat,
    sub (second line of the panel title). The further fit measures of the members
    (site_m) in the same way: glob_m, site_m, G_m, X_m, sub_m. `members`: dicts
    with "sels".
    """
    bands: List[str] = []
    comps: List[str] = []
    keys: List[Tuple[str, str]] = []
    lookup: List[Dict[Tuple[str, str], dict]] = []
    for m in members:
        d: Dict[Tuple[str, str], dict] = {}
        for s in m["sels"]:
            if s["band"] not in bands:
                bands.append(s["band"])
            if s["comp"] not in comps:
                comps.append(s["comp"])
            if (s["band"], s["comp"]) not in keys:
                keys.append((s["band"], s["comp"]))
            d[(s["band"], s["comp"])] = s
        lookup.append(d)
    keys.sort(key=lambda k: (bands.index(k[0]), comps.index(k[1])))
    kind, _ = parse_stat(stat)
    nm = len(members)
    out: List[dict] = []
    for key in keys:
        X = np.full((nm, n_sites), np.nan)
        N = np.full((nm, n_sites), np.nan)
        G = np.full(nm, np.nan)
        nG = np.full(nm, np.nan)
        nU = np.full(nm, np.nan)
        for k, d in enumerate(lookup):
            s = d.get(key)
            if s is None:
                continue
            X[k] = s["nrms_site"]
            N[k] = np.where(s["n_site"] > 0, s["n_site"], np.nan)
            G[k], nG[k], nU[k] = s["nrms"], s["n"], s["n_unassigned"]
        names: List[str] = []
        for d in lookup:
            names += [k for k in d.get(key, {}).get("site_m", {}) if k not in names]
        Xm = {q: np.full((nm, n_sites), np.nan) for q in names}
        Gm = {q: np.full(nm, np.nan) for q in names}
        for k, d in enumerate(lookup):
            s = d.get(key)
            if s is not None:
                for q in s.get("site_m", {}):
                    Xm[q][k] = s["site_m"][q]
                    Gm[q][k] = s["glob_m"][q]
        gm = {q: float(ens_statistic(Gm[q], stat)) for q in names}
        n_have = int(np.sum(np.isfinite(G)))
        g = float(ens_statistic(G, stat))
        n_med = int(round(float(ens_statistic(nG, "median"))))
        what = "std of global nRMS" if kind == "std" else "global nRMS"
        words = "" if kind == "std" else f"{stat_words(stat)}, "
        out.append(dict(
            ib=bands.index(key[0]), ic=comps.index(key[1]), band=key[0], comp=key[1],
            n=n_med, nrms=g,
            n_site=np.nan_to_num(np.rint(ens_statistic(N, "median"))).astype(np.int64),
            nrms_site=ens_statistic(X, stat),
            n_unassigned=int(round(float(np.nan_to_num(ens_statistic(nU, "median"))))),
            M=n_have, G=G, X=X, stat=stat,
            sub=f"{what} = {g:.2f} ({words}M = {n_have}), n = {n_med}",
            glob_m=gm, site_m={q: ens_statistic(Xm[q], stat) for q in names}, G_m=Gm, X_m=Xm,
            sub_m={q: f"{what.replace('nRMS', measure_label(q))} = {measure_text(gm[q], q)} "
                      f"({words}M = {n_have}), n = {n_med}" for q in names}))
    return out


def iteration_text(iters: Sequence[int]) -> str:
    """"8" for one iteration, "5-8" for a range (smallest-largest)."""
    lo, hi = int(min(iters)), int(max(iters))
    return str(lo) if lo == hi else f"{lo}-{hi}"


# ---------------------------------------------------------------------------
# Map extent and coordinates
# ---------------------------------------------------------------------------
def map_extent(lon: np.ndarray, lat: np.ndarray, *, mode: str = "sites",
               box: Optional[Sequence[float]] = None,
               center: Optional[Sequence[float]] = None,
               size_km: Sequence[float] = (50.0, 50.0), margin_frac: float = 0.15,
               margin_min_km: float = 2.0) -> Tuple[float, float, float, float]:
    """
    (lon_min, lon_max, lat_min, lat_max) of the map. mode "sites": the box of the
    sites (`lon`, `lat`) plus a margin of `margin_frac` of its size on each side,
    at least `margin_min_km`; "box": `box` as given; "center": `size_km` (width,
    height) around `center` = (lon, lat).
    """
    if mode == "box":
        if box is None or len(box) != 4:
            raise ValueError("MAP_BOX = (lon_min, lon_max, lat_min, lat_max) needed")
        return float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if mode == "center":
        if center is None or len(center) != 2:
            raise ValueError("MAP_CENTER = (lon, lat) needed")
        lon_c, lat_c = float(center[0]), float(center[1])
        kx = _KM_PER_DEG * math.cos(math.radians(lat_c))
        hw, hh = 0.5 * float(size_km[0]) / kx, 0.5 * float(size_km[1]) / _KM_PER_DEG
        return lon_c - hw, lon_c + hw, lat_c - hh, lat_c + hh
    if mode != "sites":
        raise ValueError(f"MAP_EXTENT_MODE = {mode!r}: \"sites\", \"box\" or \"center\"")
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    if lon.size == 0:
        raise ValueError("no site to take the map extent from")
    lat_c = float(np.mean(lat))
    kx = _KM_PER_DEG * math.cos(math.radians(lat_c))
    span_lon, span_lat = float(lon.max() - lon.min()), float(lat.max() - lat.min())
    mlon = max(float(margin_frac) * span_lon, float(margin_min_km) / kx)
    mlat = max(float(margin_frac) * span_lat, float(margin_min_km) / _KM_PER_DEG)
    return (float(lon.min()) - mlon, float(lon.max()) + mlon,
            float(lat.min()) - mlat, float(lat.max()) + mlat)


def make_frame(display: str, lon0: float, lat0: float) -> dict:
    """Plot coordinates: "latlon" (degrees) or "km" (from (lon0, lat0), local scale)."""
    if display not in ("latlon", "km"):
        raise ValueError(f"DISPLAY_COORDS = {display!r}: \"latlon\" or \"km\"")
    c = math.cos(math.radians(lat0))
    return dict(display=display, lon0=float(lon0), lat0=float(lat0),
                kx=_KM_PER_DEG * c, ky=_KM_PER_DEG,
                aspect=(1.0 / c if display == "latlon" else 1.0))


def to_frame(frame: dict, lon: Any, lat: Any) -> Tuple[np.ndarray, np.ndarray]:
    """(x, y) plot coordinates of (lon, lat) in degrees."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    if frame["display"] == "latlon":
        return lon, lat
    return (lon - frame["lon0"]) * frame["kx"], (lat - frame["lat0"]) * frame["ky"]


# ---------------------------------------------------------------------------
# Overlays: profile lines and other polylines
# ---------------------------------------------------------------------------
class OverlayError(ValueError):
    """A profile or line that cannot be used (file, coordinates, geometry)."""


_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_UTM_K0 = 0.9996
_UTM_TOL_M = 25.0                  # site.dat easting / northing must agree with lat / lon to this (median)
_COORDS = ("lonlat", "latlon", "utm", "model")
# style keys of the entries and the setting that holds the default of each
_PROFILE_STYLE = {
    "color": "PROFILE_COLOR", "lw": "PROFILE_LW", "ls": "PROFILE_LS",
    "line_alpha": "PROFILE_ALPHA", "zorder": "PROFILE_ZORDER", "halo": "PROFILE_HALO",
    "halo_color": "PROFILE_HALO_COLOR", "halo_width": "PROFILE_HALO_WIDTH",
    "marker": "PROFILE_MARKER", "markersize": "PROFILE_MARKER_SIZE",
    "end_marker": "PROFILE_END_MARKER", "end_marker_size": "PROFILE_END_MARKER_SIZE",
    "fontsize": "PROFILE_FONTSIZE", "fontweight": "PROFILE_FONTWEIGHT",
    "text_color": "PROFILE_TEXT_COLOR", "label_offset": "PROFILE_LABEL_OFFSET",
    "tick_fontsize": "PROFILE_TICK_FONTSIZE", "tick_length": "PROFILE_TICK_LENGTH",
    "tick_lw": "PROFILE_TICK_LW", "swath_color": "PROFILE_SWATH_COLOR",
    "swath_alpha": "PROFILE_SWATH_ALPHA", "mark_sites": "PROFILE_MARK_SITES",
    "ring_size": "PROFILE_RING_SIZE", "ring_lw": "PROFILE_RING_LW", "panels": "PROFILE_PANELS",
}
_LINE_STYLE = {
    "color": "LINE_COLOR", "lw": "LINE_LW", "ls": "LINE_LS", "line_alpha": "LINE_ALPHA",
    "zorder": "LINE_ZORDER", "halo": "LINE_HALO", "halo_color": "LINE_HALO_COLOR",
    "halo_width": "LINE_HALO_WIDTH", "marker": "LINE_MARKER",
    "markersize": "LINE_MARKER_SIZE", "alpha": "LINE_FILL_ALPHA", "panels": "LINE_PANELS",
}
_STYLE_ALIASES = {"linewidth": "lw", "linestyle": "ls", "ms": "markersize"}
_MARKER_STYLE = {
    "marker": "MARKER_SYMBOL", "markersize": "MARKER_SIZE", "color": "MARKER_COLOR",
    "edgecolor": "MARKER_EDGECOLOR", "edge_lw": "MARKER_EDGE_LW", "alpha": "MARKER_ALPHA",
    "zorder": "MARKER_ZORDER", "names": "MARKER_NAMES", "fontsize": "MARKER_FONTSIZE",
    "fontweight": "MARKER_FONTWEIGHT", "text_color": "MARKER_TEXT_COLOR",
    "text_offset": "MARKER_TEXT_OFFSET", "halo": "MARKER_HALO", "halo_color": "MARKER_HALO_COLOR",
    "halo_width": "MARKER_HALO_WIDTH", "panels": "MARKER_PANELS",
}
_MARKER_ALIASES = {"ms": "markersize", "mec": "edgecolor", "mew": "edge_lw", "c": "color"}
_TEXT_STYLE = {
    "rotation": "TEXT_ROTATION", "ha": "TEXT_HA", "va": "TEXT_VA", "fontsize": "TEXT_FONTSIZE",
    "fontweight": "TEXT_FONTWEIGHT", "fontstyle": "TEXT_FONTSTYLE", "color": "TEXT_COLOR",
    "alpha": "TEXT_ALPHA", "zorder": "TEXT_ZORDER", "halo": "TEXT_HALO",
    "halo_color": "TEXT_HALO_COLOR", "halo_width": "TEXT_HALO_WIDTH",
    "box_color": "TEXT_BOX_COLOR", "box_alpha": "TEXT_BOX_ALPHA", "panels": "TEXT_PANELS",
}
_TEXT_ALIASES = {"rot": "rotation", "c": "color", "size": "fontsize", "weight": "fontweight"}
_PROFILE_KEYS = ("name", "points", "file", "start", "end", "center", "azimuth", "length_km",
                 "coords", "width_km", "ticks_km", "tick_labels", "labels",
                 "label") + tuple(_PROFILE_STYLE) + tuple(_STYLE_ALIASES)
_LINE_KEYS = ("label", "file", "points", "segments", "coords", "closed",
              "fill") + tuple(_LINE_STYLE) + tuple(_STYLE_ALIASES)
_MARKER_KEYS = ("label", "file", "points", "coords") + tuple(_MARKER_STYLE) + tuple(_MARKER_ALIASES)
_TEXT_KEYS = ("file", "points", "at", "text", "coords") + tuple(_TEXT_STYLE) + tuple(_TEXT_ALIASES)
# kinds of the style values (for the checks)
_STYLE_KINDS = {
    "color": "color", "halo_color": "color", "text_color": "color_or_none",
    "swath_color": "color_or_none", "lw": "pos", "ls": "ls", "line_alpha": "unit",
    "alpha": "unit", "swath_alpha": "unit", "zorder": "num", "halo": "bool",
    "halo_width": "nonneg", "marker": "marker", "end_marker": "marker", "markersize": "pos",
    "end_marker_size": "pos", "fontsize": "pos", "tick_fontsize": "pos_or_none",
    "fontweight": "weight", "label_offset": "nonneg", "tick_length": "pos_or_none",
    "tick_lw": "pos_or_none", "mark_sites": "bool", "ring_size": "pos", "ring_lw": "pos",
    "edgecolor": "color", "edge_lw": "nonneg", "names": "bool", "text_offset": "offset",
    "panels": "panels", "rotation": "num", "fontstyle": "fontstyle", "ha": "ha", "va": "va",
    "box_color": "color_or_none", "box_alpha": "unit",
}
_FONT_WEIGHTS = ("ultralight", "light", "normal", "regular", "book", "medium", "roman",
                 "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")
_SMALL_PANEL_CM = 6.0              # smaller panels get a note (PANEL_SIZE was in inches before)
_SCALE_BAR_LW = 2.0                # [pt] line of the scale bar
_LEGEND_LOCS = (None, "best", "upper right", "upper left", "lower left", "lower right", "right",
                "center left", "center right", "lower center", "upper center", "center")
_MAX_TICKS = 2000
_PROFILE_TICK_FRAC = 0.012         # length of a tick: this fraction of the width of the map
_END_TOL_KM = 0.01                 # a site this close beyond the end of a profile still counts (10 m)


def _krueger(n: float) -> Tuple[tuple, tuple, tuple]:
    """Series coefficients (alpha, beta, delta) of the Krueger transverse Mercator, to n**4."""
    a = (n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180,
         13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440,
         61 * n**3 / 240 - 103 * n**4 / 140,
         49561 * n**4 / 161280)
    b = (n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360,
         n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440,
         17 * n**3 / 480 - 37 * n**4 / 840,
         4397 * n**4 / 161280)
    d = (2 * n - 2 * n**2 / 3 - 2 * n**3 + 116 * n**4 / 45,
         7 * n**2 / 3 - 8 * n**3 / 5 - 227 * n**4 / 45,
         56 * n**3 / 15 - 136 * n**4 / 35,
         4279 * n**4 / 630)
    return a, b, d


def utm_forward(lat: Any, lon: Any, zone: int, north: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    UTM (easting, northing) in m of (lat, lon) in degrees, WGS84, for `zone`
    (central meridian 6 * zone - 183 deg); `north` False = southern hemisphere
    (false northing 10000 km). Kruger series to 4th order (sub-millimetre inside
    the zone and some degrees beyond), no external library.
    """
    n = _WGS84_F / (2.0 - _WGS84_F)
    big_a = _WGS84_A / (1.0 + n) * (1.0 + n**2 / 4.0 + n**4 / 64.0)
    al = _krueger(n)[0]
    e = 2.0 * math.sqrt(n) / (1.0 + n)
    phi = np.radians(np.asarray(lat, float))
    lam = np.radians(np.asarray(lon, float) - (6.0 * int(zone) - 183.0))
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi0 = np.arctan2(t, np.cos(lam))
    eta0 = np.arcsinh(np.sin(lam) / np.hypot(t, np.cos(lam)))
    xi, eta = xi0.copy(), eta0.copy()
    for j, aj in enumerate(al, start=1):
        xi = xi + aj * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
        eta = eta + aj * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
    return (500000.0 + _UTM_K0 * big_a * eta,
            (0.0 if north else 1.0e7) + _UTM_K0 * big_a * xi)


def utm_inverse(east: Any, north_m: Any, zone: int, north: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """(lon, lat) in degrees of the UTM (easting, northing) in m; inverse of utm_forward."""
    n = _WGS84_F / (2.0 - _WGS84_F)
    big_a = _WGS84_A / (1.0 + n) * (1.0 + n**2 / 4.0 + n**4 / 64.0)
    _, be, de = _krueger(n)
    xi0 = (np.asarray(north_m, float) - (0.0 if north else 1.0e7)) / (_UTM_K0 * big_a)
    eta0 = (np.asarray(east, float) - 500000.0) / (_UTM_K0 * big_a)
    xi, eta = xi0.copy(), eta0.copy()
    for j, bj in enumerate(be, start=1):
        xi = xi - bj * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
        eta = eta - bj * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
    chi = np.arcsin(np.sin(xi) / np.cosh(eta))
    phi = chi.copy()
    for j, dj in enumerate(de, start=1):
        phi = phi + dj * np.sin(2 * j * chi)
    lam = np.arctan2(np.sinh(eta), np.cos(xi))
    return np.degrees(lam) + (6.0 * int(zone) - 183.0), np.degrees(phi)


def utm_zone_of(lon: float) -> int:
    """UTM zone (1 .. 60) of a longitude in degrees (no Norway / Svalbard exceptions)."""
    return int(math.floor((float(lon) + 180.0) / 6.0)) % 60 + 1


def make_geo(sites: Sequence[Dict[str, Any]], st: Optional[dict] = None) -> dict:
    """
    Georeferencing of the overlays: dict(zone, north, resid, frame, shift).
    zone / north = the UTM zone and hemisphere in which the easting / northing
    of the site.dat sites are the UTM coordinates of their lat / lon (the one
    with the smallest median distance, `resid` in m), zone None if no zone fits
    within 25 m (then "utm" and "model" coordinates cannot be used). frame /
    shift = those of the assignment of the site ids by position (assign_sites
    stats `st`: "x=north, y=east" or "x=east, y=north", and the shift (sx, sy)
    in m that turns model coordinates into UTM), "" and NaN otherwise.
    """
    geo: Dict[str, Any] = dict(zone=None, north=True, resid=float("nan"), frame="",
                               shift=(float("nan"), float("nan")))
    if st:
        sh = st.get("shift", geo["shift"])
        geo["frame"] = str(st.get("frame", "") or "")
        geo["shift"] = (float(sh[0]), float(sh[1]))
    if not sites:
        return geo
    lat = np.array([s["lat"] for s in sites], float)
    lon = np.array([s["lon"] for s in sites], float)
    east = np.array([s["easting"] for s in sites], float)
    north = np.array([s["northing"] for s in sites], float)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(east) & np.isfinite(north)
    if not ok.any():
        return geo
    lat, lon, east, north = lat[ok], lon[ok], east[ok], north[ok]
    zones = set()
    for lo in (lon.min(), lon.max(), lon.mean()):
        z0 = utm_zone_of(lo)
        for dz in (-1, 0, 1):
            zones.add((z0 - 1 + dz) % 60 + 1)
    best = None
    for z in sorted(zones):
        for nh in (True, False):
            e, n = utm_forward(lat, lon, z, nh)
            r = float(np.median(np.hypot(e - east, n - north)))
            if best is None or r < best[0]:
                best = (r, z, nh)
    geo["resid"] = best[0]
    if best[0] <= _UTM_TOL_M:
        geo["zone"], geo["north"] = best[1], best[2]
    return geo


def to_lonlat(x: Any, y: Any, coords: str, geo: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    (lon, lat) in degrees of the coordinates (x, y) given in `coords`: "lonlat"
    (lon, lat), "latlon" (lat, lon), "utm" (easting, northing in m, zone of
    site.dat) or "model" (x, y in m of the FEMTIC model, as site_x, site_y of
    the results file). OverlayError if the coordinates cannot be converted or
    are not finite or not on the globe.
    """
    if coords not in _COORDS:
        raise OverlayError(f"coords = {coords!r}: one of {list(_COORDS)}")
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise OverlayError("coordinates are not finite")
    if coords == "lonlat":
        lon, lat = x, y
    elif coords == "latlon":
        lon, lat = y, x
    else:
        if geo.get("zone") is None:
            res = geo.get("resid", float("nan"))
            raise OverlayError(
                f"coords = {coords!r} needs the UTM easting / northing of site.dat; they do not "
                "agree with its lat / lon in any zone"
                + (f" (median distance {res:.0f} m)" if np.isfinite(res) else ""))
        if coords == "utm":
            east, north = x, y
        else:
            sx, sy = geo.get("shift", (float("nan"), float("nan")))
            fr = geo.get("frame", "")
            if not (np.isfinite(sx) and np.isfinite(sy)) or fr not in ("x=north, y=east",
                                                                       "x=east, y=north"):
                raise OverlayError("coords = \"model\" needs the sites assigned by position "
                                   "(SITE_MATCH = \"coords\" or \"auto\" with site coordinates)")
            if fr == "x=north, y=east":
                north, east = x + sx, y + sy
            else:
                east, north = x + sx, y + sy
        lon, lat = utm_inverse(east, north, geo["zone"], geo["north"])
    if np.any(np.abs(lat) > 90.0) or np.any(np.abs(lon) > 180.0):
        raise OverlayError(f"lon / lat out of range with coords = {coords!r} "
                           "(lonlat and latlon mixed up?)")
    return lon, lat


def local_km(lon: Any, lat: Any, lon0: float, lat0: float) -> Tuple[np.ndarray, np.ndarray]:
    """(east, north) in km of (lon, lat) from (lon0, lat0), flat earth at the latitude lat0."""
    kx = _KM_PER_DEG * math.cos(math.radians(lat0))
    return ((np.asarray(lon, float) - lon0) * kx, (np.asarray(lat, float) - lat0) * _KM_PER_DEG)


def local_lonlat(x: Any, y: Any, lon0: float, lat0: float) -> Tuple[np.ndarray, np.ndarray]:
    """(lon, lat) of the local (east, north) in km from (lon0, lat0); inverse of local_km."""
    kx = _KM_PER_DEG * math.cos(math.radians(lat0))
    return lon0 + np.asarray(x, float) / kx, lat0 + np.asarray(y, float) / _KM_PER_DEG




# --- profiles and lines ---
def _as_points(pts: Any, what: str) -> np.ndarray:
    """(N, 2) float array of a sequence of pairs; OverlayError if it is none."""
    try:
        a = np.array([[float(p[0]), float(p[1])] for p in pts], float)
    except (TypeError, ValueError, IndexError) as exc:
        raise OverlayError(f"{what}: a sequence of (a, b) pairs is needed") from exc
    if a.ndim != 2 or a.shape[1] != 2:
        raise OverlayError(f"{what}: a sequence of (a, b) pairs is needed")
    return a


def _read_parts(spec: dict, geo: dict) -> List[dict]:
    """Parts [dict(lon, lat, closed)] of the file of `spec`; coords as given, or lon / lat."""
    path = str(spec["file"])
    try:
        raw, geographic = read_geometry_file(path)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise OverlayError(f"{path}: {exc}") from exc
    if not raw:
        raise OverlayError(f"{path}: no polyline found")
    coords = "lonlat" if geographic else spec.get("coords", "lonlat")
    out = []
    for p in raw:
        try:
            lon, lat = to_lonlat(p["xy"][:, 0], p["xy"][:, 1], coords, geo)
        except OverlayError as exc:
            raise OverlayError(f"{path}: {exc}") from exc
        out.append(dict(lon=lon, lat=lat, closed=bool(p["closed"])))
    return out


def _end_point(p: Any, what: str) -> Tuple[Tuple[float, float], Optional[str]]:
    """((a, b), label) of an end point of a profile: (a, b), or (a, b, "A") with the label of that
    end (a third entry that is no text is ignored). OverlayError for anything else."""
    try:
        label = None
        if len(p) >= 3 and isinstance(p[2], str) and p[2].strip():
            label = p[2].strip()
        return (float(p[0]), float(p[1])), label
    except (TypeError, ValueError, IndexError) as exc:
        raise OverlayError(f"{what}: (a, b) or (a, b, \"label\") is needed") from exc


def default_end_labels(name: str) -> Tuple[str, str]:
    """End labels of a profile from its name: "A-A'" -> ("A", "A'"), "P1" -> ("P1", "P1'")."""
    m = re.match(r"^\s*([^-]+?)\s*-\s*([^-]+?)\s*$", str(name))
    return (m.group(1), m.group(2)) if m else (str(name), str(name) + "'")


def style_entries(spec: dict, table: Dict[str, str],
                  aliases: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    The style keys that an entry of PROFILES / LINES / MARKERS gives (`table`:
    _PROFILE_STYLE, _LINE_STYLE or _MARKER_STYLE), with the aliases (`aliases`, default
    linewidth, linestyle, ms; for markers _MARKER_ALIASES) turned into the short
    names. A value None is the same as a key that is not given. OverlayError if a key
    and its alias are both given.
    """
    aliases = _STYLE_ALIASES if aliases is None else aliases
    out: Dict[str, Any] = {}
    for key, val in spec.items():
        name = aliases.get(key, key)
        if name not in table or val is None:
            continue
        if name in out:
            raise OverlayError(f"{name!r} is given twice (also as an alias)")
        out[name] = val
    return out


def overlay_style(item: dict, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    The complete style of a prepared profile, line, group of markers or of texts: its own
    entries, else the settings PROFILE_* / LINE_* / MARKER_* / TEXT_* of `cfg` (a setting that `cfg` does not hold:
    that of this script). Derived values are filled in: text and swath colour
    (the line colour), size and width of the distance ticks, tick length. A
    marker "" / "none" / False is None.
    """
    table = {"profile": _PROFILE_STYLE, "line": _LINE_STYLE, "markers": _MARKER_STYLE,
             "texts": _TEXT_STYLE}[item["kind"]]
    st = {k: (item[k] if item.get(k) is not None else cfg.get(setting, globals()[setting]))
          for k, setting in table.items()}
    for k in ("marker", "end_marker"):
        if k in st and (st[k] is False or st[k] in ("", "none", "None")):
            st[k] = None
    if item["kind"] == "markers":
        if st["text_color"] is None:                   # the colour of the symbol; its outline if that is light
            from matplotlib.colors import to_rgb
            r, g, b = to_rgb(st["color"])
            st["text_color"] = (st["edgecolor"] if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.6
                                else st["color"])
        st["text_offset"] = (float(st["text_offset"][0]), float(st["text_offset"][1]))
        return st
    if item["kind"] == "profile":
        st["text_color"] = st["text_color"] or st["color"]
        st["swath_color"] = st["swath_color"] or st["color"]
        if st["tick_fontsize"] is None:
            st["tick_fontsize"] = max(float(st["fontsize"]) - 2.0, 1.0)
        if st["tick_length"] is None:
            st["tick_length"] = _PROFILE_TICK_FRAC
        if st["tick_lw"] is None:
            st["tick_lw"] = max(0.8 * float(st["lw"]), 0.8)
    return st


def _panel_numbers(panels: Any) -> list:
    """The entries of a `panels` value as a list ("first" -> 1, "last" -> -1)."""
    items = [panels] if isinstance(panels, (str, int, np.integer)) else list(panels)
    return [{"first": 1, "last": -1}.get(v, v) if isinstance(v, str) else v for v in items]


def check_panels(value: Any, what: str) -> None:
    """ValueError if `value` is no `panels` value: None, "all", "first", "last", a number
    (1 = first, -1 = last; not 0) or a list of "first", "last" and numbers."""
    ok = value is None or value == "all"
    if not ok:
        items = [value] if isinstance(value, (str, int, np.integer)) else value
        ok = (isinstance(items, (list, tuple, np.ndarray)) and len(items) > 0 and all(
            (isinstance(v, str) and v in ("first", "last"))
            or (isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and v != 0)
            for v in items))
    if not ok:
        raise ValueError(f"{what} = {value!r}: panels is \"all\", \"first\", \"last\", a number "
                         "(1 = first, -1 = last; not 0) or a list of these")


def panel_selected(panels: Any, k: int, n: int) -> bool:
    """True if the panel with the index `k` (0 = first) of `n` panels is one of `panels` (see
    check_panels; None and "all" = every panel)."""
    if panels is None or (isinstance(panels, str) and panels == "all"):
        return True
    return any((v - 1 if v > 0 else n + v) == k for v in _panel_numbers(panels))


def check_style_value(value: Any, kind: str, what: str) -> None:
    """ValueError if `value` is no style value of the kind `kind` (see _STYLE_KINDS)."""
    from matplotlib.colors import is_color_like
    is_num = (isinstance(value, (int, float, np.integer, np.floating))
              and not isinstance(value, (bool, np.bool_)) and bool(np.isfinite(value)))
    if kind.endswith("_or_none"):
        if value is None:
            return
        kind = kind[:-len("_or_none")]
    if kind == "color":
        if not is_color_like(value):
            raise ValueError(f"{what} = {value!r} is not a matplotlib colour")
    elif kind == "ls":
        from matplotlib.lines import Line2D
        try:
            Line2D([], [], linestyle=value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{what} = {value!r} is not a matplotlib line style: {exc}") from None
    elif kind == "marker":
        if value is None or value is False or value in ("", "none", "None"):
            return
        from matplotlib.markers import MarkerStyle
        try:
            MarkerStyle(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{what} = {value!r} is no matplotlib marker: {exc}") from None
    elif kind == "weight":
        ok = (value in _FONT_WEIGHTS) or (is_num and 0 <= value <= 1000)
        if not ok:
            raise ValueError(f"{what} = {value!r}: a font weight is 0 .. 1000 or one of "
                             f"{list(_FONT_WEIGHTS)}")
    elif kind == "bool":
        if not isinstance(value, (bool, np.bool_, int)):
            raise ValueError(f"{what} = {value!r} must be True or False")
    elif kind == "fontstyle":
        if value not in ("normal", "italic", "oblique"):
            raise ValueError(f"{what} = {value!r} must be 'normal', 'italic' or 'oblique'")
    elif kind == "ha":
        if value not in ("left", "center", "right"):
            raise ValueError(f"{what} = {value!r} must be 'left', 'center' or 'right'")
    elif kind == "va":
        if value not in ("bottom", "center", "top", "baseline", "center_baseline"):
            raise ValueError(f"{what} = {value!r} must be 'bottom', 'center', 'top' or 'baseline'")
    elif kind == "panels":
        check_panels(value, what)
    elif kind == "offset":
        ok = (isinstance(value, (tuple, list, np.ndarray)) and len(value) == 2
              and all(isinstance(v, (int, float, np.integer, np.floating))
                      and not isinstance(v, (bool, np.bool_)) and bool(np.isfinite(v))
                      for v in value))
        if not ok:
            raise ValueError(f"{what} = {value!r} must be two numbers (dx, dy) in pt")
    else:
        need = {"pos": "a number > 0", "nonneg": "a number >= 0", "unit": "a number in 0 .. 1",
                "num": "a number"}[kind]
        ok = is_num and {"pos": lambda v: v > 0, "nonneg": lambda v: v >= 0,
                         "unit": lambda v: 0 <= v <= 1, "num": lambda v: True}[kind](value)
        if not ok:
            raise ValueError(f"{what} = {value!r} must be {need}")


def font_rc(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The matplotlib rcParams of the font settings (FONT_FAMILY, FONT_RC)."""
    rc: Dict[str, Any] = {}
    fam = cfg.get("FONT_FAMILY")
    if fam:
        rc["font.family"] = [fam] if isinstance(fam, str) else list(fam)
    rc.update(cfg.get("FONT_RC") or {})
    return rc


def font_size(cfg: Dict[str, Any], key: str, offset: float = 0.0) -> float:
    """The setting `key` [pt]; None = TICK_FONTSIZE + offset."""
    v = cfg.get(key)
    return max(float(cfg["TICK_FONTSIZE"]) + offset, 1.0) if v is None else float(v)


def check_appearance(cfg: Dict[str, Any]) -> None:
    """ValueError for a style, font or panel size setting that cannot work."""
    for table in (_PROFILE_STYLE, _LINE_STYLE, _MARKER_STYLE, _TEXT_STYLE):
        for key, setting in table.items():
            check_style_value(cfg[setting], _STYLE_KINDS[key], setting)
    if cfg["MARKER_SYMBOL"] in (None, False, "", "none", "None"):
        raise ValueError(f"MARKER_SYMBOL = {cfg['MARKER_SYMBOL']!r}: a matplotlib marker is needed")
    for key in ("TICK_FONTSIZE", "LABEL_FONTSIZE", "CREDIT_FONTSIZE"):
        check_style_value(cfg[key], "pos", key)
    for key in ("AXIS_LABEL_FONTSIZE", "TITLE_FONTSIZE", "PANEL_TITLE_FONTSIZE",
                "LEGEND_FONTSIZE", "CBAR_LABEL_FONTSIZE", "CBAR_TICK_FONTSIZE",
                "SCALEBAR_FONTSIZE"):
        check_style_value(cfg[key], "pos_or_none", key)
    for key in ("TITLE_FONTWEIGHT", "LABEL_FONTWEIGHT"):
        check_style_value(cfg[key], "weight", key)
    check_style_value(cfg["LABEL_COLOR"], "color_or_none", "LABEL_COLOR")
    for key in ("PANEL_FIT", "PANEL_SHARE_AXES", "PANEL_COLS_ADAPT"):
        check_style_value(cfg[key], "bool", key)
    for key, kind in (("MAP_HALO", "bool"), ("MAP_HALO_COLOR", "color"),
                      ("MAP_HALO_WIDTH", "nonneg")):
        check_style_value(cfg[key], kind, key)
    fam = cfg["FONT_FAMILY"]
    if fam is not None and not (isinstance(fam, str) or (
            isinstance(fam, (list, tuple)) and fam and all(isinstance(f, str) for f in fam))):
        raise ValueError(f"FONT_FAMILY = {fam!r}: must be None, a name or a list of names")
    rc = cfg["FONT_RC"]
    if rc is not None:
        if not isinstance(rc, dict):
            raise ValueError("FONT_RC must be None or a dict of matplotlib rcParams")
        import matplotlib
        for key, val in rc.items():
            if key not in matplotlib.rcParams:
                raise ValueError(f"FONT_RC: {key!r} is not a matplotlib rcParam")
            try:
                with matplotlib.rc_context({key: val}):
                    pass
            except (ValueError, TypeError) as exc:
                raise ValueError(f"FONT_RC[{key!r}] = {val!r}: {exc}") from None
    ps = cfg["PANEL_SIZE"]
    try:
        ok = len(ps) == 2 and all(float(v) > 0 and np.isfinite(float(v)) for v in ps)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"PANEL_SIZE = {ps!r}: must be (width, height) in cm, both > 0")


#: Largest |x|, |y| (km) of overlay positions given in the settings.
_SETTING_KM_LIMITS = {"utm": (2000.0, 20000.0), "model": (1000.0, 1000.0)}


def _settings_xy(a: np.ndarray, coords: str, what: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    (x, y) of the (N, 2) positions of a PROFILES / LINES entry in the units of
    to_lonlat: "utm" and "model" positions are km in the settings and m there;
    "lonlat" / "latlon" are passed on. ValueError if they look like metres.
    """
    x, y = a[:, 0], a[:, 1]
    if coords not in _SETTING_KM_LIMITS:
        return x, y
    for v, limit in zip((x, y), _SETTING_KM_LIMITS[coords]):
        v = v[np.isfinite(v)]
        if v.size and np.max(np.abs(v)) > limit:
            raise ValueError(
                f"{what}: positions with coords = {coords!r} are given in km; "
                f"{v[np.argmax(np.abs(v))]:g} looks like metres")
    return x * 1000.0, y * 1000.0


def prepare_profile(spec: dict, geo: dict, index: int = 0) -> dict:
    """
    One profile from its spec (see PROFILES): the vertices in lon / lat and in
    km (flat earth around their mean position, origin lon0 / lat0), cumulative
    distance cum, length, the swath polygons (lon / lat) if width_km > 0, and
    the style entries of the spec (keys of _PROFILE_STYLE; color, lw, ls are
    None if not given). OverlayError if the geometry cannot be made.
    """
    name = str(spec.get("name") or f"P{index + 1}")
    coords = spec.get("coords", "lonlat")
    end_labels: Tuple[Optional[str], Optional[str]] = (None, None)
    try:
        if "points" in spec:
            a = _as_points(spec["points"], "points")
            lon, lat = to_lonlat(*_settings_xy(a, coords, name), coords, geo)
            source = "points"
        elif "file" in spec and spec["file"]:
            parts = _read_parts(spec, geo)
            if len(parts) > 1:
                _say(f"WARNING: profile {name!r}: {spec['file']} holds {len(parts)} polylines; "
                     "the first is used.")
            lon, lat = parts[0]["lon"], parts[0]["lat"]
            source = str(spec["file"])
        elif "start" in spec:
            (p0, l0), (p1, l1) = _end_point(spec["start"], "start"), _end_point(spec["end"], "end")
            a = _as_points([p0, p1], "start / end")
            end_labels = (l0, l1)
            lon, lat = to_lonlat(*_settings_xy(a, coords, name), coords, geo)
            source = "start, end"
        else:
            c = _as_points([spec["center"]], "center")
            c_lon, c_lat = to_lonlat(*_settings_xy(c, coords, name), coords, geo)
            half = 0.5 * float(spec["length_km"])
            az = math.radians(float(spec["azimuth"]))
            kx = _KM_PER_DEG * math.cos(math.radians(float(c_lat[0])))
            lon = float(c_lon[0]) + np.array([-half, half]) * math.sin(az) / kx
            lat = float(c_lat[0]) + np.array([-half, half]) * math.cos(az) / _KM_PER_DEG
            source = "center, azimuth, length_km"
    except KeyError as exc:
        raise OverlayError(f"missing {exc}") from exc
    lon0, lat0 = float(np.mean(lon)), float(np.mean(lat))
    x, y = local_km(lon, lat, lon0, lat0)
    keep = np.ones(x.size, bool)                        # no zero-length segments
    keep[1:] = np.hypot(np.diff(x), np.diff(y)) > 1e-6
    lon, lat, x, y = lon[keep], lat[keep], x[keep], y[keep]
    if x.size < 2:
        raise OverlayError("a profile needs two different points")
    seg = np.hypot(np.diff(x), np.diff(y))
    cum = np.r_[0.0, np.cumsum(seg)]
    width = float(spec.get("width_km") or 0.0)
    ticks = spec.get("ticks_km")
    ticks = float(ticks) if ticks else None
    if ticks is not None and cum[-1] / ticks > _MAX_TICKS:
        raise OverlayError(f"ticks_km = {ticks:g} gives more than {_MAX_TICKS} ticks on "
                           f"{cum[-1]:.1f} km")
    lab = spec.get("labels")
    if lab is False:
        labels = None
    else:                                  # a label in start / end, else labels, else from the name
        base = default_end_labels(name) if lab is None else (str(lab[0]), str(lab[1]))
        labels = (end_labels[0] or base[0], end_labels[1] or base[1])
    prof = dict(kind="profile", name=name, source=source, labels=labels, lon=lon, lat=lat,
                x=x, y=y, lon0=lon0, lat0=lat0, cum=cum, length=float(cum[-1]), width=width,
                ticks_km=ticks, tick_labels=bool(spec.get("tick_labels", True)),
                color=None, lw=None, ls=None, label=spec.get("label"))
    prof.update(style_entries(spec, _PROFILE_STYLE))   # the own style of the entry
    prof["swath"] = profile_swath(prof) if width > 0 else []
    return prof


def profile_swath(prof: dict, n_circle: int = 24) -> List[np.ndarray]:
    """
    The swath of a profile as (N, 2) lon / lat polygons that all have the same
    orientation: one rectangle of the width per segment, and a disc at every
    inner vertex (rounded corners); together they are the set of points within
    width / 2 of the profile, without end caps.
    """
    w2 = 0.5 * float(prof["width"])
    x, y = prof["x"], prof["y"]
    polys: List[np.ndarray] = []
    for i in range(x.size - 1):
        d = np.array([x[i + 1] - x[i], y[i + 1] - y[i]])
        nrm = np.array([-d[1], d[0]]) / np.hypot(*d) * w2
        a, b = np.array([x[i], y[i]]), np.array([x[i + 1], y[i + 1]])
        polys.append(np.array([a - nrm, b - nrm, b + nrm, a + nrm]))
    ang = np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=False)
    circ = np.c_[np.cos(ang), np.sin(ang)] * w2
    for i in range(1, x.size - 1):
        polys.append(circ + np.array([x[i], y[i]]))
    out = []
    for p in polys:
        lo, la = local_lonlat(p[:, 0], p[:, 1], prof["lon0"], prof["lat0"])
        out.append(np.c_[lo, la])
    return out


def project_on_profile(prof: dict, lon: Any, lat: Any) -> dict:
    """
    Position of points relative to a profile: along (km from the start, along the
    polyline), offset (km, signed distance to the polyline, positive to the right
    of the direction start -> end), dist (|offset|) and inside (within width / 2
    of the polyline, and not beyond the start or the end of it; all False
    without a width). Flat earth around the profile (local_km).
    """
    x, y = local_km(lon, lat, prof["lon0"], prof["lat0"])
    px, py = prof["x"], prof["y"]
    ax_, ay_ = px[:-1, None], py[:-1, None]
    dx, dy = (px[1:] - px[:-1])[:, None], (py[1:] - py[:-1])[:, None]
    l2 = dx * dx + dy * dy
    vx, vy = x[None, :] - ax_, y[None, :] - ay_
    t_raw = (vx * dx + vy * dy) / l2
    t = np.clip(t_raw, 0.0, 1.0)
    dist = np.hypot(vx - t * dx, vy - t * dy)
    k = np.argmin(dist, axis=0)
    cols = np.arange(x.size)
    dist_k, t_k, traw_k = dist[k, cols], t[k, cols], t_raw[k, cols]
    seg_len = np.sqrt(l2[:, 0])
    along = prof["cum"][k] + t_k * seg_len[k]
    cross = dx[k, 0] * vy[k, cols] - dy[k, 0] * vx[k, cols]
    offset = np.where(cross > 0.0, -dist_k, dist_k)
    if prof["width"] > 0:
        nseg = px.size - 1
        past = (traw_k - np.clip(traw_k, 0.0, 1.0)) * seg_len[k]       # km beyond the segment
        beyond = ((k == 0) & (past < -_END_TOL_KM)) | ((k == nseg - 1) & (past > _END_TOL_KM))
        inside = (dist_k <= 0.5 * prof["width"] * (1.0 + 1e-9)) & ~beyond
    else:
        inside = np.zeros(x.size, bool)
    return dict(along=along, offset=offset, dist=dist_k, inside=inside)


def project_profiles(profiles: Sequence[dict], lon: np.ndarray, lat: np.ndarray) -> List[dict]:
    """
    The profiles with the projection of the sites (lon, lat): proj (project_on_profile),
    order (indices of the sites inside the swath, by increasing along) and ring (their
    lon, lat).
    """
    out = []
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    for p in profiles:
        pr = project_on_profile(p, lon, lat)
        idx = np.flatnonzero(pr["inside"])
        idx = idx[np.argsort(pr["along"][idx], kind="stable")]
        out.append(dict(p, proj=pr, order=idx, ring=(lon[idx], lat[idx])))
    return out


def profile_tick_points(prof: dict, spacing: float) -> dict:
    """
    Positions s = 0, spacing, 2 * spacing, ... <= length on a profile: s (km), x, y (km,
    local frame of the profile) and the unit direction ux, uy of the segment.
    """
    s = np.minimum(np.arange(int(math.floor(prof["length"] / float(spacing) + 1e-9)) + 1)
                   * float(spacing), prof["length"])
    nseg = prof["x"].size - 1
    i = np.clip(np.searchsorted(prof["cum"], s, side="right") - 1, 0, nseg - 1)
    dx = prof["x"][i + 1] - prof["x"][i]
    dy = prof["y"][i + 1] - prof["y"][i]
    ln = np.hypot(dx, dy)
    ux, uy = dx / ln, dy / ln
    t = np.minimum(s - prof["cum"][i], ln)
    return dict(s=s, x=prof["x"][i] + t * ux, y=prof["y"][i] + t * uy, ux=ux, uy=uy)


def prepare_line(spec: dict, geo: dict) -> dict:
    """
    One line (polylines and polygons) from its spec (see LINES): parts =
    [dict(lon, lat, closed)] and the style entries. OverlayError if the geometry
    cannot be made.
    """
    coords = spec.get("coords", "lonlat")
    if spec.get("file"):
        parts = _read_parts(spec, geo)
    else:
        if "points" in spec:
            groups = [spec["points"]]
        else:
            groups = list(spec["segments"])
        parts = []
        for g in groups:
            a = _as_points(g, "points")
            if a.shape[0] < 2:
                raise OverlayError("a polyline needs two points")
            lon, lat = to_lonlat(
                *_settings_xy(a, coords, str(spec.get("label") or "line")), coords, geo)
            parts.append(dict(lon=lon, lat=lat, closed=False))
    if spec.get("closed") is not None:
        for p in parts:
            p["closed"] = bool(spec["closed"])
    line = dict(kind="line", label=spec.get("label"), parts=parts, fill=spec.get("fill"),
                color=None, lw=None, ls=None, halo=None, alpha=None,
                n_vertices=int(sum(p["lon"].size for p in parts)))
    line.update(style_entries(spec, _LINE_STYLE))      # the own style of the entry
    return line


_MARKER_NAME_KEYS = ("name", "Name", "NAME", "label", "Label", "id", "ID")


def read_marker_file(path: str) -> Tuple[List[Tuple[float, float, Optional[str]]], bool]:
    """
    (rows, geographic) of a file of points: rows = [(a, b, name or None)]. GeoJSON (.geojson,
    .json): Point and MultiPoint geometries of features (name from the property name, label or
    id), always (lon, lat), geographic = True. Anything else is text: one point per line as
    "a b [name]" (blanks) or "a,b,name" (comma, semicolon or tab; further columns are ignored),
    lines that are empty or start with # or > are skipped, so is one header line at the top; the
    numbers are as `coords` says. OSError and ValueError for a file that cannot be read.
    """
    rows: List[Tuple[float, float, Optional[str]]] = []
    if str(path).lower().endswith((".geojson", ".json")):
        import json
        with open(path, encoding="utf-8") as fh:
            gj = json.load(fh)

        def geoms(obj: Any, props: dict) -> None:
            kind = obj.get("type") if isinstance(obj, dict) else None
            if kind == "FeatureCollection":
                for f in obj.get("features") or []:
                    geoms(f, {})
            elif kind == "Feature":
                geoms(obj.get("geometry"), obj.get("properties") or {})
            elif kind == "GeometryCollection":
                for g in obj.get("geometries") or []:
                    geoms(g, props)
            elif kind in ("Point", "MultiPoint"):
                pts = [obj.get("coordinates")] if kind == "Point" else (obj.get("coordinates") or [])
                name = next((str(props[k]).strip() for k in _MARKER_NAME_KEYS
                             if props.get(k) not in (None, "")), None)
                for c in pts:
                    try:
                        rows.append((float(c[0]), float(c[1]), name))
                    except (TypeError, ValueError, IndexError):
                        raise ValueError("a Point without two numbers as coordinates") from None
        geoms(gj, {})
        return rows, True
    with open(path, encoding="utf-8-sig") as fh:
        for n, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line[0] in "#>":
                continue
            sep = next((c for c in (",", ";", "\t") if c in line), None)
            f = ([t.strip().strip('"').strip("'") for t in line.split(sep)] if sep
                 else line.split(None, 2))
            try:
                a, b = float(f[0]), float(f[1])
            except (ValueError, IndexError):
                if not rows:
                    continue                      # a header line
                raise ValueError(f"line {n}: two numbers (a b [name]) are needed") from None
            name = f[2].strip().strip('"').strip("'") if len(f) > 2 else ""
            rows.append((a, b, name or None))
    return rows, False


def prepare_marker_group(spec: dict, geo: dict, index: int = 0) -> dict:
    """
    One group of markers from its spec (see MARKERS): lon, lat (degrees), point_names (text or
    None per point), the coords it was given in, and the style entries of the spec (keys of
    _MARKER_STYLE, None if not given). OverlayError if the points cannot be made.
    """
    coords = spec.get("coords", "lonlat")
    what = str(spec.get("label") or spec.get("file") or f"markers #{index + 1}")
    if spec.get("file"):
        path = str(spec["file"])
        try:
            rows, geographic = read_marker_file(path)
        except (OSError, ValueError) as exc:
            raise OverlayError(f"{path}: {exc}") from exc
        if not rows:
            raise OverlayError(f"{path}: no point found")
        if geographic:
            coords = "lonlat"
        x = np.array([r[0] for r in rows], float)          # a file: the numbers as they are (m)
        y = np.array([r[1] for r in rows], float)
        names = [r[2] for r in rows]
    else:
        pts = list(spec["points"])
        a = _as_points(pts, "points")
        x, y = _settings_xy(a, coords, what)               # settings: km for "utm" / "model"
        names = []
        for p in pts:
            nm = p[2] if len(p) >= 3 else None
            names.append(str(nm).strip() or None if nm is not None else None)
    lon, lat = to_lonlat(x, y, coords, geo)
    item = dict(kind="markers", label=spec.get("label"), lon=lon, lat=lat, point_names=names,
                coords=coords, n=int(lon.size), source=str(spec.get("file") or "MARKERS"),
                **{k: None for k in _MARKER_STYLE})
    item.update(style_entries(spec, _MARKER_STYLE, _MARKER_ALIASES))
    return item


def prepare_markers(cfg: Dict[str, Any], geo: dict) -> List[dict]:
    """
    The groups of the setting MARKERS (prepare_marker_group). A group that cannot be made is
    skipped with a warning (OverlayError for the first one if OVERLAY_STRICT).
    """
    strict = bool(cfg.get("OVERLAY_STRICT"))
    out: List[dict] = []
    for i, spec in enumerate(cfg.get("MARKERS") or []):
        what = f"markers {str(spec.get('label') or spec.get('file') or '#' + str(i + 1))!r}"
        try:
            out.append(prepare_marker_group(spec, geo, i))
        except OverlayError as exc:
            if strict:
                raise OverlayError(f"{what}: {exc}") from exc
            _say(f"WARNING: {what} skipped: {exc}")
    return out


def prepare_text_group(spec: dict, geo: dict, index: int = 0) -> dict:
    """
    One entry of TEXTS: lon, lat (degrees) of the anchors, point_names (the texts), point_rot
    (the rotation of a text that has its own, else None), the coords it was given in and the
    style entries of the spec (keys of _TEXT_STYLE, None if not given). OverlayError if it
    cannot be made.
    """
    coords = spec.get("coords", "lonlat")
    what = f"texts #{index + 1}"
    if spec.get("file"):
        path = str(spec["file"])
        try:
            rows, geographic = read_marker_file(path)
        except (OSError, ValueError) as exc:
            raise OverlayError(f"{path}: {exc}") from exc
        rows = [r for r in rows if r[2]]                    # a point without text has nothing to write
        if not rows:
            raise OverlayError(f"{path}: no point with a text found (a b text per line)")
        if geographic:
            coords = "lonlat"
        x = np.array([r[0] for r in rows], float)          # a file: the numbers as they are (m)
        y = np.array([r[1] for r in rows], float)
        texts = [str(r[2]) for r in rows]
        rots: List[Optional[float]] = [None] * len(rows)
    else:
        pts = ([(spec["at"][0], spec["at"][1], spec["text"])] if "at" in spec
               else list(spec["points"]))
        a = _as_points(pts, "points")
        x, y = _settings_xy(a, coords, what)               # settings: km for "utm" / "model"
        texts = [str(p[2]) for p in pts]
        rots = [float(p[3]) if len(p) > 3 and p[3] is not None else None for p in pts]
    lon, lat = to_lonlat(x, y, coords, geo)
    item = dict(kind="texts", index=index, lon=lon, lat=lat, point_names=texts, point_rot=rots,
                coords=coords, n=int(lon.size), source=str(spec.get("file") or "TEXTS"), label=None,
                **{k: None for k in _TEXT_STYLE})
    item.update(style_entries(spec, _TEXT_STYLE, _TEXT_ALIASES))
    return item


def prepare_texts(cfg: Dict[str, Any], geo: dict) -> List[dict]:
    """
    The entries of the setting TEXTS (prepare_text_group). An entry that cannot be made is
    skipped with a warning (OverlayError for the first one if OVERLAY_STRICT).
    """
    strict = bool(cfg.get("OVERLAY_STRICT"))
    out: List[dict] = []
    for i, spec in enumerate(cfg.get("TEXTS") or []):
        what = f"texts #{i + 1}"
        try:
            out.append(prepare_text_group(spec, geo, i))
        except OverlayError as exc:
            if strict:
                raise OverlayError(f"{what}: {exc}") from exc
            _say(f"WARNING: {what} skipped: {exc}")
    return out


def prepare_overlays(cfg: Dict[str, Any], geo: dict) -> Tuple[List[dict], List[dict]]:
    """
    (profiles, lines) of the settings PROFILES and LINES. An item that cannot be made
    is skipped with a warning (OverlayError for the first one if OVERLAY_STRICT).
    """
    strict = bool(cfg.get("OVERLAY_STRICT"))
    profiles: List[dict] = []
    lines: List[dict] = []
    for i, spec in enumerate(cfg.get("PROFILES") or []):
        what = f"profile {str(spec.get('name') or 'P' + str(i + 1))!r}"
        try:
            profiles.append(prepare_profile(spec, geo, i))
        except OverlayError as exc:
            if strict:
                raise OverlayError(f"{what}: {exc}") from exc
            _say(f"WARNING: {what} skipped: {exc}")
    for i, spec in enumerate(cfg.get("LINES") or []):
        what = f"line {str(spec.get('label') or spec.get('file') or '#' + str(i + 1))!r}"
        try:
            lines.append(prepare_line(spec, geo))
        except OverlayError as exc:
            if strict:
                raise OverlayError(f"{what}: {exc}") from exc
            _say(f"WARNING: {what} skipped: {exc}")
    return profiles, lines


def check_overlay_specs(cfg: Dict[str, Any]) -> None:
    """ValueError for PROFILES / LINES entries that cannot work (keys, options, numbers)."""
    def number(spec: dict, key: str, what: str, sign: str = "pos") -> None:
        v = spec.get(key)
        if v is None:
            return
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: {key} = {v!r} is not a number") from None
        need = {"pos": "> 0", "nonneg": ">= 0", "any": "finite"}[sign]
        bad = (not math.isfinite(f) or (sign == "pos" and f <= 0.0)
               or (sign == "nonneg" and f < 0.0))
        if bad:
            raise ValueError(f"{what}: {key} = {v!r} must be {need}")

    for key, allowed in (("PROFILES", _PROFILE_KEYS), ("LINES", _LINE_KEYS),
                         ("MARKERS", _MARKER_KEYS), ("TEXTS", _TEXT_KEYS)):
        specs = cfg.get(key) or []
        if not isinstance(specs, (list, tuple)):
            raise ValueError(f"{key} must be a list of dicts")
        for i, spec in enumerate(specs):
            what = f"{key}[{i}]"
            if not isinstance(spec, dict):
                raise ValueError(f"{what} must be a dict")
            bad = [k for k in spec if k not in allowed]
            if bad:
                raise ValueError(f"{what}: unknown key {bad[0]!r}; allowed: {list(allowed)}")
            if spec.get("coords", "lonlat") not in _COORDS:
                raise ValueError(f"{what}: coords = {spec.get('coords')!r} must be one of "
                                 f"{list(_COORDS)}")
            table = {"PROFILES": _PROFILE_STYLE, "LINES": _LINE_STYLE,
                     "MARKERS": _MARKER_STYLE, "TEXTS": _TEXT_STYLE}[key]
            try:
                own = style_entries(spec, table, {"MARKERS": _MARKER_ALIASES,
                                                  "TEXTS": _TEXT_ALIASES}.get(key))
            except OverlayError as exc:
                raise ValueError(f"{what}: {exc}") from None
            for name, val in own.items():
                if key == "MARKERS" and name == "marker" and val in (False, "", "none", "None"):
                    raise ValueError(f"{what}: marker = {val!r}: a matplotlib marker is needed")
                check_style_value(val, _STYLE_KINDS[name], f"{what}: {name}")
            if key == "TEXTS":
                modes = [m for m, on in (("file", bool(spec.get("file"))),
                                         ("points", bool(spec.get("points"))),
                                         ("at", "at" in spec)) if on]
                if len(modes) != 1:
                    raise ValueError(f"{what}: exactly one of at (+ text), points, file is needed "
                                     f"(found {modes or 'none'})")
                if "text" in spec and modes != ["at"]:
                    raise ValueError(f"{what}: text goes with at; several texts are points = "
                                     "[(a, b, \"text\"), ...]")
                if modes == ["at"]:
                    at = spec["at"]
                    if not isinstance(spec.get("text"), str) or not spec["text"].strip():
                        raise ValueError(f"{what}: at needs text = \"...\" (a text that is not empty)")
                    if not (isinstance(at, (list, tuple, np.ndarray)) and len(at) == 2):
                        raise ValueError(f"{what}: at = {at!r} must be (a, b)")
                    pts = [(at[0], at[1])]
                elif modes == ["points"]:
                    pts = spec["points"]
                    if not isinstance(pts, (list, tuple)):
                        raise ValueError(f"{what}: points must be a list of (a, b, \"text\") or "
                                         "(a, b, \"text\", rotation)")
                    for j, p in enumerate(pts):
                        if not (isinstance(p, (list, tuple, np.ndarray)) and len(p) in (3, 4)
                                and isinstance(p[2], str) and p[2].strip()):
                            raise ValueError(f"{what}: points[{j}] = {p!r} must be (a, b, \"text\") "
                                             "or (a, b, \"text\", rotation)")
                        if len(p) == 4 and p[3] is not None:
                            check_style_value(p[3], "num", f"{what}: points[{j}] rotation")
                else:
                    pts = None
                if pts is not None:
                    try:
                        a = _as_points([(p[0], p[1]) for p in pts], what)
                    except OverlayError as exc:
                        raise ValueError(str(exc)) from None
                    if not np.all(np.isfinite(a)):
                        raise ValueError(f"{what}: points are not finite")
                    _settings_xy(a, spec.get("coords", "lonlat"), what)
                continue
            if key == "MARKERS":
                modes = [m for m in ("file", "points") if spec.get(m)]
                if len(modes) != 1:
                    raise ValueError(f"{what}: exactly one of file, points is needed "
                                     f"(found {modes or 'none'})")
                if spec.get("points"):
                    pts = spec["points"]
                    if not isinstance(pts, (list, tuple)):
                        raise ValueError(f"{what}: points must be a list of (a, b) or "
                                         "(a, b, \"name\")")
                    for j, p in enumerate(pts):
                        if not (isinstance(p, (list, tuple, np.ndarray)) and len(p) in (2, 3)):
                            raise ValueError(f"{what}: points[{j}] = {p!r} must be (a, b) or "
                                             "(a, b, \"name\")")
                    try:
                        a = _as_points(pts, what)
                    except OverlayError as exc:
                        raise ValueError(str(exc)) from None
                    if not np.all(np.isfinite(a)):
                        raise ValueError(f"{what}: points are not finite")
                    _settings_xy(a, spec.get("coords", "lonlat"), what)
                continue
            if spec.get("fill") is not None and spec.get("fill") is not False:
                check_style_value(spec["fill"], "color", f"{what}: fill")
            coords = spec.get("coords", "lonlat")
            groups = [spec.get("points")] + list(spec.get("segments") or [])
            groups += [[spec[k]] for k in ("start", "end", "center") if k in spec]
            for g in groups:
                if g is None:
                    continue
                try:
                    a = _as_points(g, what)
                except OverlayError:
                    continue                  # reported when the item is made
                _settings_xy(a, coords, what)
            if key == "PROFILES":
                modes = [m for m, on in (
                    ("points", "points" in spec),
                    ("file", bool(spec.get("file"))),
                    ("start + end", "start" in spec or "end" in spec),
                    ("center + azimuth + length_km",
                     any(k in spec for k in ("center", "azimuth", "length_km")))) if on]
                if len(modes) != 1:
                    raise ValueError(f"{what}: exactly one of points, file, start + end, center + "
                                     f"azimuth + length_km is needed (found {modes or 'none'})")
                if modes[0] == "start + end" and not ("start" in spec and "end" in spec):
                    raise ValueError(f"{what}: start and end are both needed")
                if modes[0].startswith("center") and not all(
                        k in spec for k in ("center", "azimuth", "length_km")):
                    raise ValueError(f"{what}: center, azimuth and length_km are all needed")
                number(spec, "length_km", what)
                number(spec, "azimuth", what, "any")
                number(spec, "width_km", what, "nonneg")
                number(spec, "ticks_km", what)
                lab = spec.get("labels")
                if lab is not None and lab is not False and not (
                        isinstance(lab, (list, tuple)) and len(lab) == 2):
                    raise ValueError(f"{what}: labels must be False or two texts (start, end)")
            else:
                modes = [m for m in ("file", "points", "segments") if spec.get(m)]
                if len(modes) != 1:
                    raise ValueError(f"{what}: exactly one of file, points, segments is needed "
                                     f"(found {modes or 'none'})")


# ---------------------------------------------------------------------------
# File names
# ---------------------------------------------------------------------------


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", str(s)).strip("_") or "x"


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def cut_box_lonlat(bbox: Sequence[float], margin_km: float) -> Tuple[float, float, float, float]:
    """(lon_min, lon_max, lat_min, lat_max) of the map `bbox` made smaller by `margin_km` on every
    side. OverlayError if the margin leaves nothing."""
    dlat = float(margin_km) / _KM_PER_DEG
    dlon = float(margin_km) / (_KM_PER_DEG * math.cos(math.radians(0.5 * (bbox[2] + bbox[3]))))
    box = (bbox[0] + dlon, bbox[1] - dlon, bbox[2] + dlat, bbox[3] - dlat)
    if not (box[0] < box[1] and box[2] < box[3]):
        raise OverlayError(f"OVERLAY_CUT_MARGIN_KM = {margin_km:g} km is larger than the map allows")
    return box


def cut_profile(prof: dict, bbox: Optional[Sequence[float]], margin_km: Optional[float]) -> dict:
    """
    The profile `prof` cut at the map `bbox` (lon_min, lon_max, lat_min, lat_max) made smaller by
    `margin_km` on every side: a copy with `pieces` = [dict(x, y, lon, lat, s0, s1)] (the parts
    inside, x, y in km as prof["x"], s0 / s1 the distance from the start of the profile at their
    ends, so the distances of the ticks stay those of the whole profile), `cut` (True if
    anything was cut off) and, if it was cut, the swath of the parts (flat at the cut).
    Without `margin_km` or `bbox` the profile is not cut. OverlayError if the margin leaves
    no map.
    """
    whole = dict(x=prof["x"], y=prof["y"], lon=prof["lon"], lat=prof["lat"], s0=0.0,
                 s1=prof["length"])
    if margin_km is None or bbox is None:
        return dict(prof, pieces=[whole], cut=False)
    lo0, lo1, la0, la1 = cut_box_lonlat(bbox, margin_km)
    xa, ya = local_km(lo0, la0, prof["lon0"], prof["lat0"])
    xb, yb = local_km(lo1, la1, prof["lon0"], prof["lat0"])
    pieces = clip_polyline(prof["x"], prof["y"], (float(xa), float(xb), float(ya), float(yb)),
                           cum=prof["cum"])
    for pc in pieces:
        pc["lon"], pc["lat"] = local_lonlat(pc["x"], pc["y"], prof["lon0"], prof["lat0"])
    if (len(pieces) == 1 and pieces[0]["s0"] <= 1e-9
            and pieces[0]["s1"] >= prof["length"] - 1e-9):
        return dict(prof, pieces=[whole], cut=False)
    out = dict(prof, pieces=pieces, cut=True)
    if prof["width"] > 0:
        out["swath"] = [poly for pc in pieces for poly in profile_swath(
            dict(x=pc["x"], y=pc["y"], width=prof["width"], lon0=prof["lon0"], lat0=prof["lat0"]))]
    return out


def cut_line(ln: dict, bbox: Optional[Sequence[float]], margin_km: Optional[float]) -> dict:
    """
    The line `ln` (polylines and polygons) cut at the map `bbox` made smaller by `margin_km`: a
    copy with `drawn` = [dict(lon, lat, closed, fill = (lon, lat) of the polygon cut at the box
    or None)], the polylines to draw. A closed part is cut as its outline, its fill as a polygon.
    Without `margin_km` or `bbox` the parts are returned as they are.
    """
    if margin_km is None or bbox is None:
        return dict(ln, drawn=[dict(lon=p["lon"], lat=p["lat"], closed=p["closed"], fill=None,
                                    cut=False) for p in ln["parts"]])
    box = cut_box_lonlat(bbox, margin_km)
    rect = (box[0], box[1], box[2], box[3])
    drawn: List[dict] = []
    for part in ln["parts"]:
        lon, lat = np.asarray(part["lon"], float), np.asarray(part["lat"], float)
        if part["closed"]:
            lon, lat = np.r_[lon, lon[0]], np.r_[lat, lat[0]]
        pieces = clip_polyline(lon, lat, rect)
        inside = (len(pieces) == 1 and pieces[0]["x"].size == lon.size
                  and np.allclose(pieces[0]["x"], lon) and np.allclose(pieces[0]["y"], lat))
        fill = None
        if ln.get("fill") and part["closed"]:
            fx, fy = clip_polygon(part["lon"], part["lat"], rect)
            fill = (fx, fy)
        if inside:
            drawn.append(dict(lon=part["lon"], lat=part["lat"], closed=part["closed"], fill=fill,
                              cut=False))
            continue
        for k, pc in enumerate(pieces):
            drawn.append(dict(lon=pc["x"], lat=pc["y"], closed=False,
                              fill=fill if k == 0 else None, cut=True))
        if not pieces and fill is not None and fill[0].size:
            drawn.append(dict(lon=np.empty(0), lat=np.empty(0), closed=False, fill=fill, cut=True))
    return dict(ln, drawn=drawn)


def cut_report(profiles: Sequence[dict], lines: Sequence[dict], bbox: Sequence[float],
               margin_km: Optional[float]) -> List[str]:
    """Messages about what the cut at the map box takes off: one per profile (the km kept of
    its length) and per line that is cut."""
    if margin_km is None:
        return []
    out: List[str] = []
    for pr in profiles:
        c = cut_profile(pr, bbox, margin_km)
        if c["cut"]:
            kept = sum(pc["s1"] - pc["s0"] for pc in c["pieces"])
            out.append(f"profile {pr['name']!r} is cut at the map box (margin {float(margin_km):g} km): "
                       f"{kept:.1f} of {pr['length']:.1f} km are shown.")
    for ln in lines:
        c = cut_line(ln, bbox, margin_km)
        if any(d["cut"] for d in c["drawn"]):
            out.append(f"line {str(ln.get('label') or 'line')!r} is cut at the map box "
                       f"(margin {float(margin_km):g} km).")
    return out


def _cut_margin(cfg: Dict[str, Any], bbox: Optional[Sequence[float]]) -> Optional[float]:
    """OVERLAY_CUT_MARGIN_KM if the map box can have it (else a message, said once, and None)."""
    m = cfg.get("OVERLAY_CUT_MARGIN_KM")
    if m is None or bbox is None:
        return None
    try:
        cut_box_lonlat(bbox, m)
    except OverlayError as exc:
        _say_once(f"WARNING: {exc}: profiles and lines are not cut.")
        return None
    return float(m)


def draw_overlays(ax, *, frame: dict, overlays: Optional[dict], cfg: Dict[str, Any],
                  bbox: Optional[Sequence[float]] = None, panel: int = 0,
                  n_panels: int = 1) -> None:
    """
    Draws the lines and the profiles on the map `ax` (limits already set): lines
    (and polygon fills) below the sites, profiles with swath, ticks, distance
    labels, end labels and rings around the sites in the swath. `overlays` =
    dict(profiles=[...], lines=[...], markers=[...], texts=[...]) as made by prepare_overlays /
    project_profiles / prepare_markers / prepare_texts (the markers and texts are drawn on top of
    the lines and profiles, see draw_markers and draw_texts).
    With `bbox` (the map box, lon / lat) and OVERLAY_CUT_MARGIN_KM they are cut at the
    box made smaller by the margin (cut_profile, cut_line): the end labels stand at the
    ends of the cut profile, the ticks keep the distances of the whole profile. `panel` (0 = first)
    of `n_panels` is the panel of `ax` in its figure: what has the key `panels` (or the setting
    PROFILE_PANELS, ...) that does not include it is not drawn (panel_selected).
    """
    if not overlays:
        return
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    x0, x1 = ax.get_xlim()
    kx_plot = frame["kx"] if frame["display"] == "latlon" else 1.0
    map_km = abs(x1 - x0) * kx_plot                       # width of the map [km]
    margin = _cut_margin(cfg, bbox)

    from matplotlib.path import Path
    box = None if margin is None else cut_box_lonlat(bbox, margin)

    def shown(item: dict) -> bool:
        return panel_selected(overlay_style(item, cfg)["panels"], panel, n_panels)

    for ln0 in overlays.get("lines") or []:
        if not shown(ln0):
            continue
        ln = cut_line(ln0, bbox, margin)
        sty = overlay_style(ln, cfg)
        color, lw, z = sty["color"], float(sty["lw"]), float(sty["zorder"])
        pe = ([patheffects.withStroke(linewidth=lw + float(sty["halo_width"]),
                                      foreground=sty["halo_color"])] if sty["halo"] else [])
        for part in ln["drawn"]:
            px, py = to_frame(frame, part["lon"], part["lat"])
            if part["closed"]:
                px, py = np.r_[px, px[0]], np.r_[py, py[0]]
            if ln.get("fill") and part["closed"]:
                ax.fill(px, py, facecolor=ln["fill"], edgecolor="none",
                        alpha=float(sty["alpha"]), zorder=z - 0.5)
            elif part["fill"] is not None and part["fill"][0].size:     # the polygon cut at the box
                fx, fy = to_frame(frame, part["fill"][0], part["fill"][1])
                ax.fill(fx, fy, facecolor=ln["fill"], edgecolor="none", alpha=float(sty["alpha"]),
                        zorder=z - 0.5)
            if px.size:
                ax.plot(px, py, color=color, lw=lw, ls=sty["ls"], alpha=float(sty["line_alpha"]),
                        zorder=z, path_effects=pe, solid_joinstyle="round")
        if sty["marker"] is not None:                  # at the vertices of the line (inside the cut box)
            vlon = np.concatenate([np.asarray(p["lon"], float) for p in ln0["parts"]])
            vlat = np.concatenate([np.asarray(p["lat"], float) for p in ln0["parts"]])
            if box is not None:
                keep = ((vlon >= box[0]) & (vlon <= box[1]) & (vlat >= box[2]) & (vlat <= box[3]))
                vlon, vlat = vlon[keep], vlat[keep]
            if vlon.size:
                vx, vy = to_frame(frame, vlon, vlat)
                ax.plot(vx, vy, ls="", marker=sty["marker"], ms=float(sty["markersize"]),
                        color=color, alpha=float(sty["line_alpha"]), zorder=z + 0.05)

    for pr0 in overlays.get("profiles") or []:
        if not shown(pr0):
            continue
        pr = cut_profile(pr0, bbox, margin)
        if not pr["pieces"]:
            continue                                       # nothing of it inside the map
        sty = overlay_style(pr, cfg)
        color, lw, z = sty["color"], float(sty["lw"]), float(sty["zorder"])
        line_alpha = float(sty["line_alpha"])
        text_z = max(6.5, z + 0.2)
        pe = ([patheffects.withStroke(linewidth=lw + float(sty["halo_width"]),
                                      foreground=sty["halo_color"])] if sty["halo"] else [])
        halo_t = ([patheffects.withStroke(linewidth=2.0, foreground=sty["halo_color"])]
                  if sty["halo"] else [])
        if pr.get("swath"):
            verts: List[np.ndarray] = []
            codes: List[int] = []
            for poly in pr["swath"]:
                qx, qy = to_frame(frame, poly[:, 0], poly[:, 1])
                verts.append(np.c_[np.r_[qx, qx[0]], np.r_[qy, qy[0]]])
                codes += [Path.MOVETO] + [Path.LINETO] * (len(qx) - 1) + [Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(np.vstack(verts), codes), facecolor=sty["swath_color"],
                                   edgecolor="none", alpha=float(sty["swath_alpha"]),
                                   zorder=min(2.0, z - 0.5)))
        for pc in pr["pieces"]:
            px, py = to_frame(frame, pc["lon"], pc["lat"])
            ax.plot(px, py, color=color, lw=lw, ls=sty["ls"], alpha=line_alpha, zorder=z,
                    path_effects=pe, solid_capstyle="butt", solid_joinstyle="round")
        if sty["marker"] is not None:                      # at the vertices on the parts that are left
            cum = np.asarray(pr0["cum"], float)
            keep = np.zeros(cum.size, bool)
            for pc in pr["pieces"]:
                keep |= (cum >= pc["s0"] - 1e-6) & (cum <= pc["s1"] + 1e-6)
            if keep.any():
                vx, vy = to_frame(frame, pr0["lon"][keep], pr0["lat"][keep])
                ax.plot(vx, vy, ls="", marker=sty["marker"], ms=float(sty["markersize"]),
                        color=color, alpha=line_alpha, zorder=z + 0.05)
        tp = profile_tick_points(pr, pr["ticks_km"]) if pr.get("ticks_km") else None
        if tp is not None and pr["cut"]:                   # only the ticks on the parts that are left
            keep = np.zeros(tp["s"].size, bool)
            for pc in pr["pieces"]:
                keep |= (tp["s"] >= pc["s0"] - 1e-6) & (tp["s"] <= pc["s1"] + 1e-6)
            tp = {k: v[keep] for k, v in tp.items()}
        if tp is not None and tp["s"].size:
            h = 0.5 * float(sty["tick_length"]) * map_km
            a_lon, a_lat = local_lonlat(tp["x"] + h * tp["uy"], tp["y"] - h * tp["ux"],
                                        pr["lon0"], pr["lat0"])
            b_lon, b_lat = local_lonlat(tp["x"] - h * tp["uy"], tp["y"] + h * tp["ux"],
                                        pr["lon0"], pr["lat0"])
            ax1, ay1 = to_frame(frame, a_lon, a_lat)
            bx1, by1 = to_frame(frame, b_lon, b_lat)
            segs = [[(ax1[k], ay1[k]), (bx1[k], by1[k])] for k in range(ax1.size)]
            ax.add_collection(LineCollection(segs, colors=color, linewidths=float(sty["tick_lw"]),
                                             alpha=line_alpha, zorder=z, path_effects=pe))
            if pr.get("tick_labels", True):
                c_lon, c_lat = local_lonlat(tp["x"], tp["y"], pr["lon0"], pr["lat0"])
                cx, cy = to_frame(frame, c_lon, c_lat)
                tfs = float(sty["tick_fontsize"])
                off = tfs + 1.0                            # [pt] beside the tick
                for k in range(cx.size):
                    ax.annotate(f"{tp['s'][k]:g}", (cx[k], cy[k]),
                                xytext=(-off * tp["uy"][k], off * tp["ux"][k]),
                                textcoords="offset points", ha="center", va="center",
                                fontsize=tfs, color=sty["text_color"], zorder=text_z,
                                path_effects=halo_t, annotation_clip=True)
        first, last = pr["pieces"][0], pr["pieces"][-1]          # the ends of what is shown
        fx0, fy0 = to_frame(frame, first["lon"][:1], first["lat"][:1])
        fx1, fy1 = to_frame(frame, last["lon"][-1:], last["lat"][-1:])
        if sty["end_marker"] is not None:
            ax.plot([fx0[0], fx1[0]], [fy0[0], fy1[0]], ls="", marker=sty["end_marker"],
                    ms=float(sty["end_marker_size"]), mfc=color,
                    mec=sty["halo_color"] if sty["halo"] else color, mew=0.8,
                    zorder=max(6.0, z + 0.1))
        if pr.get("labels"):
            ends = ((fx0[0], fy0[0], -1.0, pr["labels"][0],
                     first["x"][1] - first["x"][0], first["y"][1] - first["y"][0]),
                    (fx1[0], fy1[0], 1.0, pr["labels"][1],
                     last["x"][-1] - last["x"][-2], last["y"][-1] - last["y"][-2]))
            for vx, vy, sgn, txt, dxk, dyk in ends:
                nrm = math.hypot(dxk, dyk) or 1.0
                d = sgn * float(sty["label_offset"])
                ax.annotate(txt, (vx, vy), xytext=(d * dxk / nrm, d * dyk / nrm),
                            textcoords="offset points", ha="center", va="center",
                            fontsize=float(sty["fontsize"]), fontweight=sty["fontweight"],
                            color=sty["text_color"], zorder=text_z, path_effects=halo_t)
        ring = pr.get("ring")
        if sty["mark_sites"] and ring is not None and len(ring[0]):
            rlon, rlat = np.asarray(ring[0], float), np.asarray(ring[1], float)
            if pr["cut"] and pr.get("proj") is not None and pr.get("order") is not None:
                al = np.asarray(pr["proj"]["along"])[np.asarray(pr["order"], int)]
                keep = np.zeros(al.size, bool)                  # only the sites along the parts left
                for pc in pr["pieces"]:
                    keep |= (al >= pc["s0"] - 1e-6) & (al <= pc["s1"] + 1e-6)
                rlon, rlat = rlon[keep], rlat[keep]
            if rlon.size:
                rx, ry = to_frame(frame, rlon, rlat)
                ax.scatter(rx, ry, s=float(sty["ring_size"]) * float(cfg["SITE_SIZE"]), marker="o",
                           facecolors="none", edgecolors=color, linewidths=float(sty["ring_lw"]),
                           zorder=4.5)

    for mk in overlays.get("markers") or []:
        if shown(mk):
            draw_markers(ax, frame=frame, group=mk, cfg=cfg, bbox=bbox)
    for tx in overlays.get("texts") or []:
        if shown(tx):
            draw_texts(ax, frame=frame, group=tx, cfg=cfg, bbox=bbox)


def draw_texts(ax, *, frame: dict, group: dict, cfg: Dict[str, Any],
               bbox: Optional[Sequence[float]] = None) -> None:
    """
    One entry of TEXTS (prepare_text_group) on the map `ax`: every text at its anchor, rotated
    by its rotation (degrees counter-clockwise on the figure, about the anchor; the style of
    the entry, then TEXT_ROTATION) and aligned by ha / va. Only the texts whose anchor is
    inside the map box `bbox` are drawn.
    """
    from matplotlib import patheffects
    sty = overlay_style(group, cfg)
    lon, lat = np.asarray(group["lon"], float), np.asarray(group["lat"], float)
    keep = np.ones(lon.size, bool)
    if bbox is not None:
        keep = (lon >= bbox[0]) & (lon <= bbox[1]) & (lat >= bbox[2]) & (lat <= bbox[3])
    if not keep.any():
        return
    x, y = to_frame(frame, lon[keep], lat[keep])
    pe = ([patheffects.withStroke(linewidth=float(sty["halo_width"]),
                                  foreground=sty["halo_color"])] if sty["halo"] else [])
    box = (dict(boxstyle="round,pad=0.25", facecolor=sty["box_color"], edgecolor="none",
                alpha=float(sty["box_alpha"])) if sty["box_color"] is not None else None)
    idx = np.flatnonzero(keep)
    for xi, yi, j in zip(x, y, idx):
        rot = group["point_rot"][j]
        ax.text(xi, yi, group["point_names"][j], rotation=float(sty["rotation"] if rot is None else rot),
                rotation_mode="anchor", ha=sty["ha"], va=sty["va"], fontsize=float(sty["fontsize"]),
                fontweight=sty["fontweight"], fontstyle=sty["fontstyle"], color=sty["color"],
                alpha=float(sty["alpha"]), zorder=float(sty["zorder"]), path_effects=pe, bbox=box,
                clip_on=True)


def marker_kwargs(sty: Dict[str, Any]) -> Dict[str, Any]:
    """Line2D keywords of a marker style (overlay_style of a group of markers): a symbol that
    is not filled ("x", "+", "|", ...) is drawn in the colour with a line of at least 1.5 pt."""
    from matplotlib.markers import MarkerStyle
    if MarkerStyle(sty["marker"]).is_filled():
        return dict(ls="", marker=sty["marker"], ms=float(sty["markersize"]), mfc=sty["color"],
                    mec=sty["edgecolor"], mew=float(sty["edge_lw"]), alpha=float(sty["alpha"]))
    return dict(ls="", marker=sty["marker"], ms=float(sty["markersize"]), mec=sty["color"],
                mew=max(float(sty["edge_lw"]), 1.5), alpha=float(sty["alpha"]))


def draw_markers(ax, *, frame: dict, group: dict, cfg: Dict[str, Any],
                 bbox: Optional[Sequence[float]] = None) -> None:
    """
    One group of markers (prepare_marker_group) on the map `ax`: the symbols, and, if the style
    says names, the names of the points beside them (offset text_offset in pt). Only the points
    inside the map box `bbox` are drawn.
    """
    from matplotlib import patheffects
    sty = overlay_style(group, cfg)
    lon, lat = np.asarray(group["lon"], float), np.asarray(group["lat"], float)
    keep = np.ones(lon.size, bool)
    if bbox is not None:
        keep = (lon >= bbox[0]) & (lon <= bbox[1]) & (lat >= bbox[2]) & (lat <= bbox[3])
    if not keep.any():
        return
    z = float(sty["zorder"])
    x, y = to_frame(frame, lon[keep], lat[keep])
    ax.plot(x, y, zorder=z, **marker_kwargs(sty))
    if not sty["names"]:
        return
    dx, dy = sty["text_offset"]
    ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
    va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
    pe = ([patheffects.withStroke(linewidth=float(sty["halo_width"]),
                                  foreground=sty["halo_color"])] if sty["halo"] else [])
    texts = [t for t, k in zip(group["point_names"], keep) if k]
    for xi, yi, txt in zip(x, y, texts):
        if txt:
            ax.annotate(txt, (xi, yi), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=float(sty["fontsize"]), fontweight=sty["fontweight"],
                        color=sty["text_color"], zorder=z + 1.0, path_effects=pe,
                        annotation_clip=True)


def overlay_handles(overlays: Optional[dict], cfg: Dict[str, Any], panel: int = 0,
                    n_panels: int = 1) -> list:
    """Legend handles of the profiles, lines and markers that have a label (in this order) and
    are drawn in the panel `panel` (0 = first) of `n_panels`, the one with the legend."""
    from matplotlib.lines import Line2D
    out = []
    if not overlays:
        return out

    def shown(item: dict) -> bool:
        return panel_selected(overlay_style(item, cfg)["panels"], panel, n_panels)

    for kind in ("profiles", "lines"):
        for it in overlays.get(kind) or []:
            if it.get("label") and shown(it):
                sty = overlay_style(it, cfg)
                out.append(Line2D([], [], color=sty["color"], lw=float(sty["lw"]), ls=sty["ls"],
                                  alpha=float(sty["line_alpha"]), marker=sty["marker"] or "",
                                  ms=float(sty["markersize"]), label=str(it["label"])))
    for it in overlays.get("markers") or []:
        if it.get("label") and shown(it):
            out.append(Line2D([], [], label=str(it["label"]),
                              **marker_kwargs(overlay_style(it, cfg))))
    return out


def _item_lonlat(it: dict) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """(lon, lat, name, text) of a profile, line, group of markers or of texts: all vertices, its
    name, and how a message calls it ("profile 'A-A'", "line 'Faults'", "markers 'Boreholes'",
    "texts #2 ('Annecy', ...)")."""
    if it["kind"] == "profile":
        return it["lon"], it["lat"], it["name"], f"profile {it['name']!r}"
    if it["kind"] == "markers":
        nm = str(it.get("label") or "markers")
        return np.asarray(it["lon"], float), np.asarray(it["lat"], float), nm, f"markers {nm!r}"
    if it["kind"] == "texts":
        nm = f"texts #{it['index'] + 1} ({it['point_names'][0]!r}{', ...' if it['n'] > 1 else ''})"
        return np.asarray(it["lon"], float), np.asarray(it["lat"], float), nm, nm
    lon = np.concatenate([p["lon"] for p in it["parts"]])
    lat = np.concatenate([p["lat"] for p in it["parts"]])
    nm = str(it.get("label") or "line")
    return lon, lat, nm, f"line {nm!r}"


def overlay_outside(items: Sequence[dict], bbox: Sequence[float]) -> List[str]:
    """Names of the profiles / lines / groups of markers whose bounding box does not touch the
    map `bbox`."""
    out = []
    for it in items:
        lon, lat, name, _ = _item_lonlat(it)
        if (lon.max() < bbox[0] or lon.min() > bbox[1] or lat.max() < bbox[2]
                or lat.min() > bbox[3]):
            out.append(name)
    return out


def outside_hints(items: Sequence[dict], bbox: Sequence[float]) -> List[str]:
    """
    One message per profile / line / group of markers that is outside the map `bbox` (see
    overlay_outside): where it is, where the map is, and, if it would be on the
    map with longitude and latitude exchanged, a note on `coords`.
    """
    out = []
    for it in items:
        if not overlay_outside([it], bbox):
            continue
        lon, lat, _, what = _item_lonlat(it)
        msg = (f"  {what}: lon {lon.min():.4f} .. {lon.max():.4f}, lat {lat.min():.4f} .. "
               f"{lat.max():.4f}; the map: lon {bbox[0]:.4f} .. {bbox[1]:.4f}, lat "
               f"{bbox[2]:.4f} .. {bbox[3]:.4f}.")
        swapped = (lat.max() >= bbox[0] and lat.min() <= bbox[1]
                   and lon.max() >= bbox[2] and lon.min() <= bbox[3])
        if swapped:
            msg += (" With longitude and latitude exchanged it would be on the map: check its "
                    "coords (\"lonlat\" = (lon, lat) pairs, \"latlon\" = (lat, lon) pairs).")
        out.append(msg)
    return out


def marker_report(items: Sequence[dict], bbox: Sequence[float]) -> List[str]:
    """Messages about the groups of markers and the entries of texts of which some points (not
    all: overlay_outside names those) are outside the map `bbox` and so not shown, with the names
    (the texts) of up to five of them."""
    out = []
    for mk in items:
        if mk["kind"] not in ("markers", "texts"):
            continue
        lon, lat = np.asarray(mk["lon"], float), np.asarray(mk["lat"], float)
        inside = (lon >= bbox[0]) & (lon <= bbox[1]) & (lat >= bbox[2]) & (lat <= bbox[3])
        if inside.all() or not inside.any():
            continue
        gone = [(mk["point_names"][i] or f"#{i + 1}") for i in np.flatnonzero(~inside)]
        more = f", ... (+{len(gone) - 5})" if len(gone) > 5 else ""
        word, hint = (("markers", " (MAP_INCLUDE_MARKERS = True: the map box includes the markers).")
                      if mk["kind"] == "markers" else ("texts", "."))
        what = (repr(str(mk.get("label") or "markers")) if mk["kind"] == "markers"
                else f"#{mk['index'] + 1}")
        out.append(f"{word} {what}: {len(gone)} of {inside.size} "
                   f"{'points' if mk['kind'] == 'markers' else 'texts'} are outside the map "
                   f"(not shown): {', '.join(gone[:5])}{more}{hint}")
    return out


def _draw_relief(ax, *, frame: dict, relief: dict, extent: Tuple[float, float, float, float],
                 cfg: Dict[str, Any]) -> None:
    """
    The basemap of a map (draw_panel): the shaded DEM (kind "gray" or "rgba"), or the image of
    BASEMAP_IMAGE (kind "image"; the shaded DEM `under` it, if there is one). `extent` =
    (lon_west, lon_east, lat_south, lat_north) of the pixel edges.
    """
    if relief["kind"] == "image" and relief.get("under") is not None:
        _draw_relief(ax, frame=frame, relief=relief["under"], extent=relief["under_extent"], cfg=cfg)
    ex0, ex1 = to_frame(frame, [extent[0], extent[1]], [extent[2], extent[2]])[0]
    ey0, ey1 = to_frame(frame, [extent[0], extent[0]], [extent[2], extent[3]])[1]
    if relief["kind"] == "gray":
        ax.imshow(np.ma.masked_invalid(relief["img"]), extent=(ex0, ex1, ey0, ey1),
                  origin="upper", cmap=cfg["BASEMAP_CMAP"], vmin=0.0, vmax=1.0,
                  alpha=float(cfg["BASEMAP_ALPHA"]), interpolation="bilinear", zorder=1)
    elif relief["kind"] == "image":
        ax.imshow(relief["img"], extent=(ex0, ex1, ey0, ey1), origin="upper",
                  alpha=float(cfg["BASEMAP_IMAGE_ALPHA"]), interpolation="antialiased", zorder=1.5)
    else:
        ax.imshow(relief["img"], extent=(ex0, ex1, ey0, ey1), origin="upper",
                  alpha=float(cfg["BASEMAP_ALPHA"]), interpolation="bilinear", zorder=1)


def draw_panel(ax, *, frame: dict, bbox: Tuple[float, float, float, float], relief: Optional[dict],
               relief_extent: Optional[Tuple[float, float, float, float]],
               lon: np.ndarray, lat: np.ndarray, values: np.ndarray,
               names: Optional[Sequence[str]], cmap, norm, cfg: Dict[str, Any],
               credit: Optional[str] = None, overlays: Optional[dict] = None,
               signed: bool = False, ellipses: Optional[dict] = None,
               fixed_color: Optional[str] = None, panel: int = 0, n_panels: int = 1):
    """
    One map: relief, then the sites as icons coloured by `values` (NaN = open
    icon, no data), and the profiles and lines of `overlays` (draw_overlays).
    Returns the scatter of the coloured icons (None if there is none). bbox =
    (lon_min, lon_max, lat_min, lat_max) of the map. The largest values are drawn
    on top (`signed`: the largest absolute values). `ellipses` (dict, see
    draw_ellipses): the sites with a value are drawn as filled phase tensor ellipses
    coloured by `values` instead of icons (the open icons stay); returns their
    collection. `fixed_color` (sites only): the sites with a value are drawn as filled
    icons of this one colour, not coloured by `values`. `panel` (0 = first) of `n_panels`:
    the place of this map in its figure (the key `panels` of the overlays, draw_overlays).
    """
    from matplotlib import patheffects
    from matplotlib.ticker import MaxNLocator
    halo, bar_halo = [], []                    # MAP_HALO: texts, scale bar line
    if cfg["MAP_HALO"]:
        hw, hc = float(cfg["MAP_HALO_WIDTH"]), cfg["MAP_HALO_COLOR"]
        halo = [patheffects.withStroke(linewidth=hw, foreground=hc)]
        bar_halo = [patheffects.withStroke(linewidth=_SCALE_BAR_LW + hw + 0.5, foreground=hc)]
    x0, x1 = to_frame(frame, [bbox[0], bbox[1]], [bbox[2], bbox[2]])[0]
    y0, y1 = to_frame(frame, [bbox[0], bbox[0]], [bbox[2], bbox[3]])[1]
    if relief is not None and relief_extent is not None:
        _draw_relief(ax, frame=frame, relief=relief, extent=relief_extent, cfg=cfg)
    x, y = to_frame(frame, lon, lat)
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    sc = None
    kw = dict(marker=cfg["SITE_MARKER"], s=float(cfg["SITE_SIZE"]), zorder=5)
    if (~ok).any():
        ax.scatter(x[~ok], y[~ok], facecolors="none", edgecolors=cfg["SITE_NODATA_EDGECOLOR"],
                   linewidths=float(cfg["SITE_LW"]), **kw)
    if ok.any() and fixed_color is not None:
        sc = ax.scatter(x[ok], y[ok], facecolors=fixed_color, edgecolors=cfg["SITE_EDGECOLOR"],
                        linewidths=float(cfg["SITE_LW"]), **kw)
    elif ok.any() and ellipses is not None:
        sc = draw_ellipses(ax, frame=frame, x=x, y=y, ok=ok, values=v, ellipses=ellipses,
                           cmap=cmap, norm=norm)
    elif ok.any():
        order = np.argsort(np.abs(v[ok]) if signed else v[ok])     # the largest value on top
        sc = ax.scatter(x[ok][order], y[ok][order], c=v[ok][order], cmap=cmap, norm=norm,
                        edgecolors=cfg["SITE_EDGECOLOR"], linewidths=float(cfg["SITE_LW"]), **kw)
    if cfg["SITE_LABELS"] and names is not None:
        look = dict(fontsize=float(cfg["LABEL_FONTSIZE"]), fontweight=cfg["LABEL_FONTWEIGHT"])
        if cfg["LABEL_COLOR"] is not None:
            look["color"] = cfg["LABEL_COLOR"]
        for xi, yi, nm in zip(x, y, label_texts(names, cfg)):
            ax.annotate(nm, (xi, yi), xytext=(4, 4), textcoords="offset points",
                        zorder=6, path_effects=halo, **look)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(frame["aspect"])
    draw_overlays(ax, frame=frame, overlays=overlays, cfg=cfg, bbox=bbox, panel=panel,
                  n_panels=n_panels)
    if cfg["MAP_GRID"]:
        ax.grid(True, color="0.5", lw=0.4, alpha=0.6)
    fs = float(cfg["TICK_FONTSIZE"])
    ax.tick_params(labelsize=fs)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.ticklabel_format(useOffset=False, style="plain")
    fs_axis = font_size(cfg, "AXIS_LABEL_FONTSIZE")
    if frame["display"] == "latlon":
        ax.set_xlabel("Longitude [deg]", fontsize=fs_axis)
        ax.set_ylabel("Latitude [deg]", fontsize=fs_axis)
    else:
        ax.set_xlabel("East [km]", fontsize=fs_axis)
        ax.set_ylabel("North [km]", fontsize=fs_axis)
    if cfg["SCALE_BAR"]:
        width_km = abs(x1 - x0) * (frame["kx"] if frame["display"] == "latlon" else 1.0)
        length_km = (float(cfg["SCALE_BAR_KM"]) if cfg["SCALE_BAR_KM"]
                     else nice_length(0.2 * width_km))
        length = length_km / (frame["kx"] if frame["display"] == "latlon" else 1.0)
        xa, ya = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
        ax.plot([xa, xa + length], [ya, ya], color="black", lw=_SCALE_BAR_LW,
                solid_capstyle="butt", zorder=7, path_effects=bar_halo)
        ax.text(xa + 0.5 * length, ya + 0.012 * (y1 - y0), f"{length_km:g} km", ha="center",
                va="bottom", fontsize=font_size(cfg, "SCALEBAR_FONTSIZE", -1.0), zorder=7,
                path_effects=halo)
    if credit:
        w_in = ax.figure.get_figwidth() * ax.get_position().width
        fs_credit = float(cfg["CREDIT_FONTSIZE"])
        ax.text(0.99, 0.01, wrap_credit(credit, w_in, fs_credit), transform=ax.transAxes,
                ha="right", va="bottom", multialignment="right", fontsize=fs_credit, color="0.15",
                zorder=7, path_effects=halo)
    return sc


def build_pages(sels: Sequence[dict], page_by: str) -> List[Tuple[str, List[dict]]]:
    """[(file tag, [selections on the page]), ...] in the order of `sels`."""
    if page_by == "all":
        return [("all", list(sels))] if sels else []
    pages: Dict[str, List[dict]] = {}
    for s in sels:
        if page_by == "none":
            tag = f"b{s['ib']:02d}_c{s['ic']:02d}"
        elif page_by == "band":
            tag = f"b{s['ib']:02d}_{_slug(s['band'])}"
        elif page_by == "component":
            tag = f"c{s['ic']:02d}_{_slug(s['comp'])}"
        else:
            raise ValueError(f"PAGE_BY = {page_by!r}: one of {list(_PAGE_BY)}")
        pages.setdefault(tag, []).append(s)
    return list(pages.items())


def make_title(spec: Optional[str], *, iteration: int, nrms: float,
               ens: Optional[dict] = None, label: str = "nRMS") -> str:
    """
    Figure title: "auto", None / "" (none) or text with {iter}, {nrms}, {M} and
    {stat}. `ens` (an ensemble) = dict(M, stat, iters): number of members, ENS_STAT,
    iterations of the members; then {iter} is "8" or "5-8", {nrms} the statistic
    of the nRMS of the members, {M} their number and {stat} the statistic in
    words (for a single run: M = 1, stat = ""). `label` = what the maps show
    (placeholder {measure}); {nrms} is always the nRMS.
    """
    if spec is None or spec is False or spec == "":
        return ""
    if ens is None:
        if spec == "auto":
            return f"FEMTIC site {label} (iteration {iteration}, global nRMS = {nrms:.2f})"
        return str(spec).format(iter=iteration, nrms=nrms, M=1, stat="", measure=label)
    it = iteration_text(ens["iters"])
    words = stat_words(ens["stat"])
    if spec == "auto":
        what = "std of global nRMS" if parse_stat(ens["stat"])[0] == "std" else "global nRMS"
        word = "iteration" if "-" not in it else "iterations"
        return (f"FEMTIC site {label}, {words} of {ens['M']} members "
                f"({word} {it}, {what} = {nrms:.2f})")
    return str(spec).format(iter=it, nrms=nrms, M=ens["M"], stat=words, measure=label)


_CM_PER_INCH = 2.54
_SAID: set = set()                 # messages that are said once (per run)


def _say_once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        _say(msg)


_FIT_TOL_IN = 0.02                 # PANEL_FIT: a change of the figure size below this ends the fit [inch]
_MIN_FIG_IN = 2.0                  # PANEL_FIT: the figure is never made smaller than this [inch]
_EDGE_IN = 0.03                    # PANEL_FIT: texts keep at least this far from the edge [inch]


def _map_box_ratio(ax) -> float:
    """height / width of the box that a map of fixed aspect ratio fills: aspect x data ratio."""
    asp = ax.get_aspect()
    asp = 1.0 if asp == "equal" else float(asp)
    return asp * float(ax.get_data_ratio())


def _renderer(fig):
    """A renderer of `fig` for the extents of texts (no drawing)."""
    try:
        return fig._get_renderer()
    except AttributeError:                           # matplotlib before 3.6
        return fig.canvas.get_renderer()


def _compress_layout(fig) -> None:
    """
    Switch the constrained layout of `fig` to its compressed form (matplotlib 3.6 and later): the
    blank strips that fixed-aspect maps leave in their cells are taken out from between the maps.
    Where this is not possible the layout stays as it was.
    """
    try:
        from matplotlib.layout_engine import ConstrainedLayoutEngine
        eng = fig.get_layout_engine()
        if not isinstance(eng, ConstrainedLayoutEngine):
            return
        fig.set_layout_engine(ConstrainedLayoutEngine(compress=True, **eng.get()))
        layout_pass(fig)
    except Exception:                              # old matplotlib, or axes of two grids
        if "eng" in locals() and eng is not None:
            fig.set_layout_engine(eng)


def _title_clash_in(fig, axes: Sequence[Any], nc: int, clear: float = 0.1) -> float:
    """
    How far [inch] the titles of neighbouring panels of a row overlap or come nearer than
    `clear` (the largest value; 0 if none does).
    """
    ren = _renderer(fig)
    ext = [ax.title.get_window_extent(ren) for ax in axes]
    worst = 0.0
    for k in range(len(axes) - 1):
        if (k + 1) % nc == 0:                      # the next panel is in the next row
            continue
        worst = max(worst, clear - (ext[k + 1].x0 - ext[k].x1) / fig.dpi)
    return worst


def fit_to_maps(fig, axes: Sequence[Any], nr: int, nc: int, *, make_bar=None, bar=None):
    """
    PANEL_FIT: size the figure (nr x nc panels) to its maps. A map of fixed aspect ratio fills
    its panel in one direction only; the rest is a blank strip, and the titles and tick labels
    that sit in it make the constrained layout give it away again, so cutting by what is
    left over does not converge. Instead: the layout is made compressed (no strips between the
    maps); with the aspect set free the panels fill their cells, and what is left of the figure
    is the margin that the texts, the colour bar and the gaps need (mx, my); each panel then
    gets the box of its map, the largest one of the aspect ratio of the map that fits in the
    panel as it was, and the figure is panels + margins. Then what still reaches out of the
    figure (a title, the colour bar title) makes the figure larger, and so do titles of
    neighbouring panels that are wider than their maps and would touch: the gap between the
    panels is then made as wide as they need (and stays that wide in inch when the figure is
    resized). At last margins that are larger than needed are cut off, if the figure is still
    clean after that. The panels are the same maps (one box ratio). `make_bar()` makes the
    colour bar again after a resize (its size depends on the layout); `bar` is the one that
    exists. Returns the colour bar (the new one if it was made again).
    """
    aspects = [ax.get_aspect() for ax in axes]
    ratio = _map_box_ratio(axes[0])
    _compress_layout(fig)
    gap = [None]                                   # the space between panels the titles need [inch]

    def resize(size) -> None:
        nonlocal bar
        fig.set_size_inches(*size)
        if gap[0] is not None:
            fig.get_layout_engine().set(wspace=gap[0] * nc / size[0])
        if make_bar is not None:
            bar.remove()
            bar = make_bar()

    def reach():
        """(dx, dy, clash) [inch]: what is out of the figure, what the titles are too near."""
        settle_layout(fig)
        fw, fh = fig.get_size_inches()
        box = fig.get_tightbbox(_renderer(fig))
        lo_x, hi_x = box.x0 - _EDGE_IN, fw - _EDGE_IN - box.x1       # room left (< 0: out)
        lo_y, hi_y = box.y0 - _EDGE_IN, fh - _EDGE_IN - box.y1
        clash = _title_clash_in(fig, axes, nc) if nc > 1 else 0.0
        return (max(0.0, -lo_x) + max(0.0, -hi_x), max(0.0, -lo_y) + max(0.0, -hi_y), clash,
                max(0.0, lo_x) + max(0.0, hi_x), max(0.0, lo_y) + max(0.0, hi_y))

    for _ in range(3):
        for ax in axes:
            ax.set_aspect("auto")
        settle_layout(fig)
        fw, fh = fig.get_size_inches()
        pos = axes[0].get_position()
        cw, ch = pos.width * fw, pos.height * fh              # one panel, filled [inch]
        mx, my = fw - nc * cw, fh - nr * ch                   # what the texts etc. need
        for ax, asp in zip(axes, aspects):
            ax.set_aspect(asp)
        bw = min(cw, ch / ratio)                              # the map box in the panel
        new = (max(nc * bw + mx, _MIN_FIG_IN), max(nr * bw * ratio + my, _MIN_FIG_IN))
        if abs(new[0] - fw) <= _FIT_TOL_IN and abs(new[1] - fh) <= _FIT_TOL_IN:
            break
        resize(new)
    for _ in range(8):                  # texts that reach out of the figure, titles that touch
        dx, dy, clash, _, _ = reach()
        if dx <= 0.01 and dy <= 0.01 and clash <= 0.01:
            break
        fw, fh = fig.get_size_inches()
        new_w = fw + 1.5 * dx + (nc - 1) * max(clash, 0.0)
        if clash > 0.01:                # the gap between the panels takes up the overlap
            par = fig.get_layout_engine().get()
            part = gap[0] if gap[0] is not None else max(2.0 * par["w_pad"],
                                                         par["wspace"] * fw / nc)
            gap[0] = part + clash
        resize((new_w, fh + 1.5 * dy))
    for _ in range(3):                  # margins larger than needed
        dx, dy, clash, ex, ey = reach()
        if dx > 0.01 or dy > 0.01 or clash > 0.01 or (ex <= 0.12 and ey <= 0.12):
            break
        fw, fh = fig.get_size_inches()
        resize((fw - 0.9 * ex * (ex > 0.12), fh - 0.9 * ey * (ey > 0.12)))
        dx, dy, clash, _, _ = reach()
        if dx > 0.01 or dy > 0.01 or clash > 0.01:               # no: back to what was clean
            resize((fw, fh))
            break
    settle_layout(fig)
    return bar


_PANEL_TITLE_FIELDS = ("band", "comp", "head", "sub", "nrms", "n", "M", "stat", "measure", "value")


def _measure_name(measure: str) -> str:
    """The name of a measure for a title; also for the fill quantities of the ellipses ("pt:phimin")."""
    if measure.startswith(_PT + ":"):
        return _PT_LABELS.get(measure.split(":", 1)[1], measure)
    try:
        return measure_label(measure)
    except KeyError:
        return measure


def panel_title_fields(s: dict, measure: str, value: float) -> Dict[str, Any]:
    """The fields of PANEL_TITLE for the selection `s` shown as `measure` (`value` = its global value)."""
    band, comp = s.get("band", ""), s.get("comp", "")
    if measure == "nrms":
        sub = s.get("sub") or f"global nRMS = {s['nrms']:.2f}, n = {s['n']}"
    else:
        sub = (s.get("sub_m", {}).get(measure)
               or f"global {_measure_name(measure)} = {measure_text(value, measure)}, n = {s['n']}")
    return dict(band=band, comp=comp, head=s.get("head") or f"{band} | {comp}", sub=sub,
                nrms=float(s.get("nrms", float("nan"))), n=int(s.get("n", 0)),
                M=int(s.get("M", 1)), stat=stat_words(s["stat"]) if s.get("stat") else "",
                measure=_measure_name(measure), value=float(value))


def panel_title(cfg: Dict[str, Any], s: dict, measure: str, value: float) -> str:
    """The title of a panel (PANEL_TITLE); "auto" is the first line and the second line."""
    f = panel_title_fields(s, measure, value)
    spec = cfg["PANEL_TITLE"]
    if spec is None or spec is False or spec == "":
        return ""
    if spec == "auto":
        return f"{f['head']}\n{f['sub']}"
    return str(spec).format(**f)


def check_panel_title(cfg: Dict[str, Any]) -> None:
    """ValueError for a PANEL_TITLE that is no text, has an unknown field or a wrong format code."""
    spec = cfg["PANEL_TITLE"]
    if spec is None or spec is False or spec == "" or spec == "auto":
        return
    if not isinstance(spec, str):
        raise ValueError(f"PANEL_TITLE = {spec!r}: must be \"auto\", None / \"\" or a text")
    dummy = dict(band="b", comp="c", head="h", sub="s", nrms=1.0, n=1, M=1, stat="median",
                 measure="m", value=1.0)
    try:
        spec.format(**dummy)
    except KeyError as exc:
        raise ValueError(f"PANEL_TITLE = {spec!r}: no field {exc}; the fields are "
                         + ", ".join("{" + k + "}" for k in _PANEL_TITLE_FIELDS)) from None
    except (ValueError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f"PANEL_TITLE = {spec!r}: {exc} (a format code fits the field: "
                         "{nrms:.2f} for numbers, none for the texts {band}, {comp}, ...; "
                         "a brace is written {{ or }})") from None


def panel_grid(n: int, cols: int, adapt: bool = True) -> Tuple[int, int]:
    """
    (rows, columns) of a page of `n` panels with at most `cols` columns (PANEL_COLS). The rows are
    those that `cols` columns give, ceil(n / cols). With `adapt` the columns are the fewest that
    hold the panels in that many rows, ceil(n / rows): so a page of fewer panels than `cols` has
    n columns, 4 panels (cols = 3) are 2 x 2 and not 3 + 1, 6 panels (cols = 4) are 3 x 2. Without
    `adapt`: min(cols, n) columns, the last row may be short.
    """
    if n < 1 or cols < 1:
        raise ValueError(f"panel_grid: n = {n} and cols = {cols} must be >= 1")
    nc = min(int(cols), int(n))
    nr = int(math.ceil(n / nc))
    if adapt:
        nc = int(math.ceil(n / nr))
    return nr, nc


def plot_page(page: Sequence[dict], *, site_lon: np.ndarray, site_lat: np.ndarray,
              site_names: Sequence[str], frame: dict,
              bbox: Tuple[float, float, float, float], relief: Optional[dict],
              relief_extent: Optional[Tuple[float, float, float, float]], norm, extend: str,
              cfg: Dict[str, Any], title: str, credit: Optional[str],
              cbar_label: str = "nRMS", overlays: Optional[dict] = None,
              measure: str = "nrms",
              cbar_ticks: Optional[Tuple[Sequence[float], Sequence[str]]] = None,
              ellipses: Optional[dict] = None, legend_handles: Sequence[Any] = ()):
    """
    One figure with the maps of `measure` of the selections of `page`, in the grid that
    panel_grid() gives for PANEL_COLS and PANEL_COLS_ADAPT; returns the figure. CMAP_NRMS
    and NRMS_REFERENCE of `cfg` are the colour map and the reference of this measure (see measure_scale). The
    second line of a panel title is s["sub"] if the selection has one (ensemble),
    else the global nRMS and n (other measures: s["sub_m"][measure] or their global
    value). The first line is s["head"] if given, else band | components. `overlays` (profiles, lines, markers,
    texts) are drawn in every panel unless their key `panels` says otherwise (panel_selected); the legend
    (LEGEND_LOC, first panel) holds the no-data icon and what is drawn in the first panel and has a label. `cbar_ticks` = (positions, texts) of
    the colour bar of a map of classes. `ellipses` = the style of the phase tensor
    ellipses (size_km, normalize, rotate_deg, edgecolor, lw, alpha, cal_color,
    cal_lw): every selection of `page` then holds s["pt"] = dict(fill, outline) (arrays
    per plotted site) and its sites are drawn as ellipses (draw_panel); `legend_handles`
    = further entries of the legend.
    """
    import matplotlib.pyplot as plt
    cfg = block_cfg(cfg, measure_block(measure))      # the labels of this plot (LABEL_BY_BLOCK)
    n = len(page)
    nr, nc = panel_grid(n, int(cfg["PANEL_COLS"]), bool(cfg["PANEL_COLS_ADAPT"]))
    pw, ph = (float(v) / _CM_PER_INCH for v in cfg["PANEL_SIZE"])        # cm -> inch
    with plt.rc_context(font_rc(cfg)):
        fig, axs = plt.subplots(nr, nc, figsize=(pw * nc + 1.0, ph * nr + (0.5 if title else 0.0)),
                                squeeze=False, constrained_layout=True)
        cmap = plt.get_cmap(cfg["CMAP_NRMS"])
        used = []
        any_open = False
        for k, s in enumerate(page):
            ax = axs[k // nc][k % nc]
            used.append(ax)
            glob_v, vals = sel_values(s, measure)
            any_open = any_open or bool(np.isnan(vals).any())
            ell = (dict(ellipses, fill=s["pt"]["fill"], outline=s["pt"]["outline"])
                   if ellipses is not None else None)
            draw_panel(ax, frame=frame, bbox=bbox, relief=relief, relief_extent=relief_extent,
                       lon=site_lon, lat=site_lat, values=vals, names=site_names, cmap=cmap,
                       norm=norm, cfg=cfg, credit=credit, overlays=overlays,
                       signed=measure in mm.SIGNED_MEASURES, ellipses=ell, panel=k, n_panels=n)
            ax.set_title(panel_title(cfg, s, measure, glob_v),
                         fontsize=font_size(cfg, "PANEL_TITLE_FONTSIZE", 1.0))
        for k in range(n, nr * nc):
            axs[k // nc][k % nc].set_visible(False)
        if cfg["PANEL_SHARE_AXES"]:                # the panels have the same axes: label the outer ones
            for k in range(n):
                if k % nc > 0:
                    axs[k // nc][k % nc].set_ylabel("")
                    axs[k // nc][k % nc].tick_params(labelleft=False)
                if k + nc < n:
                    axs[k // nc][k % nc].set_xlabel("")
                    axs[k // nc][k % nc].tick_params(labelbottom=False)
        if title:                                  # before the colour bar: its size is fitted to the layout
            fit_title(fig.suptitle(title, fontsize=font_size(cfg, "TITLE_FONTSIZE", 3.0),
                                   fontweight=cfg["TITLE_FONTWEIGHT"]))
        loc = cfg["CBAR_LOCATION"] or "right"
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)

        def make_bar():
            return add_sized_colorbar(fig, sm, used, location=loc, shrink=float(cfg["CBAR_SHRINK"]),
                                extend=extend, label=cbar_label, length_cm=cfg["CBAR_LENGTH"],
                                width_cm=cfg["CBAR_WIDTH"],
                                label_fontsize=cfg["CBAR_LABEL_FONTSIZE"],
                                tick_fontsize=cfg["CBAR_TICK_FONTSIZE"], ticks=cbar_ticks,
                                      say=_say, say_once=_say_once)
        cb = make_bar()
        if cfg["PANEL_FIT"]:
            cb = fit_to_maps(fig, used, nr, nc, make_bar=make_bar, bar=cb)
        ref = cfg["NRMS_REFERENCE"]
        if ref is not None and norm.vmin <= ref <= norm.vmax:
            (cb.ax.axhline if loc in ("right", "left") else cb.ax.axvline)(
                ref, color="black", lw=0.8, ls="--")
        handles = []
        if any_open:
            from matplotlib.lines import Line2D
            handles.append(Line2D([], [], ls="", marker=cfg["SITE_MARKER"], mfc="none",
                                  mec=cfg["SITE_NODATA_EDGECOLOR"], label="no data"))
        handles += list(legend_handles)
        handles += overlay_handles(overlays, cfg, panel=0, n_panels=n)
        leg_loc = cfg.get("LEGEND_LOC", "upper left")
        if handles and leg_loc:
            used[0].legend(handles=handles, loc=leg_loc,
                           fontsize=font_size(cfg, "LEGEND_FONTSIZE", -1.0), framealpha=0.8)
    return fig


def fit_title(text) -> None:
    """Break the figure title `text` into lines if it is wider than its figure."""
    import textwrap
    fig = text.get_figure()
    try:
        width = text.get_window_extent(fig.canvas.get_renderer()).width
    except AttributeError:                         # a canvas without get_renderer
        return
    room = 0.97 * fig.get_figwidth() * fig.dpi
    s = text.get_text()
    if width <= room or "\n" in s:
        return
    n = max(10, int(len(s) * room / width))
    text.set_text("\n".join(textwrap.wrap(s, n)))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _fmt(v: float, nd: int = 4) -> str:
    return "" if not np.isfinite(v) else f"{v:.{nd}f}"


def write_site_tables(stem: str, rows: Sequence[dict], sels: Sequence[dict],
                      used: np.ndarray, measures: Sequence[str] = ()) -> List[str]:
    """
    <stem>_nrms.csv and <stem>_n.csv: one row per site (name, lat, lon, site
    ids), one column per selection ("band | components"): nRMS, and the number
    of values. `rows` = the sites of site.dat (name, lat, lon, ids), `used` =
    their indices (the sites with data). `measures` = further fit measures: one
    table <stem>_<measure>.csv each.
    """
    paths = []
    head = ["site", "lat", "lon", "site_ids"] + [f"{s['band']} | {s['comp']}" for s in sels]
    jobs = [("nrms", lambda s: s["nrms_site"], _fmt),
            ("n", lambda s: s["n_site"], lambda v: str(int(v)))]
    jobs += [(m, lambda s, m=m: s["site_m"][m], _fmt) for m in measures]
    for suffix, values, fmt in jobs:
        p = f"{stem}_{suffix}.csv"
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            for j in used:
                r = rows[j]
                w.writerow([r["name"], f"{r['lat']:.6f}", f"{r['lon']:.6f}",
                            " ".join(str(i) for i in r.get("ids", []))]
                           + [fmt(values(s)[j]) for s in sels])
        paths.append(p)
    return paths


def write_members_table(stem: str, members: Sequence[dict], sels: Sequence[dict]) -> str:
    """
    <stem>_members.csv: one row per member (in the order found): member, path
    (the results file read), iteration, nrms (of the iteration), used (1 / 0), note
    (why it is not used), then the global nRMS of the member for every selection
    of `sels` ("band | comp"). `members`: dicts with name, path, res (None if not
    read), keep, note, sels.
    """
    p = f"{stem}_members.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["member", "path", "iteration", "nrms", "used", "note"]
                   + [f"{s['band']} | {s['comp']}" for s in sels])
        for m in members:
            res = m.get("res")
            look = {(t["band"], t["comp"]): t["nrms"] for t in m.get("sels", [])}
            w.writerow([m["name"], res["path"] if res else m["path"],
                        res["iter"] if res else "", _fmt(res["rms"]) if res else "",
                        int(bool(m.get("keep"))), m.get("note", "")]
                       + [_fmt(look.get((s["band"], s["comp"]), float("nan"))) for s in sels])
    return p


def write_ens_stats(stem: str, rows: Sequence[dict], sels: Sequence[dict],
                    used: np.ndarray, measure: str = "nrms") -> str:
    """
    <stem>_ens_stats.csv: for every selection and site with data, the number of
    members M and the mean, median, std (ddof = 1), min and max of the member nRMS.
    `sels` = aggregate_members result (key X), `rows`, `used` as in write_site_tables.
    Another fit `measure`: <stem>_<measure>_ens_stats.csv (keys X_m).
    """
    p = f"{stem}_ens_stats.csv" if measure == "nrms" else f"{stem}_{measure}_ens_stats.csv"
    kinds = ("mean", "median", "std", "min", "max")
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["band", "components", "site", "lat", "lon", "M"] + list(kinds))
        for s in sels:
            x = s["X"] if measure == "nrms" else s["X_m"][measure]
            cnt = np.sum(np.isfinite(x), axis=0)
            vals = {k: ens_statistic(x, k) for k in kinds}
            for j in used:
                if cnt[j] == 0:
                    continue
                r = rows[j]
                w.writerow([s["band"], s["comp"], r["name"], f"{r['lat']:.6f}", f"{r['lon']:.6f}",
                            int(cnt[j])] + [_fmt(vals[k][j]) for k in kinds])
    return p


def overlay_summary(profiles: Sequence[dict], lines: Sequence[dict],
                    markers: Sequence[dict] = (), texts: Sequence[dict] = ()) -> List[str]:
    """Text lines about the profiles (length, swath, sites in it), lines and markers, for the
    summary."""
    out = []
    for p in profiles:
        txt = f"profile {p['name']}: {p['length']:.1f} km, {p['lon'].size} vertices"
        if p["width"] > 0:
            n = int(p["proj"]["inside"].sum()) if "proj" in p else 0
            txt += f", swath {p['width']:g} km wide with {n} sites"
        out.append(txt)
    for ln in lines:
        nm = ln.get("label") or "(no label)"
        out.append(f"line {nm}: {len(ln['parts'])} parts, {ln['n_vertices']} vertices")
    for mk in markers:
        nm = mk.get("label") or "(no label)"
        out.append(f"markers {nm}: {mk['n']} point{'s' if mk['n'] != 1 else ''} "
                   f"(coords {mk['coords']!r}, {mk['source']})")
    for tx in texts:
        out.append(f"texts #{tx['index'] + 1}: {tx['n']} text{'s' if tx['n'] != 1 else ''} "
                   f"(coords {tx['coords']!r}, {tx['source']})")
    return out


def write_marker_table(stem: str, markers: Sequence[dict], geo: dict) -> str:
    """
    <stem>_markers.csv: one row per marker point: group (label), name, lon, lat (deg), then,
    where the sites of site.dat allow it, easting_m, northing_m (UTM of the zone of the sites)
    and model_x_m, model_y_m (the model coordinates, as site_x, site_y of the results file);
    empty where they cannot be given. Written with the positions as they are on the map, so it
    is the check of coords = "utm" / "model" against "lonlat" / "latlon".
    """
    p = f"{stem}_markers.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "name", "lon", "lat", "easting_m", "northing_m", "model_x_m",
                    "model_y_m"])
        for mk in markers:
            lon, lat = np.asarray(mk["lon"], float), np.asarray(mk["lat"], float)
            e = n = mx = my = np.full(lon.size, np.nan)
            if geo.get("zone") is not None:
                e, n = utm_forward(lat, lon, geo["zone"], geo["north"])
                sx, sy = geo.get("shift", (float("nan"), float("nan")))
                fr = geo.get("frame", "")
                if np.isfinite(sx) and np.isfinite(sy) and fr == "x=north, y=east":
                    mx, my = n - sx, e - sy
                elif np.isfinite(sx) and np.isfinite(sy) and fr == "x=east, y=north":
                    mx, my = e - sx, n - sy
            for i in range(lon.size):
                w.writerow([mk.get("label") or "", mk["point_names"][i] or "", f"{lon[i]:.6f}",
                            f"{lat[i]:.6f}", _fmt(e[i], 1), _fmt(n[i], 1), _fmt(mx[i], 1),
                            _fmt(my[i], 1)])
    return p


def write_profile_tables(stem: str, profiles: Sequence[dict], rows: Sequence[dict],
                         used: np.ndarray, sels: Sequence[dict],
                         extra: Sequence[Tuple[str, np.ndarray]] = ()) -> List[str]:
    """
    <stem>_profiles.csv: one row per profile (name, vertices, length_km, width_km,
    n_sites in the swath, lon / lat of the start and the end, source).
    <stem>_profile_sites.csv (profiles with a swath): the sites in the swath, by
    profile and increasing distance: profile, site, lat, lon, along_km (from the
    start), offset_km (positive to the right of the direction start -> end) and the
    nRMS of every selection of `sels`, then the columns `extra` = (heading, value per
    site of site.dat). `profiles` = project_profiles result, `rows`
    = the sites of site.dat (name, lat, lon), `used` = their indices behind the
    projection.
    """
    paths = []
    p1 = f"{stem}_profiles.csv"
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["profile", "vertices", "length_km", "width_km", "n_sites", "lon_start",
                    "lat_start", "lon_end", "lat_end", "source"])
        for p in profiles:
            w.writerow([p["name"], p["lon"].size, f"{p['length']:.3f}", f"{p['width']:g}",
                        len(p["order"]), f"{p['lon'][0]:.6f}", f"{p['lat'][0]:.6f}",
                        f"{p['lon'][-1]:.6f}", f"{p['lat'][-1]:.6f}", p["source"]])
    paths.append(p1)
    if any(p["width"] > 0 for p in profiles):
        p2 = f"{stem}_profile_sites.csv"
        with open(p2, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["profile", "site", "lat", "lon", "along_km", "offset_km"]
                       + [f"{s['band']} | {s['comp']}" for s in sels]
                       + [name for name, _ in extra])
            for p in profiles:
                for k in p["order"]:
                    j = int(used[k])
                    r = rows[j]
                    w.writerow([p["name"], r["name"], f"{r['lat']:.6f}", f"{r['lon']:.6f}",
                                f"{p['proj']['along'][k]:.3f}", f"{p['proj']['offset'][k]:.3f}"]
                               + [_fmt(s["nrms_site"][j]) for s in sels]
                               + [_fmt(v[j]) for _, v in extra])
        paths.append(p2)
    return paths


def format_summary(sels: Sequence[dict], *, header: Sequence[str],
                   measure: str = "nrms") -> str:
    """
    Plain-text table: global nRMS and the spread of the site values per selection.
    For an ensemble (selections of aggregate_members) with the number of members M
    and the smallest and largest global nRMS of a member (m_min, m_max). Another
    fit `measure` in place of nRMS.
    """
    ens = bool(sels) and "G" in sels[0]
    label = measure_label(measure)
    cols = ("band", "components", "n", label) + (("M", "m_min", "m_max") if ens else ()) \
        + ("sites", "min", "median", "max", "n_unassigned")
    body = []
    for s in sels:
        glob_v, v = sel_values(s, measure)
        v = v[np.isfinite(v)]
        row = [s["band"], s["comp"], str(s["n"]), _fmt(glob_v, 3)]
        if ens:
            g = s["G"] if measure == "nrms" else s["G_m"][measure]
            g = g[np.isfinite(g)]
            row += [str(s["M"]), _fmt(float(g.min()), 3) if g.size else "",
                    _fmt(float(g.max()), 3) if g.size else ""]
        row += [str(v.size), _fmt(float(v.min()), 3) if v.size else "",
                _fmt(float(np.median(v)), 3) if v.size else "",
                _fmt(float(v.max()), 3) if v.size else "", str(s["n_unassigned"])]
        body.append(tuple(row))
    w = [max(len(c), *(len(r[i]) for r in body)) if body else len(c) for i, c in enumerate(cols)]
    line = "-" * (sum(w) + 2 * (len(w) - 1))
    fmtrow = lambda r: "  ".join(                                    # noqa: E731
        (str(x).ljust(w[i]) if i < 2 else str(x).rjust(w[i])) for i, x in enumerate(r))
    out = list(header) + ["", "=" * len(line), fmtrow(cols), line]
    out += [fmtrow(r) for r in body]
    out += [line,
            "n = number of values (real and imaginary parts), global = all rows of the "
            "selection;",
            f"sites, min, median, max = {label} of the sites; n_unassigned = values of rows "
            "that belong to no site."]
    if ens:
        stat = stat_words(sels[0]["stat"])
        out += [f"{label} and the {label} of the sites = {stat} over the members (M = members with a "
                "value; n, n_unassigned = median of the members);",
                f"m_min, m_max = smallest and largest global {label} of a member."]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Site labels (SITE_LABEL_SUB, SITE_LABEL_SLICE, SITE_LABEL_CASE)
# ---------------------------------------------------------------------------
_LABEL_CASES = ("upper", "lower")


def check_label_settings(cfg: Dict[str, Any]) -> None:
    """ValueError for SITE_LABEL_SUB, SITE_LABEL_SLICE or SITE_LABEL_CASE that cannot work."""
    sub = cfg["SITE_LABEL_SUB"]
    if sub is not None:
        if (isinstance(sub, (str, bytes)) or not hasattr(sub, "__len__") or len(sub) != 2
                or not all(isinstance(s, str) for s in sub)):
            raise ValueError(f"SITE_LABEL_SUB = {sub!r}: must be None or (pattern, replacement), "
                             "two strings")
        try:
            re.sub(sub[0], sub[1], "x")
        except re.error as exc:
            raise ValueError(f"SITE_LABEL_SUB = {sub!r}: {exc}") from exc
    sl = cfg["SITE_LABEL_SLICE"]
    if sl is not None:
        if (isinstance(sl, (str, bytes)) or not hasattr(sl, "__len__") or len(sl) != 2
                or not all(v is None or (isinstance(v, (int, np.integer))
                                         and not isinstance(v, (bool, np.bool_))) for v in sl)):
            raise ValueError(f"SITE_LABEL_SLICE = {sl!r}: must be None or (start, stop), two "
                             "integers or None, e.g. (0, -3) = without the last three characters")
    case = cfg["SITE_LABEL_CASE"]
    if case is not None and (not isinstance(case, str) or case.strip().lower() not in _LABEL_CASES):
        raise ValueError(f"SITE_LABEL_CASE = {case!r}: must be None (as written in site.dat), "
                         "\"upper\" or \"lower\"")


def _cut_name(name: Any, cfg: Dict[str, Any]) -> str:
    """SITE_LABEL_SUB, then SITE_LABEL_SLICE applied to a name (the result can be empty)."""
    out = str(name)
    sub = cfg["SITE_LABEL_SUB"]
    if sub is not None:
        out = re.sub(sub[0], sub[1], out)
    sl = cfg["SITE_LABEL_SLICE"]
    if sl is not None:
        out = out[slice(None if sl[0] is None else int(sl[0]),
                        None if sl[1] is None else int(sl[1]))]
    return out


def check_basemap_image(cfg: Dict[str, Any]) -> None:
    """ValueError for a wrong BASEMAP_IMAGE, BASEMAP_IMAGE_ALPHA, _DEM, _MAX_PIXELS or _CREDIT."""
    path = cfg["BASEMAP_IMAGE"]
    if path is not None:
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError(f"BASEMAP_IMAGE = {path!r}: must be None or the path of a GeoTIFF")
        if not str(path).lower().endswith((".tif", ".tiff")):
            raise ValueError(f"BASEMAP_IMAGE = {str(path)!r}: must be a GeoTIFF (.tif or .tiff)")
        if not os.path.isfile(path):
            raise ValueError(f"BASEMAP_IMAGE = {str(path)!r}: no such file")
    a = cfg["BASEMAP_IMAGE_ALPHA"]
    if not (isinstance(a, (int, float, np.integer, np.floating)) and not isinstance(a, bool)
            and 0.0 <= a <= 1.0):
        raise ValueError(f"BASEMAP_IMAGE_ALPHA = {a!r}: must be a number from 0 to 1")
    if not isinstance(cfg["BASEMAP_IMAGE_DEM"], (bool, np.bool_)):
        raise ValueError(f"BASEMAP_IMAGE_DEM = {cfg['BASEMAP_IMAGE_DEM']!r}: must be True or False")
    if cfg["BASEMAP_IMAGE_DEM"] and cfg["DEM_SOURCE"] == "none":
        raise ValueError("BASEMAP_IMAGE_DEM = True draws the DEM below the image, but DEM_SOURCE = "
                         "\"none\"")
    mp = cfg["BASEMAP_IMAGE_MAX_PIXELS"]
    if not (isinstance(mp, (int, np.integer)) and not isinstance(mp, bool) and mp >= 2):
        raise ValueError(f"BASEMAP_IMAGE_MAX_PIXELS = {mp!r}: must be an integer >= 2")
    cr = cfg["BASEMAP_IMAGE_CREDIT"]
    if cr is not None and not isinstance(cr, str):
        raise ValueError(f"BASEMAP_IMAGE_CREDIT = {cr!r}: must be None or text")


def check_show_backend(cfg: Dict[str, Any]) -> None:
    """ValueError for a SHOW_BACKEND that is not None or a name."""
    name = cfg["SHOW_BACKEND"]
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"SHOW_BACKEND = {name!r}: must be None (automatic) or the name of a backend, "
                         "e.g. \"inline\", \"qt\", \"QtAgg\"")


def check_file_tag(cfg: Dict[str, Any]) -> None:
    """ValueError for an NRMS_FILE_TAG that is no part of a file name or is the name of another measure."""
    tag = cfg["NRMS_FILE_TAG"]
    if tag is None:
        return
    if not isinstance(tag, str) or re.fullmatch(r"[A-Za-z0-9_.-]*", tag) is None:
        raise ValueError(f"NRMS_FILE_TAG = {tag!r}: must be None or a string of letters, digits "
                         "and _ . - (a part of a file name)")
    if tag in mm.FIT_MEASURE_NAMES and tag != "nrms":
        raise ValueError(f"NRMS_FILE_TAG = {tag!r} is the name of another fit measure: the "
                         "files of its maps would have the same names")


_LABEL_KEYS = ("SITE_LABELS", "SITE_LABEL_SUB", "SITE_LABEL_SLICE", "SITE_LABEL_CASE",
               "LABEL_FONTSIZE", "LABEL_FONTWEIGHT", "LABEL_COLOR")


def block_cfg(cfg: Dict[str, Any], block: str) -> Dict[str, Any]:
    """`cfg` with the label settings of LABEL_BY_BLOCK[block] (cfg itself if the block has none)."""
    over = cfg["LABEL_BY_BLOCK"].get(block)
    return dict(cfg, **over) if over else cfg


def check_label_blocks(cfg: Dict[str, Any]) -> None:
    """ValueError for a LABEL_BY_BLOCK that cannot work (also the values it sets)."""
    lb = cfg["LABEL_BY_BLOCK"]
    if not isinstance(lb, dict):
        raise ValueError(f"LABEL_BY_BLOCK = {lb!r}: must be a dict {{block: {{setting: value}}}}")
    for block, over in lb.items():
        if block not in _BLOCKS:
            raise ValueError(f"LABEL_BY_BLOCK: {block!r} is no block; the blocks are "
                             + ", ".join(_BLOCKS))
        if not isinstance(over, dict):
            raise ValueError(f"LABEL_BY_BLOCK[{block!r}] = {over!r}: must be a dict "
                             "{setting: value}")
        bad = [k for k in over if k not in _LABEL_KEYS]
        if bad:
            raise ValueError(f"LABEL_BY_BLOCK[{block!r}]: {bad[0]!r} cannot be set per block; "
                             "the settings are " + ", ".join(_LABEL_KEYS))
        merged = dict(cfg, **over)
        try:
            if "SITE_LABELS" in over:
                check_style_value(merged["SITE_LABELS"], "bool", "SITE_LABELS")
            check_style_value(merged["LABEL_FONTSIZE"], "pos", "LABEL_FONTSIZE")
            check_style_value(merged["LABEL_FONTWEIGHT"], "weight", "LABEL_FONTWEIGHT")
            check_style_value(merged["LABEL_COLOR"], "color_or_none", "LABEL_COLOR")
            check_label_settings(merged)
        except ValueError as exc:
            raise ValueError(f"LABEL_BY_BLOCK[{block!r}]: {exc}") from None


def label_text(name: Any, cfg: Dict[str, Any]) -> str:
    """
    The name as written next to an icon: SITE_LABEL_SUB, then SITE_LABEL_SLICE; if nothing is
    left, the full name; then SITE_LABEL_CASE.
    """
    out = _cut_name(name, cfg)
    return fm.display_name(out if out.strip() else str(name), cfg["SITE_LABEL_CASE"])


def label_texts(names: Sequence[Any], cfg: Dict[str, Any]) -> List[str]:
    """
    label_text of every name. Said once: how many names would be empty (they keep the full
    name), and which labels are no longer unique (different names with one label).
    """
    full = [str(n) for n in names]
    if (cfg["SITE_LABEL_SUB"] is None and cfg["SITE_LABEL_SLICE"] is None
            and cfg["SITE_LABEL_CASE"] is None):
        return full
    opts = "SITE_LABEL_SUB / SITE_LABEL_SLICE" + (" / SITE_LABEL_CASE" if cfg["SITE_LABEL_CASE"] else "")
    cut = [_cut_name(n, cfg) for n in full]
    n_empty = sum(1 for c in cut if not c.strip())
    if n_empty:
        _say_once(f"WARNING: SITE_LABEL_SUB / SITE_LABEL_SLICE leave nothing of {n_empty} "
                  "name(s); their full names are written.")
    out = [fm.display_name(c if c.strip() else f, cfg["SITE_LABEL_CASE"]) for c, f in zip(cut, full)]
    owners: Dict[str, set] = {}
    for o, f in zip(out, full):
        owners.setdefault(o, set()).add(f)
    dup = sorted(o for o, s in owners.items() if len(s) > 1)
    if dup:
        _say_once(f"WARNING: {opts}: {len(dup)} label(s) are no longer "
                  f"unique ({', '.join(dup[:5])}{' ...' if len(dup) > 5 else ''}); the tables "
                  "keep the full names.")
    return out


# ---------------------------------------------------------------------------
# Sites map (block "sites" of WORKFLOW)
# ---------------------------------------------------------------------------
def check_sites_settings(cfg: Dict[str, Any]) -> None:
    """ValueError for SITES_FROM, SITES_RUN or SITES_COLOR that cannot work (before a file is read)."""
    run_ = cfg["SITES_RUN"]
    if isinstance(run_, (bool, np.bool_)) or not (
            (isinstance(run_, str) and run_.strip())
            or (isinstance(run_, (int, np.integer)) and run_ >= 0)):
        raise ValueError(f"SITES_RUN = {run_!r}: \"first\", \"best\", \"all\", a member name or "
                         "a member number (0, 1, ...)")
    src = cfg["SITES_FROM"]
    if src is not None:
        items = [src] if isinstance(src, (str, os.PathLike)) else list(src)
        if not items or not all(isinstance(p, (str, os.PathLike)) and str(p) for p in items):
            raise ValueError(f"SITES_FROM = {src!r}: must be None, a path or a list of paths")
    from matplotlib.colors import is_color_like
    if not is_color_like(cfg["SITES_COLOR"]):
        raise ValueError(f"SITES_COLOR = {cfg['SITES_COLOR']!r}: not a matplotlib colour")


def sites_files(spec: Any) -> List[str]:
    """
    The files behind SITES_FROM (a path or a list), in the order given and without
    repeats: the *.edi files of a directory (sorted; not those of its sub-directories),
    a file (.edi, or a collection / station .npz), or the .edi and .npz files that a
    glob pattern matches (sorted; ** = all sub-directories). ValueError if an entry
    is none of these or has no such file.
    """
    items = [spec] if isinstance(spec, (str, os.PathLike)) else list(spec)
    out: List[str] = []
    for it in items:
        p = os.fspath(it)
        if os.path.isdir(p):
            found = sorted(f for f in glob.glob(os.path.join(glob.escape(p), "*"))
                           if f.lower().endswith(".edi") and os.path.isfile(f))
            if not found:
                raise ValueError(f"no EDI files (*.edi) in the directory {p}")
        elif os.path.isfile(p):
            if not p.lower().endswith((".edi", ".npz")):
                raise ValueError(f"{p}: neither an EDI file (.edi) nor a collection (.npz)")
            found = [p]
        else:
            found = sorted(f for f in glob.glob(p, recursive=True)
                           if os.path.isfile(f) and f.lower().endswith((".edi", ".npz")))
            if not found:
                raise ValueError(f"{p}: no such directory or file, and no .edi or .npz file "
                                 "matches it")
        out.extend(f for f in found if f not in out)
    return out


def _float_or_nan(v: Any) -> float:
    """`v` as a float; NaN for None, for text that is no number and for anything else."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _first_num(rec: Dict[str, Any], keys: Sequence[str]) -> float:
    """The first finite number among rec[k] for k in `keys`; NaN if there is none."""
    for k in keys:
        v = _float_or_nan(rec.get(k))
        if np.isfinite(v):
            return v
    return float("nan")


def _edi_position(path: str) -> Dict[str, Any]:
    """
    name, lat, lon, elev of an EDI file, from its header only (DATAID, LAT, LONG,
    ELEV; as data_proc.load_edi reads them, which is used instead if the header
    helpers of data_proc are not there).
    """
    import data_proc as dp
    try:
        header = dp._extract_header_lines(dp._split_lines(dp.read_edi_text(path)))
        meta = dp._parse_simple_meta(header)
    except AttributeError:
        e = dp.load_edi(path)
        meta = dict(station=e.get("station"), lat_deg=e.get("lat"), lon_deg=e.get("lon"),
                    elev_m=e.get("elev"))
    name = str(meta.get("station") or "").strip() or os.path.splitext(os.path.basename(path))[0]
    return dict(name=name, lat=_float_or_nan(meta.get("lat_deg")),
                lon=_float_or_nan(meta.get("lon_deg")), elev=_float_or_nan(meta.get("elev_m")))


def _npz_positions(path: str) -> List[Dict[str, Any]]:
    """
    name, lat, lon, elev of the records of a collection (data_proc.save_list_of_dicts_npz,
    key "records") or of a station file (data_proc.save_npz). The key "lat" or "lat_deg"
    (and "lon" / "lon_deg", "elev" / "elev_m") is used; "station" is the name. Such files
    hold pickled objects: read only files that you trust.
    """
    import data_proc as dp
    with np.load(path, allow_pickle=True) as z:
        keys = list(z.files)
    if "records" in keys:
        recs = dp.load_list_of_dicts_npz(path)
    elif "lat" in keys or "lat_deg" in keys:
        recs = [dp.load_npz(path)]
    else:
        raise ValueError("neither a collection (key 'records') nor a station file "
                         "(keys 'station', 'lat', 'lon')")
    stem = os.path.splitext(os.path.basename(path))[0]
    out = []
    for k, r in enumerate(recs):
        if not isinstance(r, dict):
            raise ValueError(f"record {k + 1} is a {type(r).__name__}, not a dict")
        name = str(r.get("station") or "").strip() or f"{stem}_{k + 1}"
        out.append(dict(name=name, lat=_first_num(r, ("lat_deg", "lat")),
                        lon=_first_num(r, ("lon_deg", "lon")),
                        elev=_first_num(r, ("elev_m", "elev"))))
    return out


def _names_text(names: Sequence[str], k: int = 8) -> str:
    """The first `k` names of a list, then "... (n in all)"."""
    txt = ", ".join(str(s) for s in names[:k])
    return txt + (f", ... ({len(names)} in all)" if len(names) > k else "")


def read_sites_from(spec: Any) -> List[Dict[str, Any]]:
    """
    The sites of SITES_FROM (see sites_files for the forms of `spec`) as dicts of the
    kind of read_site_dat: name, lat, lon [deg], elev [m, NaN if not known], sitenum (a
    running number from 1) and easting, northing [m] (UTM of the middle of the sites:
    its zone and hemisphere, what the "utm" coordinates of PROFILES and LINES refer
    to), plus source (the file). A file that cannot be read is skipped with a warning;
    so are sites without a position (no or no finite LAT / LONG, |lat| > 90, |lon| > 360, or
    exactly 0, 0, the usual stand-in for "unknown") and repeats (same name and
    position). Longitudes above 180 are given as lon - 360. ValueError if no site is left.
    """
    files = sites_files(spec)
    recs: List[Dict[str, Any]] = []
    for f in files:
        try:
            got = _npz_positions(f) if f.lower().endswith(".npz") else [_edi_position(f)]
        except Exception as exc:                 # one bad file does not stop the map
            _say(f"WARNING: {f}: not read ({type(exc).__name__}: {exc})")
            continue
        recs.extend(dict(r, source=f) for r in got)
    sites: List[Dict[str, Any]] = []
    no_pos: List[str] = []
    zero: List[str] = []
    seen = set()
    n_dup = 0
    for r in recs:
        lat, lon = r["lat"], r["lon"]
        if not (np.isfinite(lat) and np.isfinite(lon)) or abs(lat) > 90.0 or abs(lon) > 360.0:
            no_pos.append(r["name"])
            continue
        if lat == 0.0 and lon == 0.0:
            zero.append(r["name"])
            continue
        lon = lon - 360.0 if lon > 180.0 else lon
        key = (r["name"], round(lat, 6), round(lon, 6))
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        sites.append(dict(name=r["name"], lat=lat, lon=lon, elev=r["elev"], source=r["source"]))
    if no_pos:
        _say(f"WARNING: {len(no_pos)} of {len(recs)} sites without a usable LAT / LONG left "
             f"out: {_names_text(no_pos)}.")
    if zero:
        _say(f"WARNING: {len(zero)} site{'s' if len(zero) != 1 else ''} at lat = lon = 0 (taken "
             f"as 'not known') left out: {_names_text(zero)}.")
    if n_dup:
        _say(f"{n_dup} repeats (same name and position) left out.")
    if not sites:
        raise ValueError(f"no site with a position in {len(files)} file(s)")
    lat = np.array([s["lat"] for s in sites])
    lon = np.array([s["lon"] for s in sites])
    zone, north = utm_zone_of(float(np.median(lon))), bool(np.median(lat) >= 0.0)
    east, nort = utm_forward(lat, lon, zone, north)
    for k, s in enumerate(sites):
        s.update(sitenum=k + 1, easting=float(east[k]), northing=float(nort[k]))
    return sites


def write_sites_table(stem: str, sites: Sequence[dict]) -> str:
    """
    <stem>_sites.csv: one row per site: site, lat, lon (deg), elev_m (empty if not
    known), easting_m, northing_m (UTM of the middle of the sites), source (file).
    """
    p = f"{stem}_sites.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "lat", "lon", "elev_m", "easting_m", "northing_m", "source"])
        for s in sites:
            w.writerow([s["name"], f"{s['lat']:.6f}", f"{s['lon']:.6f}", _fmt(s["elev"], 1),
                        f"{s['easting']:.1f}", f"{s['northing']:.1f}", s["source"]])
    return p


def sites_title(spec: Optional[str], n: int, source: str) -> str:
    """
    Figure title of the sites map: "auto" ("<n> sites (<source>)"), None / "" (none)
    or text with {n} and {source}. Text with other fields (the {iter}, {nrms}, ... of
    the maps of the results) is used as it is.
    """
    if spec is None or spec is False or spec == "":
        return ""
    if spec == "auto":
        return f"{n} site{'s' if n != 1 else ''} ({source})"
    try:
        return str(spec).format(n=n, source=source)
    except (KeyError, IndexError, ValueError):
        return str(spec)


# ---------------------------------------------------------------------------
# An image as basemap (BASEMAP_IMAGE): a georeferenced RGB(A) GeoTIFF
# ---------------------------------------------------------------------------


def load_image_basemap(cfg: Dict[str, Any], bbox: Sequence[float]) -> Optional[Tuple[dict, Tuple[float, float, float, float]]]:
    """
    (relief, extent) of the image BASEMAP_IMAGE for the map `bbox`: relief = dict(kind="image",
    img). None, with a warning, if the image cannot be read or does not cover the map.
    """
    path = cfg["BASEMAP_IMAGE"]
    name = os.path.basename(str(path))
    try:
        raster = read_geotiff_image(str(path))
        part = image_for_map(raster, bbox, int(cfg["BASEMAP_IMAGE_MAX_PIXELS"]))
    except (OSError, ValueError, RuntimeError, ImportError, MemoryError) as exc:     # RuntimeError: pyproj's CRSError
        _say(f"WARNING: BASEMAP_IMAGE: {exc}")
        return None
    if part is None:
        if raster["geographic"]:
            where = (f"lon {raster['x0']:.4f} .. {raster['x0'] + raster['width'] * raster['dx']:.4f}, "
                     f"lat {raster['y0'] - raster['height'] * raster['dy']:.4f} .. {raster['y0']:.4f}")
        else:
            where = f"EPSG:{raster['epsg']}"
        _say(f"WARNING: BASEMAP_IMAGE {name} does not cover the map ({where}; map: lon "
             f"{bbox[0]:.4f} .. {bbox[1]:.4f}, lat {bbox[2]:.4f} .. {bbox[3]:.4f}).")
        return None
    e = part["extent"]
    inter = (max(0.0, min(e[1], bbox[1]) - max(e[0], bbox[0]))
             * max(0.0, min(e[3], bbox[3]) - max(e[2], bbox[2])))
    share = inter / ((bbox[1] - bbox[0]) * (bbox[3] - bbox[2]))
    crs = (f"lon / lat (EPSG:{raster['epsg']})" if raster["geographic"] and raster["epsg"]
           else "lon / lat" if raster["geographic"] else f"EPSG:{raster['epsg']}")
    ny, nx = part["img"].shape[:2]
    _say(f"Basemap image {name}: {raster['width']} x {raster['height']} pixels, {crs}; "
         f"{nx} x {ny} pixels for the map.")
    if share < 0.98:
        _say(f"WARNING: BASEMAP_IMAGE {name} covers only {100.0 * share:.0f} % of the map; the rest "
             "is left without basemap.")
    return dict(kind="image", img=part["img"]), e


def load_basemap(cfg: Dict[str, Any], bbox: Sequence[float], what: str = "map") -> Tuple[Optional[dict],
                 Optional[Tuple[float, float, float, float]], Optional[str]]:
    """
    (relief, relief_extent, credit) of the basemap of the settings for the map `bbox`: the
    shaded DEM (DEM_SOURCE), or the image BASEMAP_IMAGE (with the DEM below it if
    BASEMAP_IMAGE_DEM). (None, None, None) for DEM_SOURCE = "none" and no image, or if the DEM
    cannot be had and DEM_STRICT is off (with a warning). RuntimeError if DEM_STRICT and no DEM.
    `what` ("map" or "maps") is the word of the warnings.
    """
    relief, relief_extent, credit = None, None, None
    verb = "has" if what == "map" else "have"
    image = load_image_basemap(cfg, bbox) if cfg["BASEMAP_IMAGE"] else None
    if cfg["DEM_SOURCE"] != "none" and (not cfg["BASEMAP_IMAGE"] or cfg["BASEMAP_IMAGE_DEM"]):
        try:
            dem = load_dem(cfg["DEM_SOURCE"], bbox, file=cfg["DEM_FILE"],
                           url_template=cfg["DEM_URL_TEMPLATE"], cache_dir=cfg["DEM_CACHE_DIR"],
                           download=cfg["DEM_DOWNLOAD"], timeout=cfg["DEM_TIMEOUT"],
                           max_tiles=cfg["DEM_MAX_TILES"], fill=cfg["DEM_FILL_MISSING"],
                           strict=cfg["DEM_STRICT"], max_pixels=cfg["DEM_MAX_PIXELS"],
                           user_agent=_USER_AGENT, say=_say)
            if dem is not None:
                relief = shade_dem(dem, style=cfg["DEM_STYLE"], azdeg=cfg["HILLSHADE_AZIMUTH"],
                                   altdeg=cfg["HILLSHADE_ALTITUDE"],
                                   vert_exag=cfg["HILLSHADE_VERT_EXAG"], cmap=cfg["DEM_CMAP"])
                relief_extent = dem_extent(dem)
                _say(f"DEM: {dem['z'].shape[1]} x {dem['z'].shape[0]} pixels, "
                     f"{np.nanmin(dem['z']):.0f} .. {np.nanmax(dem['z']):.0f} m.")
            else:
                _say(f"WARNING: no DEM -- the {what} {verb} no relief.")
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            if cfg["DEM_STRICT"]:
                raise RuntimeError(f"DEM: {exc}") from exc
            _say(f"WARNING: DEM: {exc} -- the {what} {verb} no relief.")
    credits = []
    if relief is not None:
        c = dem_credit(cfg["DEM_SOURCE"], cfg["DEM_URL_TEMPLATE"], cfg["DEM_CREDIT"])
        if c:
            credits.append(c)
    if image is not None:
        img_relief, img_extent = image
        if relief is not None:                              # the DEM below the image
            img_relief["under"], img_relief["under_extent"] = relief, relief_extent
        relief, relief_extent = img_relief, img_extent
        if cfg["BASEMAP_IMAGE_CREDIT"]:
            credits.append(str(cfg["BASEMAP_IMAGE_CREDIT"]))
    if relief is not None:
        credit = "; ".join(credits) if credits else None
    return relief, relief_extent, credit


def parse_sites_run(pick: Union[str, int], names: Sequence[str]) -> Tuple[str, Optional[int]]:
    """
    SITES_RUN as (mode, member index): "first", "best" or "all" (index None), or "member"
    with the index of the member (a member name as member_names gives them, or a number from
    0). ValueError if `pick` is none of these.
    """
    if isinstance(pick, (int, np.integer)) and not isinstance(pick, bool):
        if not 0 <= int(pick) < len(names):
            raise ValueError(f"SITES_RUN = {int(pick)}: {len(names)} member(s), numbered from 0")
        return "member", int(pick)
    word = str(pick).strip().lower()
    if word in ("first", "best", "all"):
        return word, None
    if pick in names:
        return "member", list(names).index(pick)
    raise ValueError(f"SITES_RUN = {pick!r}: \"first\", \"best\", \"all\" or a member "
                     f"({_names_text(names)})")


def choose_sites_run(mode: str, members: Sequence[dict]) -> List[dict]:
    """
    The members whose sites are drawn: `members` are dicts with name, res and used (the site.dat
    entries with data), the readable members in the order of the run (for mode "member" only
    the one that was asked for). "first": the first one; "best": the one with the smallest
    nRMS (at the iteration that was read); "all" and "member": all that were given.
    """
    members = list(members)
    if mode == "first":
        return members[:1]
    if mode == "best" and len(members) > 1:
        rms = [float(m["res"]["rms"]) for m in members]
        best = int(np.argmin([r if np.isfinite(r) else float("inf") for r in rms]))
        _say(f"best of {len(members)} members: {members[best]['name']}, nRMS = {rms[best]:.3f}.")
        return [members[best]]
    return members


def sites_run_label(chosen: Sequence[dict]) -> str:
    """The words for the title: "ann02, iteration 3" for one member, "3 members" for several."""
    if len(chosen) == 1:
        return f"{chosen[0]['name']}, iteration {int(chosen[0]['res']['iter'])}"
    return f"{len(chosen)} members"


def read_sites_of_runs(cfg: Dict[str, Any], *, with_stats: bool = False) -> Tuple[Any, ...]:
    """
    The sites of the FEMTIC runs (SITES_FROM None): the site.dat entries that have data in
    the run chosen by SITES_RUN, read at ITERATION (the members, site.dat, SITE_MATCH ... and
    DATATYPES as for the maps of the results). Returns (sites, label): dicts of the kind of
    read_site_dat plus source (the results file), and the words for the title ("ann02,
    iteration 3"); with `with_stats` (sites, label, st), st = the assign_sites statistics of
    the first run used (frame and shift of the model coordinates, for make_geo: the
    "model" coordinates of the overlays). SITES_RUN: see parse_sites_run and choose_sites_run. A member that cannot be
    read is skipped with a warning (not if it is named). ValueError if there is no run, no
    site.dat, no member that can be read, or no site id of the run can be assigned to a site.
    """
    paths, how = member_paths(cfg)
    if not paths:
        raise ValueError(f"RUN_PATHS matches no path: {list(cfg['RUN_PATHS'] or [])}")
    names = member_names(paths)
    mode, k_pick = parse_sites_run(cfg["SITES_RUN"], names)
    todo = [k_pick] if mode == "member" else list(range(len(paths)))
    site_dirs = site_search_dirs(cfg["TEMPLATES_DIR"], cfg["WORK_DIR"])
    site_path = find_site_dat(cfg["SITE_DAT"], site_dirs)
    if site_path is None:
        raise ValueError(f"no site.dat found (SITE_DAT = {cfg['SITE_DAT']!r}; looked in "
                         f"{', '.join(site_dirs)})")
    dat = read_site_dat(site_path)
    loaded: List[dict] = []
    last_err = None
    for k in todo:
        if mode == "first" and loaded:
            break
        try:
            lm = load_member(paths[k], cfg)
            idx, st = assign_sites(lm["ds"], dat, match=cfg["SITE_MATCH"],
                                   tol=1000.0 * cfg["SITE_MATCH_TOL"], offset=cfg["SITE_ID_OFFSET"])
            if st["n_hit"] == 0:
                raise ValueError(f"no site id could be assigned to a site of {site_path}; check "
                                 "SITE_MATCH, SITE_MATCH_TOL and SITE_ID_OFFSET")
        except (OSError, ValueError, KeyError) as exc:     # DataTypeError is a ValueError
            if mode == "member":
                raise ValueError(f"member {names[k]}: {exc}") from exc
            last_err = exc
            _say(f"WARNING: member {names[k]} skipped: {exc}")
            continue
        loaded.append(dict(k=k, name=names[k], res=lm["res"], st=st,
                           used=np.unique(idx[idx >= 0])))
    if not loaded:
        raise ValueError(f"cannot read the results of any member ({last_err})")
    chosen = choose_sites_run(mode, loaded)
    where: Dict[int, str] = {}
    for m in chosen:
        res, st = m["res"], m["st"]
        _say(f"{res['path']}: iteration {res['iter']}, nRMS = {res['rms']:.3f}; {m['used'].size} "
             f"of {len(dat)} sites of {site_path} have data (assigned by {st['mode']}).")
        if st["unmatched"]:
            _say(f"WARNING: no site for the site ids {st['unmatched'][:10]}"
                 f"{' ...' if len(st['unmatched']) > 10 else ''}.")
        if st["n_ids"] and st["n_hit"] < 0.5 * st["n_ids"]:
            _say("WARNING: fewer than half of the site ids assigned -- is this the site.dat of "
                 "the data set?")
        for j in m["used"]:
            where.setdefault(int(j), res["path"])
    sites = [dict(dat[j], source=where[j]) for j in sorted(where)]
    if with_stats:
        return sites, sites_run_label(chosen), chosen[0]["st"]
    return sites, sites_run_label(chosen)


def draw_sites_map(cfg: Dict[str, Any], *, sites: Sequence[dict], label: str, frame: dict,
                   bbox: Sequence[float], relief: Optional[dict],
                   relief_extent: Optional[Tuple[float, float, float, float]],
                   credit: Optional[str], overlays: Optional[dict]):
    """
    The figure of the map of the positions of `sites` (dicts with name, lat, lon): icons
    of the colour SITES_COLOR on the relief, with the profiles and lines of `overlays`
    (as draw_panel, with bbox, frame, relief and credit of the caller). `label` names the
    source in the title (sites_title). The figure is not saved; call this inside
    plt.rc_context(font_rc(cfg)), so that the fonts are those of the settings.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cfg = block_cfg(cfg, "sites")                    # the labels of this plot (LABEL_BY_BLOCK)
    n = len(sites)
    names = [s["name"] for s in sites]
    lon_s = np.array([s["lon"] for s in sites])
    lat_s = np.array([s["lat"] for s in sites])
    title = sites_title(cfg["TITLE"], n, label)
    pw, ph = (float(v) / _CM_PER_INCH for v in cfg["PANEL_SIZE"])        # cm -> inch
    fig, ax = plt.subplots(figsize=(pw + 0.4, ph + (0.5 if title else 0.0)),
                           constrained_layout=True)
    draw_panel(ax, frame=frame, bbox=bbox, relief=relief, relief_extent=relief_extent,
               lon=lon_s, lat=lat_s, values=np.zeros(n), names=names, cmap=None, norm=None,
               cfg=cfg, credit=credit, overlays=overlays, fixed_color=cfg["SITES_COLOR"])
    if title:
        fit_title(fig.suptitle(title, fontsize=font_size(cfg, "TITLE_FONTSIZE", 3.0),
                               fontweight=cfg["TITLE_FONTWEIGHT"]))
    handles = overlay_handles(overlays, cfg)
    if handles and cfg["LEGEND_LOC"]:
        handles.insert(0, Line2D([], [], ls="", marker=cfg["SITE_MARKER"],
                                 mfc=cfg["SITES_COLOR"], mec=cfg["SITE_EDGECOLOR"],
                                 label=f"{n} site{'s' if n != 1 else ''}"))
        ax.legend(handles=handles, loc=cfg["LEGEND_LOC"],
                  fontsize=font_size(cfg, "LEGEND_FONTSIZE", -1.0), framealpha=0.8)
    if cfg["PANEL_FIT"]:
        fit_to_maps(fig, [ax], 1, 1)
    return fig


_NON_INTERACTIVE_BACKENDS = ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template")
_GUI_BACKENDS = ("QtAgg", "TkAgg", "GTK4Agg", "GTK3Agg", "WXAgg", "MacOSX")
_BACKEND_NAMES = {"qt": "QtAgg", "qt5": "Qt5Agg", "qt6": "QtAgg", "tk": "TkAgg", "gtk3": "GTK3Agg",
                  "gtk4": "GTK4Agg", "wx": "WXAgg", "macosx": "MacOSX", "osx": "MacOSX"}   # IPython -> matplotlib


def _ipython():
    """The running IPython shell (Spyder, Jupyter, ipython), or None."""
    try:
        from IPython import get_ipython
        return get_ipython()
    except Exception:
        return None


def can_show() -> bool:
    """True if the matplotlib backend in use can show figures (not Agg, PDF, SVG, ...)."""
    import matplotlib
    return str(matplotlib.get_backend()).lower() not in _NON_INTERACTIVE_BACKENDS


def _use_backend(name: str) -> bool:
    """Switch to the backend `name`; True if figures can be shown afterwards.

    In IPython the switch is %matplotlib `name`, which also sets up the event loop of a GUI backend (and,
    for "inline", the Plots pane of Spyder); elsewhere plt.switch_backend(). Switching closes open figures,
    so this is done before the first figure.
    """
    import matplotlib.pyplot as plt
    ip = _ipython()
    if ip is not None:
        try:
            ip.run_line_magic("matplotlib", name)
        except Exception:
            pass
        else:
            if can_show():
                return True
    if name.lower() == "inline":                     # only IPython has it
        return False
    try:
        plt.switch_backend(_BACKEND_NAMES.get(name.lower(), name))
    except Exception:                                # toolkit missing, no display, ...
        return False
    return can_show()


def _no_display_note() -> None:
    import matplotlib
    _say_once(f"NOTE: SHOW = True, but the matplotlib backend {matplotlib.get_backend()!r} cannot show "
              "figures (no GUI toolkit found, or MPLBACKEND / matplotlibrc sets it); the figures are "
              "saved, not shown. Install PyQt6 or tkinter, or set MPLBACKEND (QtAgg, TkAgg), or use "
              "SHOW = False. In Spyder use the inline backend (Plots pane) or SHOW_BACKEND = \"qt\".")


def prepare_display(name: Optional[str] = None) -> bool:
    """SHOW = True: True if figures can be shown. Called before the first figure is made.

    `name` is SHOW_BACKEND. None (automatic): in IPython (Spyder, Jupyter) the "inline" backend, the Plots
    pane, whatever the console had (also Agg, which an earlier run with SHOW = False left behind in versions
    before 2026-12-19); outside IPython the backend in use if it can show figures, else the GUI backends
    (_GUI_BACKENDS) in turn. If none works, a note says so and the figures are only saved (a show would only
    warn "FigureCanvasAgg is non-interactive").
    """
    import matplotlib
    if name is not None and str(name).strip().lower() not in ("", "auto"):
        if _use_backend(str(name).strip()):
            return True
        _say_once(f"WARNING: SHOW_BACKEND = {name!r} cannot be used here; the automatic choice is used.")
    if _ipython() is not None:
        if "inline" in str(matplotlib.get_backend()).lower() or _use_backend("inline"):
            return True
    if can_show():
        return True
    for gui in _GUI_BACKENDS:
        if _use_backend(gui):
            return True
    _no_display_note()
    return False


def show_figures() -> None:
    """Show the open figures, if the backend can show them (prepare_display says why not)."""
    import matplotlib.pyplot as plt
    if can_show():
        plt.show()
    else:
        _no_display_note()


def close_figures(figs: Sequence[Any], shown: bool) -> None:
    """Close the figures. After a show in IPython with a GUI backend (interactive: show() does not wait)
    they stay open, closing them would remove the windows; "inline" destroys its figures itself."""
    import matplotlib
    import matplotlib.pyplot as plt
    if shown and matplotlib.is_interactive() and "inline" not in str(matplotlib.get_backend()).lower():
        return
    for fig in figs:
        plt.close(fig)


def run_sites(cfg: Dict[str, Any], *, profile_tables: bool = True) -> int:
    """
    The map of the positions of the sites (block "sites" of WORKFLOW; settings already checked):
    one figure, <OUTPUT_BASENAME>_sites.<fmt>, with the table <OUTPUT_BASENAME>_sites.csv, and
    the tables of the profiles (_profiles.csv, _profile_sites.csv without the nRMS columns;
    not with profile_tables False, for a run that makes the tables of the maps of the results
    as well). The sites are those of SITES_FROM (EDI files, collection), or, if it is None,
    those of the runs (read_sites_of_runs). Return codes as run(): 0 success, 1 no site or no
    map extent or DEM_STRICT without a DEM.
    """
    srcs = cfg["SITES_FROM"]
    st_run: Optional[dict] = None                 # model frame of the runs (the "model" coordinates)
    if srcs:
        try:
            sites = read_sites_from(srcs)
        except (OSError, ValueError) as exc:
            print(f"{_TAG} SITES_FROM: {exc}", file=sys.stderr)
            return 1
        n_files = len({s["source"] for s in sites})
        label = (os.path.basename(os.path.normpath(os.fspath(srcs[0]))) if len(srcs) == 1
                 else f"{len(srcs)} sources")
        n = len(sites)
        _say(f"{n} site{'s' if n != 1 else ''} from {n_files} file{'s' if n_files != 1 else ''} "
             f"({label}).")
    else:
        try:
            sites, label, st_run = read_sites_of_runs(cfg, with_stats=True)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{_TAG} sites of the runs: {exc}", file=sys.stderr)
            return 1
        n = len(sites)
        _say(f"{n} site{'s' if n != 1 else ''} of the runs ({label}).")
    lon_s = np.array([s["lon"] for s in sites])
    lat_s = np.array([s["lat"] for s in sites])

    # --- profiles and lines ---
    profiles: List[dict] = []
    lines: List[dict] = []
    markers: List[dict] = []
    texts: List[dict] = []
    geo = make_geo(sites, st_run)
    if cfg["PROFILES"] or cfg["LINES"] or cfg["MARKERS"] or cfg["TEXTS"]:
        try:
            profiles, lines = prepare_overlays(cfg, geo)
            markers = prepare_markers(cfg, geo)
            texts = prepare_texts(cfg, geo)
        except OverlayError as exc:
            print(f"{_TAG} {exc}", file=sys.stderr)
            return 1
        profiles = project_profiles(profiles, lon_s, lat_s)
    overlays = (dict(profiles=profiles, lines=lines, markers=markers, texts=texts)
                if (profiles or lines or markers or texts) else None)

    # --- tables ---
    out_dir = cfg["OUTPUT_DIR"]
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, cfg["OUTPUT_BASENAME"])
    files = [write_sites_table(stem, sites)]
    if profiles and profile_tables:
        files += write_profile_tables(stem, profiles, sites, np.arange(n), [], [])
    if markers:
        files.append(write_marker_table(stem, markers, geo))
    for line in overlay_summary(profiles, lines, markers, texts):
        _say(line)

    # --- basemap ---
    ext_lon, ext_lat = lon_s, lat_s
    if cfg["MAP_INCLUDE_PROFILES"] and profiles:
        ext_lon = np.concatenate([lon_s] + [p["lon"] for p in profiles])
        ext_lat = np.concatenate([lat_s] + [p["lat"] for p in profiles])
    if cfg["MAP_INCLUDE_MARKERS"] and markers:
        ext_lon = np.concatenate([ext_lon] + [m["lon"] for m in markers])
        ext_lat = np.concatenate([ext_lat] + [m["lat"] for m in markers])
    try:
        bbox = map_extent(ext_lon, ext_lat, mode=cfg["MAP_EXTENT_MODE"], box=cfg["MAP_BOX"],
                          center=cfg["MAP_CENTER"], size_km=cfg["MAP_SIZE_KM"],
                          margin_frac=cfg["MAP_MARGIN_FRAC"],
                          margin_min_km=cfg["MAP_MARGIN_MIN_KM"])
    except ValueError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 1
    inside = ((lon_s >= bbox[0]) & (lon_s <= bbox[1]) & (lat_s >= bbox[2]) & (lat_s <= bbox[3]))
    if not inside.all():
        _say(f"WARNING: {int(np.count_nonzero(~inside))} of {inside.size} sites lie outside the "
             "map (not shown; see the table).")
    out_of_map = overlay_outside(list(profiles) + list(lines) + list(markers) + list(texts), bbox)
    if out_of_map:
        _say(f"WARNING: outside the map (not shown): {', '.join(out_of_map)}.")
        for msg in outside_hints(list(profiles) + list(lines) + list(markers) + list(texts), bbox):
            _say(msg)
    for msg in marker_report(list(markers) + list(texts), bbox):
        _say(f"WARNING: {msg}")
    try:
        for msg in cut_report(profiles, lines, bbox, cfg["OVERLAY_CUT_MARGIN_KM"]):
            _say(msg)
    except OverlayError as exc:
        _say(f"WARNING: {exc}: profiles and lines are not cut.")
    frame = make_frame(cfg["DISPLAY_COORDS"], 0.5 * (bbox[0] + bbox[1]), 0.5 * (bbox[2] + bbox[3]))
    try:
        relief, relief_extent, credit = load_basemap(cfg, bbox)
    except RuntimeError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 1

    # --- map ---
    import matplotlib.pyplot as plt
    for name in missing_fonts(cfg["FONT_FAMILY"]):
        _say(f"WARNING: FONT_FAMILY: matplotlib finds no font {name!r}; another font is used.")
    with plt.rc_context(font_rc(cfg)):
        fig = draw_sites_map(cfg, sites=sites, label=label, frame=frame, bbox=bbox,
                             relief=relief, relief_extent=relief_extent, credit=credit,
                             overlays=overlays)
        files.extend(save_figure(fig, f"{stem}_sites", cfg["OUTPUT_FORMATS"], cfg["DPI"]))
        _say(f"{len(files)} files in {out_dir}:")
        for p in files:
            print("   " + os.path.basename(p))
        if cfg["SHOW"]:
            show_figures()
    close_figures([fig], cfg["SHOW"])
    return 0


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(cfg: Dict[str, Any]) -> int:
    """
    Run with the settings `cfg` (see settings()). Return code: 0 success, 1 data
    problem (nothing to plot), 2 usage (WORK_DIR missing).

    In IPython (Spyder) the console keeps its backend: SHOW = False draws with Agg, and the backend of
    the console is set again afterwards (else a later run with SHOW = True finds Agg).
    """
    keep = None
    if not cfg.get("SHOW") and _ipython() is not None:
        import matplotlib
        keep = matplotlib.get_backend()
    try:
        return _run(cfg)
    finally:
        if keep is not None:
            import matplotlib
            import matplotlib.pyplot as plt
            if matplotlib.get_backend() != keep:
                try:
                    plt.switch_backend(keep)
                except Exception:
                    pass


def _run(cfg: Dict[str, Any]) -> int:
    wd = cfg["WORK_DIR"]
    _SAID.clear()                            # the messages that are said once: once per run
    if not os.path.isdir(wd):
        print(f"{_TAG} WORK_DIR is not a directory: {wd}", file=sys.stderr)
        return 2
    try:
        check_settings(cfg)
    except ValueError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 2
    import matplotlib
    if not cfg["SHOW"]:
        matplotlib.use("Agg")
    else:
        prepare_display(cfg["SHOW_BACKEND"])    # a backend that shows figures, before the first figure
    _say(f"WORK_DIR = {wd}")
    blocks = activated(cfg)
    measures = active_measures(cfg)          # () if only "sites" (or nothing) is in WORKFLOW
    if not blocks:
        _say(f"WORKFLOW = {cfg['WORKFLOW']!r}: no block is made; the run and site.dat are "
             "read, nothing is written.")
    if measures:
        for m in dropped_measures(cfg):
            _say(f"NOTE: {m} of SITE_MEASURES is not made: '{measure_block(m)}' is not in "
                 "WORKFLOW.")
    if cfg["SITES_FROM"] and "sites" not in blocks:
        _say("NOTE: SITES_FROM is set, but 'sites' is not in WORKFLOW: no sites map is made.")
    from matplotlib.colors import same_color
    for block in blocks:
        bc = block_cfg(cfg, block)
        if bc["SITE_LABELS"] and bc["MAP_HALO"] and bc["LABEL_COLOR"] is not None and \
                same_color(bc["LABEL_COLOR"], bc["MAP_HALO_COLOR"]):
            _say_once("WARNING: LABEL_COLOR is the colour of the halo (MAP_HALO_COLOR): the site "
                      "names cannot be read; change one of them or set MAP_HALO = False."
                      + (f" (plot {block}: LABEL_BY_BLOCK)" if cfg["LABEL_BY_BLOCK"].get(block) else ""))
    if "sites" in blocks and cfg["SITES_FROM"]:      # EDI files / collection: own map and extent
        rc = run_sites(cfg, profile_tables=not measures)
        if rc != 0 or not measures:
            return rc
    elif "sites" in blocks and not measures:         # the sites of the runs, nothing else
        return run_sites(cfg)
    sites_of_runs = "sites" in blocks and not cfg["SITES_FROM"]    # with the maps of the results

    # --- members: the first one that can be read ---
    paths, how = member_paths(cfg)
    if not paths:
        print(f"{_TAG} RUN_PATHS matches no path: {list(cfg['RUN_PATHS'] or [])}", file=sys.stderr)
        return 1
    n_paths = len(paths)
    names = member_names(paths)
    if sites_of_runs:                        # SITES_RUN is checked before the members are read
        try:
            sites_mode, sites_k = parse_sites_run(cfg["SITES_RUN"], names)
        except ValueError as exc:
            print(f"{_TAG} {exc}", file=sys.stderr)
            return 1
    if n_paths > 1:
        _say(f"ensemble of {n_paths} members ({how}); statistic over the members: "
             f"{stat_words(cfg['ENS_STAT'])}.")
    failed: Dict[int, str] = {}              # member index -> why it is not read
    first, k0, err0 = None, 0, None
    for k, pth in enumerate(paths):
        try:
            first = load_member(pth, cfg)
            k0 = k
            break
        except (OSError, ValueError, KeyError) as exc:       # DataTypeError is a ValueError
            if err0 is None:
                err0 = exc
            failed[k] = str(exc)
            if n_paths > 1:
                _say(f"WARNING: member {names[k]} skipped: {exc}")
    if first is None:
        if isinstance(err0, DataTypeError):
            print(f"{_TAG} {err0}", file=sys.stderr)
        else:
            print(f"{_TAG} cannot read the results{' of any member' if n_paths > 1 else ''}: "
                  f"{err0}", file=sys.stderr)
        return 1
    res, ds, n_rows = first["res"], first["ds"], first["n_rows"]
    _say(f"{res['path']}: iteration {res['iter']}, {n_rows} data rows, nRMS = {res['rms']:.3f}.")

    # --- sites ---
    site_dirs = site_search_dirs(cfg["TEMPLATES_DIR"], wd)
    site_path = find_site_dat(cfg["SITE_DAT"], site_dirs)
    if site_path is None:
        print(f"{_TAG} no site.dat found (SITE_DAT = {cfg['SITE_DAT']!r}; looked in "
              f"{', '.join(site_dirs)}).", file=sys.stderr)
        return 1
    try:
        sites = read_site_dat(site_path)
    except (OSError, ValueError) as exc:
        print(f"{_TAG} cannot read site.dat: {exc}", file=sys.stderr)
        return 1
    site_index, st = assign_sites(ds, sites, match=cfg["SITE_MATCH"],
                                  tol=1000.0 * cfg["SITE_MATCH_TOL"],
                                  offset=cfg["SITE_ID_OFFSET"])
    _say(f"{len(sites)} sites in {site_path}; assigned by {st['mode']}: {st['n_hit']} of "
         f"{st['n_ids']} site ids ({st['n_sites']} sites)"
         + (f"; frame {st['frame']}, shift {st['shift'][0]:.1f}, {st['shift'][1]:.1f} m, "
            f"largest distance {st['dmax']:.1f} m" if st["mode"] == "coords" else "") + ".")
    if st.get("n_spread"):
        _say(f"{st['n_spread']} site ids share a position with another id; they were given the "
             "site.dat entries at that position in the order of their numbers.")
    if st["unmatched"]:
        _say(f"WARNING: no site for the site ids {st['unmatched'][:10]}"
             f"{' ...' if len(st['unmatched']) > 10 else ''}; their data count in the global "
             "values only.")
    if st["n_hit"] == 0:
        print(f"{_TAG} no site id could be assigned to a site of {site_path}; "
              "check SITE_MATCH, SITE_MATCH_TOL, SITE_ID_OFFSET and the site.dat.", file=sys.stderr)
        return 1
    if st["n_ids"] and st["n_hit"] < 0.5 * st["n_ids"]:
        _say("WARNING: fewer than half of the site ids assigned -- is this the site.dat of the "
             "data set?")

    if not blocks:                           # WORKFLOW = None / []: the run was read, nothing is made
        _say("nothing is made (WORKFLOW).")
        return 0

    # --- nRMS (and the other measures) of every member ---
    fits = fit_names(measures)
    dims = dim_names(measures)
    want_pt = _PT in measures
    quantities = pt_quantities(cfg) if want_pt else ()

    def ids_of_all_rows(member: dict, lm: dict) -> Dict[int, int]:
        """{site id: site index} of all rows of a member (also those DATATYPES leaves out)."""
        if lm.get("all_ids") is None:
            return member["id_to_site"]
        with _print_once(seen):                        # DATATYPES: match the ids of all rows
            return assign_sites(lm["all_ids"], sites, match=cfg["SITE_MATCH"],
                                tol=1000.0 * cfg["SITE_MATCH_TOL"],
                                offset=cfg["SITE_ID_OFFSET"])[1]["id_to_site"]

    def add_impedances(member: dict, lm: dict) -> None:
        """member["z"] = impedance_per_site of a loaded member (DIM_SOURCE "results")."""
        if lm.get("mt") is not None:
            member["z"], member["z_stats"] = impedance_per_site(lm["mt"],
                                                                ids_of_all_rows(member, lm))

    def add_tensors(member: dict, lm: dict) -> None:
        """member["pt_sites"] = build_pt_sites of a loaded member (phase tensor ellipses)."""
        if lm.get("pt") is not None:
            member["pt_sites"], member["pt_stats"] = build_pt_sites(lm["pt"],
                                                                    ids_of_all_rows(member, lm),
                                                                    cfg)

    def add_distortion(member: dict, lm: dict) -> None:
        """member["dist"] (None = not available) of a loaded member."""
        member.update(dist=None, dist_source="", dist_why="")
        if _DISTORTION not in measures:
            return
        found, text = read_run_distortion(lm["res"]["path"], int(lm["res"]["iter"]),
                                          file_template=cfg["DISTORTION_FILE"])
        if found is None:
            member["dist_why"] = text
            return
        ids = ids_of_all_rows(member, lm)
        member.update(dist=distortion_per_site(found, ids, len(sites)), dist_source=text)

    seen: set = set()                        # messages of the selections: once
    try:
        with _print_once(seen):
            sels0 = member_selections(first, site_index, len(sites), cfg)
    except ValueError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 1
    members = [dict(k=k0, name=names[k0], path=paths[k0], res=res, n_rows=n_rows, sels=sels0,
                    keep=True, note="", used=np.unique(site_index[site_index >= 0]),
                    id_to_site=st["id_to_site"])]
    add_distortion(members[0], first)
    add_impedances(members[0], first)
    add_tensors(members[0], first)
    for k in range(k0 + 1, n_paths):
        try:
            lm = load_member(paths[k], cfg)
            idx, st_k = assign_sites(lm["ds"], sites, match=cfg["SITE_MATCH"],
                                     tol=1000.0 * cfg["SITE_MATCH_TOL"],
                                     offset=cfg["SITE_ID_OFFSET"])
            if st_k["n_hit"] == 0:
                raise ValueError("no site id could be assigned to a site of the site.dat")
            with _print_once(seen):
                sels_k = member_selections(lm, idx, len(sites), cfg)
        except (OSError, ValueError, KeyError) as exc:
            failed[k] = str(exc)
            _say(f"WARNING: member {names[k]} skipped: {exc}")
            continue
        if (st_k["n_hit"], st_k["n_ids"]) != (st["n_hit"], st["n_ids"]):
            _say(f"WARNING: member {names[k]}: {st_k['n_hit']} of {st_k['n_ids']} site ids "
                 f"assigned ({st['n_hit']} of {st['n_ids']} in {names[k0]}).")
        members.append(dict(k=k, name=names[k], path=paths[k], res=lm["res"],
                            n_rows=lm["n_rows"], sels=sels_k, keep=True, note="",
                            used=np.unique(idx[idx >= 0]), id_to_site=st_k["id_to_site"]))
        add_distortion(members[-1], lm)
        add_impedances(members[-1], lm)
        add_tensors(members[-1], lm)
        if n_paths <= 20 or len(members) % 10 == 0 or k == n_paths - 1:
            _say(f"member {names[k]} ({k + 1} of {n_paths}): iteration {lm['res']['iter']}, "
                 f"nRMS = {lm['res']['rms']:.3f}.")

    # --- which members count ---
    mmax = cfg["MEMBER_NRMS_MAX"]
    if mmax is not None:
        for m in members:
            if not m["res"]["rms"] <= float(mmax):
                m["keep"] = False
                m["note"] = f"nRMS above MEMBER_NRMS_MAX = {float(mmax):g}"
        out_ = [m["name"] for m in members if not m["keep"]]
        if out_:
            _say(f"{len(out_)} members with nRMS above MEMBER_NRMS_MAX = {float(mmax):g} left "
                 f"out: {', '.join(out_[:10])}{' ...' if len(out_) > 10 else ''}.")
    kept = [m for m in members if m["keep"]]
    if not kept:
        print(f"{_TAG} no member left: the nRMS of all {len(members)} members is above "
              f"MEMBER_NRMS_MAX = {float(mmax):g}.", file=sys.stderr)
        return 1
    ens = len(kept) > 1
    if n_paths > 1:
        _say(f"{len(kept)} of {n_paths} members used"
             + ("" if ens else " (plotted as a single run)") + ".")
    used = np.unique(np.concatenate([m["used"] for m in kept]))
    ids_of: Dict[int, set] = {}              # site.dat entry -> its site ids in the members
    for m in kept:
        for sid_, j in m["id_to_site"].items():
            ids_of.setdefault(j, set()).add(sid_)
    site_rows = [dict(name=s["name"], lat=s["lat"], lon=s["lon"], ids=sorted(ids_of.get(j, ())))
                 for j, s in enumerate(sites)]
    kind = parse_stat(cfg["ENS_STAT"])[0]
    if ens:
        sels = aggregate_members(kept, cfg["ENS_STAT"], len(sites))
    else:
        res = kept[0]["res"]
        sels = kept[0]["sels"]
    plot_sels = [s for s in sels if np.isfinite(s["nrms_site"][used]).any()]
    if not plot_sels:
        print(f"{_TAG} no selection (band, components) has data at a site.", file=sys.stderr)
        return 1
    for s in sels:
        if s not in plot_sels:
            _say(f"selection {s['band']} | {s['comp']}: no data at a site, no map.")

    # --- distortion strength ---
    dsel = None
    if _DISTORTION in measures:
        have = [m for m in kept if m["dist"] is not None]
        why = [m for m in kept if m["dist"] is None]
        dsel = distortion_selection(kept, cfg["ENS_STAT"], used, ens=ens)
        if not have:
            _say(f"WARNING: distortion strength not available: {why[0]['dist_why']}"
                 + (f" (member {why[0]['name']}; none of {len(kept)} members has it)"
                    if ens else "") + ". No distortion map.")
        else:
            _say("distortion from " + "; ".join(sorted({m["dist_source"] for m in have}))
                 + (f": {len(have)} of {len(kept)} members" if ens else "") + ".")
            if why:
                _say(f"WARNING: {len(why)} members without distortion, e.g. {why[0]['name']}: "
                     f"{why[0]['dist_why']}.")
            lost = sorted({i for m in have for i in m["dist"]["unmatched"]})
            if lost:
                _say(f"WARNING: distortion: no site for the site ids {lost[:10]}"
                     f"{' ...' if len(lost) > 10 else ''}.")
            if any(m["dist"]["n_multi"] for m in have):
                _say("distortion: sites with several site ids get the mean of their strengths.")
            if dsel is None:
                _say("WARNING: distortion: no value at a site with data. No distortion map.")

    # --- dimensionality ---
    dim_sels: List[dict] = []
    dim_banded: dict = {}
    dim_from = ""
    if dims:
        data = None
        if cfg["DIM_SOURCE"] == "results":
            ref = kept[0]
            data = ref.get("z", {})
            dim_from = "observed impedances of " + (f"member {ref['name']}" if ens
                                                    else ref["res"]["path"])
            zs = ref.get("z_stats", {})
            if zs.get("n_repeated"):
                _say(f"WARNING: dimensionality: {zs['n_repeated']} repeated impedance rows "
                     "(several ids of one site?); the first one counts.")
            if zs.get("n_incomplete"):
                _say(f"dimensionality: {zs['n_incomplete']} site frequencies without four "
                     "usable impedance components left out.")
            other = [m["name"] for m in kept[1:] if not same_impedances(data, m.get("z", {}))]
            if other:
                _say(f"WARNING: dimensionality: the observed impedances of {len(other)} members "
                     f"differ from those of {ref['name']} (perturbed data?); those of "
                     f"{ref['name']} are used. DIM_SOURCE can name the original data.")
        else:
            src = cfg["DIM_SOURCE"]
            dim_from = "data of " + ", ".join(
                map(str, [src] if isinstance(src, (str, os.PathLike)) else src))
        try:
            found, notes = classify_sites(cfg, sites, data)
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"{_TAG} dimensionality: {exc}", file=sys.stderr)
            return 1
        for msg in notes:
            _say(msg)
        try:
            with _print_once(seen):
                dim_sels, dim_banded = dim_selections(found, used, len(sites), dims, cfg)
        except ValueError as exc:
            print(f"{_TAG} dimensionality: {exc}", file=sys.stderr)
            return 1
        if dim_sels:
            _say(f"dimensionality: {len(dim_banded)} of {used.size} sites with impedances, "
                 f"{dim_from}.")
        else:
            _say("WARNING: dimensionality: no impedances at a site with data (data type MT "
                 "in the results file, or DIM_SOURCE). No dimensionality map.")

    # --- phase tensors ---
    pt_sels: List[dict] = []
    pt_from = ""
    pt_stats: dict = {}
    if want_pt:
        ref = kept[0]
        pt_data = ref.get("pt_sites", {})
        pt_stats = ref.get("pt_stats", {})
        pt_from = f"member {ref['name']}" if ens else ref["res"]["path"]
        if pt_stats.get("n_pt") or pt_stats.get("n_z"):
            _say(f"phase tensors of {pt_stats['n_pt'] + pt_stats['n_z']} sites: "
                 f"{pt_stats['n_pt']} from PT rows, {pt_stats['n_z']} computed from the "
                 f"impedances (PT_SOURCE = {cfg['PT_SOURCE']!r}); the trace of the tensor is "
                 f"positive for {100.0 * pt_stats['agreement']:.0f} % of {pt_stats['n_trace']} "
                 f"observed tensors with the sign {pt_stats['sign']:+.0f} "
                 f"(PT_FT_CONVENTION = {cfg['PT_FT_CONVENTION']!r}).")
            if cfg["PT_FT_CONVENTION"] == "auto" and pt_stats["agreement"] < 0.8:
                _say("WARNING: phase tensors: less than 80 % of the traces have the same sign; "
                     "the time convention is uncertain (set PT_FT_CONVENTION).")
            if pt_stats["n_repeated"]:
                _say(f"WARNING: phase tensors: {pt_stats['n_repeated']} repeated rows (several "
                     "ids of one site?); the first one counts.")
            if pt_stats["n_incomplete"]:
                _say(f"phase tensors: {pt_stats['n_incomplete']} site frequencies without four "
                     "usable components left out.")
            other = [m["name"] for m in kept[1:]
                     if not same_tensors(pt_data, m.get("pt_sites", {}))]
            if other:
                _say(f"WARNING: phase tensors: the observed tensors of {len(other)} members "
                     f"differ from those of {ref['name']} (perturbed data?); those of "
                     f"{ref['name']} are used.")
            if ens and cfg["PT_DATA"] != "obs":
                _say(f"WARNING: phase tensors: the calculated tensors are those of member "
                     f"{ref['name']} only.")
        try:
            with _print_once(seen):
                pt_sels = pt_selections(pt_data, used, len(sites), cfg)
        except ValueError as exc:
            print(f"{_TAG} phase tensors: {exc}", file=sys.stderr)
            return 1
        if pt_sels:
            _say(f"phase tensors: {len(pt_data)} sites with tensors, {pt_from}.")
        else:
            _say("WARNING: phase tensors: no impedances (data type MT) or PT rows at a site "
                 f"with data (PT_SOURCE = {cfg['PT_SOURCE']!r}). No phase tensor map.")

    # --- profiles and lines ---
    lon_s = np.array([site_rows[j]["lon"] for j in used])
    lat_s = np.array([site_rows[j]["lat"] for j in used])
    profiles: List[dict] = []
    lines: List[dict] = []
    markers: List[dict] = []
    texts: List[dict] = []
    geo = make_geo(sites, st)
    if cfg["PROFILES"] or cfg["LINES"] or cfg["MARKERS"] or cfg["TEXTS"]:
        try:
            profiles, lines = prepare_overlays(cfg, geo)
            markers = prepare_markers(cfg, geo)
            texts = prepare_texts(cfg, geo)
        except OverlayError as exc:
            print(f"{_TAG} {exc}", file=sys.stderr)
            return 1
        profiles = project_profiles(profiles, lon_s, lat_s)
    overlays = (dict(profiles=profiles, lines=lines, markers=markers, texts=texts)
                if (profiles or lines or markers or texts) else None)

    # --- output: tables ---
    out_dir = cfg["OUTPUT_DIR"]
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, cfg["OUTPUT_BASENAME"])
    files = write_site_tables(stem, site_rows, sels, used, fits)
    if dsel is not None:
        files.append(write_distortion_table(stem, site_rows, dsel, used, kept, ens=ens))
    if profiles:
        extra = [(f"{m} | {s['band']} | {s['comp']}", s["site_m"][m]) for m in fits for s in sels]
        if dsel is not None:
            extra.append((_DISTORTION, dsel["site_m"][_DISTORTION]))
        extra += [(f"{m} | {s['band']}", s["codes"].get(m, s["site_m"][m]))
                  for m in dims for s in dim_sels]
        extra += [(f"pt {q} | {s['band']}", s["codes"].get(f"pt:{q}", s["site_m"][f"pt:{q}"]))
                  for q in quantities for s in pt_sels]
        files += write_profile_tables(stem, profiles, site_rows, used, sels, extra)
    if ens:
        rms_k = np.array([m["res"]["rms"] for m in kept], float)
        its = [int(m["res"]["iter"]) for m in kept]
        n_drop = len(members) - len(kept)
        header = [f"femtic_plot_sitemap.py: nRMS of the sites, ensemble of {len(kept)} members "
                  f"({how})",
                  f"statistic over the members: {stat_words(cfg['ENS_STAT'])}; {n_paths} members "
                  f"found, {len(kept)} used, {n_drop} above MEMBER_NRMS_MAX, {len(failed)} "
                  "not readable",
                  f"iterations {iteration_text(its)}; nRMS of the iteration: min "
                  f"{np.nanmin(rms_k):.4f}, median {np.nanmedian(rms_k):.4f}, max "
                  f"{np.nanmax(rms_k):.4f}",
                  f"{len(used)} sites with data of {len(sites)} in {site_path}; "
                  f"site ids assigned by {st['mode']}"]
    else:
        header = [f"femtic_plot_sitemap.py: nRMS of the sites ({res['path']})",
                  f"iteration {res['iter']}, {kept[0]['n_rows']} data rows, "
                  f"nRMS of the iteration = {res['rms']:.4f}",
                  f"{len(used)} sites with data of {len(sites)} in {site_path}; "
                  f"site ids assigned by {st['mode']}"]
    if n_paths > 1:
        every = sorted([dict(m) for m in members] +
                       [dict(k=k, name=names[k], path=paths[k], res=None, sels=[], keep=False,
                             note=msg) for k, msg in failed.items()], key=lambda m: m["k"])
        files.append(write_members_table(stem, every, sels))
    if ens:
        files.append(write_ens_stats(stem, site_rows, sels, used))
        files += [write_ens_stats(stem, site_rows, sels, used, m) for m in fits]
    if markers:
        files.append(write_marker_table(stem, markers, geo))
    header += overlay_summary(profiles, lines, markers, texts)
    txt = format_summary(sels, header=header)
    for m in fits:
        txt += "\n" + format_summary(sels, header=[f"{measure_label(m)} of the sites"], measure=m)
    if dsel is not None:
        txt += "\n" + format_distortion(dsel, used, ens=ens, stat=cfg["ENS_STAT"], members=kept)
    if dim_sels:
        import dimens
        about = [f"dimensionality of the sites: {dim_from}",
                 f"WAL thresholds {cfg['DIM_THRESHOLD']:g} (I3-I7), {cfg['DIM_Q_THRESHOLD']:g} "
                 f"(Q); phase tensor thresholds |beta| {cfg['DIM_PT_BETA_THRESHOLD']:g} deg, "
                 f"ellipticity {cfg['DIM_PT_ELLIPTICITY_THRESHOLD']:g}",
                 f"errors: {cfg['DIM_ERROR_PERCENT']:g} percent per element (rule of dimens)"
                 if cfg["DIM_ERROR_PERCENT"] is not None else "errors: those of the data",
                 "angles in the .csv and .npz files refer to the x axis of the data"]
        if cfg["DIM_OPTIONS"]:
            about.append(f"DIM_OPTIONS: {cfg['DIM_OPTIONS']}")
        files += [str(q) for q in dimens.write_summary(
            dim_banded, out_dir, name=f"{cfg['OUTPUT_BASENAME']}_dimensionality",
            header=about)]
        txt += "\n" + format_dimensionality(dim_sels, dim_banded, header=about)
    if pt_sels:
        data_words = _PT_DATA_WORDS[cfg["PT_DATA"]]
        about_pt = [f"phase tensors of the sites: {pt_from}",
                    f"data: {data_words}; PT_SOURCE = {cfg['PT_SOURCE']!r}: "
                    f"{pt_stats['n_pt']} sites from PT rows, "
                    f"{pt_stats['n_z']} computed from the impedances",
                    f"band values: mean of phi_max, phi_min, ellipticity, circular mean of "
                    f"azimuth and beta over the frequencies of the band; classes with |beta| "
                    f"{cfg['DIM_PT_BETA_THRESHOLD']:g} deg, ellipticity "
                    f"{cfg['DIM_PT_ELLIPTICITY_THRESHOLD']:g}",
                    "angles refer to the x axis of the data (azimuth = direction of the major "
                    "axis, clockwise)"]
        files.append(write_pt_table(stem, site_rows, pt_sels, used, cfg))
        txt += "\n" + format_pt(pt_sels, used, header=about_pt)
    with open(stem + "_summary.txt", "w") as fh:
        fh.write(txt)
    files.append(stem + "_summary.txt")
    print(txt)

    # --- basemap ---
    ext_lon, ext_lat = lon_s, lat_s
    if cfg["MAP_INCLUDE_PROFILES"] and profiles:
        ext_lon = np.concatenate([lon_s] + [p["lon"] for p in profiles])
        ext_lat = np.concatenate([lat_s] + [p["lat"] for p in profiles])
    if cfg["MAP_INCLUDE_MARKERS"] and markers:
        ext_lon = np.concatenate([ext_lon] + [m["lon"] for m in markers])
        ext_lat = np.concatenate([ext_lat] + [m["lat"] for m in markers])
    try:
        bbox = map_extent(ext_lon, ext_lat, mode=cfg["MAP_EXTENT_MODE"], box=cfg["MAP_BOX"],
                          center=cfg["MAP_CENTER"], size_km=cfg["MAP_SIZE_KM"],
                          margin_frac=cfg["MAP_MARGIN_FRAC"],
                          margin_min_km=cfg["MAP_MARGIN_MIN_KM"])
    except ValueError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 1
    inside = ((lon_s >= bbox[0]) & (lon_s <= bbox[1]) & (lat_s >= bbox[2]) & (lat_s <= bbox[3]))
    if not inside.all():
        _say(f"WARNING: {int(np.count_nonzero(~inside))} of {inside.size} sites lie outside the "
             "map (not shown; see the tables).")
    out_of_map = overlay_outside(list(profiles) + list(lines) + list(markers) + list(texts), bbox)
    if out_of_map:
        _say(f"WARNING: outside the map (not shown): {', '.join(out_of_map)}.")
        for msg in outside_hints(list(profiles) + list(lines) + list(markers) + list(texts), bbox):
            _say(msg)
    for msg in marker_report(list(markers) + list(texts), bbox):
        _say(f"WARNING: {msg}")
    try:
        for msg in cut_report(profiles, lines, bbox, cfg["OVERLAY_CUT_MARGIN_KM"]):
            _say(msg)
    except OverlayError as exc:
        _say(f"WARNING: {exc}: profiles and lines are not cut.")
    frame = make_frame(cfg["DISPLAY_COORDS"], 0.5 * (bbox[0] + bbox[1]), 0.5 * (bbox[2] + bbox[3]))
    try:
        relief, relief_extent, credit = load_basemap(cfg, bbox, what="maps")
    except RuntimeError as exc:
        print(f"{_TAG} {exc}", file=sys.stderr)
        return 1

    # --- maps ---
    spread = ens and kind == "std"           # spread of the members: sequential scale from 0
    if ens:
        n_k = len(kept)
        run_title = dict(iteration=its[0], nrms=float(ens_statistic(rms_k, cfg["ENS_STAT"])))
    else:
        run_title = dict(iteration=int(res["iter"]), nrms=float(res["rms"]))
    import matplotlib.pyplot as plt
    for name in missing_fonts(cfg["FONT_FAMILY"]):
        _say(f"WARNING: FONT_FAMILY: matplotlib finds no font {name!r}; another font is used.")
    if max(float(v) for v in cfg["PANEL_SIZE"]) < _SMALL_PANEL_CM:
        _say(f"NOTE: PANEL_SIZE = {tuple(cfg['PANEL_SIZE'])} is in cm (inch until 2026-11-26): "
             "small panels.")
    figs, n_figs = [], 0                     # figs: kept open for SHOW only

    def emit(fig, tag: str) -> None:
        """Save a figure and close it, or keep it for SHOW."""
        nonlocal n_figs
        files.extend(save_figure(fig, f"{stem}_{tag}", cfg["OUTPUT_FORMATS"], cfg["DPI"]))
        n_figs += 1
        if cfg["SHOW"]:
            figs.append(fig)
        else:
            plt.close(fig)                   # many measures x pages: do not keep them all

    pt_size = None
    if pt_sels:
        if cfg["PT_SIZE_KM"] is not None:
            pt_size = float(cfg["PT_SIZE_KM"])
            _say(f"phase tensor ellipses: major axis {pt_size:g} km (PT_SIZE_KM).")
        else:
            width_km = abs(bbox[1] - bbox[0]) * frame["kx"]
            pt_size = auto_pt_size_km(lon_s, lat_s, 0.05 * width_km)
            _say(f"phase tensor ellipses: major axis {pt_size:.3g} km ({_PT_SIZE_FRACTION:g} x the "
                 "median distance to the nearest site; PT_SIZE_KM = None).")

    with plt.rc_context(font_rc(cfg)):             # also for the text made when saving / showing
        if sites_of_runs:                          # block "sites": the sites of the run SITES_RUN
            pool = (members if sites_mode != "member" else
                    [m for m in members if m["k"] == sites_k])
            if not pool:
                _say(f"WARNING: no sites map: member {names[sites_k]} was not read: "
                     f"{failed.get(sites_k, 'unknown reason')}.")
            else:
                chosen = choose_sites_run(sites_mode, pool)
                where: Dict[int, str] = {}         # site.dat entry -> the first chosen results file
                for m in chosen:
                    for j in m["used"]:
                        where.setdefault(int(j), m["res"]["path"])
                sites_used = [dict(sites[j], source=where[j]) for j in sorted(where)]
                files.append(write_sites_table(stem, sites_used))
                emit(draw_sites_map(cfg, sites=sites_used, label=sites_run_label(chosen),
                                    frame=frame, bbox=bbox, relief=relief,
                                    relief_extent=relief_extent, credit=credit,
                                    overlays=overlays), "sites")
        for measure in measures:
            if measure == _PT:
                if not pt_sels:
                    continue
                pt_art = dict(size_km=pt_size, normalize=bool(cfg["PT_NORMALIZE"]),
                              rotate_deg=float(cfg["PT_ROTATE_DEG"]),
                              edgecolor=cfg["PT_EDGECOLOR"], lw=float(cfg["PT_LW"]),
                              alpha=float(cfg["PT_ALPHA"]), cal_color=cfg["PT_CAL_COLOR"],
                              cal_lw=float(cfg["PT_CAL_LW"]))
                for q in quantities:
                    key = f"pt:{q}"
                    label = _PT_LABELS[q]
                    if not any(np.isfinite(s["site_m"][key][used]).any() for s in pt_sels):
                        _say(f"{label}: no value at a site, no map.")
                        continue
                    style = pt_style(q, pt_sels, used, cfg)
                    pcfg = dict(cfg, CMAP_NRMS=style["cmap"], NRMS_REFERENCE=style["reference"])
                    if cfg["TITLE"] == "auto":
                        title = (f"Site phase tensors, {_PT_DATA_WORDS[cfg['PT_DATA']]}; fill: "
                                 f"{label}" + (", major axes normalized" if cfg["PT_NORMALIZE"]
                                               else ""))
                    else:
                        m_ens = dict(M=len(kept), stat=cfg["ENS_STAT"], iters=its) if ens else None
                        title = make_title(cfg["TITLE"], ens=m_ens, label=label, **run_title)
                    for tag, page in build_pages(pt_sels, cfg["PT_PAGE"]):
                        page_sels = [slice_pt_selection(s, used) for s in page]
                        fig = plot_page(page_sels, site_lon=lon_s, site_lat=lat_s,
                                        site_names=[site_rows[j]["name"] for j in used],
                                        frame=frame, bbox=bbox, relief=relief,
                                        relief_extent=relief_extent, norm=style["norm"],
                                        extend=style["extend"], cfg=pcfg, title=title,
                                        credit=credit, cbar_label=label, overlays=overlays,
                                        measure=key, cbar_ticks=style["ticks"], ellipses=pt_art,
                                        legend_handles=pt_legend_handles(cfg))
                        emit(fig, f"pt_{q}_{tag.rstrip('_')}")
                continue
            if measure in _DIM_MEASURES:
                if not dim_sels:
                    continue
                if not any(np.isfinite(s["site_m"][measure][used]).any() for s in dim_sels):
                    _say(f"{measure_label(measure)}: no value at a site, no map.")
                    continue
                style = dim_style(measure, dim_sels, used, cfg)
                pcfg = dict(cfg, CMAP_NRMS=style["cmap"], NRMS_REFERENCE=style["reference"])
                label = measure_label(measure)
                if cfg["TITLE"] == "auto":
                    title = (f"Site {label}, observed impedances"
                             if cfg["DIM_SOURCE"] == "results" else f"Site {label}")
                else:
                    m_ens = dict(M=len(kept), stat=cfg["ENS_STAT"], iters=its) if ens else None
                    title = make_title(cfg["TITLE"], ens=m_ens, label=label, **run_title)
                for tag, page in build_pages(dim_sels, cfg["DIM_PAGE"]):
                    page_sels = [dict(s, site_m={q: v[used] for q, v in s["site_m"].items()})
                                 for s in page]
                    fig = plot_page(page_sels, site_lon=lon_s, site_lat=lat_s,
                                    site_names=[site_rows[j]["name"] for j in used],
                                    frame=frame, bbox=bbox, relief=relief,
                                    relief_extent=relief_extent, norm=style["norm"],
                                    extend=style["extend"], cfg=pcfg, title=title,
                                    credit=credit, cbar_label=label, overlays=overlays,
                                    measure=measure, cbar_ticks=style["ticks"])
                    emit(fig, f"{measure}_{tag.rstrip('_')}")
                continue
            if measure == _DISTORTION:
                if dsel is None:
                    continue
                m_sels, pages = [dsel], [(_DISTORTION, [dsel])]
            else:
                m_sels = [s for s in plot_sels
                          if np.isfinite(sel_values(s, measure)[1][used]).any()]
                prefix = (f"{cfg['NRMS_FILE_TAG']}_" if cfg["NRMS_FILE_TAG"] else "") \
                    if measure == "nrms" else f"{measure}_"
                pages = [(prefix + tag, page)
                         for tag, page in build_pages(m_sels, cfg["PAGE_BY"])]
            allv = np.concatenate([sel_values(s, measure)[1][used] for s in m_sels] or [[]])
            if not np.isfinite(allv).any():
                _say(f"{measure_label(measure)}: no value at a site, no map.")
                continue
            scale = measure_scale(measure, cfg, spread=spread)
            pcfg = dict(cfg, CMAP_NRMS=scale["cmap"], NRMS_REFERENCE=scale["reference"])
            norm, extend = make_norm(
                allv, vmin=scale["vmin"], vmax=scale["vmax"], reference=scale["reference"],
                floor=None if measure in mm.SIGNED_MEASURES else 0.0,
                name="NRMS_REFERENCE" if measure == "nrms" else f"the reference of {measure}", say=_say)
            label = measure_label(measure)
            short = "|C - I|" if measure == _DISTORTION else label
            m_ens = None
            if ens:
                m_k = dsel["M"] if measure == _DISTORTION else n_k
                m_ens = dict(M=m_k, stat=cfg["ENS_STAT"], iters=its)
                cbar_label = (f"std of {short} ({m_k} members)" if spread
                              else f"{short} ({stat_words(cfg['ENS_STAT'])} of {m_k} members)")
            else:
                cbar_label = _DISTORTION_LABEL if measure == _DISTORTION else label
            title = make_title(cfg["TITLE"], ens=m_ens, **run_title,
                               label="distortion strength" if measure == _DISTORTION else label)
            for tag, page in pages:
                page_sels = [dict(s, nrms_site=s["nrms_site"][used],
                                  site_m={q: v[used] for q, v in s["site_m"].items()})
                             for s in page]
                fig = plot_page(page_sels, site_lon=lon_s, site_lat=lat_s,
                                site_names=[site_rows[j]["name"] for j in used], frame=frame,
                                bbox=bbox, relief=relief, relief_extent=relief_extent, norm=norm,
                                extend=extend, cfg=pcfg, title=title, credit=credit,
                                cbar_label=cbar_label, overlays=overlays, measure=measure)
                emit(fig, tag)
        _say(f"{len(files)} files in {out_dir}:")
        for p in files:
            print("   " + os.path.basename(p))
        if cfg["SHOW"]:
            show_figures()
    close_figures(figs, cfg["SHOW"])
    if not n_figs:
        print(f"{_TAG} no map: nothing to show for SITE_MEASURES = {list(measures)}.",
              file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str]) -> int:
    """
    Command line: -w, -i, --dem, --runs, --stat, --measures, --dim-source, --sites-from,
    --activate (--workflow), --label-slice, --label-sub, --label-fontsize, --label-color, --profile,
    --line, --marker, --no-overlays.
    """
    ap = argparse.ArgumentParser(
        prog="femtic_plot_sitemap.py",
        description="Site map of a FEMTIC run or ensemble: nRMS (or other fit measures per "
                    "site, band and component, the distortion strength, or the dimensionality "
                    "of the impedances per site and band) on a shaded relief "
                    "(Copernicus DEM by default), or just the positions of sites from EDI "
                    "files or a collection (--sites-from). All paths are taken relative to "
                    "WORK_DIR.")
    ap.add_argument("-w", "--work-dir", default=None, metavar="DIR",
                    help="base of all relative paths (replaces WORK_DIR)")
    ap.add_argument("-i", "--iteration", default=None, metavar="N",
                    help="\"best\", \"last\" or a number (replaces ITERATION)")
    ap.add_argument("--dem", default=None, choices=DEM_SOURCES,
                    help="DEM source (replaces DEM_SOURCE)")
    ap.add_argument("--basemap-image", default=None, metavar="FILE",
                    help="a georeferenced GeoTIFF (a geological map, an air photo) as basemap "
                         "instead of the DEM relief; \"none\" = no image (replaces BASEMAP_IMAGE)")
    ap.add_argument("--runs", nargs="+", default=None, metavar="PATH",
                    help="members of the ensemble: run directories, results files or globs "
                         "(replaces RUN_PATHS)")
    ap.add_argument("--stat", default=None, metavar="STAT",
                    help="statistic over the members: mean, median, min, max, std or pNN "
                         "(replaces ENS_STAT)")
    ap.add_argument("--measures", nargs="+", default=None, metavar="NAME",
                    help="what the maps show: " + ", ".join(mm.FIT_MEASURE_NAMES)
                         + ", distortion, " + ", ".join(_DIM_MEASURES) + ", " + _PT
                         + " (replaces SITE_MEASURES)")
    ap.add_argument("--dim-source", nargs="+", default=None, metavar="PATH",
                    help="data of the dimensionality measures: \"results\", EDI directories "
                         "or files, .npz collections (replaces DIM_SOURCE)")
    ap.add_argument("--sites-from", nargs="*", default=None, metavar="PATH",
                    help="plot only the positions of sites: EDI directories or files, .npz "
                         "collections (of mt_data_processor.py), or glob patterns (replaces "
                         "SITES_FROM); without a path: the sites of the runs (SITES_RUN, "
                         "-i). Unless --activate is given, this is the only map made")
    ap.add_argument("--activate", "--workflow", nargs="+", default=None, metavar="BLOCK",
                    choices=_BLOCKS + ("none",),
                    help="the blocks that are made, no other (replaces WORKFLOW): "
                         + ", ".join(_BLOCKS) + "; none = nothing is made, the run and site.dat "
                         "are read")
    ap.add_argument("--label-slice", nargs=2, default=None, metavar=("START", "STOP"),
                    help="the part of the site names written on the maps, as a Python slice: "
                         "0 -3 = without the last three characters, 2 none = without the first "
                         "two; none = open end (replaces SITE_LABEL_SLICE; LABEL_BY_BLOCK still wins for the plots it names)")
    ap.add_argument("--label-sub", nargs=2, default=None, metavar=("PATTERN", "REPL"),
                    help="regular expression and replacement applied to the site names on the "
                         "maps before --label-slice, e.g. '_[0-9]+$' '' (replaces "
                         "SITE_LABEL_SUB; LABEL_BY_BLOCK still wins for the plots it names)")
    ap.add_argument("--label-case", default=None, choices=("upper", "lower", "none"),
                    help="the site names on the maps in upper or lower case, after --label-sub and "
                         "--label-slice; none = as written in site.dat (replaces SITE_LABEL_CASE; "
                         "LABEL_BY_BLOCK still wins for the plots it names)")
    ap.add_argument("--label-fontsize", default=None, metavar="PT", type=float,
                    help="font size of the site names on the maps, in pt (replaces "
                         "LABEL_FONTSIZE; LABEL_BY_BLOCK still wins for the plots it names)")
    ap.add_argument("--label-color", default=None, metavar="COLOR",
                    help="colour of the site names on the maps, any matplotlib colour, e.g. "
                         "white or '#303030' (replaces LABEL_COLOR; LABEL_BY_BLOCK still wins for the plots it names)")
    ap.add_argument("--panel-title", default=None, metavar="TEXT",
                    help="the title of each panel (replaces PANEL_TITLE): auto, a text with the fields "
                         "{band} {comp} {head} {sub} {nrms} {n} {M} {stat} {measure} {value} (\\n = new "
                         "line), e.g. '{head}' for the first line only, or '' for no panel titles")
    ap.add_argument("--profile", nargs=5, action="append", default=None,
                    metavar=("NAME", "LON1", "LAT1", "LON2", "LAT2"),
                    help="a profile line from (LON1, LAT1) to (LON2, LAT2), in degrees; can be "
                         "repeated (added to PROFILES)")
    ap.add_argument("--line", action="append", default=None, metavar="FILE",
                    help="a polyline file (text / GMT with lon lat columns, GeoJSON, KML, KMZ); "
                         "can be repeated (added to LINES)")
    ap.add_argument("--marker", action="append", default=None, metavar="FILE",
                    help="a file of points (text \"lon lat [name]\" per line, or GeoJSON Points) drawn as "
                         "markers; can be repeated (added to MARKERS; set coords, symbol, colour, ... "
                         "in MARKERS itself)")
    ap.add_argument("--no-overlays", action="store_true",
                    help="no profiles, lines, markers and texts (empties PROFILES, LINES, MARKERS "
                         "and TEXTS)")
    args = ap.parse_args(list(argv))
    over: Dict[str, Any] = {}
    if args.no_overlays:
        if args.profile or args.line or args.marker:
            ap.error("--no-overlays cannot be combined with --profile, --line or --marker")
        over["PROFILES"] = []
        over["LINES"] = []
        over["MARKERS"] = []
        over["TEXTS"] = []
    if args.profile:
        new = []
        for name, *num in args.profile:
            try:
                lon1, lat1, lon2, lat2 = (float(v) for v in num)
            except ValueError:
                ap.error("--profile: LON1 LAT1 LON2 LAT2 must be numbers")
            new.append(dict(name=name, start=(lon1, lat1), end=(lon2, lat2)))
        over["PROFILES"] = list(PROFILES) + new
    if args.line:
        over["LINES"] = list(LINES) + [dict(file=f, label=os.path.basename(f)) for f in args.line]
    if args.marker:
        over["MARKERS"] = list(MARKERS) + [dict(file=f, label=os.path.basename(f), coords="lonlat")
                                           for f in args.marker]
    if args.iteration is not None:
        if args.iteration in ("best", "last"):
            over["ITERATION"] = args.iteration
        else:
            try:
                over["ITERATION"] = int(args.iteration)
            except ValueError:
                ap.error("--iteration: \"best\", \"last\" or an integer")
    if args.dem is not None:
        over["DEM_SOURCE"] = args.dem
    if args.basemap_image is not None:
        over["BASEMAP_IMAGE"] = None if args.basemap_image.lower() == "none" else args.basemap_image
    if args.runs is not None:
        over["RUN_PATHS"] = args.runs
    if args.dim_source is not None:
        src = args.dim_source
        over["DIM_SOURCE"] = src[0] if len(src) == 1 else src
    if args.activate is not None:
        if "none" in args.activate:
            if len(args.activate) > 1:
                ap.error("--activate / --workflow: none cannot be combined with block names")
            over["WORKFLOW"] = None
        else:
            over["WORKFLOW"] = [b for b in _BLOCKS if b in args.activate]
    if args.sites_from is not None:
        over["SITES_FROM"] = args.sites_from or None          # no path: the sites of the runs
        if args.activate is None:                             # the only map made: the sites
            flags = [("--stat", args.stat), ("--measures", args.measures),
                     ("--dim-source", args.dim_source)]
            if args.sites_from:                               # files: the runs are not used
                flags += [("--runs", args.runs), ("--iteration", args.iteration)]
            clash = [flag for flag, v in flags if v is not None]
            if clash:
                ap.error("--sites-from alone plots the sites only; it cannot be combined with "
                         + ", ".join(clash) + " (add --activate sites nrms ... to make "
                         "other maps as well)")
            over["WORKFLOW"] = ["sites"]
    if args.label_slice is not None:
        ends = []
        for v in args.label_slice:
            if v.strip().lower() in ("none", ""):
                ends.append(None)
                continue
            try:
                ends.append(int(v))
            except ValueError:
                ap.error("--label-slice: START and STOP must be integers or \"none\"")
        over["SITE_LABEL_SLICE"] = tuple(ends)
    if args.label_sub is not None:
        over["SITE_LABEL_SUB"] = tuple(args.label_sub)
    if args.label_case is not None:
        over["SITE_LABEL_CASE"] = None if args.label_case == "none" else args.label_case
    if args.label_fontsize is not None:
        over["LABEL_FONTSIZE"] = args.label_fontsize
    if args.label_color is not None:
        over["LABEL_COLOR"] = args.label_color
    if args.panel_title is not None:
        over["PANEL_TITLE"] = args.panel_title.replace("\\n", "\n")
    if args.stat is not None:
        try:
            parse_stat(args.stat)
        except ValueError as exc:
            ap.error(str(exc))
        over["ENS_STAT"] = args.stat
    if args.measures is not None:
        try:
            over["SITE_MEASURES"] = list(parse_measures(args.measures))
        except ValueError as exc:
            ap.error(str(exc))
        if args.activate is None and args.sites_from is None:  # exactly these measures
            blocks_of = {measure_block(m) for m in over["SITE_MEASURES"]}
            over["WORKFLOW"] = [b for b in _BLOCKS if b in blocks_of]
    return run(settings(args.work_dir, **over))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
