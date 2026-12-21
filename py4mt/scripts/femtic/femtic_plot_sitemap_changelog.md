# femtic_plot_sitemap -- changelog

Change history of `femtic_plot_sitemap.py` and its readme `femtic_plot_sitemap_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-21 (last)  Claude Sonnet 5.5 (Anthropic) -- WORKFLOW: only the blocks in the list are made

Request: "can you also apply the same logic (WORKFLOW) to the femtic_plot_sitemap?" (logic of `mt_data_processor.py`: only the
steps in `WORKFLOW` are run; `WORKFLOW = None` means nothing is done).  Behaviour change, not a compatible one: the five switches are gone.

- New first setting `WORKFLOW`: `None`, `[]`, or a list of the blocks `"sites"`, `"nrms"`, `"distortion"`, `"waldim"`, `"pt"`.  A block is made
  if it is in the list.  Removed: `ACTIVATE_SITES`, `ACTIVATE_NRMS`, `ACTIVATE_DISTORTION`, `ACTIVATE_WALDIM`, `ACTIVATE_PT`
  (`settings(ACTIVATE_NRMS=...)` is a KeyError now).  The list in the script is `["sites", "nrms", "distortion", "waldim"]`, what the
  switches of the file made (ACTIVATE_PT was `False`).
- The order of the list is not used: the blocks are made in the fixed order of the code (sites, nrms, distortion, waldim, pt), as before; they do not
  depend on each other.  A block listed twice, a name that is no block, and a value that is neither `None` nor a list stop the script before any
  file is read (return code 2, `workflow_blocks`, `check_workflow`).
- `WORKFLOW = None` (or `[]`, `--workflow none`): nothing is made.  The script reads the run (first member, `site.dat`, assignment of the
  sites), prints the usual messages, and returns 0; nothing is written, no DEM is read.  Before, a run with no block on stopped with return code 2
  ("nothing is switched on").  Reading the run is the one thing that is not "nothing": a `RESULTS_PATH` without results gives return code 1.
- Command line: `--workflow` is a second name of `--activate` (same option; `none` = `WORKFLOW = None`).  `--sites-from` alone sets
  `WORKFLOW = ["sites"]`, `--measures` alone the blocks of its measures, as before; the 13 argument lists tested give the blocks of the version before.
- Messages: `NOTE: nrms of SITE_MEASURES is not made: 'nrms' is not in WORKFLOW.` and `NOTE: SITES_FROM is set, but 'sites' is not in WORKFLOW: no sites
  map is made.` (before: "ACTIVATE_NRMS is False", "ACTIVATE_SITES is False").
- Readme: "What is made", the settings table, the sites chapter and the output table.  Docstring and comments of the script.
- Tested (`test_sitemap_workflow.py`, with stand-ins for h5py and pyproj): blocks, measures and dropped measures of all 32 switch settings x 7
  `SITE_MEASURES` equal those of the equivalent list; no setting other than the five switches was removed or has another default; the command line
  as above; `_run()` with a stand-in for the HDF5 reader: `None` / `[]` read the run, write nothing and return 0, `["nrms"]` and `["distortion"]` go on to the
  measures, wrong values return 2; the sites map from EDI files (no DEM) is the same as that of the version before (tables byte for byte, PNG pixel for pixel).
  NOT run: real FEMTIC results, the maps of the results after the change, a DEM; the code of those parts is unchanged.
AI-generated; review before use.

## 2026-12-21 (later still)  Claude Sonnet 5.5 (Anthropic) -- PANEL_COLS_ADAPT: fewer columns for pages with few panels

Request: "if there are only less than the entered number of columns, the panels get wrong ... can you adapt the number of columns
to cases when there are less than PANEL_COLS?"

- Found: a page of fewer panels than `PANEL_COLS` already got fewer columns (`min(PANEL_COLS, n)`), and 1 to 5 panels with
  `PANEL_COLS = 3` gave correct figures in the tests (equal panels, nothing outside the figure, colour bar clear of the maps; tall and
  wide map boxes; with and without `PANEL_FIT` / `PANEL_SHARE_AXES`; the geological basemap with faults, markers and texts).
  What looks wrong is a short last row: 4 panels with 3 columns are 3 + 1, the panel above the lone one has no tick labels while
  the top right one has, and a blank cell is left. If something else was meant, a screenshot of that figure is needed.
- New setting `PANEL_COLS_ADAPT` (default `True`) and function `panel_grid(n, cols, adapt)`: the rows are those of `PANEL_COLS`
  columns, `ceil(n / cols)`; the columns are the fewest that hold n panels in that many rows, `ceil(n / rows)`.
  4 panels with `PANEL_COLS = 3` are 2 x 2, 6 with 4 are 3 x 2, 9 with 4 are 3 x 3; up to `PANEL_COLS` panels are one row of n, as before.
  5 and 7 panels with 3 columns stay 3 + 2 and 3 + 3 + 1. `PANEL_COLS_ADAPT = False`: `min(PANEL_COLS, n)` columns as before.
- Changes figures that had a short last row (the number of columns, hence the figure width); nothing else. The tables and the
  messages do not change. The sites map has one panel and is not affected (byte-identical to the version before, with a profile).
AI-generated; review before use.

## 2026-12-21 (later)  Claude Sonnet 5.5 (Anthropic) -- LINES: the Vuache fault and the two range faults as continuous lines

Request: "Back to the digitized maps. Can this be improved? Here we are only interested in the Vuache Fault (striking
approx. NW-SE) and the two faults north of the mountain ranges, which seem to be broken. The small ones are not relevant here."

- The default `LINES` entry now reads `faults_main.gmt` (new, made by `annecy_faults_trace.py`): the Vuache fault, and the
  two faults on the NW side of the two green ranges, each one polyline, with the two range faults joined to the Vuache fault.
  The minor faults are not in it. The earlier file `faults_dashed.gmt` (every dashed line found automatically) stays
  as a commented alternative. Only the comment above `LINES` and the `LINES` entry changed in the script; the data are in the files,
  not in the script.
- `OVERLAY_CUT_MARGIN_KM` (default 1 km) still cuts lines 1 km inside the map box; with `None` they are drawn to the frame.
AI-generated; review before use.

## 2026-12-21  Claude Sonnet 5.5 (Anthropic) -- TEXTS (rotated text on the maps) and `panels` (overlays on some panels only)

Request: "To make the basemaps (nearly) perfect: (1) add a block for overlaying text (possibly rotated), same scheme as
markers. (2) allow to optionally add features like markers etc only to the first subplot, not all."

- New setting `TEXTS`, a list of dicts like `MARKERS`: one text (`text` + `at`), a group of texts of one style
  (`points = [(a, b, "text"), (a, b, "text", rotation)]`) or a `file` (the file readers of the markers; the name is the
  text). `coords` = `"lonlat"`, `"latlon"`, `"utm"`, `"model"` as for markers (km in the settings for `"utm"` / `"model"`).
  Style keys, each with a setting `TEXT_*` as default: `rotation` (`rot`; degrees counter-clockwise on the figure, about
  the position), `ha`, `va`, `fontsize` (`size`), `fontweight` (`weight`), `fontstyle`, `color` (`c`), `alpha`, `zorder`,
  `halo`, `halo_color`, `halo_width`, `box_color`, `box_alpha`. Texts are drawn above the markers (`TEXT_ZORDER = 6.6`).
  A text with its anchor outside the map is not drawn and is named in a warning. No `MAP_INCLUDE_TEXTS`, no table, no
  command line option, no legend entry.
- New key `panels` for every entry of `PROFILES`, `LINES`, `MARKERS` and `TEXTS`, default from the new settings
  `PROFILE_PANELS`, `LINE_PANELS`, `MARKER_PANELS`, `TEXT_PANELS` (`"all"`): `"all"`, `"first"`, `"last"`, a number
  (1 = first, -1 = last), or a list. `draw_overlays()` and `draw_panel()` have the new arguments `panel` (0 = first) and
  `n_panels` (defaults 0 and 1: nothing changes for a caller that does not pass them); `plot_page()` passes `panel=k`,
  `n_panels=n`. The legend (first panel) lists only what is drawn in the first panel (`overlay_handles(..., panel, n_panels)`).
- `MARKER_HALO` is `False` (the user's setting) and the readme says so; `TEXT_HALO` is `False` too.
- `--no-overlays` also empties `TEXTS`.
- Tests: same place in four coordinate systems gives the same anchor (2e-6 m); text, CSV file, rotation, `ha` / `va`,
  halo and box drawn on the sites map; 38 cases of wrong settings and files; `panels` through `plot_page()` with synthetic
  pages of 3 and 4 panels (markers, texts, profiles, lines; first / last / numbers / lists; per entry and by the PANELS
  settings; legend); the earlier marker tests; with no markers, texts and lines the sites map and the tables of the new
  script are byte-identical to the version before.
- Not tested: the real run with FEMTIC results (`plot_page()` is called there with the two new arguments; it was called
  directly with synthetic pages instead).
AI-generated; review before use.

## 2026-12-20 (later)  Claude Sonnet 5.5 (Anthropic) -- MARKERS: the boreholes SV 108 / SV 109 and Epagny

Request: "From the borehole plots collect Epagny, SV 108/109 and add into the Markers section."

- `MARKERS` now holds two groups, taken from `femtic_ens_plot_bh.py` (`MOD_BH`; the same positions are in
  `femtic_mod_plot_bh.py`, and the Epagny epicentre in the slice scripts): "Boreholes" = SV 108 (lon 6.053423, lat 45.92574)
  and SV 109 (lon 6.05340119, lat 45.940467), black squares; "Epagny 1996 earthquake (2 +- 1 km deep)" = the epicentre
  (lon 6.0883, lat 45.9383), gold star. Epagny is an epicentre, not a borehole, so it is its own group.
- The borehole scripts write these positions as `x=(6.053423, "latlon"), y=(45.92574, "latlon")`; there the tag only says
  "degrees" and x is the longitude (see their docstring). In `MARKERS`, `"latlon"` means (lat, lon) pairs, so the entries
  use `coords="lonlat"`. Checked: the values read back from `femtic_ens_plot_bh.py` are the ones in the entries, and they
  lie west of Annecy in the Vuache area, where lon ~6.05 and lat ~45.93 are right.
AI-generated; review before use.

## 2026-12-20  Claude Sonnet 5.5 (Anthropic) -- markers (MARKERS): boreholes, warm springs, ...

Request: "add markers (e.g. for boreholes, warm springs), coordinates in model/utm/latlon, marker properties
configurable (all in dict)." The faults of the Annecy area stay what they were: `LINES` reads
`faults_dashed.gmt` from a file (no coordinates in the script).

- New setting `MARKERS`: a list of dicts like `PROFILES` / `LINES`, one dict per group of points with one symbol and one
  legend entry. Keys: `label`, `points` = `[(a, b), (a, b, "name")]` or `file` (text / CSV `a b [name]`, GeoJSON
  Point / MultiPoint), `coords` = `"lonlat"`, `"latlon"`, `"utm"`, `"model"` (km in the settings for `"utm"` / `"model"`,
  m in a text file: as for `PROFILES` / `LINES`), and the style: `marker`, `markersize` (`ms`), `color`, `edgecolor`,
  `edge_lw`, `alpha`, `zorder`, `names`, `fontsize`, `fontweight`, `text_color`, `text_offset`, `halo`, `halo_color`,
  `halo_width`. A key that is not given takes the setting `MARKER_SYMBOL`, `MARKER_SIZE`, `MARKER_COLOR`,
  `MARKER_EDGECOLOR`, `MARKER_EDGE_LW`, `MARKER_ALPHA`, `MARKER_ZORDER`, `MARKER_NAMES`, `MARKER_FONTSIZE`,
  `MARKER_FONTWEIGHT`, `MARKER_TEXT_COLOR`, `MARKER_TEXT_OFFSET`, `MARKER_HALO`, `MARKER_HALO_COLOR`,
  `MARKER_HALO_WIDTH`. New setting `MAP_INCLUDE_MARKERS` (default `False`): the map box includes the markers.
- Drawn in every map (`draw_overlays` -> `draw_markers`) above the sites, legend entries after the lines; unfilled
  symbols (`"x"`, `"+"`) are drawn in `color`; the name of a point beside it (`text_offset`, white halo).
- Checked in `check_overlay_specs` / `check_appearance` before anything is read (unknown key, both / neither of `points` and
  `file`, a point that is not `(a, b[, "name"])`, not finite numbers, km that look like metres, colour, symbol, size,
  opacity, offset); a group that cannot be made is a warning (`OVERLAY_STRICT`: stop). Points outside the map: a warning
  with the names of up to five (`marker_report`), a group completely outside like a line (`outside_hints`, with the
  note on exchanged lon / lat).
- New table `<OUTPUT_BASENAME>_markers.csv` (group, name, lon, lat, easting_m, northing_m, model_x_m, model_y_m) and a
  line per group in the summary. Command line: `--marker FILE` (lon / lat file, repeatable); `--no-overlays` also empties
  `MARKERS`.
- Bug that this showed: in the map of the sites (`ACTIVATE_SITES`) `coords = "model"` never worked (profiles and lines
  included), because the frame and shift of the assignment of the site ids were not passed on. `read_sites_of_runs`
  has the new keyword `with_stats` (default `False`: the return value is the same two-tuple as before) and
  `run_sites` passes the statistics of the first run used to `make_geo`.
- Test (the script through `main()`, with the readers stubbed and 18 synthetic sites with UTM columns): the same three places
  given as lonlat, latlon, utm (km) and model (km) give the same row of `_markers.csv` (lon / lat to 1e-6 degree, UTM and
  model x / y equal); files (text with header, `;`-separated CSV in UTM m, GeoJSON with Point and MultiPoint); 29 cases of
  errors and warnings; the map on `annecy_geol50.tif` with the faults. Not tested: a run with real FEMTIC results (the
  edit of that path is the same as that of the map of the sites, but it was not run).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- helpers moved to util and femtic_misfit

Request: "afterwards go through plot_sitemap, and check which reusable helper functions can be taken from/put to modules (probably femtic or util) an imported from there." (carried out for the part of the report `femtic_plot_sitemap_helpers.md` that needs no decision.)

No change in what the script does: the figures, tables and messages of 37 runs are identical to those before
(pixel for pixel), and the 13 test suites pass (576 checks). The script is 938 lines shorter (7414 to 6476).

- To `util` (new there, see `util_changelog.md`): `read_text_polylines`, `read_geojson_polylines`,
  `read_kml_polylines`, `read_geometry_file`, `clip_polyline`, `clip_polygon`; the GeoTIFF reader (`read_geotiff_image`,
  `image_for_map`, `geotiff_georef` and their private parts); `settle_layout`, `layout_pass`, `save_figure`,
  `wrap_credit`, `missing_fonts`, `nice_length`, `make_norm`, and `add_colorbar` as `add_sized_colorbar` (both with
  `say=` in place of the script's `_say`).
- To `femtic_misfit` (new there, see `femtic_misfit_changelog.md`): `find_site_dat`, `spread_colocated`, `assign_sites`,
  `row_residuals`, `nrms_pooled`, `nrms_per_site`.
- Replaced by what the modules have: `_case_name` by `femtic_misfit.display_name`; `decade_bands` is now a call of
  `femtic_misfit.select_bands` (new keyword `label`; the labels stay "100 - 1000 s"); the private
  `fm._NO_STATION_POSITION` is not used any more.
- The names are imported into the script (`from util import ...`, `from femtic_misfit import ...`), so
  `femtic_plot_sitemap.make_norm` and the others still work from outside.
- Needs the `util.py` and `femtic_misfit.py` of this delivery (`py4mt_sitemap_helpers_2026-12-19.zip`): with the
  modules of the tarball the import fails.
- Not moved (they need a decision, see `femtic_plot_sitemap_helpers.md`): the phase tensor functions (dimens has
  private ones), the UTM functions (util's take scalars only), the site.dat reader, `circular_mean`, `ellipse_polygons`,
  `anchor` / `resolve_work_dir`.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- a georeferenced GeoTIFF as basemap (BASEMAP_IMAGE)

Request: "as an option, allow this kind of geotiff as basemap." (annecy_geol50.tif, made with gdal.Translate from the
BRGM WMS layer SCAN_H_GEOL50, EPSG:4326, 2100 x 1500 RGB pixels.)

- New settings: `BASEMAP_IMAGE` (path, `None` = the DEM relief as before), `BASEMAP_IMAGE_ALPHA` (1.0),
  `BASEMAP_IMAGE_DEM` (False: the DEM below the image), `BASEMAP_IMAGE_MAX_PIXELS` (1600), `BASEMAP_IMAGE_CREDIT`
  (None); command line `--basemap-image FILE` (`none` replaces a set image). Validated at the start (rc 2): file
  exists and is a .tif / .tiff, alpha 0 .. 1, the DEM below needs a `DEM_SOURCE`.
- The image replaces the relief; the DEM is then not loaded (no download, no DEM credit). Credits: the DEM credit
  (if the DEM is shown) and `BASEMAP_IMAGE_CREDIT`, joined by "; ".
- Reading: the georeferencing (pixel size, corner, EPSG code, point or area pixels, ModelTransformation without
  rotation) is read from the GeoTIFF tags with `tifffile`, or Pillow if tifffile is missing or cannot decode the file;
  no GDAL / rasterio. Grey, palette, RGB, RGBA, 8 and 16 bit, planar, tiled / deflate. A rotated, south-up or
  control-point image, no or no EPSG coordinate system, and a one-band image of numbers (elevation: points to
  `DEM_FILE`) are refused with a message.
- A geographic coordinate system is used as it is; a projected one is warped to lon / lat with pyproj (nearest
  for palette images, else bilinear weighted by the alpha). Only the part of the map (+ 2 pixels) is used and reduced
  to at most `BASEMAP_IMAGE_MAX_PIXELS` per side (block mean, then bilinear; palette images keep their colours).
- Failures do not stop a run: an unreadable image, a missing pyproj or an image that does not cover the map is a
  warning and the maps have no basemap; a partial cover (< 98 %) is said.
- Code: `read_geotiff_image`, `geotiff_georef`, `image_for_map`, `load_image_basemap`; `load_basemap` serves the
  sites map and (new: it replaced the inline copy in the main run) all other maps, with the same messages as before;
  `draw_panel` draws through the new `_draw_relief`.
- Tested (`test_image.py`, 154 checks): the user's file (georeferencing, cut-out 1 : 1, the white lake at Lake
  Annecy), every pixel kind with tifffile and with Pillow, georeferencing variants and refusals, windows and
  reduction (orientation, alpha, palette), the projected case with a fake pyproj on the script's own UTM (colour of
  every sampled pixel at its lon / lat), drawing in lat/lon and km, alpha and DEM below, settings, `load_basemap`,
  whole runs (nRMS and sites maps, km), warnings, the command line; the figures of a run without image are
  identical to those before this change (pixel for pixel), and so are the DEM warnings and the DEM_STRICT message.
- Not run: the real pyproj (a fake built on the script's UTM functions was used for the projected case), rasterio,
  a real WMS download, an image in a projected system from a real file, a very large image.
- Also delivered: `femtic_plot_sitemap_helpers.md`, a report on which helpers of the script duplicate functions of
  the modules (import instead) and which could move to a module. No code was moved.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- site names in upper or lower case (SITE_LABEL_CASE)

Request: "add name uppercase/lowercase to read_site_dat options"

- `read_site_dat(path)` has no options (it returns the names as written in site.dat), so this is made an option of
  the site labels, next to `SITE_LABEL_SUB` and `SITE_LABEL_SLICE`: new setting `SITE_LABEL_CASE`, default `None`
  (as written), `"upper"` (`ANN01`) or `"lower"` (`ann01`; the word in any case, spaces around are ignored). Other
  values are refused at the start (ValueError, return code 2).
- Order: `SITE_LABEL_SUB`, then `SITE_LABEL_SLICE` (so patterns see the name as written), then the case. A label
  that the first two leave empty keeps the full name, in the case asked for.
- Like the other label settings it can be set per plot in `LABEL_BY_BLOCK` (`"sites": dict(SITE_LABEL_CASE="upper")`)
  and wins over the global setting and over the command line; new command line option `--label-case upper|lower|none`
  (`none` replaces a set `SITE_LABEL_CASE`).
- Two names that differ only in their case (`Ann01`, `ann01`) get one label; the warning about labels that are no
  longer unique says so and names `SITE_LABEL_CASE`. Without the option the warnings are worded as before.
- The labels on the maps only: the tables, the profile tables and every identifier keep the names as written in
  site.dat. If you meant the names everywhere (tables and matching by name included), that is a change of
  `read_site_dat`'s result and not made here: say so.
- Tested (`test_label_case.py`, 36 checks): upper, lower, any case of the word, the order with `SITE_LABEL_SUB` and
  `SITE_LABEL_SLICE`, the empty label, the warning (once, with and without the option), six wrong values and a wrong
  value in `LABEL_BY_BLOCK` (rc 2), the sites map, the nRMS maps and the dimensionality maps with different cases per
  plot, global setting against block, the tables unchanged, the command line (also `none`, and a wrong choice).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- the figures in Spyder (SHOW_BACKEND)

Request: "I would like to see them in spyder" and, a minute later, "all other plot windows are not useful."
(read as: the figures belong on Spyder's Plots pane, not in separate windows; if only some of the figures were
meant, say which.)

- In IPython (Spyder, Jupyter) `SHOW = True` now switches the console to the `inline` backend (`%matplotlib
  inline`) before the first figure, whatever backend it had (also Agg, or a Qt backend with windows). The figures
  appear on the Plots pane after they are saved. Outside IPython nothing changes from the previous entry (the
  backend in use, else the GUI backends in turn, else the note).
- New setting `SHOW_BACKEND`, default `None` = the automatic choice above. `"qt"`, `"tk"`, `"macosx"`, `"gtk3"`,
  `"gtk4"`, `"wx"` (IPython's names; `%matplotlib <name>`) or a matplotlib name (`"QtAgg"`, ...) for windows;
  `"inline"` for the Plots pane. A name that cannot be used gives one warning and the automatic choice; a value
  that is not None or a text is refused at the start (rc 2).
- The version of the previous entry left Agg behind after a run with `SHOW = False` in the same console
  (`matplotlib.use("Agg")` stays), so that the next run with `SHOW = True` could find Agg. This is probably what
  you saw in Spyder. Now `run()` gives the console its backend back after a `SHOW = False` run (IPython only).
- Figures that were shown in a window backend that does not wait (`SHOW_BACKEND = "qt"` in Spyder) are no longer
  closed by the script right after `show()`; they stay open (inline destroys its own). In a terminal, where
  `show()` waits, they are closed as before.
- The inline backend of IPython sets a transparent figure face while a script runs; the PNG files were then saved
  with a transparent background (checked with the rc values: corner alpha 0 in the version before, 255 now).
  `save_figure` now writes a white face when the figure face is transparent and `savefig.facecolor` is "auto";
  normal runs are unchanged.
- Tested (`test_spyder.py`, 35 checks) with a fake IPython shell and fake inline and window backends: console
  with Agg, with a window backend and with inline; `SHOW_BACKEND = "qt"` (windows stay open); an unusable name;
  `SHOW = False` keeps the backend of the console, a later `SHOW = True` shows; a terminal with a waiting and a
  non-waiting window backend and with Agg; sites map alone and with the nRMS maps; the transparent face; wrong
  and good values of `SHOW_BACKEND`. NOT run: real IPython, Spyder, matplotlib's own inline backend (not installed
  here, no network), or a real window. How the Plots pane shows the figures (size, resolution) is Spyder's setting.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- SHOW = True without a GUI backend

Request (the console text after a run with `SHOW = True`): "UserWarning: FigureCanvasAgg is non-interactive, and
thus cannot be shown  plt.show()"

- Cause: with `SHOW = True` the script left matplotlib's backend as it was. When matplotlib finds no GUI toolkit
  it falls back to Agg (and `MPLBACKEND` or matplotlibrc can set Agg), and `plt.show()` on Agg warns when a
  display is set. The script itself only sets Agg for `SHOW = False`.
- Now, for `SHOW = True`, `prepare_display()` runs before the first figure: a backend that can open windows is
  kept; otherwise `QtAgg`, `TkAgg`, `GTK4Agg`, `GTK3Agg`, `WXAgg`, `MacOSX` are tried in turn (before the first
  figure, since switching the backend closes open figures). If none loads there is one note ("NOTE: SHOW = True,
  but the matplotlib backend 'agg' cannot open windows ... the figures are saved, not shown. Install PyQt6 or
  tkinter, or set MPLBACKEND ...") and no `plt.show()`; the files are saved as always. `show_figures()` replaces
  the two `plt.show()` calls (it also covers `run_sites` called on its own). `SHOW = False` is unchanged.
- If you want the windows: install a GUI toolkit in the environment that runs the script (`PyQt6` or `tkinter`)
  and make sure `MPLBACKEND` is not set to Agg; the script then finds it. If you only want the files, set
  `SHOW = False`.
- Tested (`test_show.py`, 19 checks): without a GUI backend (Agg) one note, no warning (also with `DISPLAY` set and
  matplotlib's own show, which gave the warning in the version before), the files are saved, the six GUI backends
  tried in order, for the maps, the sites map alone and both; `SHOW = False` tries nothing; a simulated TkAgg is
  found after QtAgg fails and the figures are shown; a backend that is interactive already (QtAgg, inline) is kept
  and shown; PDF, SVG, Cairo count as non-interactive. NOT run: a real GUI backend (no display or toolkit
  in the test environment), so that the windows really open is not tested.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- text of the panel titles (PANEL_TITLE); settings of your file

Request: "make the text configurable, for example a template like `TITLE` has with `{band}`, `{comp}`,
`{nrms}`, `{n}`, or an option to drop the second line. Dropping that line would also make narrow maps
tighter, since it is the long one that sets the gap there. current behavior as default. you can now take
the other settings from the just uploaded."

- New setting `PANEL_TITLE`, default `"auto"` = the two lines as before (`<band> | <comp>` or the
  `head` of the selection; the global value of the measure and `n`, for an ensemble with its statistic
  and `M`). `None` / `""`: no panel titles. Or a template for `str.format` with the fields `{band}`,
  `{comp}`, `{head}` (first line of "auto"), `{sub}` (second line), `{nrms}`, `{n}`, `{M}`, `{stat}`,
  `{measure}`, `{value}`; `\n` is a new line, format codes work (`{nrms:.2f}`). It holds for every block
  (nRMS and the other fit measures, distortion, dimensionality, phase tensor ellipses). Command line:
  `--panel-title TEXT` (`\n` becomes a new line; `''` for none). A template with an unknown field or a
  wrong format code is refused at the start (ValueError, return code 2, the fields are listed).
- The title text was built inside `plot_page`; it is now `panel_title()` (fields: `panel_title_fields()`,
  check: `check_panel_title()`). `"auto"` gives exactly the earlier strings (compared with the earlier code
  for six kinds of selections).
- Dropping the second line does shrink the gap of narrow maps (synthetic ensemble, two panels, figure height
  4.9 in): box 0.08 x 0.14 degrees 1.24 -> 0.28 in; box 0.05 x 0.14 degrees 1.80 -> 0.13 in; the default
  extent keeps 0.15 in. The height of the figure stays that of `PANEL_SIZE`, so the space is shared by a
  narrower figure (tall: 5.94 -> 5.65 in) and larger maps; for a map that is not narrow the figure becomes
  wider (9.64 -> 9.97 in with `"{head}"`, 10.43 in without titles) because the maps grow into the free height.
  Nothing reaches out of the figure and the titles do not touch (checked for all three texts).
- Settings of your file `ba381395-femtic_plot_sitemap.py` taken over (14 values, nothing else of your file;
  the code of this script is kept, with `PANEL_FIT`, `LABEL_BY_BLOCK` over the command line options and
  `NRMS_FILE_TAG`): `ACTIVATE_SITES`, `ACTIVATE_DISTORTION`, `ACTIVATE_WALDIM`, `ACTIVATE_PT` = `True`;
  `COMPONENTS = ["Z", "T"]`; `SITE_SIZE = 50.0`; `SITE_LABELS = False`; `SITE_LABEL_SLICE = (0, -3)`;
  `LABEL_BY_BLOCK = {"sites": dict(SITE_LABELS=True, LABEL_FONTSIZE=8, LABEL_COLOR="navy")}`;
  `LABEL_FONTSIZE = 4.0`; `PANEL_COLS = 3`; `TITLE = ""`; `SHOW = True`; `OUTPUT_FORMATS = ["pdf"]`. The other
  settings of your file were the same as in this script. These are changes of the delivered CONFIG, not of the
  code: with the earlier values the script behaves as before.
- Tested: `test_paneltitle.py` (70 checks: `"auto"` against the earlier code for single run, ensemble, other fit
  measure and phase tensor selections; templates and fields; nine wrong templates (rc 2); runs on the synthetic
  ensemble; the command line; the gaps of tall and narrow maps). `test_ported.py` (27 checks): the 14 values,
  and a run with the values as shipped (PDF only, sites map with the names in navy size 8 cut by the last three
  characters, nRMS maps without names, one row of panels with `PANEL_COLS = 3`, no figure title). The older suites
  (test_activate 60, test_labels 48, test_label_style 17, test_cli 15, test_fit 50, test_label_blocks 30,
  test_filetag 15) run on the values of the version before your file (set in the test harness), since several
  of them look for the old defaults (blocks off, names on, two columns, PNG).
- NOT run: real HDF5 results and a real DEM; `ACTIVATE_DISTORTION = True` on data with a `/distortion` group (the
  stand-in has none: the script warns and makes no distortion map, the rest is made); `SHOW = True` in an
  interactive session (not tested: the runs here are headless). Titles of the dimensionality and phase tensor
  maps were compared as strings, not drawn with real data.
- Behaviour changes with your settings: all blocks are on, so one run makes the sites map, the nRMS maps, the
  distortion map (if the data have it), the dimensionality maps and the phase tensor maps; the output is PDF
  only; the figure windows open (`SHOW = True`).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- name of the nRMS maps in the file name (NRMS_FILE_TAG)

Request: "Where does the b00 in the nrms filenane come from? should be something like  misfit."

- `b00` is the page tag of `build_pages`: `b` + the number of the frequency band (`PAGE_BY = "band"`;
  0 = the first band of `BANDS`) + the band label; for `PAGE_BY = "component"` it is `c00_all`, `c01_T`,
  for `"all"` just `all`. The nRMS maps were the only maps without the name of the measure in the
  file name (`femtic_sitemap_b00_all_bands.png` against `femtic_sitemap_r_mae_b00_all_bands.png`).
- New setting `NRMS_FILE_TAG`, default `"misfit"`: `femtic_sitemap_misfit_b00_all_bands.png`. `""` or
  `None` gives the earlier names. Checked at the start (letters, digits, `_ . -`; not the name of another
  fit measure, whose files would then clash; ValueError, rc 2). The tables keep `_nrms.csv`, `_n.csv`;
  the maps of the other measures keep their names.
- Behaviour change: the default names of the nRMS maps are new; scripts that pick up
  `femtic_sitemap_b00_*.png` need the tag (or `NRMS_FILE_TAG = ""`).
- Tested (15 checks): the default name, the other fit measure and the tables unchanged, `""` / `None` /
  `"nrms"`, the three kinds of pages, bands "decades", with the sites map, five wrong values (rc 2). The
  checks of the other suites that look for the file name use the new name; the comparison with the
  original script's results (identical) uses `NRMS_FILE_TAG = ""`.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- labels of each plot (LABEL_BY_BLOCK)

Request: "Each activated plot should have a distinct LABEL command." Read as: each activated block
(sites, nrms, distortion, waldim, pt) can have its own site-label settings.

- New setting `LABEL_BY_BLOCK` = `{block: {setting: value}}`; blocks as in `ACTIVATE_*`; the settings
  a block may change: `SITE_LABELS`, `SITE_LABEL_SUB`, `SITE_LABEL_SLICE`, `LABEL_FONTSIZE`,
  `LABEL_FONTWEIGHT`, `LABEL_COLOR`. What a block does not name comes from the setting of the same
  name; default `{}` = no change. `block_cfg()` merges them at the start of `plot_page` and
  `draw_sites_map`; `check_label_blocks()` checks the dict and its values (ValueError, rc 2, the
  message names `LABEL_BY_BLOCK[block]`).
- `measure_block()` now maps the fill quantities of the phase tensor maps ("pt:phimin", ...) to the
  block "pt" (they fell through to "nrms"; found by the tests).
- Command line: `--label-slice`, `--label-sub`, `--label-fontsize`, `--label-color` replace the global
  setting only; `LABEL_BY_BLOCK` wins over them for the plots it names (user, 2026-12-19, after the
  first version, where the command line won: "BLOCK setting should overrule"). No command line
  option per block.
- The warning about a label colour equal to `MAP_HALO_COLOR` is made per plot, once, and names the plot
  if it comes from `LABEL_BY_BLOCK`.
- Tested (stand-ins as before; 30 checks): sites map and nRMS maps with different size, colour and
  cut at the same time; a block that names only one setting; `SITE_LABELS` of a block against the global switch, both ways (a block `True` over a global
  `False` and the reverse; sites of the runs, sites from EDI files, nRMS maps), `SITE_LABELS = False` for the
  phase tensor maps only (waldim keeps its names, in its own colour); blocks that are off; the
  empty default; ten kinds of wrong values (rc 2); the halo warning; the command line against a
  `LABEL_BY_BLOCK` (the block wins where it names a setting, the option holds elsewhere). NOT run: the block ACTIVATE_DISTORTION (the stand-in cannot read /distortion;
  it uses the same code path as nrms).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- tighter pages (PANEL_FIT, PANEL_SHARE_AXES)

Request: "there's a lot of free space between plots..can this be made more tight?" and the remark
"I guess the white space is related to the title (or titles)".

Causes found (synthetic maps; the gap between two maps of the default shape was 0.87 inch):
1. every panel repeated its tick labels and axis titles;
2. a map of fixed aspect ratio fills its cell in one direction only, and `fig.colorbar` anchors the
   panels to the side of the bar, so the blank strip of the cell ended up between the maps;
3. the titles: yes for narrow maps. The long second title line (about 2.8 inch) is wider than a
   map that is narrower than that; the cell then had to be as wide as the title. For maps of
   the shape of `PANEL_SIZE` the titles are not the cause;
4. found on the way, in the original script as well: the layout was not final when the figure was
   saved (one constrained-layout pass), so the longitude title could touch or pass the edge of the
   PNG (0 px margin).

Changes:
- `PANEL_SHARE_AXES` (True): with several panels the tick labels and axis titles only on the left
  column and the bottom row (a panel with none below keeps its longitude labels).
- `PANEL_FIT` (True): `fit_to_maps()` sizes the figure to its maps; `PANEL_SIZE` is the starting
  size. Compressed constrained layout (matplotlib >= 3.6; if it cannot be set, the layout stays as it
  was); the margins that texts, gaps and colour bar need are measured with the aspect set free, each
  panel gets the largest box of its map, then what reaches out of the figure makes the figure
  larger, titles of neighbouring panels that would touch (less than 0.1 inch) widen the gap
  (kept in inch when the figure is resized), and margins that are larger than needed are cut off if
  the figure is still clean. A panel title wider than a narrow map still sets the gap (no wrapping).
- `settle_layout()` runs the layout until the axes no longer move; it is called before saving and
  in the fit of the colour bar to `CBAR_LENGTH` / `CBAR_WIDTH` (without it the saved bar was
  4.58 cm instead of the asked 5.0 cm in the test).
- The sites map (`draw_sites_map`) is fitted the same way.
- Both settings are checked (True / False, else rc 2). Behaviour change: the default figures have
  other sizes and the inner panels have no axis labels. `PANEL_FIT = False` and `PANEL_SHARE_AXES =
  False` restore the old geometry (the layout is still settled before saving).

Figure size (width x height in inch) and gap between the maps, old -> new, synthetic maps:

| map | pages (2 panels) | sites map |
|---|---|---|
| default (box 3.9 x 3.8) | 10.60 x 4.90 -> 9.63 x 4.90; gap 0.87 -> 0.15 | 5.2 x 4.9 -> 4.91 x 4.9 |
| tall (1.5 x 3.8) | 10.60 x 4.90 -> 5.99 x 4.90 | 5.2 x 4.9 -> 2.3 x 4.56 |
| wide (4.4 x 0.8) | 10.60 x 4.90 -> 10.60 x 2.11 | 5.2 x 4.9 -> 5.2 x 1.72 |
| square | 10.60 x 4.90 -> 9.92 x 4.90 | 5.2 x 4.9 -> 5.02 x 4.9 |

- Tested (50 checks, `matplotlib 3.11.2`): the sizes above (not larger than before, tall and wide much
  smaller); no text outside the figure (tight bounding box) and at least 2 px free at the edge of
  the PNG; titles apart; which panels carry axis labels (3 panels in 2 columns, one column, one
  panel); the gap at least halved; colour bar at the right, left, top, bottom; `CBAR_LENGTH` =
  5 cm and `CBAR_WIDTH` held; the sites map; the waldim and pt pages; wrong settings (rc 2); six
  pages of one run have one size. The earlier 140 checks
  ran again: with the two settings off and without the settled layout the results are identical
  to the original script's (tables byte for byte, PNG pixel for pixel). Looked at: default, tall and
  wide figures.
- NOT tested: real data, a real DEM, the shapes of the maps of the real runs, other matplotlib
  versions (compressed layout needs 3.6), a horizontal colour bar below many rows of panels.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- size and colour of the site names

Request: "sitename fontsize, color".

- The size and the weight of the site names were already settings (`LABEL_FONTSIZE`,
  `LABEL_FONTWEIGHT`); not duplicated. New: `LABEL_COLOR` (any matplotlib colour; default None =
  matplotlib's text colour, so the default figures do not change). Command line
  `--label-fontsize PT` and `--label-color COLOR`. The comment of `SITE_LABELS` points to the three
  settings.
- `LABEL_COLOR` is checked by `check_appearance` (a wrong colour: ValueError, return code 2;
  `LABEL_FONTSIZE` was checked already). With `MAP_HALO` the names have an outline of
  `MAP_HALO_COLOR`: a warning if that is the colour of the names (they could not be read).
- Applies to every map (nRMS and the other measures, ellipses, sites map). Profile and line texts
  are not changed (they have their own `text_color`).
- Tested (stand-ins as before): the font size, colour and weight that matplotlib is given on the sites
  map and the nRMS maps, defaults (size 6, no colour passed), wrong colours and sizes, the halo
  warning (same colour, different colours, no halo), `SITE_LABELS = False`, the command line
  (also a bad size, a bad colour, a negative size). 17 checks; the earlier 123 checks and the
  comparison with the results of the version before the changes (identical) were run again.
  Looked at: the sites map with white names of 9.5 pt (low contrast on the pale relief, as
  expected; `MAP_HALO` with a dark `MAP_HALO_COLOR` helps).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- parts of the site names as labels

Request: "Allow optional parts of sitename string: e.g without last three chars, or similar".

- New settings `SITE_LABEL_SUB` (None, or `(pattern, replacement)` of `re.sub`) and
  `SITE_LABEL_SLICE` (None, or `(start, stop)` as in Python, `None` = open end; `(0, -3)` = without
  the last three characters). The regular expression is applied first, then the slice. Command line
  `--label-slice START STOP` (`none` = open end) and `--label-sub PATTERN REPL`.
- Only the labels written next to the icons change (`draw_panel`, so every map: nRMS and the other
  measures, ellipses, sites map). The tables, the profile tables and the messages keep the full
  names, which are the identifiers. Default (both None): no change.
- A name of which nothing is left keeps its full name (a warning, once, counts them). If different
  names get the same label, a warning (once) lists some of them.
- New functions `check_label_settings` (called by `check_settings`; wrong settings give a
  ValueError, return code 2), `label_text`, `label_texts`. `run()` now clears the set of the
  messages that are said once (`_SAID`) at its start, as its comment says it does; before, a
  message was said once per process.
- Docstring (usage, notice), readme (section "Site labels", settings table) updated.
- Tested (the stand-ins of the entry below): the cut for slices and patterns (open ends, numpy
  integers, groups in the replacement, SUB then SLICE, empty result), the two warnings (and that
  they come once), 10 wrong and 6 accepted settings, the labels given to matplotlib (a spy on
  `Axes.annotate`) on the sites map and on the nRMS maps (all panels), `SITE_LABELS = False`, the
  tables with full names, the command line (also the negative number in `--label-slice 0 -3`, bad
  values, bad regular expression). 48 checks; the other 75 checks and the comparison with the
  results of the version before the changes (identical) were run again. Looked at: the sites map
  with `SITE_LABEL_SLICE = (3, None)`.
- NOT tested: names with characters outside ASCII (the code does not treat them specially).
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- ACTIVATE_* switches, sites of the FEMTIC runs

Request: "SITES_FROM = None, that explains it. I interpreted the description otherwise. the
script could have taken the sites from any of the runs (e.g. best). I suggest you add a general
OPTION list [ACTIVATE_SITES, ACTIVATE_WALDIM, ACTIVATE....], which switches on the respective
blocks. This should be very near to the beginning."

Behaviour changes (read first):

- `SITES_FROM = None` no longer means "no sites map": with `ACTIVATE_SITES` it is the sites of
  the FEMTIC runs. A path or a list is as before (EDI files, collection).
- An entry of `SITE_MEASURES` whose block is switched off is not made (a note says so). With the
  defaults (`ACTIVATE_NRMS = True`, the others `False`) and `SITE_MEASURES = "nrms"` or a list of
  fit measures, the output is unchanged; `"dim"`, `"pt"` and `"distortion"` entries now need
  `ACTIVATE_WALDIM`, `ACTIVATE_PT`, `ACTIVATE_DISTORTION`.
- Command line: `--measures NAME ...` without `--activate` / `--sites-from` switches on exactly
  the blocks of the measures named; `--sites-from` works without a path; with paths it is
  refused together with `--stat`, `--measures`, `--dim-source`, `--runs`, `-i` (without
  paths only the first three) unless `--activate` is given.

Changes:

- Block of switches at the very start of the user configuration: `ACTIVATE_SITES` (False),
  `ACTIVATE_NRMS` (True), `ACTIVATE_DISTORTION`, `ACTIVATE_WALDIM`, `ACTIVATE_PT` (False).
  Command line `--activate sites nrms distortion waldim pt` (the blocks named on, the others off).
  New functions `measure_block`, `activated`, `active_measures` (the entries of `SITE_MEASURES`
  of the blocks that are on, plus the default measure of a measure block that is on and has no
  entry), `dropped_measures`, `check_activate_settings` (non-bool or nothing on: ValueError,
  return code 2). `load_member` and `member_selections` use `active_measures`.
- New setting `SITES_RUN` for `SITES_FROM = None`: `"first"` (default), `"best"` (smallest nRMS
  at `ITERATION`), `"all"` (union), a member name or a member number from 0. New functions
  `parse_sites_run`, `choose_sites_run`, `sites_run_label`, `read_sites_of_runs` (the
  `site.dat` entries that have data in the run; members, `site.dat`, `SITE_MATCH`,
  `DATATYPES` as for the maps of the results). `SITES_RUN` is checked before a member is read.
- The map of the sites is now `draw_sites_map` (taken out of `run_sites`, same drawing). `run()`
  makes it either alone (`run_sites`; only the sites, or EDI / collection sites with their own
  extent) or in the same run as the maps of the results, with their members, extent and DEM; the
  maps of the results are not changed by it. A named member that cannot be read gives a warning
  and no sites map there (an error if the sites map is alone).
- A note if `SITES_FROM` is set but `ACTIVATE_SITES` is False.
- Docstring, readme (sections "What is made" and "Sites", settings, output, limitations) and
  the usage lines are updated.
- Tested (synthetic ensembles of 3 members with 10 to 12 sites, a synthetic DEM file; the real
  py4mt modules `femtic_misfit`, `femtic`, `util`, `data_proc`, `dimens`; only the HDF5 reader
  and `pyproj` were stand-ins, as no h5py / pyproj is installed): the logic of the blocks and
  the command line (`--activate`, `--sites-from` with and without paths, `--measures`, the
  refused combinations), `SITES_RUN` = first / best / all / name / number alone and with the maps
  of the results (the same sites; "best" against `femtic_misfit.resolve_run`), unknown name,
  number out of range, an unreadable named member, no `site.dat`, nothing switched on, EDI sites
  with a profile and the nRMS maps, and the results mode against the version before the change:
  the tables are identical byte for byte and the PNG files pixel for pixel (19 files). 75 checks
  in all. `ACTIVATE_WALDIM` and `ACTIVATE_PT` ran on synthetic impedances. Looked at: the sites
  map of 10 sites from 3 members.
- NOT run: real HDF5 results files (h5py), a downloaded DEM, real EDI files and collections of
  `mt_data_processor.py`, the block `ACTIVATE_DISTORTION` (the stand-in reader could not read the
  `/distortion` group; the block stops with return code 1 and the message "no map" there), and
  the dimensionality or phase tensor maps on real data.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic) -- sites only (EDI directory or collection)

Request: "in _plot_sitemap: add functionality to simply plot sites from edi-dir, or
collection npz (see mt_data_processor)".

- New settings `SITES_FROM` (None = the maps of the results as before) and `SITES_COLOR`;
  command line `--sites-from PATH [PATH ...]` (refused together with `--runs`, `--stat`,
  `--measures`, `--dim-source`, `-i`). `settings()` anchors the paths at `WORK_DIR`;
  `check_sites_settings()` is called by `check_settings()`.
- `run()` hands over to the new `run_sites()` right after the settings check when
  `SITES_FROM` is set; nothing else in `run()` changed.
- New functions: `sites_files` (directory / file / glob pattern -> `.edi` and `.npz` files),
  `read_sites_from` (positions from the EDI headers via the `data_proc` header helpers, or from
  the records of a collection / a station file via `data_proc.load_list_of_dicts_npz` /
  `load_npz`; sites without a position, at 0 / 0 and repeats are left out with a warning;
  UTM easting / northing of the zone in the middle of the sites, as `make_geo` needs them for
  the `"utm"` coordinates of profiles and lines), `write_sites_table`, `sites_title`,
  `load_basemap` (the DEM steps of `run()`, for `run_sites`; `run()` keeps its own copy) and
  `run_sites`.
- `draw_panel` has the new keyword `fixed_color` (default None: no change); with it the
  sites with a value are filled icons of that colour.
- Outputs: `<OUTPUT_BASENAME>_sites.<fmt>`, `_sites.csv`, and with profiles `_profiles.csv` and
  `_profile_sites.csv` (no nRMS columns).
- Tested with synthetic EDI files (decimal and d:m:s positions, no position, 0 / 0, no
  elevation, a header line with "LAT" in a comment), a synthetic collection and station file
  (keys `lat` / `lon` and `lat_deg` / `lon_deg`, a record without name or position), a
  recursive glob, a synthetic DEM file, a lon / lat and a `"utm"` profile, `"model"` profile
  (skipped; error with `OVERLAY_STRICT`), box extent with sites outside, one site,
  `DEM_STRICT`, and bad settings. The AST of everything else in the script is unchanged.
  NOT run: the results mode after the change (no h5py here), real EDI files, a collection of
  `mt_data_processor.py` itself, a downloaded DEM.
- Docstring: a short paragraph, two usage lines and the test note; readme: section "Sites
  only", settings and output tables, quick start.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_plot_sitemap_readme.md`)

### Verification performed

**2026-12-05** (phase tensor ellipses): new test file `tests/test_sitemap_pt.py` (47
tests, all pass) on made-up impedances of 1-D, 2-D (strike 30 deg) and 3-D (skew
about 5 deg) sites, through a stand-in for `femtic.read_results_data`. Tensor and
azimuth against an SVD of Phi (random tensors, including det < 0); the ellipse
polygons against the image of the unit circle under Phi^-1 (exact, with the swap
of north and east), the lengths of the axes in km on a km and on a lon / lat map,
`PT_ROTATE_DEG`; the circular mean; the sign for exp(-i w t) data; the band averages
against `dimens.summarise_band`; the tensors of `PT` rows against those computed
from the `MT` rows (equal to 1e-10), `"auto"` with `PT` rows for some sites only,
incomplete and repeated rows; whole runs with every fill colour, `"obs"`, `"cal"`,
`"both"`, `PT_PAGE`, conjugated impedances with `"auto"` and a wrongly forced
convention, an ensemble with perturbed members (the warnings), `DATATYPES`, no `PT`
rows with `PT_SOURCE = "results"`, 17 wrong settings, the table values of the 1-D and 2-D
sites against their known band means, and a round tensor with cancelling azimuths.
Regression: the original script of the archive and this one were run on the same
made-up two-member ensemble with a profile and `SITE_MEASURES` `nrms`, `r_mae`,
`mean`, `ptdim`, `ptskew`, `ellipt`, `dim`: the 39 output files are identical (tables
byte by byte, PNG pixels) and so is the console text. Maps were looked at. **Not
tested**: a real results file, and any results file with `PT` rows (none was available;
`h5py` and `pyproj` were not installed, their imports in `util.py` were replaced by
stand-ins), so the component names, the units, the time convention and the sign of the
phase tensors of real FEMTIC output rest on the code of `femtic.py` and on the sign
check of `"auto"`; a DEM background with these maps; the `PT_SCALES` option beyond its
settings check. The earlier test files of this script were not available and have not
been run.

**2026-11-28 (b)** (dimensionality measures): 27 checks on made-up data (14 sites:
synthetic 1-D, 2-D, distorted 2-D and 3-D tensors and the four sample EDI files of
py4mt; two members) through a stand-in for `femtic.read_results_data`: sources
(results, EDI directory, EDI file, both sample collections, unmatched and missing
files), `DATATYPES` without MT, perturbed members, incomplete and repeated rows,
no MT data, settings errors, page options, titles, thresholds, colour bar places,
profile table, command line. Maps were looked at. For `SITE_MEASURES` without
these measures the outputs of three set-ups (47 files, console text) are identical
to those of the previous version (PNG pixels, other files byte by byte). The
earlier test files of this script were not available and have not been run. **Not
tested**: a real results file (`h5py` and `pyproj` not installed; `pyproj` and
`h5py` imports of `util.py` replaced by a stand-in), so the component names, the
units (Ohm) and the time convention of real FEMTIC output rest on the code of
`femtic.py`; a DEM background with these maps.

**2026-11-28** (halos off, measures, distortion strength): new test file
`test_femtic_plot_sitemap_measures.py` (90 tests) and the 816 tests of
`test_femtic_plot_sitemap.py` (two changed for the halo defaults); all pass on a
copy of the script with the run settings of the CONFIG block set back to their
defaults, on synthetic data. Every fit measure per site and global was compared
with a plain loop over the rows and independent formulas (`numpy`,
`scipy.stats`), the distortion strength with `numpy.linalg.norm`, the ensemble
statistics with `numpy`. Maps of a made-up ensemble were looked at. **Not
tested**: a real results file; the reading of a real `/distortion` group (`h5py`
not installed: stand-in with the documented fields) and a real
`distortion_iter<N>.dat`.

**2026-11-27** (`dem.py`, fonts, styles, cm sizes): the test file has 36 new tests
(own styles, fonts and panel size, the hints for overlays outside the map, the
module `dem.py`). All 816 tests pass on a copy of the script in which the run
settings of the CONFIG block that the tests depend on were set back to their
defaults (`WORK_DIR`, `RESULTS_PATH`, `RUN_PATHS`, `COMPONENTS`, `PROFILES`,
`PROFILE_MARK_SITES = True`, `DEM_STYLE`, `DEM_CREDIT`, `CMAP_NRMS`, `NRMS_VMIN`,
`NRMS_VMAX`, `CBAR_SHRINK`, `SITE_LABELS = False`, `OUTPUT_FORMATS = ["png"]`);
with other run values some tests fail. Maps with the Vuache profile, own styles
and other fonts were drawn from made-up data and looked at. `h5py`, `pyproj` and
`rasterio` were replaced by test stand-ins (not installed, no network). The
numbers below are those of the earlier versions.

What was checked, and how. `h5py` and `rasterio` were not available and there was
no network where the script was written.

- **Unit and run tests**: `scripts/general/test_femtic_plot_sitemap.py`, 779
  tests (about 75 s; the whole `scripts/general` suite: 1291 passed, 2 skipped, 112 s), on synthetic results files (the HDF5 reader replaced by a
  stand-in that returns the same structure) and synthetic tiles: names and URLs
  of tiles, the `.hgt` reader (both sizes, void values, the overlapping edge row
  and column), the mosaic and the cache, the download with a mocked `urlopen`
  (success, 403 / 404, other errors, `.part` files), DEM files, crop and
  thinning, hillshade, map extent and frames, colour scale, assignment of the
  sites (by position, by id, order, tolerance, HTF / NMT, co-located stations),
  bands and components against the engine, nRMS against a brute-force loop over
  all rows, drawing, pages, tables, settings, return codes and command line.
  Ensemble: the statistics against `numpy` (with missing values), the discovery of
  the members, every `ENS_STAT` through `run` against a brute-force nRMS of every
  member and site, the tables, `MEMBER_NRMS_MAX` (also: one member left, none left),
  unreadable members (also the first), members with other site ids, without a
  site or without a selection, messages printed once, titles, colour scales and
  colours of the icons, settings and command line.
  Profiles and lines: the UTM transform against an independent numerical meridian
  arc (agreement about 5e-11 m) and against the 100 real Krafla `site.dat` rows;
  the zone search, `"model"` coordinates in both frames; the readers (text, GeoJSON,
  KML, KMZ, with comments, holes, broken files); the projection of the sites on
  straight and bent profiles against a plain loop (along, offset, sign, ends,
  round joins); the swath (one patch, same pixel value in the overlap); ticks;
  the specs (every error path), drawing (z-order, styles, labels, rings,
  legend), the tables, the summary, the extent, `run` and the command line.
  DEM sources (2026-11-22): names, URLs and the notice of every source; the tile
  kind from the extension; the download into the cache (whole tile, `.part` file,
  403 / 404, other errors, a broken cached file loaded once more); the window
  reader against an analytic surface (window and margin, averaging to
  `DEM_MAX_PIXELS`, nodata, flipped axes, projected rasters through a stand-in
  `WarpedVRT`, rotated and south-up rasters refused); `merge_dems` (pixel sizes,
  first valid value wins, ocean boxes in whole pixels, so that the land pixels do
  not move); `load_dem_raster` (missing tiles, ocean fill, all tiles missing),
  files, settings, credit line and `run` with every source. `rasterio` is a
  stand-in in `sys.modules` (pickled rasters, a fake `urlopen` server).
- **Mutation testing**: about 70 hand-made changes of the main logic (comparison
  signs, constants, indices, ordering, dropped checks) and 106 of the ensemble
  code; every one that changes the behaviour is caught by a test (two of the 106
  are equivalent: a one-value std is NaN anyway, and all-missing columns are NaN
  anyway). For the profiles and lines 211 changes (UTM series and signs, zone
  search, readers, profile geometry, swath, projection, ticks, specs, drawing,
  tables, `run`, command line): 207 are caught; the last four have no effect on
  the result (the `%` comment test of the text reader, because a line that starts
  with `%` is no number anyway; the candidate zones taken from the extremes of
  the longitudes, which the mean +- 1 zone covers; the `min` in the tick position,
  which only removes a rounding error; `not overlays` against `overlays is None`
  with an empty dict). The 24 that survived the first round led to new tests.
  For the DEM code (2026-11-22) about 209 changes (tile names, URLs, kind of tile,
  cache and download, window and margin, averaging, nodata, warping, merging,
  ocean boxes, clipping, `load_dem_file`, settings, credit line, command line):
  about 205 are caught; the four that survive do not change the result (two
  latitude arguments of the window reader that only matter for rotated rasters,
  the order of two lookups in `load_dem_file`, a clip of the ocean boxes that the
  merge repeats, and `fill=None` in the merge with no box). Two real defects
  were found this way and are fixed: ocean boxes were not clipped to the map when
  no fill value was given, and boxes that were not a whole number of pixels wide
  shifted the land pixels.
- **Real data**: the script was run on the Krafla RTO member `krafla_rto_26`
  (iteration 8, 8608 data rows, 100 sites, 22 frequencies, MT only) with the real
  `templates/site.dat`; the HDF5 file was read with a libhdf5 reader written for the
  test (through `ctypes`), not with `h5py`. The global nRMS for all bands and
  components is 1.387, the RMS of iteration 8 in the `.cnv` file (1.3870); the
  values of iterations 1 and 7 also agree with the `.cnv` file (2.0337, 1.3906).
  The 100 site ids are matched by position (shift 7288933.8, 418059.5 m, largest
  distance 0.7 m) and agree with the matching by number (`SITE_ID_OFFSET = 1`).
  Two pairs of ids sit at the same position (ids 59 / 89 and 86 / 88): they get
  the two `site.dat` entries each. In this run no DEM was used (no network).
- **Real data, ensemble**: only one real member was available, so a pseudo-ensemble
  was made of its iterations 1, 7 and 8 (three member directories and one
  `templates/` with the real `site.dat`). The three members are found, read and
  matched (100 of 100 sites each); their nRMS of the iteration (2.034, 1.391, 1.387)
  agrees with the `.cnv` file, and the median and std maps and the tables were
  produced. This tests the reading, the aggregation and the figures on real
  data, not the statistics of a real RTO ensemble.
- **Real data, profiles**: on the Krafla member two profiles of the same line,
  one given in lon / lat and one in UTM (zone 28 N found from `site.dat`, median
  distance 0.05 m), gave the same 36 sites in a 2 km swath; a profile given by
  centre, azimuth and length gave 14 sites in a 1 km swath; a polygon (text and
  GeoJSON) and a two-part fault file were drawn with `DISPLAY_COORDS` `"km"` and
  `"latlon"`, and the figures were looked at. The files were made for the test.
- **Colour bar size and the cut of profiles and lines** (2026-11-22): tests on synthetic figures
  (`TestColorbarSize`: sizes at the four locations with length, width, both, and a length that is
  too long; extension triangles; with and without a title; no leftover bar; no fit pass without
  a size) and on synthetic geometry
  (`TestClipPolyline` against dense sampling of polylines, `TestClipPolygon` against a grid
  count, `TestCutBox`, `TestCutProfile`, `TestCutLine`, `TestCutDrawing`, `TestCutRun`;
  `TestProfileEndLabels`, `TestProfileEndMarker`). 116 mutations of the new code (clipping,
  cut box, cut of profiles and lines, drawing, end labels, validation, colour bar fit and
  its measure): 108 are caught by the tests; the 8 that are not are equivalent (redundant
  guards, e.g. the length check of a clipped part, a zero-length guard that no profile can
  reach, or early returns that only save time). The colour bar sizes were checked on
  matplotlib 3.11.2 only (the layout code of the colour bar differs between versions).
  Not looked at with real data.
- **Not tested**: the readers on files that come from GIS programs (QGIS, Google
  Earth, `ogr2ogr`; only hand-made files); `rasterio` itself (not installed where
  this was written: only the stand-in), so the reading of a real GeoTIFF / COG and
  the warping of a raster in a projected system (`WarpedVRT`) have not run; the
  download from the AWS buckets (no network; the file names are those of the bucket
  documentation); and a real DEM in the real-data run. The default `"copernicus30"`
  needs `rasterio` on your machine; `"skadi"` does not. The Krafla area (65.7 N) is
  north of the SRTM coverage, so the "skadi" tiles there come from the other sources
  of the composite; the Copernicus DEM covers it.

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-11-21 | Claude Sonnet 5.5 (Anthropic) | Created. Per-site nRMS for bands x components as coloured icons on a shaded relief from SRTM-format tiles (download with a cache, or a DEM file, or none); tables and summary; `site.dat` searched in `TEMPLATES_DIR`, `WORK_DIR` and next to `WORK_DIR`; ids at one position get the co-located `site.dat` entries in the order of their numbers. AI-generated; review before use. Checked on synthetic data and on the Krafla RTO member (see "Verification performed"); the DEM download and the GeoTIFF reader were not run. |
| 2026-11-21 | Claude Sonnet 5.5 (Anthropic) | A full ensemble is read: `WORK_DIR` = ensemble root (members and `templates/`), or `RUN_PATHS`; `ENS_STAT` (mean, median, min, max, std, percentile) over the members for every site and selection; `MEMBER_NRMS_MAX`; unreadable members are skipped; new tables `_members.csv`, `_ens_stats.csv`; ensemble summary, titles, colour bar label and a sequential scale for the std; `--runs`, `--stat`. Single-run output unchanged. AI-generated; review before use. Checked on synthetic ensembles and on a pseudo-ensemble of three real Krafla iterations. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | Profile lines and other polylines: `PROFILES` (points, file, start + end, centre + azimuth + length; swath, ticks, end labels, the sites in the swath with `along_km` / `offset_km`) and `LINES` (points, segments, text / GMT, GeoJSON, KML, KMZ; polygons with fill); coordinates lonlat, latlon, utm (own Krueger series, zone found from `site.dat`) and model; legend (`LEGEND_LOC`); map extent with the profiles; new tables `_profiles.csv`, `_profile_sites.csv`; `--profile`, `--line`, `--no-overlays`. Without `PROFILES` and `LINES` the output is unchanged. AI-generated; review before use. Checked on synthetic data (417 tests) and on the real Krafla results; the readers were not tried on files from GIS programs. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | DEM: default Copernicus DEM GLO-30 (`DEM_SOURCE` `"copernicus30"`, also `"copernicus90"`, `"tiles"` with own URL or path pattern, GeoTIFF or `.hgt`); GeoTIFF / COG read with `rasterio` (window, averaging to `DEM_MAX_PIXELS`, warping of projected rasters), tiles merged, ocean tiles filled; the AWS Terrain Tiles are now `"skadi"` and `"srtm"` is refused; `DEM_URL_TEMPLATE` default None, `DEM_CACHE_DIR` default `dem_cache`; credit line = the licence notice; example lines for the GLO-30 (cache, colour relief, offline, own tile names, one GeoTIFF, Python). AI-generated; review before use. Checked with 596 tests and about 209 mutations on a `rasterio` stand-in; `rasterio`, the real GeoTIFF reading, the warping and the AWS download were not run. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | `CBAR_LENGTH`, `CBAR_WIDTH` [cm]: the size of the colour bar (the figure title is now set before the bar). Profiles and lines are cut at the map box made smaller by `OVERLAY_CUT_MARGIN_KM` (default 1 km): both ends of a cut profile are inside the map, end labels, swath, rings and ticks follow (ticks keep the distances of the whole profile). End labels in `start` / `end`: `start=(x, y, "A")`, `end=(x, y, "A'")`; `PROFILE_END_MARKER`. AI-generated, review before use. Checked with 779 tests and 116 mutations on synthetic data; not run on real results. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | `MAP_INCLUDE_PROFILES` now defaults to `False`: the map box (`"sites"`: sites + margin) is not enlarged by profiles that go beyond it; they are cut at that box (`OVERLAY_CUT_MARGIN_KM`). `True` gives the earlier behaviour. This changes the extent of maps with profiles that went beyond the sites. AI-generated, review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | All user settings are km: `SITE_MATCH_TOL` (`0.015`; before `15.0` m) and `"utm"` / `"model"` positions of `PROFILES` / `LINES` typed in the settings (before: m; the default profile is the same one written in km). Personal settings in metres must be converted; values that look like metres are refused. Coordinates read from files stay in m. `--profile` (degrees) is unchanged. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-11-27 | Claude Sonnet 5.5 (Anthropic) | (1) The DEM routines moved to the new module `modules/dem.py`. (2) Fonts are user settings (`FONT_FAMILY`, `FONT_RC`, sizes and weights). (3) Profiles and lines: the "Vuache fault" entry was not drawn because its (longitude, latitude) pairs were read with `coords="latlon"`; it is now `"lonlat"`, with `labels=False` and a legend label. Style settings and per-entry keys for profiles and lines; the warning for an overlay outside the map gives the ranges and a hint on swapped coordinates. (4) `PANEL_SIZE` is in cm (before: inch), default `(12.2, 11.2)`. AI-generated; review before use. Tested on synthetic data only. |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Halos off by default (`PROFILE_HALO`, `LINE_HALO` `False`; new `MAP_HALO` `False` for site names, scale bar and DEM credit). New `SITE_MEASURES`, `DISTORTION_FILE`, `MEASURE_SCALES`, `--measures`: maps and tables of the fit measures (`misfit_measures.py`) and of the galvanic distortion strength `\|C - I\|`. With `SHOW = False` every figure is closed once saved. AI-generated, review before use. Checked with synthetic data only (see "Verification performed"). |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Dimensionality of the observed impedances (new module `dimens.py`): measures `dim`, `ptdim`, `ptskew`, `ellipt`, `swift`, `bahr`, settings `DIM_*`, `--dim-source`, tables `_dimensionality.*`, class colour bar. Outputs of the other measures unchanged. AI-generated, review before use. Checked with made-up and sample data and a stand-in results reader only. |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | Wording only: `DIM_ERROR_PERCENT` is a percentage of max(\|Re\|, \|Im\|) of each element, not of \|Z\|. AI-generated, review before use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | Documentation only: `"latlon"` / `"lonlat"` now mean the same in the slice scripts as here. AI-generated; review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | The DEM routines are imported from `modules/util.py`; `modules/dem.py` was merged into it and removed. No other change. AI-generated; review before production use. |
| 2026-12-05 | Claude Sonnet 5.5 (Anthropic) | New `SITE_MEASURES` entry `"pt"`: phase tensors of the sites as filled ellipses, one panel per frequency band (the bands of the dimensionality maps), read from the data type `PT` of the results file or computed from the impedances (`MT`); observed, calculated or both; fill colours phi_min, phi_max, beta, ellipticity, class. Settings `PT_*`, table `_phase_tensor.csv`, summary section, `_profile_sites.csv` columns, `--measures pt`. Other measures and their outputs are unchanged (39 files compared). AI-generated; review before production use. Tested on made-up data through a stand-in results reader; not run on a real results file. |

## From the module docstring (`femtic_plot_sitemap.py`)

```text
Changelog
---------
2026-11-21  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            created. Per-site nRMS for bands x components on an SRTM shaded
            relief, DEM download from the AWS Terrain Tiles with a cache.
            site.dat is searched in TEMPLATES_DIR, WORK_DIR and next to
            WORK_DIR (ensemble layout); ids at one position are given the
            site.dat entries at that position in the order of their numbers
            (two stations at one place in the Krafla data).
2026-11-21  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            a full ensemble is read. WORK_DIR = ensemble root (members and
            templates/) or RUN_PATHS; every member is read, matched to the
            sites and evaluated on its own; ENS_STAT (mean, median, min, max,
            std, percentile) over the members per site and selection;
            MEMBER_NRMS_MAX; unreadable members are skipped; new tables
            _members.csv and _ens_stats.csv; ensemble summary, titles ({M},
            {stat}), colour bar label and a sequential scale (CMAP_SPREAD) for
            the std; command line --runs, --stat. Output of a single run
            unchanged.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            profile lines and other polylines on the maps. PROFILES (points,
            file, start + end, or centre + azimuth + length_km; swath with the
            sites in it, ticks with distances, end labels) and LINES (points,
            segments, text / GMT, GeoJSON, KML, KMZ; polygons with fill),
            coordinates lonlat, latlon, utm (own Kruger series, zone from
            site.dat) or model (frame and shift of the site assignment);
            legend with the labelled items (LEGEND_LOC); the map extent can
            include the profiles (MAP_INCLUDE_PROFILES); new tables
            _profiles.csv and _profile_sites.csv; command line --profile,
            --line, --no-overlays. Without PROFILES and LINES the output is
            unchanged.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            the default DEM is the Copernicus DEM GLO-30 instead of the AWS
            Terrain Tiles. DEM_SOURCE "copernicus30" (default), "copernicus90",
            "skadi" (the former "srtm", now named for what the tiles are:
            "srtm" is refused with a hint), "tiles" (own URL or path pattern,
            GeoTIFF or .hgt), "file", "none". GeoTIFF tiles and files are read
            with rasterio, windowed and averaged down to DEM_MAX_PIXELS; a
            raster in a projected system is warped to lon / lat; tiles are
            merged (also with different pixel sizes; ocean tiles are filled
            over the map and a margin of three pixels only); credit line of the maps
            = the licence notice, wrapped to the width of the panel;
            DEM_URL_TEMPLATE is now None = the URL of the source;
            DEM_CACHE_DIR default "dem_cache" (was "srtm_cache"; tiles of the
            old cache can be copied there).
2026-11-22  Claude Sonnet 5.5 (Anthropic), later: example lines for the
            Copernicus GLO-30 in the CONFIG block, the Usage and the readme
            (cache, colour relief, offline, own tile names, one GeoTIFF).
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            CBAR_LENGTH, CBAR_WIDTH [cm] set the size of the colour bar (the
            length with the extension triangles; the figure is laid out without
            drawing and the bar made again until it has the size; CBAR_SHRINK
            as before without them; CBAR_SHRINK is checked, 0 < s <= 1).
            Profiles and lines are cut at the map box made smaller by
            OVERLAY_CUT_MARGIN_KM (default 1 km; None = not cut): both ends of
            a cut profile are inside the map, the end labels stand at the cut
            ends, the swath is flat there, rings and ticks follow, the ticks
            keep the distances of the whole profile (tables unchanged; message
            with the km shown). End labels in the start / end keys,
            start=(x, y, "A"), end=(x, y, "A'"); PROFILE_END_MARKER marks the
            ends with a symbol. Tests on synthetic data only.
2026-11-22  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            MAP_INCLUDE_PROFILES now defaults to False: the map box (MAP_EXTENT_MODE
            "sites": sites + margin) is not enlarged by profiles that go beyond it;
            they are cut at that box (OVERLAY_CUT_MARGIN_KM). True restores the
            earlier behaviour (box large enough for the profiles).

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              Settings in km: SITE_MATCH_TOL (0.015; before 15.0 m) and
              PROFILES / LINES positions with coords = 'utm' or 'model'
              typed in the settings; values that look like metres are
              refused. Coordinates read from files (site.dat, text files of
              a profile or line) stay in metres. Tested on synthetic files
              only. AI-generated; review before production use.

2026-11-27  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) The DEM functions moved to the new module modules/dem.py,
            which this script now needs. (2) Style of profiles and lines:
            new settings PROFILE_* and LINE_* (colour, width, style,
            opacity, order, halo, markers; end markers, texts, ticks,
            swath, rings; fill), each also a key of an entry of PROFILES
            / LINES; the warning for an overlay outside the map says
            where it is and hints at exchanged lon / lat. The default
            profile "Vuache fault" did not show: its points are
            (lon, lat) but coords was "latlon"; now "lonlat" (also
            labels=False and a legend entry). (3) Fonts are settings (see
            "Appearance"). (4) PANEL_SIZE is in cm (before: inch; the
            default (12.2, 11.2) is about the former (4.8, 4.4)); panels
            below 6 cm get a note. Tested on synthetic data only.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (1) Halos are off by default: PROFILE_HALO and LINE_HALO are now
            False; the halo of the site names, the scale bar and the DEM
            credit (before: always drawn) is the new setting MAP_HALO
            (False; MAP_HALO_COLOR, MAP_HALO_WIDTH). (2) New settings
            SITE_MEASURES, DISTORTION_FILE, MEASURE_SCALES and option
            --measures: maps, tables and summary sections of the fit
            measures of modules/misfit_measures.py and of the galvanic
            distortion strength |C - I|. With the default SITE_MEASURES =
            "nrms" the nRMS tables and summary are as before. (3) With
            SHOW = False every figure is closed as soon as it is saved.
            Tested on synthetic data only; the reading of a real /distortion
            group (h5py not installed) has not been run.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (b) Dimensionality of the observed impedances (new module
            modules/dimens.py): SITE_MEASURES "dim", "ptdim", "ptskew",
            "ellipt", "swift", "bahr", settings DIM_*, option --dim-source,
            tables <OUTPUT_BASENAME>_dimensionality.*; a colour bar of class
            names (turned by 45 deg on a horizontal bar). Outputs of the
            other measures are unchanged. Tested with synthetic and sample
            data through a stand-in for the HDF5 results reader (h5py not
            installed); not run on a real results file.

2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            (c) Wording only: DIM_ERROR_PERCENT is a percentage of
            max(|Re|, |Im|) of each element, not of |Z|.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Comment only: the note that "latlon" meant [lon, lat] in the
              slice scripts is removed; since femtic.py of this date the
              tags "latlon" / "lonlat" mean the same there as here. No
              change of the code. AI-generated; review before production
              use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              The DEM functions are now imported from modules/util.py
              (modules/dem.py was merged into it and removed). No other
              change. AI-generated; review before production use.

2026-12-05  Claude Sonnet 5.5 (Anthropic), AI-generated, review before use:
            New SITE_MEASURE "pt": phase tensors of the sites as filled
            ellipses, one panel per frequency band (the bands of the
            dimensionality maps), read from the data type "PT" of the
            results file or computed from the impedances ("MT");
            observed, calculated or both. Settings PT_*, option
            --measures pt, table <OUTPUT_BASENAME>_phase_tensor.csv, a
            section in _summary.txt, columns in _profile_sites.csv. Fill
            colours: phi_min, phi_max, beta, ellipticity, class (ptdim).
            Other measures and their outputs are unchanged. Tested with
            synthetic data through a stand-in for the HDF5 reader; not run
            on a real results file.
```
