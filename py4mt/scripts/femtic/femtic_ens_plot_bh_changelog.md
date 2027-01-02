# femtic_ens_plot_bh -- changelog

Change history of `femtic_ens_plot_bh.py` and its readme `femtic_ens_plot_bh_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2027-01-02  Claude Sonnet 5.6 (Anthropic)

New setting MOD_BH_DEPTH_REF ("sea" default, or "surface").
Needs femtic.py and femtic_viz.py of the same date.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_ens_plot_bh_readme.md`)

### Changelog

| Date | Author | Change |
|---|---|---|
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | Created: the borehole block (`MOD_BH`, step 9) of `femtic_ens_post.py` as a stand-alone script that reads the results `.npz` (including `<P>_ens_perturbed` for the converged-and-perturbed layout). Sampling in `femtic.py` (`sample_boreholes`, `BoreholeMesh`, `heat_scale_*`), drawing in `femtic_viz.py`. Default `z_bot` is `MOD_ZLIM[1]` (else 20 km) instead of the site-derived ROI. |
| 2026-11-09 | Claude Sonnet 5.5 (Anthropic) | New `MOD_TITLE` (figure title: auto / none / text); `BoreholeFigureOptions.suptitle = None` draws no title. Default unchanged. AI-generated; review before production use. |
| 2026-11-10 | Claude Sonnet 5.5 (Anthropic) | `MOD_MESH_SWAP_XY` now defaults to `True` (was `None`); description corrected. Without the swap the mesh is transposed relative to the borehole positions. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | New `MOD_PANEL_TITLES`, `MOD_BH_HEAT_CBAR_LOCATION`, `MOD_BH_HEAT_CBAR_SHRINK`, `MOD_BH_HEAT_CBAR_THICKNESS` (passed as `BoreholeFigureOptions.panel_titles` / `heat_cbar_location` / `heat_cbar_shrink` / `heat_cbar_thickness`); `MOD_TITLE` accepts `{"default": spec}`. The same settings were added to `femtic_ens_plot_bh_SV.py`. Defaults: figures unchanged (checked pixel by pixel in `plot_boreholes`). Needs the `femtic_viz.py` of the same date. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | New settings `ENS_MODEL_SOURCE` (`"auto"` = as before, `"converged"`, `"perturbed"`, `"both"`) and `ENS_PERTURBED_SUFFIX`; both were only mentioned in comments and are now defined (the suffix was fixed as `"_perturbed"`). The choice is made by `fem.select_ensemble_source()`; for `"perturbed"` from a `"both"` file the statistics are recomputed from the perturbed models. The same change is in `femtic_ens_plot_bh_SV.py`. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-11c | Claude Sonnet 5.5 (Anthropic) | Panel placement with `MOD_BH_HEAT_CBAR_LOCATION` (and `MOD_BH_HEAT_CBAR_THICKNESS`): with several rows of panels (e.g. `MOD_BH_PER_FIG = 2`, `MOD_BH_NCOLS = 1`, converged | perturbed) the x label of a row overlapped the titles of the next row and a wide empty strip was left next to the bar. Fixed in `femtic_viz.plot_boreholes` (the strip for the bar is reserved before the layout); no setting changed in this script. Needs the `femtic_viz.py` of the same date. Default (`MOD_BH_HEAT_CBAR_LOCATION = None`): figures unchanged. AI-generated; review before production use. |
| 2026-11-22 | Claude Sonnet 5.5 (Anthropic) | **Contents of the results `.npz`.** The list of the arrays of `ENSEMBLE_RESULTS` (key, shape, type, meaning) is printed after reading (if `OUT`) and appended to `femtic_ens_plot_bh_summary.md` (`fem.print_results_contents()`, `fem.append_results_contents()`; the `femtic.py` of the same date). Nothing else changes. Tested on synthetic results files; not on your data. AI-generated; review before production use. |
| 2026-11-26d | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N` and `(value, "utm")` borehole positions (before: metres). A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only: same output as before for the same positions. AI-generated; review before production use. |
| 2026-12-02b | Claude Sonnet 5.5 (Anthropic) | **log(pdf) density plot.** New `MOD_BH_HEAT_NORM = "pdf"` (fraction per unit log10 rho), `MOD_BH_HEAT_FLOOR`, `MOD_BH_HEAT_CBAR_LOG10`, `MOD_BH_X_LOG10`, `MOD_BH_DEPTH_SCALE` (optional `"log"`: depth below the top) and the entry keys `per_decade` / `z_first` (log-spaced levels). **Changed defaults:** `MOD_BH_STYLE` `"med"` is now black (was crimson), `"sigma1"` red solid (was navy dashed), `"sigma2"` red dashed (was steelblue dotted); set the old values to get the earlier colours. Everything else keeps its default; figures without the new settings and without `"med"` / `"sigma*"` lines are byte-identical to before (checked on five synthetic cases). Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-02c | Claude Sonnet 5.5 (Anthropic) | **White background on any colour scale.** New `MOD_BH_HEAT_WHITE_BG` (`BoreholeFigureOptions.heat_white_bg`): empty bins and bins below `MOD_BH_HEAT_VMIN` are left blank. Before, a linear / sqrt scale drew empty bins in the lowest colour (`MOD_BH_HEAT_FLOOR` had no effect there), and on every scale bins below `MOD_BH_HEAT_VMIN` were drawn in the lowest colour; the comments of `MOD_BH_HEAT_VMIN` / `MOD_BH_HEAT_FLOOR` and this readme said otherwise and are corrected. Default `False`: figures unchanged. Needs `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02d | Claude Sonnet 5.5 (Anthropic) | **Colour-scale norm `"count"`.** `MOD_BH_HEAT_NORM = "count"`: members per bin (fraction x number of members, whole numbers); colour bar `members per bin` (`log10(members per bin)` with `MOD_BH_HEAT_CBAR_LOG10`), integer ticks on a linear / sqrt scale. `MOD_BH_HEAT_VMIN` / `_VMAX` and the isoline levels are then numbers of members. The profile dicts carry `n_ens`; the `.npz` still holds the fractions. Other norms and defaults unchanged. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02 | Claude Sonnet 5.5 (Anthropic) | **Density isolines.** New `what` item `"isolines"`: the density of the ensemble as contour lines, an alternative to (or on top of) `"heatmap"` and `"ensemble"`; same histogram, bins and colour scale as the heat map. New settings `MOD_BH_ISO_LEVELS`, `MOD_BH_ISO_CMAP`, `MOD_BH_ISO_SMOOTH`, `MOD_BH_ISO_LABELS`, `MOD_BH_ISO_LABEL_FMT`, entry keys `iso_levels` / `iso_smooth`, style key `MOD_BH_STYLE["isolines"]`. The `.npz` header lists `"isolines"` under the borehole keys. Needs `femtic.py` and `femtic_viz.py` of the same date. Without `"isolines"` the figures are byte-identical to before (checked on five synthetic cases). Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | **Radius average / median.** New `MOD_BH_RADIUS`, `MOD_BH_RADIUS_STAT`, `MOD_BH_RADIUS_POINTS`, `MOD_BH_RADIUS_MIN_FRAC`, entry keys `radius` / `radius_stat`, `what` items `rad_avg` / `rad_med`. Without a radius figures and `.npz` are unchanged. Needs `femtic.py` and `femtic_viz.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |

## From the module docstring (`femtic_ens_plot_bh.py`)

```text
2026-11-09  Claude Sonnet 5.5 (Anthropic)
              New MOD_TITLE: figure title of the borehole figures ("auto" = as
              before, None / False / "" = no title, a string with the
              placeholders {prefix} and {dir}). The panel titles (borehole name
              and position) are not affected. Needs the femtic_viz.py of the
              same date (BoreholeFigureOptions.suptitle = None: no title). With
              the default the figures are unchanged. AI-generated; review before
              production use.

2026-11-10  Claude Sonnet 5.5 (Anthropic)
              MOD_MESH_SWAP_XY now defaults to True (was None): mesh.dat
              holds x = northing, y = easting, the borehole positions are in
              the geographic frame (x = easting, y = northing); without the
              swap the mesh is transposed relative to them and the logs are
              taken in the wrong tetrahedra. The comment is corrected. None =
              leave femtic's default (no swap), False = force no swap.
              AI-generated; review before production use.

2026-11-11  Claude Sonnet 5.5 (Anthropic)
              Title and colour bar settings in the form of all plot scripts.
              MOD_TITLE now also takes a dict ({"default": spec}; the figure
              has one title, so only "default" matters) and is resolved by
              fviz.resolve_title(); same results as before for "auto", None /
              False / "" and strings. New MOD_PANEL_TITLES (True = borehole
              name and position above every panel, as before; False = none)
              and the heat-map colour bar settings MOD_BH_HEAT_CBAR_LOCATION
              (None = at the right as before; "right", "left", "top",
              "bottom"), MOD_BH_HEAT_CBAR_SHRINK (default 0.6 as before) and
              MOD_BH_HEAT_CBAR_THICKNESS [cm]. Needs the femtic_viz.py of the
              same date (new BoreholeFigureOptions fields). With the defaults
              the figures are unchanged. AI-generated; review before
              production use.

2026-11-11b Claude Sonnet 5.5 (Anthropic)
              New settings ENS_MODEL_SOURCE ("auto" | "converged" | "perturbed" |
              "both") and ENS_PERTURBED_SUFFIX (both were only mentioned in
              comments and are now defined; the suffix was fixed as
              "_perturbed"). "auto" (default) is the behaviour so far: the
              results file decides. "converged" leaves the perturbed models of
              a "both" file out; "perturbed" draws them alone (statistics
              recomputed from them, outputs named MOD_BH_FILE +
              ENS_PERTURBED_SUFFIX, figure title tagged); "both" requires a
              "both" file. The choice is made by fem.select_ensemble_source()
              (femtic.py of the same date); a file that cannot give it stops
              the script with a message. AI-generated; review before
              production use.

2026-11-22  Claude Sonnet 5.5 (Anthropic)
              The contents of the results .npz that was read
              (ENSEMBLE_RESULTS: every key with shape, type and meaning) are
              printed after reading (if OUT) and appended to
              femtic_ens_plot_bh_summary.md (fem.print_results_contents(),
              fem.append_results_contents(), femtic.py of the same date).
              Nothing else changes.
              AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N and (value, 'utm') borehole positions. Needs femtic.py of
              the same date. Tested on synthetic files only. AI-generated;
              review before production use.

2026-12-02  Claude Sonnet 5.5 (Anthropic)
              New "what" item "isolines": the density of the ensemble drawn
              as contour lines -- an alternative to the colour image
              ("heatmap") and to the member curves ("ensemble"), or on top of
              the image. It uses the same per-depth histogram, so MOD_BH_HEAT_BINS,
              "heat_bins", the colour scale (MOD_BH_HEAT_NORM / _SCALE / _VMIN /
              _VMAX, the scale file) and the .npz arrays heat_<name> are shared.
              New settings MOD_BH_ISO_LEVELS (number of levels or the levels;
              entry key "iso_levels"), MOD_BH_ISO_CMAP (lines coloured by
              level, with the colour bar, or None = black), MOD_BH_ISO_SMOOTH
              (entry key "iso_smooth"), MOD_BH_ISO_LABELS, MOD_BH_ISO_LABEL_FMT;
              line style: MOD_BH_STYLE["isolines"] (contour() keywords). Needs
              femtic.py and femtic_viz.py of the same date. Without "isolines"
              in "what" the results are unchanged. Tested on synthetic data
              only. AI-generated; review before production use.

2026-12-02b Claude Sonnet 5.5 (Anthropic)
              The density plot as a log(pdf) colour image (after a figure of
              the user): MOD_BH_HEAT_NORM = "pdf" (fraction per unit log10 rho,
              independent of the bin width), MOD_BH_HEAT_FLOOR (empty bins in
              the lowest colour, log scale), MOD_BH_HEAT_CBAR_LOG10 (colour bar
              ticks -2.5 ... 0 and the label "log(pdf)"), MOD_BH_X_LOG10
              (resistivity axis labelled 0, 1, 2 ... = log10 rho) and the
              optional MOD_BH_DEPTH_SCALE = "log" (depth below the top on a log
              axis; log-spaced profiles with the entry keys "per_decade" and
              "z_first"). The default line styles are now black (median) and
              red (sigma pairs), as in that figure: MOD_BH_STYLE "med",
              "sigma1", "sigma2" CHANGED -- set the old values (crimson, navy
              dashed, steelblue dotted) to get the earlier colours. Everything
              else keeps its default, so figures with "avg" / "percentiles" /
              "ensemble" / "heatmap" are unchanged. Needs femtic.py and
              femtic_viz.py of the same date. Tested on synthetic data only.
              AI-generated; review before production use.

2026-12-02c Claude Sonnet 5.5 (Anthropic)
              Settings of the user's copy set to the log(pdf) density figure
              (viridis colours, log10 resistivity axis, log depth axis in m,
              black median, red sigma pair). "iso_smooth" in the "what" list of
              the Epagny1998 entry and as the MOD_BH_STYLE key was a slip for
              "heatmap" ("iso_smooth" is only the smoothing key of an entry;
              as a "what" item it is unknown and skipped, so no density was
              drawn): corrected, also in the commented example. MOD_BH_HEAT_VMIN
              = 10**-2.5 and MOD_BH_HEAT_FLOOR = True give the dark background of
              the example; MOD_BH_HEAT_FLOOR = False gives a white background.
              No code changed. AI-generated; review before production use.

2026-12-02d Claude Sonnet 5.5 (Anthropic)
              New MOD_BH_HEAT_WHITE_BG: empty bins and bins below the lower
              end of the colour scale (MOD_BH_HEAT_VMIN) are left blank, so the
              white axes background shows -- on ANY colour scale. Before, a
              linear / sqrt scale (MOD_BH_HEAT_SCALE) drew empty bins in the
              lowest colour and MOD_BH_HEAT_FLOOR had no effect there; on every
              scale bins below VMIN were drawn in the lowest colour (the
              comment of MOD_BH_HEAT_VMIN said they were left out, and an
              earlier comment of MOD_BH_HEAT_FLOOR said a larger VMIN blanks
              more of the sparse tails: both wrong, corrected). Default False =
              figures unchanged. Needs femtic_viz.py of the same date. Tested
              on synthetic data only.
              The user's copy: linear colour scale and colour bar, linear
              depth axis with regular sampling (entry key "dz" instead of
              "per_decade" / "z_first"), MOD_BH_HEAT_CBAR_LOG10 = False,
              MOD_BH_HEAT_WHITE_BG = True.
              AI-generated; review before production use.

2026-12-02e Claude Sonnet 5.5 (Anthropic)
              New colour-scale norm MOD_BH_HEAT_NORM = "count": the number of
              ensemble members per bin (the fraction times the number of
              members, whole numbers; colour bar "members per bin", integer
              ticks on a linear / sqrt scale). Absolute counts are not
              comparable between ensembles of different size -- use "fraction"
              or "pdf" for that. MOD_BH_HEAT_VMIN / _VMAX and the isolines
              levels are then numbers of members. The .npz still holds the
              fractions. The other norms and all defaults are unchanged.
              Needs femtic.py and femtic_viz.py of the same date. Tested on
              synthetic data only.
              AI-generated; review before production use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Radius average / median around a borehole: new settings
              MOD_BH_RADIUS (km, None = off), MOD_BH_RADIUS_STAT,
              MOD_BH_RADIUS_POINTS, MOD_BH_RADIUS_MIN_FRAC, entry keys
              "radius" / "radius_stat", "what" items "rad_avg" / "rad_med",
              MOD_BH_STYLE keys of the same names. The disc statistic is taken
              member by member, then averaged ("avg") or the median taken
              ("med") over the members. The .npz gets rad_avg_<name>,
              rad_med_<name>, ensemble_rad_*_<name> (per member) and
              rad_n_<name>. Without a radius figures and results are
              unchanged. Needs femtic.py and femtic_viz.py of the same date.
              Tested on synthetic data only.
              AI-generated; review before production use.
```
