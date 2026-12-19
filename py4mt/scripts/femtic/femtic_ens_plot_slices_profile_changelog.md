# femtic_ens_plot_slices_profile -- changelog

Change history of `femtic_ens_plot_slices_profile.py`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the module docstring (`femtic_ens_plot_slices_profile.py`)

```text
2026-11-09  Claude Sonnet 5.5 (Anthropic)
              (1) Titles: new MOD_TITLE (figure title of every figure:
              "auto" = as before, None / False / "" = no title, a string with
              placeholders {key} {label} {prefix} {n} {source} {best} {iter}
              {nrms}, or a dict per figure key) and MOD_PANEL_TITLES (False =
              no panel titles; single panels: title="" / title="text" in the
              MOD_SLICES entry). (2) Joint colour bar: new MOD_CBAR_LOCATION
              ("panel" = one bar per panel, as before; "right" / "left" /
              "top" / "bottom" = ONE colour bar for all panels of a figure),
              MOD_CBAR_SHRINK, MOD_CBAR_THICKNESS. Needs the femtic_viz.py of
              the same date (plot_model_slices: panel_titles, cbar_location,
              cbar_shrink, cbar_thickness; figure_title="" = no title). With
              the new settings at their defaults the figures are unchanged.
              AI-generated; review before production use.

2026-11-09  Claude Sonnet 5.5 (Anthropic)
              Plane slices. (1) The `point` of a kind="plane" entry in
              MOD_SLICES may now be CRS-tagged like x0 / y0: ([lon, lat, z],
              "latlon"), ([E, N, z], "utm") (UTM metres) or ([x, y, z],
              "model"); z is always model-local km, depth positive down;
              plain [x, y(, z)] stays model-local km. (2) Dips other than
              90 deg no longer give a sheared, mislabelled panel: strike is
              the geographic azimuth for every dip, the plane dips towards
              strike + 90, and the axes are along-strike and down-dip
              distance from `point` (see the readme). Needs femtic.py and
              femtic_viz.py of the same date. Entries with dip = 90 and all
              other kinds are unchanged.
              AI-generated; review before production use.

2026-11-10  Claude Sonnet 5.5 (Anthropic)
              MOD_MESH_SWAP_XY now defaults to True (was None). Since
              2026-10-11 femtic.read_femtic_mesh does not swap the node
              columns, but mesh.dat holds x = northing, y = easting and
              femtic_viz / the sites use x = easting, y = northing, so the
              maps, curtains and borehole positions were drawn transposed
              (a NNE structure appeared as ENE). The comment, which claimed
              that no swap gives x = easting, is corrected. None = leave
              femtic's default, False = force no swap. Checked on a
              synthetic mesh with a N30E block, not on real data.
              AI-generated; review before production use.

2026-11-11  Claude Sonnet 5.5 (Anthropic)
              Polylines. New MOD_POLYLINES = {name: entry} (km; {} = none):
              lines (faults, profiles, boundaries, ...) drawn on the slice
              panels of every figure. Maps show the polyline in plan view
              (optional z_range); vertical sections (ns, ew, plane) show
              the parts within max_dist of the section plane, projected into
              it. Points may be model-local km or CRS-tagged ("utm" metres,
              "latlon" degrees, longitude first). Passed to
              fviz.plot_model_slices(polylines=...) via
              fem.polylines_km_to_m. The intersection line of two slices
              can be computed with fviz.slice_intersection_polyline
              (comment under MOD_POLYLINES). Needs femtic.py and
              femtic_viz.py of the same date. With MOD_POLYLINES = {} the
              figures are unchanged. Tested on a synthetic mesh only.
              AI-generated; review before production use.

2026-11-12  Claude Sonnet 5.5 (Anthropic)
              Fault from two surface points. A kind="profile" entry of
              MOD_SLICES takes an optional `dip` (default 90 = vertical
              fence as before): with dip != 90 it is the dipping plane
              through p1 -> p2 (dips to the right of p1 -> p2), shown as a
              panel with along-strike x down-dip axes. An optional
              `overlay` (True or Line2D keywords, + label) on any entry also
              draws that plane on every other panel (trace on maps, dipping
              line on sections). Commented example under MOD_SLICES. Profile
              keys (p1, p2, z_top, z_bot, xlim, ylim) are degrees / metres
              even in this km script. Needs femtic.py and femtic_viz.py of
              the same date. Entries without `dip` / `overlay`: figures
              unchanged. Tested on a synthetic mesh only.
              AI-generated; review before production use.

2026-11-12  Claude Sonnet 5.5 (Anthropic)
              Fault trace without a fault panel: an entry with `overlay`
              and `panel=False` is no panel, it only draws its line on all
              the other panels (the fault trace in every slice). Without
              `panel=False` the fault is a panel as well. The commented
              example under MOD_SLICES shows both. Needs femtic_viz.py of the
              same date. Tested on a synthetic mesh only.
              AI-generated; review before production use.

2026-11-15  Claude Sonnet 5.5 (Anthropic)
              Raw or volume-normalised sensitivity. New MOD_SENS_KIND
              ("auto" | "raw" | "volume_normalised" | "both"; default
              "auto"): femtic_ens_post.py (SENS_KIND = "both") can store both
              sensitivities, as sens_*_cum (raw) and sens_*_vn
              (volume_normalised); this setting says which one the sens_*
              entries of MOD_STATS_WHAT and the name in MOD_ALPHA_SOURCE stand
              for. "auto" = the one kind of a single-kind file, the
              volume-normalised one of a file with both; "both" draws every
              sens_* panel once per kind. A kind that the file does not hold
              gives a message and no panel (never the other kind's map). A
              name that carries the kind ("sens_mean_an_cum") is used as it
              is. MOD_STATS_STYLE of the plain name applies to the suffixed
              keys; their colour bars name the kind; block files and figures
              of a both-kinds file are named with the suffixed key. For a file
              with one kind (and for files from before this date) panel names,
              scales and file names are unchanged (checked against the
              previous script on synthetic results). Needs the femtic.py of
              the same date (resolve_sens_stat, read_ensemble_results ->
              sens_kinds). The drawing itself was not run here; the settings
              and panel selection were tested with the drawing stubbed out.
              AI-generated; review before production use.

2026-11-15 (b)  Claude Sonnet 5.5 (Anthropic)
              femtic_ens_post.py now stores every sensitivity divided by a
              max (sens_mean_raw was the one key in native units and, for the
              raw kind, ranged far above 1) and stores the native scale and
              ranges. The default style of "sens_mean_raw" is therefore the
              normalised one (clim [-5, 0], label "log10 S/Smax"); results
              files from before this date (no res["sens_ranges"]) keep the
              native-units style (auto-scaled) unless MOD_STATS_STYLE has an
              entry of your own. Nothing else changed. Needs the femtic.py of
              the same date. Tested with the drawing stubbed out.
              AI-generated; review before production use.

2026-11-15 (c)  Claude Sonnet 5.5 (Anthropic)
              femtic_ens_post.py no longer stores the "_na" / "_an" versions:
              the sensitivity panels are now sens_mean, sens_median,
              sens_min, sens_max, sens_std (log10 of the statistic divided by
              its own max; the native ranges are res["sens_ranges"]) and
              sens_cv (linear). Settings: MOD_STATS_WHAT has sens_mean,
              sens_median, sens_cv (was sens_mean_raw, sens_mean_an,
              sens_median_an, sens_cv_an); MOD_ALPHA_SOURCE =
              "sens_median > -6." (was "sens_median_an > -6.": the threshold
              is now relative to the maximum of the median itself). The special
              style of sens_mean_raw of (b) is gone (it was the same map as
              sens_mean_an). Files written before this date still work: the
              plain names are read from their "_an" keys with a printed
              note, and the old names ("sens_median_an", ...) can still be
              asked for there; "_na" names give a message. Example entry of
              MOD_SLICES (commented): the Vuache-fault plane through the two
              surface points now has dip=110, i.e. 70 deg to the NE (the
              example had dip=70, which dips to the right of p1 -> p2, i.e.
              SW). Needs the femtic.py of the same date. Tested with the
              drawing stubbed out. AI-generated; review before production
              use.

2026-11-15 (d)  Claude Sonnet 5.5 (Anthropic)
              Fault limited to its defining points. The kind="profile" entry
              of MOD_SLICES takes two optional keys: limit_km (km; default
              0.0 for a fault = a profile with dip != 90 or with `overlay`)
              and alpha_outside (0 ... 1; default 0.25). The part of the
              fault plane between p1 and p2 -- widened by limit_km at both
              ends, narrowed if negative -- is drawn as given (overlay lines
              on the other panels; with panel=True the model on the fault
              panel), the part outside it fainter (alpha = alpha_outside, 0 =
              hidden, 1 = no difference; on the fault panel the model is
              faded towards white). limit_km=None = no distinction, as
              before. The Vuache entry of MOD_SLICES carries both keys; the
              commented example and the comment above it describe them. Your
              file of 2026-11-15 16:12 was the base: all your settings (paths,
              MOD_SLICES with the Vuache fault, MOD_ALPHA_SOURCE threshold,
              MOD_TITLE, MOD_CBAR_*) are kept, the sens_* names are those of
              (c). No code change in this script; needs the femtic_viz.py of
              the same date (slice_overlay_polylines, plot_model_slices).
              Tested on a synthetic mesh (drawing run, Agg backend); not on
              your data. AI-generated; review before production use.

2026-11-15 (e)  Claude Sonnet 5.5 (Anthropic)
              alpha_outside fades. Outside p1 ... p2 the opacity of the fault
              no longer steps to alpha_outside: it falls linearly from 1 at
              the ends of the stretch to alpha_outside over the new optional
              key fade_km of the kind="profile" entry (km; default 2.0;
              0 = abrupt, as in (d); alpha_outside=0 fades to fully
              transparent), like MOD_ALPHA_MODE="fade". For the overlay lines
              alpha_outside is now relative to the line's own alpha (0.9 *
              0.25 far out), dots / dashes keep their pattern across the fade.
              The Vuache entry of MOD_SLICES carries fade_km=2.0; the
              commented example and the comment above it describe it. No code
              change in the script body; needs the femtic_viz.py of the same
              date (the one of (d) draws a step). Tested on a synthetic mesh
              (drawing run, Agg backend); not on your data. AI-generated;
              review before production use.

2026-11-15 (g)  Claude Sonnet 5.5 (Anthropic)
              Point markers on maps AND sections. MOD_MAP_MARKERS (km) now
              holds an example: the Epagny 1996 epicentre (45.9383 N,
              6.0883 E, depth 2 +- 1 km) as a yellow star with a +-1 km depth
              bar, and the model centre as a black cross. Entries accept the
              new keys depth / depth_err / max_dist (km), kinds and err_*;
              with a depth a marker is also drawn on the ns / ew / plane /
              profile sections within max_dist (default MOD_PROJECTION_DIST)
              of the section; the is_model_centre entry takes the same keys.
              Commented example sections through both points are next to the
              Vuache entry of MOD_SLICES. The call converts the list with the
              new fem.markers_km_to_m. Without markers (MOD_MAP_MARKERS = [])
              the figures are unchanged. Needs femtic.py and femtic_viz.py of
              the same date. Tested on a synthetic mesh (drawing run, Agg
              backend); not on your data. AI-generated; review before
              production use.

2026-11-15 (h)  Claude Sonnet 5.5 (Anthropic)
              Difference to the prior model. MOD_STATS_WHAT accepts
              "diff_prior" (log10(rho_ens) - log10(rho_prior), signed) and
              "abs_diff_prior" (its absolute value) when femtic_ens_post.py
              ran with COMPUTE_PRIOR_DIFF; MOD_STATS_STYLE has entries for
              both (diverging "RdBu", clim [-1, 1]; viridis, clim [0, 1]).
              Neither is in the default MOD_STATS_WHAT; either can also be
              the name in MOD_ALPHA_SOURCE ("abs_diff_prior > 0.3"). A file
              without the key skips the panel with a printed message. No code
              change in the script body; needs the femtic.py of the same date
              ((g) of its header) and a results file of femtic_ens_post.py
              2026-11-15 (d). Tested on synthetic data (drawing run, Agg
              backend); not on your data. AI-generated; review before
              production use.

2026-11-22  Claude Sonnet 5.5 (Anthropic)
              Spread of the iter0 models and its ratio to the converged
              spread. MOD_STATS_WHAT accepts "qdiff0_<lo>_<hi>" (|P_hi - P_lo|
              of the iter0 / perturbed models, e.g. "qdiff0_15_9_84_1") and
              "qratio_<lo>_<hi>" (= qdiff / qdiff0, iterX over iter0, X = the
              best-nRMS iteration of each member; < 1 = narrowed by the data)
              when femtic_ens_post.py ran with COMPUTE_QDIFF_ITER0 and
              ENS_MODEL_SOURCE = "both"; MOD_STATS_STYLE has entries for both
              (qdiff0: as qdiff; qratio: "coolwarm", clim [0, 2], so 1 is
              the neutral colour). Neither is in the default MOD_STATS_WHAT
              (commented lines show them); either can be the name in
              MOD_ALPHA_SOURCE ("qratio_15_9_84_1 < 0.5"). A file without the
              keys skips the panel with a printed message. No code change in
              the script body; needs the femtic.py of the same date and a
              results file of femtic_ens_post.py of the same date. Tested on
              synthetic results (reader and style entries); not on your data.
              AI-generated; review before production use.

2026-11-22 (b)  Claude Sonnet 5.5 (Anthropic)
              The contents of the results .npz that was read
              (ENSEMBLE_RESULTS: every key with shape, type and meaning) are
              printed after reading (if OUT) and appended to
              femtic_ens_plot_slices_summary.md
              (fem.print_results_contents(), fem.append_results_contents(),
              femtic.py of the same date). Nothing else changes.
              AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N, (value, 'utm') positions, profile p1 / p2 / z_top / z_bot
              / xlim / ylim, per-panel limits and polylines. Needs femtic.py
              of the same date. Tested on synthetic files only.
              AI-generated; review before production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Geographic CRS tags now say what they mean: "latlon" = [lat,
              lon], new "lonlat" = [lon, lat] (femtic.py, femtic_viz.py,
              util.py of the same date). The Vuache p1 / p2 entry of
              MOD_SLICES, ([45.962166, 6.030869], "latlon"), is therefore
              correct as written and the fault trace appears (before, it was
              read as [lon, lat] and lay thousands of km outside the maps).
              An earlier change of the same date which swapped these numbers
              is withdrawn. BREAKING: own p1 / p2, plane points or polylines
              written [lon, lat] need the tag "lonlat". Commented examples
              retagged. Tested on a synthetic mesh only. AI-generated;
              review before production use.

2026-11-30  Claude Sonnet 5.5 (Anthropic)
              New MOD_PANEL_ALIGN ("center" default, "left", "right",
              "point"; None = no alignment step) and MOD_ALIGN_POINT (for "point"; here the Epagny 1996
              epicentre): horizontal alignment of the panels stacked in one
              grid column. Needs the femtic_viz.py of the same date. Tested on
              a synthetic mesh only. In this file also: the profile entry
              of MOD_SLICES is replaced by two (the fault as trace only,
              and a vertical section rotated by 90 deg about the same
              midpoint, depth range as MOD_ROI_ZLIM). AI-generated; review
              before production use.

2026-12-04  Claude Sonnet 5.5 (Anthropic)
              Blanking / fading by several conditions. MOD_ALPHA_SOURCE may
              combine comparisons "<name> <op> <value>" with and / or
              ("sens_median_vn > -6. and err < 0.3"; "and" binds tighter than
              "or", parentheses group, "&" and "|" are accepted). Every name
              is resolved as before (MOD_SENS_KIND); if one cannot be, a
              message is printed for it and the fading is switched off. For
              "blank" the conditions are combined as plain logic; for "fade"
              every condition fades by itself, "and" takes the smaller alpha,
              "or" the larger. MOD_ALPHA_FADE_WIDTH may be a dict
              {name: width, "default": width} when the statistics have
              different units; a number applies to all, as before. One
              condition gives the same alpha as before (checked bit for bit
              on synthetic arrays). Commented examples next to
              MOD_ALPHA_SOURCE. Needs the femtic.py of the same date
              (parse_alpha_expression, alpha_from_expression). The drawing
              itself was not run here. AI-generated; review before
              production use.
```
