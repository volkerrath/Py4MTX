# femtic_viz -- changelog

Change history of `femtic_viz.py` and its readme `femtic_viz_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2027-01-02  Claude Sonnet 5.6 (Anthropic)

Depth axis of the borehole figures below sea level or below surface:
BoreholeFigureOptions.depth_ref and plot_borehole_logs(depth_ref=...), default "sea"; new
surface_depth_view(). Axis label now says "depth below sea level". Needs femtic.py of the same date.
AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_viz_readme.md`)

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2025-12-23 | vrath | Created (with ChatGPT GPT-5 Thinking). |
| 2026-03-24 | Claude | Added `plot_data_ensemble` and `plot_model_ensemble`. |
| 2026-03-29 | Claude | Added `n_sites` to `plot_data_ensemble` (random site draw). Fixed `ocean_value` default: `1e-10` → `3e-1` Ohm·m. Added `ocean_color` (`'lightgrey'`) to all Matplotlib plotting helpers. |
| 2026-03-30 | Claude | Fixed `plot_data_ensemble`: replaced `fem.read_observe()` with `fem.read_observe_dat()`; added `_observe_to_site_list()`. Fixed ρ_a unit mismatch: FEMTIC Z in SI Ω → scaled by `1/(μ₀×10³)` to mV/km/nT. Split `show_errors` into `show_errors_orig` / `show_errors_pert`. |
| 2026-04-02 | Claude | Added `xlim`, `ylim`, `zlim` to `plot_model_ensemble`. |
| 2026-04-03 | Claude | Added `alpha_orig`/`alpha_pert` to `plot_data_ensemble`. Added `mesh_lines`/`mesh_lw`/`mesh_color` to `plot_model_ensemble`, `map_slice_from_cells`, `curtain_from_cells`, `plot_points_matplotlib`. |
| 2026-04-12 | Claude | Added `comp_markers` / `markersize` / `markevery` to `plot_data_ensemble`. Added `error_style_orig` / `error_style_pert` (`'shade'` / `'bar'` / `'both'`). Multi-panel `what` list redesign; `axs` shape `(n_samples, n_panels)`. |
| 2026-05-13 | Claude | Added `plot_model_3d` (PyVista 3-D renderer). Added `plot_ensemble_slices` (exact tet-plane intersection, member × slice layout, optional mean/std/median rows). |
| 2026-05-26 | Claude Sonnet 4.6 | Moved `plot_model_slices` (all inner geometry helpers) and `plot_borehole_logs` from `femtic_mod_plot.py` into this module. Added `import math`, `import os`. Added `vtu_file` to `plot_model_3d`. |
| 2026-05-31 | vrath / Claude Sonnet 4.6 | Added per-panel `invert_x` key to `plot_model_slices` and `plot_ensemble_slices`. Fixed `_outline_curtain_top` calls (removed). Fixed `read_femtic_mesh` node-coordinate column swap and index assignment. |
| 2026-06-03 | Claude Sonnet 4.6 | `plot_borehole_logs`: log-scale Ω·m x-axis; `z_top="surface"`; lat/lon legend; per-trace Line2D style; `npz_file` NPZ export with JSON header. Added `_sample_borehole_logs()` private helper (shared by `plot_borehole_logs` and `plot_model_slices`). `plot_model_slices`: added `borehole_sites` / `borehole_style` / `borehole_clim` / `borehole_shared` / `borehole_resolve_xy` for embedded borehole columns. |
| 2026-06-04 | vrath / Claude Sonnet 4.6 | Script-level split only: `femtic_mod_plot_slice.py` drives `plot_model_slices`; new `femtic_mod_plot_bh.py` drives `plot_borehole_logs`. Both functions and `_sample_borehole_logs` remain in this module. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: fixed a depth-axis sign bug in the `"ns"`/`"ew"` curtain-panel branches. Polygon y-coordinates are plotted as `-depth`, but the `zlim` override applied `ax.set_ylim([zlim[1], zlim[0]])` with the *positive* depth values, so the axis range never overlapped the plotted data whenever `zlim` was actually set — panels came out blank or upside down. Fixed to negate `zlim` to match the data convention. No effect when `zlim=None` (the previous default), which is why this went unnoticed until callers (`femtic_ens_post.py`'s `MOD_ROI_AUTO`) started passing an explicit `MOD_ZLIM`. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_ensemble_slices`: fixed two independent bugs in the `"ns"`/`"ew"` curtain panels. (1) This function has its own local `_axis_slice_params` (separate from `plot_model_slices`'s), which set `inv=[True, True, False]` for axis 0/1. The resulting `v_ax` already works out to `[0,0,-1]` (plotted depth = `-depth`), which is already the correct top-shallow/bottom-deep orientation under matplotlib's default axis direction — so the `invert_yaxis()` triggered by `inv=True` was flipping it a second time, putting deep at the top. `inv` is now `[False, False, False]` for these two axes. (2) The per-panel `zlim` override applied `ax.set_ylim([zlim[1], zlim[0]])` using the *positive* depth values directly against that same `-depth` data convention, so a positive `zlim` never overlapped the plotted data — same root cause as the `plot_model_slices` fix above, just a separate code path; now negates `zlim` to `ax.set_ylim([-zlim[1], -zlim[0]])`. (`"map"` panels were never affected by either bug. A spot-check of the `"plane"` panel's `invert_v=True` at a representative strike/dip suggests it's correctly oriented as-is — its `v_ax` sign is strike/dip-dependent, unlike the fixed axis-aligned ns/ew case — but this was not exhaustively verified across all strike/dip combinations.) |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Documentation fix only (no code change in this module): added missing `tick_fontsize` / `label_fontsize` rows to the `plot_model_slices` and `plot_ensemble_slices` parameter tables above — both parameters already existed in the actual function signatures (since the 2026-07-09 / earlier updates) but were never documented here. Prompted by adding `MOD_TICK_FONTSIZE`/`MOD_LABEL_FONTSIZE`/`ENS_TICK_FONTSIZE`/`ENS_LABEL_FONTSIZE` config to the calling scripts (`femtic_ens_post.py`, `femtic_gst_prep.py`, `femtic_rto_prep.py`, `femtic_nss.py`), which previously had no way to override these font sizes at all. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: added a `show` parameter (default `False`). Previously a figure was either saved (`plot_file` given) or shown interactively (`plot_file=None`) — never both, so callers running in an interactive environment (Spyder, Jupyter) that also wanted to save to disk never saw the figure inline. `show=True` now calls `plt.show()` in addition to `fig.savefig()` when `plot_file` is given; `show=False` (default) preserves prior save-only behaviour. `plot_ensemble_slices` applies this to both the joint figure and per-member figures (`per_member_file=True`). |
| 2026-07-27 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: added `plt.close(fig)` after the save/show block and now returns `fig`, matching `plot_ensemble_slices`'s existing behaviour. Previously the figure was never closed, so the per-member QC/model-slice loops in `femtic_rto_prep.py` and `femtic_gst_prep.py` (`_plot_member_slices`, called once per `VIZ_SAMPLES` entry) leaked one open figure per call, eventually triggering matplotlib's "more than 20 figures have been opened" `RuntimeWarning` and growing memory use over long ensemble runs. No caller changes required — the return value is optional to use. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: fixed a site-marker elevation sign bug in the `"ns"`/`"ew"`/`"plane"` curtain/plane panels. Mesh polygons plot `v = -z_mesh` (z positive-down), and since `site.dat`'s `elev` column is standard positive-up elevation with `z_mesh = -elev`, a site's correct plotted v-coordinate is `-z_mesh = -(-elev) = +elev` — the same sign the mesh polygons already use. The site-marker code instead plotted `-elev` (the opposite sign): a station on a topographic high (`elev > 0`) appeared *below* the surface and vice versa, while the surrounding topography (drawn from the mesh) was correctly oriented — an inconsistency that reads as "still upside down" even after the two prior 2026-07-25 sign fixes above, which only affected the mesh-polygon axis range/orientation, not this separate site-marker computation. Fixed in all three branches (`ns`/`ew`: `-elev*dz_sc` → `elev*dz_sc`; `plane`: same fix, though that panel's own mesh-polygon orientation uses a separate strike/dip-dependent `v_ax` + `invert_v=True` convention that was not independently re-verified in this pass). |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: `ns`/`ew` curtain panels' depth axis showed *negative* tick labels (`0, -2.5, -5, ..., -20`) even though the vertical orientation itself (shallow top / deep bottom) was already correct after the prior sign fixes — the negative numbers came from the internal `-depth` plot coordinate leaking into the displayed ticks. Added a `matplotlib.ticker.FuncFormatter` on the y-axis of `ns`/`ew` panels in both functions that displays the tick's positive-down value instead (internal `-15` → label `"15"`), so depth reads as positive-down, while the internal plotting convention (needed for correct stacking order) is unchanged. Not applied to `"plane"` panels (down-dip axis, separate convention, not independently re-verified). |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: found and fixed the actual remaining cause of "still upside down" in the `"ns"`/`"ew"` curtain panels — a **double negation**. `_slice_geometry()` already projects each 3-D intersection point onto `v_ax = [0,0,-1]`, so the `pz` unpacked from its returned `polys` is already `-z_mesh`. The `polys_d` line then negated it *again* (`-pz`), giving effective `v = +z_mesh`: underground structure (large positive `z_mesh`, z positive-down) landed at large positive `v` — entirely outside any sane `zlim` window like `[-20,0]` km — while only the small above-datum sliver (topography) stayed visible, with its sense flipped besides. This exactly matches the reported figures: a thin, topography-shaped coloured strip near the top of the window and a uniform blank/grey field below, even though `"map"` panels at the same depths (a different code path) showed real structure throughout. Fixed by using `pz` directly instead of negating it again, in both the `"ns"` and `"ew"` branches. The `"plane"` branch was checked and does **not** have this bug — it passes `_slice_geometry`'s `polys` straight through with no second transform. No changes were needed to the prior zlim-sign fix, the site-marker elevation-sign fix, or the depth-tick-label formatter above — all three were built on the (correct, as it turns out) assumption that `v = -z_mesh`, which is what this fix now actually produces. |
| 2026-08-10 | Claude Sonnet 5 (Anthropic) | `plot_model_slices` / `plot_ensemble_slices`: fixed `"ns"` curtain panels plotting **mirrored left-right** relative to true geography — a distinct bug from the depth-axis fixes above (that family of fixes covered the *vertical* axis; this one is the *horizontal* axis of the N-S panel only). In the nested `_axis_slice_params(axis, val)` helper (a separate copy in each function), `u = cross(n, ref)` with the shared `ref=[0,0,1]` gives `u=[0,-1,0]` (negative northing) for `axis=0` ("ns") but `u=[1,0,0]` (positive easting) for `axis=1` ("ew") — an asymmetry from sharing one reference vector across axes, never compensated downstream. Increasing real northing therefore plotted *left* instead of right, while the `"S"`(left)/`"N"`(right) compass-corner labels in `plot_model_slices` assumed the untouched (unmirrored) convention, so data and labels were both wrong in a way that didn't cancel out. Verified against two real ensemble QC figures (`misti_gst_suzuki_ext_err_boot`, `misti_gst_suzuki_rnd_err_boot`): a resistive body sitting north-central in the `"map"` panels appeared on the `"S"` side of the `"N-S"` curtain panel in both. Fixed by flipping `u` only for `axis == 0` (not `v`, which the already-fixed depth handling above relies on being `[0,0,-1]`) in both functions' copies of the helper — `"ew"` and `"map"` panels were unaffected by the bug and are unchanged by the fix. Also added a `tick_decimals` parameter to both functions (see updated parameter tables above; `None` = unchanged formatting) to control decimal digits on depth / easting-northing / lat-lon tick labels. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Added `plot_convergence_bar()`: standalone bar chart of per-member nRMS (e.g. from `femtic.cnv`), coloured/hatched by status (`"accepted"` / `"rejected_nrms"` / `"missing_cnv"` / `"missing_model"`, inferred from a `threshold` when not supplied explicitly). Members with no usable nRMS (`None`/NaN) render as a small hatched "n/a" stub bar rather than being silently dropped. Sortable by nRMS (ascending, missing sort last) or original order; optional dashed threshold line and per-bar value labels. Used by `femtic_ens_post.py`'s new `MOD_CONV` convergence diagnostic (see `femtic_ens_post_readme.md`). No changes to any existing function. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Added `plot_convergence_histogram()`: binned, stacked-by-status companion to `plot_convergence_bar` for large ensembles, where a one-bar-per-member chart becomes a wall of rows. Bins nRMS into `"auto"` (default 15) or a fixed number of equal-width bins, stacks accepted/rejected_nrms counts per bin, and tallies members with no usable nRMS into one extra `"missing"` bar appended after the last numeric bin (split by `missing_cnv`/`missing_model` if both present) rather than dropping them. Factored the shared status → color/hatch/legend default map out of `plot_convergence_bar` into a new `_conv_status_style_map()` module helper, used by both functions (no behaviour change to `plot_convergence_bar`). Now `femtic_ens_post.py`'s default `MOD_CONV` rendering (`MOD_CONV_PER_MEMBER=True` switches back to `plot_convergence_bar`; see `femtic_ens_post_readme.md`). |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | `plot_convergence_histogram()`: changed the bin range to cover only members whose status is in the new `binned_statuses` parameter (default `("accepted",)`) instead of the full finite nRMS range. Rejected members no longer get real bins at all — they're always lumped into one aggregate `"rejected"` bar (new `show_rejected_bar` parameter, default `True`), appended after the numeric bins next to the existing `"missing"` aggregate bar. A single far-over-threshold rejected member could previously stretch the shared bin range and compress the entire accepted population into an unreadable sliver at one edge of the plot; that's no longer possible. Removed the now-meaningless `status_order` parameter (only `binned_statuses` gets real bins now). `plot_convergence_bar` is unaffected. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: added a `show_model_centre` parameter (default `True`). On `"map"` panels, whenever `display_coords` is `"utm"`/`"latlon"` (axes not in intrinsic model-local coordinates), marks the model origin (model-local x=0, y=0) so the mesh centre stays identifiable once the axes are relabelled — no-op for `display_coords="model"`. Default style: black `"+"`, `ms=10`; never gets a legend entry. Style is overridable via a `map_markers` entry carrying `"is_model_centre": True` instead of `"latlon"` — that entry is filtered out of the regular per-panel `map_markers` loop before rendering (so it never needs a `"latlon"` key and can't collide with a real marker). `plot_ensemble_slices` is unaffected — it has no `display_coords` support and always plots in model-local metres, where a model-centre marker adds no information. |

### Provenance table (readme)

| 2026-09-25 | Claude Opus 5.5 (Anthropic) | `plot_model_slices`: new `alpha_mode="direct"` (raw alpha-file value = polygon alpha, clipped to [0, 1]; NaN/<=0 omitted). Fixed the inverted `"fade"` formula (`clip(w/thresh)` -> `clip(1 - w/thresh)` for `thresh < 0`, now matching the docstring). **Behaviour change** for any caller using `alpha_mode="fade"` with `alpha_blank_thresh < 0`: fading now goes the documented way. Unknown `alpha_mode` raises. New `cbar_label` (default `"log10(rho / Ohm*m)"`) and `air_log10_thresh` (default `8.0`) parameters. Auto `clim` now excludes air (region 0 / log10 > `air_log10_thresh`), ocean (region 1 at `ocean_value`) and non-positive values, computed from raw element values (previously region 1 was forced to `ocean_value` even for land models). Colourbar built from a plain `ScalarMappable`, so faded panels keep an opaque colourbar. |
| 2026-09-25b | Claude Opus 5.5 (Anthropic) | Fix for the 2026-09-25 colourbar change: its `ScalarMappable` was named `_sm`, which shadowed the site-marker dict `_sm` in `plot_model_slices`, so every map panel after the first one with sites raised `TypeError: '_ScalarMappable' object is not iterable`. Renamed to `_cb_mappable`.  Legend now drawn only when a labelled artist exists (silences the `No artists with labels found` warning when `site_marker` has `label=None`). |
| 2026-09-25c | Claude Opus 5.5 (Anthropic) | `plot_model_slices`: new `figure_title_fontsize` parameter; default for the figure title (file name) raised from `label_fontsize + 2` to `label_fontsize + 6`. |
| 2026-09-26 | Claude Sonnet 5 (Anthropic) | `plot_model_slices`: the model-centre marker (`show_model_centre`) was being drawn correctly but was effectively invisible in practice — a thin black `"+"` at `ms=10`/`zorder=12` is easily lost against the axes frame, ticks, and the (also black by default) site markers. Changed the default style to a large yellow star with a black edge (`marker="*"`, `markerfacecolor="yellow"`, `markeredgecolor="black"`, `ms=14`, `mew=1.2`) at `zorder=15`, above every other map-panel artist including site markers, so it now reads unambiguously against any colormap. No change to the on/off logic (still `"map"` panels only, still requires `display_coords in ("utm", "latlon")`); still overridable via a `map_markers` entry with `"is_model_centre": True`. |
| 2026-10-07 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: `"plane"` panels with `dip = 90` (vertical sections) rewritten. The legacy basis put elevation on the horizontal axis and along-strike distance on the vertical axis for vertical planes. They now follow the `"ns"`/`"ew"` convention: horizontal = along-strike distance from `point`, always in model km (independent of `display_coords`), vertical = depth (positive-down tick labels, `zlim` honoured), optional spec-level `xlim` = along-strike range in m relative to `point`, compass corner labels (e.g. `SW`/`NE`), equal aspect, correctly projected site markers. Spec: `dict(kind="plane", point=[x, y, 0.], strike=45., dip=90., invert_x=False, xlim=None)`; for `dip = 90` `strike` is a geographic azimuth clockwise from north (45 = SW left, NE right). Dipping planes (`dip != 90`) are unchanged. Verified on a synthetic mesh with a conductor 4.2 km NE of the origin (appears on the NE side of the 45 deg section, absent from the 135 deg section). |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | `read_femtic_mesh()` removed from `femtic_viz.py`; the only mesh reader is now `femtic.read_femtic_mesh(path, swap_xy=None) -> (nodes, conn)`. Internally `femtic_viz` wraps it in a private `_load_mesh()` returning a `FemticMesh`. The x/y column swap added 2026-05-31 is no longer applied by default; it is an option (`swap_xy=True`, or set `femtic.MESH_SWAP_XY = True` once for a whole run) for meshes stored as x = northing, y = easting. Outside callers of `fviz.read_femtic_mesh(path)` must switch to `nodes, conn = fem.read_femtic_mesh(path)`. |
| 2026-10-22 | Claude Sonnet 5.5 (Anthropic) | `_observe_to_site_list`: VTF / PT stations with 0 frequencies (dummy VTF stations of the `OWNER_ELEMENT -1` layout) are skipped, since they hold no data. Reading of the 4-6 token station lines is in `femtic.read_observe_dat` (see `femtic_readme.md`, 2026-10-22). No other change. |
| 2026-10-27 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `vert_exag` (vertical exaggeration of ns / ew / vertical-plane panels from the real axis units, so it also works for `display_coords="latlon"`, where the legacy `equal_aspect` has no effect; `None` = unchanged, defaults checked pixel-identical) and optional reference model `reference_file` / `reference_levels` / `reference_style` / `reference_label` / `reference_ocean_value` / `reference_air_log10_thresh` (exact iso-resistivity lines from shared polygon edges between cells of different level class; new helper `_class_boundary_segments`; `ValueError` for a reference on another mesh). `plot_borehole_logs`: new `reference_file` / `reference_style` / `reference_label` (dashed twin profile per borehole, `reference_rho_<name>` in the NPZ). **Fix** in `plot_borehole_logs`: the depth axis was inverted once per borehole, so it pointed *upward* for an even number of boreholes -- now inverted only if not already. Doc fix: `air_color` default is `"white"`. AI-generated; review before production use. |
| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | New: `plot_nrms_histogram` (per-member nRMS, accepted / rejected stacked), `BoreholeFigureOptions`, `plot_boreholes`, `plan_borehole_figures`, `draw_borehole_figures`, `borehole_view`, `borehole_line_style`, `heat_display`, `heat_style`, `heat_log_ticks`, `heat_norm`, `depth_edges`. Moved from `femtic_ens_post.py` (now `femtic_data_misfit.py`, method `"nrms"`, and `femtic_ens_plot_bh.py`); no existing function was changed. |
| 2026-11-08b | Claude Sonnet 5.5 (Anthropic) | New: `plot_model_slices_robust`, `append_catalog_page` (batches of single-model figures, `femtic_mod_plot_slice.py` / `femtic_mod_plot_bh.py`). `plot_borehole_logs` now also returns its figure (it returned `None`; the figure is left open as before). |
| 2026-11-09 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: `figure_title=""` / `False` = no figure title; new `panel_titles` (False = no panel titles); new `cbar_location` (None / "panel" = one colour bar per panel as before; "right" / "left" / "top" / "bottom" = one joint colour bar for the whole panel grid), `cbar_shrink`, `cbar_thickness`. The joint bar is placed in a strip reserved in the `tight_layout` rectangle (a plain `fig.colorbar(ax=[all axes])` rescales every panel position and makes the titles / axis labels of neighbouring rows collide). Default arguments: output pixel-identical to the previous version (checked). `BoreholeFigureOptions.suptitle`: `None` / `False` = no figure title. `plot_nrms_histogram`: docstring only (`title=None` was already "no title"). AI-generated code -- review before production use. |
| 2026-11-09b | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: dipping `"plane"` panels (dip != 90) rewritten: `strike` is the geographic azimuth for every dip (dip towards `strike + 90`), axes are along-strike and down-dip distance from `point` (km if `depth_km` else m, true aspect where the layout supports it, column width from the real spans), default extent = plane cut with the `xlim` x `ylim` x `zlim` box, per-spec `xlim` / `ylim`, compass corner labels, in-plane site markers; the old panel was sheared and labelled "km" while showing metres. `dip` outside [0, 180] raises `ValueError`. `dip = 90` and all other kinds unchanged (pixel-identical). `plot_ensemble_slices`: same plane frame and default extent; the figure-level limits are no longer applied to the plane axes (they overrode the inversion, depth pointed up). New private helpers `_strike_dip_frame`, `_plane_roi_extent`. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `polylines` argument (dict of 3-D polylines drawn on the map and vertical panels; `points` model-local m or CRS-tagged `"utm"` / `"latlon"`, `style`, `label`, `kinds`, `max_dist` (slab projection on vertical sections, default `projection_dist`), `z_range` (maps); legend entries, axis limits never changed; `None` / `{}` = figure pixel-identical to before, checked). New public functions `slice_intersection_polyline` (line in which two slices meet, any of map / ns / ew / vertical or dipping plane, clipped to the ROI box and the finite extents of the slices; `None` if parallel or outside) and `slice_intersection_polylines` (ready `polylines` entries for pairs of slices); new private helpers `_slice_frame`, `_slice_label`, `_line_style`, `_clip_polyline_to_slab`, `_prepare_polylines`. Tests: `test_femtic_viz_polylines.py` (synthetic mesh; intersection points lie in both planes to ~1e-9 m, expected line positions from independent formulas). `femtic.polylines_km_to_m` converts the km settings of `femtic_ens_plot_slices.py`. Not used by `plot_ensemble_slices`. AI-generated code -- review before production use. |
| 2026-11-11b | Claude Sonnet 5.5 (Anthropic) | Titles and colour bar position for all plot scripts. New public helpers `check_cbar_location`, `resolve_title` (the former `_title_for()` of `femtic_ens_plot_slices.py`) and `add_colorbar`. `plot_ensemble_slices`: new `figure_title`, `figure_title_fontsize`, `panel_titles`, `cbar_location`, `cbar_shrink`, `cbar_thickness` (joint colour bars at right / left / top / bottom; new private helpers `_cbar_tracks`, `_joint_cbar_geometry`, `_place_joint_colorbars`). `BoreholeFigureOptions`: new `heat_cbar_location`, `heat_cbar_shrink`, `heat_cbar_thickness`, `panel_titles`. `plot_borehole_logs`: new `panel_titles`, `figure_title_fontsize`; `figure_title=""` = no title. Defaults: figures pixel-identical to before (checked). **Fix:** `plot_ensemble_slices` raised `AttributeError` on Matplotlib 3.11 (`matplotlib.cm.colormaps` removed), now `plt.get_cmap(name).copy()`. Tests: `test_femtic_viz_titles_cbar.py`, `test_femtic_viz_ens_titles_cbar.py`, `test_femtic_viz_bh_cbar.py`. AI-generated code -- review before production use. |
| 2026-11-11c | Claude Sonnet 5.5 (Anthropic) | **Fix:** `plot_boreholes` panel placement with a heat-map colour bar at a chosen side (`heat_cbar_location` `"top"` / `"bottom"` / `"left"` / `"right"`, or `heat_cbar_thickness`). The bar was added after `tight_layout` and took its space from the panels, which squeezed the rows of a multi-row figure (the x label of one row ran into the titles of the next) and left a wide empty strip between the panels and the bar. Now the strip for the bar is reserved in the `tight_layout` rectangle first (`_joint_cbar_geometry`) and the bar is put into it afterwards (`_place_joint_colorbars`, which now also takes an `extend` entry), as in `plot_model_slices`. Default placement (`heat_cbar_location=None`, no thickness) unchanged; an explicit `"right"` now also uses the strip, and the bar thickness defaults to that of the slice figures. Tests added to `test_femtic_viz_bh_cbar.py` (rows do not collide, bar clear of the text and 0.1 in from it on every side, row spacing independent of the bar); they fail with the former code. AI-generated code -- review before production use. |
| 2026-11-12 | Claude Sonnet 5.5 (Anthropic) | Fault planes on slice figures. New public `slice_overlay_polylines()`; `plot_model_slices`: a slice spec with `overlay` (`True` or `Line2D` keywords, optional `label`) is drawn as a line on every other panel (trace on maps, dipping line on sections; clipped to the ROI box and the extent of the flagged slice; each line on its own panel only). New polyline-entry key `panels` (panel index or list of 0-based indices; default all). With `femtic.py` of the same date, `kind="profile"` takes `dip` and so defines a fault from two surface points. No `overlay`, no `panels`: figures byte-identical to before (checked on a synthetic mesh, default slices + polylines). New slice-spec key `panel=False`: the spec is no panel, only the source of its `overlay` lines (fault trace in all slices without a fault panel); panel numbers of `panels` count displayed slices. `plot_ensemble_slices` handles `overlay` / `panel=False` too (line in every row of the column; no legend). Tests: `test_femtic_fault_plane.py` (26 cases; synthetic mesh with a conductive fault zone; plot_model_slices and plot_ensemble_slices; mutation-checked). AI-generated code -- review before production use. |
| 2026-11-15 | Claude Sonnet 5.5 (Anthropic) | **Fault plane limited to its defining points.** New slice-spec keys `limit_km` (km; default `0.0` for a fault = profile with `dip != 90` or with `overlay`; `> 0` widens, `< 0` narrows the stretch p1-p2 at both ends; `None` = off) and `alpha_outside` (default `0.25`). `slice_overlay_polylines` splits each overlay line at the ends of the stretch (inside = style as given, outside = `alpha_outside`, `0` = not drawn; entries `..._out<k>`); `plot_model_slices` and `plot_ensemble_slices` fade the fault panel itself outside the stretch (white veil). New private helpers `_fault_limit_range`, `_split_polyline_by_strike_range`, `_fault_veil`. Faults with `dip != 90` or `overlay` now show the part outside the points fainter by default (`limit_km=None` restores the old look); every other figure is byte-identical to before (checked against the previous module: plain plane, vertical fence profile, overlay and fault panel with `limit_km=None`). Tests (`test_fault_limit.py`, 84 checks): the stretch geometry, the exact cuts, the legend label, the panel positions, the veil, and real figures of a synthetic tetra mesh with a conductive fault zone (plot_model_slices and plot_ensemble_slices, Agg backend); not tried on a real model. AI-generated code -- review before production use. The step at the points of this first version was replaced by a fade the same day (next row). |
| 2026-11-15b | Claude Sonnet 5.5 (Anthropic) | **`alpha_outside` fades.** The opacity of a fault outside its defining points now falls linearly from 1 at the ends of the stretch to `alpha_outside` over the new spec key `fade_km` (default `2.0` km; `0` / `None` = the abrupt step of the first version; `alpha_outside=0` fades to fully transparent), like `alpha_mode="fade"`. `slice_overlay_polylines` returns one entry per panel (no more `..._out<k>`), cut at the ends and at the 16 steps of the fade, with the new entry key `alpha_fn` (opacity factor per segment, multiplies the style's `alpha`: `alpha_outside` is now relative to it, not absolute). New private `_FadeLine2D` (a `Line2D` with an opacity per segment, drawn as stacked layers: no seam, dash pattern continuous, butt caps) and helpers; the fault panel's veil is a stack of overlapping rectangles. `_prepare_polylines` carries `alpha_fn`; `_fault_limit_range` returns `(lo, hi, alpha_outside, fade)`. Without `limit_km` nothing changes (byte-identical figures). AI-generated code -- review before production use. Tests (`test_fault_limit.py`, 114 checks; `test_fade_draw.py`, 36 checks): the ramp and its staircase, exact cuts, dash positions of a faded dotted / dashed / dash-dot line equal to the plain line's within 1 px, no seam in a solid line, veil pixels over black, real figures of a synthetic mesh (plot_model_slices, plot_ensemble_slices; Agg, png / pdf / svg); not tried on a real model. |
| 2026-11-15c | Claude Sonnet 5.5 (Anthropic) | **Point markers on the vertical sections.** `plot_model_slices(map_markers=...)`: entries take the new keys `depth` (m, positive down), `depth_err` (+- depth bar; `err_color`, `err_lw`, `err_cap`), `kinds` (`"map"`, `"ns"`, `"ew"`, `"plane"`, `"vertical"`, `"all"`; default `"all"` with a depth, else `"map"`) and `max_dist` (m, default `projection_dist`). With a depth a marker is also drawn on the ns / ew / vertical and dipping plane sections within `max_dist` of the section (distance measured to (x, y, depth)); the bar is the depth direction projected into the plane. The `is_model_centre` entry takes the same keys (e.g. a black cross on maps and sections) and its `name` is now used as legend label (it was ignored). Section markers are artists of the panel (no change of the axis limits); markers whose position is inside the final view are un-clipped. The legend is drawn above the white veil of a limited fault panel (zorder 6.5; the text was washed out there). **Changed:** lat/lon entries without `latlon_to_model_fn` are skipped with a message (they were drawn at the model origin). New private `_prepare_point_markers`. Entries with the old keys draw as before (figures byte-identical to the previous module, checked for maps, sections and sites). Tests: `test_markers.py` (positions on ns / ew / vertical / dipping sections against independent formulas, tolerance, limits, legends, byte-identity), `test_script_markers.py`. Not in `plot_ensemble_slices`. AI-generated code -- review before production use. |
| 2026-11-20 | Claude Sonnet 5.5 (Anthropic) | **Phase wraps in `plot_data_ensemble`.** New keywords `phase_wrap_mode` (`"direct"` default, `"short"`, `"off"` = as before), `phase_wrap_style` and `phase_wrap_range`, passed to the `'phase'` panels only: a curve that jumps by more than half the window is interrupted and the two points are joined by a dotted line. The component markers skip the connection lines. Needs `data_viz.py` of the same date. AI-generated; review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | **Borehole figures for single models** (`femtic_mod_plot_bh.py`). `BoreholeFigureOptions`: new `shared`, `markers` (new `annotate_borehole_markers`), `key_labels`, `ref_follows_color`, `catalog`. Defaults draw as before. `plot_borehole_logs` is unchanged but no longer used by the mod script. AI-generated; review before use. |
| 2026-11-26b | Claude Sonnet 5.5 (Anthropic) | Optional single-panel figures: new `single_panel_jobs`; `draw_borehole_figures(name_suffix=...)`, `BoreholeFigureOptions.depth_range`. Defaults draw as before. AI-generated code -- review before production use. |
| 2026-11-29 | Claude Sonnet 5.5 (Anthropic) | Geographic CRS tags: `"latlon"` = `[lat, lon]`, new `"lonlat"` = `[lon, lat]` (`util.geo_to_latlon`). **Breaking:** polyline points tagged `"latlon"` were read as `[lon, lat]` before; write `"lonlat"` or reorder. `map_markers` take `latlon=` or `lonlat=`; borehole `x` / `y` accept both tags. Positions far outside the survey's UTM zone (usually lat / lon exchanged; not every exchange can be noticed) raise `ValueError`; for a polyline the median point is tested. Needs `util.py` and `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-11-30 | Claude Sonnet 5.5 (Anthropic) | `plot_model_slices`: new `panel_align` (`None` default, `"center"`, `"left"`, `"right"`, `"point"`) and `align_point`: horizontal alignment of the panels stacked in one grid column (new `check_panel_align`, private `_resolve_align_point`, `_align_panels`). Default figures unchanged. Tested on a synthetic mesh only (Agg). AI-generated code -- review before production use. |
| 2026-12-02 | Claude Sonnet 5.5 (Anthropic) | **Density isolines in `plot_boreholes`.** New draw key `"isolines"` (contour lines of the same per-depth histogram as `"heatmap"`; an alternative to the heat map and the member curves, or on top of the heat map). `BoreholeFigureOptions`: new `iso_levels`, `iso_cmap`, `iso_smooth`, `iso_labels`, `iso_label_fmt`; per-entry `"iso_levels"` / `"iso_smooth"` and `MOD_BH_STYLE["isolines"]` (contour keywords). New `DENSITY_KEYS`, `has_density`, `isoline_levels`, `smooth_density`, `isoline_style`, `draw_isolines`. `plan_borehole_figures` counts panels with isolines for the colour scale; the colour bar is taken from the isolines when there is no heat map (ticks at the levels). Needs `femtic.py` of the same date. Figures without `"isolines"` are byte-identical to before (five synthetic cases, Agg). Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02b | Claude Sonnet 5.5 (Anthropic) | **log(pdf) density plot in `plot_boreholes`.** `heat_display(frac, cs, edges=None)`: new norm `"pdf"` (fraction / bin width in log10 rho). `BoreholeFigureOptions`: new `heat_floor` (empty bins in the lowest colour, log scale), `heat_cbar_log10` (colour bar ticks and label in log10; `log(pdf)` with `"pdf"`), `x_log10` (resistivity axis labelled 0, 1, 2 ...), `depth_scale` (`"linear"` default, `"log"` = depth below the top on a log axis). New `rel_depth_view`; `depth_edges(depth, log=False)`. Isolines are coloured level by level (no log norm for `contour`, which masked z <= 0). Defaults draw as before: figures without the new options are byte-identical to the previous version (five synthetic cases, Agg). Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02c | Claude Sonnet 5.5 (Anthropic) | **White background of the density heat map.** `BoreholeFigureOptions`: new `heat_white_bg`. On any colour scale (log, linear, sqrt) the empty bins and the bins below the lower end of the colour scale (`vmin`) are left blank, so the white axes background shows. Before, a linear / sqrt scale drew empty bins in the lowest colour (`heat_floor` had no effect there), and on every scale bins below `vmin` were drawn in the lowest colour. Takes precedence over `heat_floor`. Default `False`: figures are unchanged. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-02d | Claude Sonnet 5.5 (Anthropic) | **Colour-scale norm `"count"` (members per bin).** `heat_display(frac, cs, edges=None, n=None)`: `"count"` = fraction x `n`, rounded (`n` = profile key `n_ens` of `femtic.sample_boreholes()`; `ValueError` without it); the colour bar reads `members per bin` (`log10(members per bin)` with `heat_cbar_log10`) and has integer ticks on a linear / sqrt scale. The profile views are passed to `heat_display` with their `n_ens`. Other norms and all defaults unchanged (18 synthetic cases byte-identical to the previous version). Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated code -- review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | **Radius statistics in `plot_boreholes`.** Draw keys `rad_avg` / `rad_med`, new `RADIUS_LINE_STYLE`; legend text with the radius; on shared axes the borehole colour (solid mean drawn dotted). Figures without a radius are unchanged. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-12b | Claude Sonnet 5.5 (Anthropic) | Repair: a patch had been applied twice; removed the second, identical copy of `_select_sites`, `select_data_sites` and `_plot_data_by_site`, of the `DEFAULT_COMP_COLORS` / `_PANEL_KEY` / `_PANEL_TITLE` constants and of doubled docstring text. No change in behaviour. AI-generated; review before production use. |
| 2026-12-13 | Claude Sonnet 5.5 (Anthropic) | `plot_data_ensemble`: legend names original and perturbed data (`layout="site"`: one entry per component and data set, drawn like its curve, two columns; `"sample"`: extra solid / dashed entries); new `orig_label` / `pert_label`. `plot_model_slices`: new slice-spec key `model_file` (that panel shows another model on the same mesh); slice geometry computed once per plane. New `compare_panel_slices(slices, model_files, labels) -> (panels, nrows, ncols)`. Figures without `model_file` unchanged (checked on a synthetic mesh). Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-13 | Claude Sonnet 5.5 (Anthropic) | `plot_data_ensemble`: if the files of all selected members are byte-identical to the original (data not perturbed), only the original data are drawn and named (errors shown if either `show_errors_*` asks for them). Before, the same curves were drawn twice and labelled as perturbed. Tested on synthetic data only. AI-generated; review before production use. |

## From the module docstring (`femtic_viz.py`)

```text
Provenance:
    2025-12-23  vrath   Created (with ChatGPT GPT-5 Thinking).
    2026-03-24  Claude  Added plot_data_ensemble and plot_model_ensemble
                        for RTO ensemble diagnostic plots.
    2026-03-29  Claude  Added n_sites parameter to plot_data_ensemble for
                        random site sub-sampling per row.
                        Fixed ocean_value default: 1e-10 -> 3e-1 Ohm.m in
                        prepare_rho_for_plotting and
                        unstructured_grid_from_femtic.
                        Added ocean_color parameter (default 'lightgrey') to
                        plot_points_matplotlib, plot_map_grid_matplotlib,
                        plot_curtain_matplotlib, map_slice_from_cells,
                        curtain_from_cells, and plot_model_ensemble.
    2026-03-30  Claude  Fixed plot_data_ensemble: replaced non-existent
                        fem.read_observe() with fem.read_observe_dat();
                        added _observe_to_site_list() helper to flatten the
                        nested blocks->sites structure and build Z/Z_err/T/P
                        complex arrays for data_viz.datadict_to_plot_df;
                        plotter now iterates per-site rather than passing the
                        whole file dict; n_sites sub-sampling now operates on
                        site index list rather than dict keys.
    2026-03-30  Claude  Fixed rho_a unit mismatch in _observe_to_site_list:
                        FEMTIC observe.dat Z is in SI Ohm; data_viz assumes
                        mV/km/nT (field units). Rewrote helper to use
                        fem.observe_to_site_viz_list() as authoritative reader,
                        then scales Z by 1/(mu0*1e3) to field units before
                        passing to datadict_to_plot_df. Also simplified
                        plot_data_ensemble: removed redundant read_observe_dat
                        pre-call; _observe_to_site_list now takes file path
                        directly.
    2026-03-30  Claude  Split show_errors into show_errors_orig and
                        show_errors_pert in plot_data_ensemble (default both
                        False); raw template errors are misleading at long
                        periods, perturbed files carry reset relative errors.
    2026-04-02  Claude  Added xlim/ylim/zlim parameters to plot_model_ensemble.
                        Map slices: xlim/ylim clip easting/northing axes.
                        Curtain slices: ylim clips profile-distance axis,
                        zlim clips the depth axis. Per-slice dict keys
                        override the function-level defaults.
    2026-04-03  Claude  Added alpha_orig/alpha_pert to plot_data_ensemble
                        (opacity per curve type; defaults 1.0/0.6).
                        Added mesh_lines/mesh_lw/mesh_color to
                        plot_model_ensemble, map_slice_from_cells,
                        curtain_from_cells, and plot_points_matplotlib;
                        triplot overlay drawn after tripcolor when enabled.
    2026-04-12  Claude  Added comp_markers to plot_data_ensemble: different
                        marker symbols for diagonal (ii), off-diagonal (ij),
                        and invariant components.  Default dict maps 'ii'->'o',
                        'ij'->'s', 'inv'->'^'; pass None to disable markers.
                        Added error_style_orig / error_style_pert parameters
                        ('shade' / 'bar' / 'both') for independent control of
                        error rendering on original vs. perturbed curves; no
                        shared fallback variable.
                        Markers applied post-hoc (snapshot ax.lines before
                        plotter call, patch new Line2D objects after).
                        Fixed legend: each component gets legend=True on its
                        first occurrence; final ax.legend() deduplicates.
                        plot_data_ensemble redesigned for multi-panel layouts:
                        'what' now accepts a list of panel types (e.g.
                        ['rho', 'phase', 'tipper']); 'comps' may be a single
                        string (shared) or a per-panel list; returned axs
                        shape is (n_samples, n_panels).
    2026-04-12  Claude  Added perlims / rholims / phslims / vtflims / ptlims
                        parameters to plot_data_ensemble for optional axis-
                        limit control.  perlims sets ax.set_xlim on every
                        panel; the remaining four set ax.set_ylim on their
                        respective panel type only.  Applied post-hoc after
                        each cell is filled so underlying plotters cannot
                        override them.
    2026-05-13  Claude  Added plot_model_3d: PyVista 3-D renderer with
                        axis-aligned x/y/z plane slices, arbitrary oblique
                        plane slices, and iso-surfaces of any cell-data
                        scalar.  Outputs interactive HTML or static screenshot.
    2026-05-26  Claude Sonnet 4.6 (Anthropic)
                        plot_model_3d: added vtu_file parameter -- saves the
                        full unstructured grid (cell-centred) as .vtu/.vtk
                        for ParaView / Zenodo before any rendering.
                        plot_file=*.vtu/.vtk accepted directly (skips
                        plotter).  Added ImportError fallback for HTML export
                        when trame_vtk absent (warns, saves .png instead).
                        Added import math, import os to module imports.
                        Moved plot_model_slices (exact tet-plane intersection,
                        all inner helpers) and plot_borehole_logs from
                        femtic_mod_plot.py into this module; all formerly-
                        implicit config globals are now explicit keyword
                        parameters.  femtic_mod_plot.py reduced to config +
                        thin call wrappers.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                        plot_model_3d: added xlim/ylim/zlim; VTU export and
                        PyVista scene clipped to the same spatial box as the
                        2-D slice panels (pv.clip_box before grid.save and
                        rendering).
                        plot_model_slices: added alpha_file / alpha_mode for
                        polygon-level fading or blanking driven by a second
                        block file (log10 values, <0 = suppress).
    2026-05-31  vrath / Claude Sonnet 4.6 (Anthropic)
                        plot_model_slices, plot_ensemble_slices: added
                        per-panel ``invert_x`` key in slice-spec dicts for
                        ns / ew / plane panels.  Calls ``ax.invert_xaxis()``
                        after rendering, enabling left-right flip for direct
                        comparison with sections from other software.
                        Added highest-point lat/lon diagnostic print.
    2026-05-31  vrath / Claude Sonnet 4.6 (Anthropic)
                        plot_model_slices: actually removed the broken
                        _outline_curtain_top calls from the ns and ew
                        panel branches (the 2026-05-31 changelog entry
                        above claimed removal but the calls were still
                        present).  _outline_curtain_top drew one vertex
                        per polygon connected in x-order, producing dense
                        zigzag lines that appeared as vertical stripes
                        across the full depth of curtain panels.
                        The function definition is retained for reference
                        but is no longer called.
    2026-05-31  vrath / Claude Sonnet 4.6 (Anthropic)
                        read_femtic_mesh: swapped node coordinate columns on
                        read: FEMTIC stores nodes as (id, x=northing,
                        y=easting, z-down); femtic_viz.py uses geographic
                        convention ([:,0]=easting, [:,1]=northing).
                        Confirmed from femtic_make_cutaway_imp.py which
                        uses node_xyz[:,0] as horizontal axis of EW
                        sections (= northing in FEMTIC) and [:,1] for
                        map horizontal axis (= easting).
                        read_femtic_mesh: fixed node and element readers to
                        use the file index (parts[0]) rather than the
                        sequential loop counter, matching femtic.py's
                        read_femtic_mesh.  Same root cause as the
                        resistivity-block bug: if nodes or elements are
                        not stored in strict sequential order the previous
                        code silently assigned coordinates / connectivity
                        to the wrong indices.  _map_node helper removed
                        (no longer needed).
    2026-06-03  Claude Sonnet 4.6 (Anthropic)
                        plot_borehole_logs: (1) z_top="surface" auto-detects
                        the mesh surface elevation at the borehole (x, y)
                        location using a KD-tree nearest-node search on the
                        minimum node-z per x/y column.  (2) Position and
                        elevation appended to each legend / title label
                        (x_m, y_m, z_top_m).  (3) X-axis switched to
                        log-scale (ax.set_xscale("log")); rho is now plotted
                        in Ohm*m rather than log10(Ohm*m), so clim is in
                        Ohm*m too (e.g. [1.0, 1e4]).  BOREHOLE_XLIM in
                        femtic_mod_plot.py updated accordingly.
                        (4) legend shows lat/lon when spec dict contains
                        "lat"/"lon" keys (replaces raw x/y model-local metres
                        in the annotation line).  (5) Per-spec line style:
                        any Matplotlib Line2D kwargs ("color", "ls", "lw",
                        "marker", "alpha", …) placed in the spec dict override
                        the global borehole_style for that trace only.
    2026-06-03  Claude Sonnet 4.6 (Anthropic)
                        plot_borehole_logs: added npz_file parameter for NPZ
                        export of all sampled depth/rho arrays.  Arrays stored
                        as depth_<name> and rho_<name>; JSON header string
                        (model file, mesh file, timestamp, per-borehole meta)
                        stored as scalar string array "header".  npz_file
                        defaults to plot_file with .npz extension when None;
                        falls back to "borehole_logs.npz" when plot_file is
                        also None.  Config vars BOREHOLE_NPZ / BOREHOLE_NPZ_FILE
                        added to femtic_mod_plot_slice.py.
                        Added _sample_borehole_logs() private helper (shared
                        by plot_borehole_logs and plot_model_slices).
                        plot_model_slices: added borehole_sites,
                        borehole_style, borehole_clim, borehole_shared,
                        borehole_resolve_xy parameters; when borehole_sites is
                        non-empty, borehole panels are appended as extra
                        columns to the right of the slice grid in the same
                        figure (one column per borehole when
                        borehole_shared=False, one shared column when True).
                        Fixed _sample_borehole_logs: CRS-tagged x/y positions
                        ("utm", "latlon") now correctly converted jointly
                        via fem.latlon_to_model / fem.utm_to_model rather than
                        the single-axis resolve_pos_x/y (which held the other
                        coordinate at the mesh origin).  lat/lon for the legend
                        now auto-inferred from the CRS tag: latlon → lon from
                        x, lat from y; utm → back-converted via
                        utl.utm_to_latlon_zn.  Explicit "lat"/"lon" spec keys
                        still override the auto-inferred values.
                        plot_borehole_logs: added utm_zone, utm_northern,
                        utm_origin_e, utm_origin_n parameters (passed through
                        to _sample_borehole_logs for CRS conversion without
                        a resolver function).
                        read_resistivity_block: fixed element->region and
                        region->rho assignment to use the index from the
                        file (parts[0]) rather than the sequential loop
                        counter.  When elements or regions are not stored
                        in strict order the previous code silently assigned
                        resistivities to the wrong regions, producing
                        scrambled / uniformly-conductive model plots.
    2026-06-04  vrath / Claude Sonnet 4.6 (Anthropic)
                        Script-level split only: ``femtic_mod_plot_slice.py``
                        drives ``plot_model_slices``; new
                        ``femtic_mod_plot_bh.py`` drives
                        ``plot_borehole_logs``.  Both functions and
                        ``_sample_borehole_logs`` remain in this module.
    2026-06-04  vrath / Claude Sonnet 4.6 (Anthropic)
                        plot_borehole_logs: added ``markers`` parameter for
                        free annotations (arrows + text) on borehole depth
                        axes.  Each marker dict accepts ``depth`` [m] (arrow
                        tip, required), ``rho`` [Ohm*m] (tip x-position),
                        ``rho_text`` [Ohm*m] (text x-position, display units),
                        ``depth_text`` [m] (text y-position, display units),
                        ``text``, ``borehole`` (name or list for targeting),
                        ``arrowprops``, and any ``ax.annotate`` kwargs.
                        Both text positions in natural axis units (Ohm*m / m)
                        so values can be read directly off the axes.
                        Added ``legend_fontsize`` parameter (default 9) that
                        controls the shared-mode legend and per-panel title
                        font size; tick labels scale with it.
    2026-06-07  Claude Sonnet 4.6 (Anthropic)
                        plot_model_ensemble / _draw_slice: replaced ``'type'``
                        key dispatch with ``'kind'`` (accepting ``'map'``,
                        ``'ns'``, ``'ew'``, ``'curtain'``); ``'type'`` still
                        accepted as legacy fallback.  ``'ns'``/``'ew'`` now
                        build the curtain polyline from ``x0``/``y0`` and mesh
                        bounding-box extents, matching the ``plot_model_slices``
                        slice-spec format.  Routing keys ``kind``, ``type``,
                        ``x0``, ``y0``, ``invert_x``, ``title`` are stripped
                        before forwarding to slicer functions.  Docstring
                        updated accordingly.
    2026-06-26  vrath / Claude Sonnet 4.6 (Anthropic)
                        plot_model_slices: added ``tick_fontsize`` (default 7)
                        and ``label_fontsize`` (default 8) parameters;
                        replaced all hardcoded fontsize literals in tick
                        labels, axis labels, panel titles, colourbar label,
                        inline borehole columns, and suptitle.
                        plot_borehole_logs: added ``tick_fontsize`` and
                        ``label_fontsize`` parameters (both default ``None``
                        → derived from ``legend_fontsize``); replaced
                        hardcoded tick / xlabel / ylabel literals.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices: fixed depth-axis sign bug in the
                        "ns" and "ew" curtain-panel branches. Polygon
                        y-coordinates are plotted as -depth (positive-down
                        depth negated), but the zlim override applied
                        ax.set_ylim([zlim[1], zlim[0]]) with the *positive*
                        depth values, so the axis range never overlapped
                        the (negative) plotted data whenever zlim was
                        actually set -- panels came out blank or upside
                        down. Both branches now negate zlim to match the
                        data convention: ax.set_ylim([-zlim[1]*dz_sc,
                        -zlim[0]*dz_sc]). No effect when zlim=None (the
                        previous default), which is why this went
                        unnoticed until callers started passing an
                        explicit MOD_ZLIM.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_ensemble_slices: fixed a second, independent
                        upside-down bug in the "ns"/"ew" curtain panels --
                        this function has its own local _axis_slice_params
                        (separate from plot_model_slices's), which set
                        inv=[True, True, False] for axis 0/1. The resulting
                        v_ax already works out to [0,0,-1] (plotted depth =
                        -depth, 0 at the surface, negative going down),
                        which is already the correct top-shallow /
                        bottom-deep orientation under matplotlib's default
                        axis direction -- so the invert_yaxis() triggered by
                        inv=True was flipping it a second time, putting
                        deep at the top. inv is now [False, False, False]
                        for these two axes. (The "map" panels were never
                        affected -- they don't use invert_v -- and a
                        spot-check of the "plane" panel's invert_v=True at
                        a representative strike/dip suggests it is correctly
                        oriented as-is, since its v_ax sign convention is
                        strike/dip-dependent and differs from the
                        axis-aligned ns/ew case; not exhaustively verified
                        across all strike/dip combinations.) A second,
                        related bug was fixed in the same rendering loop:
                        the per-panel zlim override applied
                        ax.set_ylim([zlim[1], zlim[0]]) using the *positive*
                        depth values directly against the same -depth data
                        convention -- same root cause as the plot_model_
                        slices fix above, just not caught there since it's
                        a separate code path. Now negates zlim to
                        ax.set_ylim([-zlim[1], -zlim[0]]).
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices / plot_ensemble_slices: added a
                        show parameter (default False). Previously a
                        figure was either saved (plot_file given) or shown
                        interactively (plot_file=None) -- never both, so
                        callers running in an interactive environment
                        (Spyder, Jupyter) that also wanted to save to disk
                        never saw the figure inline. show=True now calls
                        plt.show() in addition to fig.savefig() when
                        plot_file is given (unchanged, save-only, when
                        show=False -- default preserves prior behaviour).
                        plot_ensemble_slices applies this to both the
                        joint figure and per-member figures
                        (per_member_file=True).
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices: fixed a site-marker elevation
                        sign bug in the "ns"/"ew"/"plane" curtain/plane
                        panels. Mesh polygons plot v = -z_mesh (z positive-
                        down), and since site.dat's elev column is
                        standard positive-up elevation with z_mesh = -elev,
                        a site's correct plotted v-coordinate is
                        -z_mesh = -(-elev) = +elev -- the same sign the
                        mesh polygons already use. The site-marker code
                        instead plotted -elev (the opposite sign): a
                        station on a topographic high (elev > 0) appeared
                        below the surface, and vice versa, while the
                        surrounding topography (drawn from the mesh) was
                        correctly oriented -- an inconsistency that reads
                        as "still upside down" even after the two 2026-07-
                        25 sign fixes above, which only affected the mesh-
                        polygon axis range/orientation, not this separate
                        site-marker computation. Fixed in all three
                        branches (ns/ew: -elev*dz_sc -> elev*dz_sc; plane:
                        same fix, though that panel's own mesh-polygon
                        orientation uses a separate strike/dip-dependent
                        v_ax + invert_v=True convention that was not
                        independently re-verified in this pass).
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices / plot_ensemble_slices: ns/ew
                        curtain panels' depth axis showed negative tick
                        labels (0, -2.5, -5, ..., -20) even though the
                        vertical orientation itself (shallow top / deep
                        bottom) was already correct after the prior
                        2026-07-25 sign fixes -- the negative numbers came
                        from the internal -depth plot coordinate leaking
                        into the displayed ticks. Added a FuncFormatter
                        (mticker) on the y-axis of ns/ew panels in both
                        functions that displays the tick's positive-down
                        value instead (e.g. internal -15 -> label "15"),
                        so depth reads as positive-down as expected, while
                        the internal plotting convention (needed for
                        correct stacking order) is unchanged. Not applied
                        to "plane" panels (down-dip axis, separate
                        convention, not independently re-verified).
    2026-07-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices: found and fixed the actual
                        remaining cause of "still upside down" in the
                        "ns"/"ew" curtain panels -- a double negation.
                        _slice_geometry() already projects each 3-D
                        intersection point onto v_ax = [0,0,-1] (see
                        _axis_slice_params), so the "pz" unpacked from its
                        returned polys is already -z_mesh. The polys_d
                        line then negated it AGAIN (-pz), giving effective
                        v = +z_mesh: underground structure (z_mesh large
                        positive, since z is positive-down) landed at
                        large positive v -- entirely outside any sane
                        zlim window like [-20,0] km -- while only the
                        small above-datum sliver (topography, z_mesh
                        slightly negative -> small positive pz -> small
                        negative v after the bad double negation) stayed
                        visible, and with its sense flipped besides. This
                        is exactly what the reported figures showed: a
                        thin wavy (topography-like) coloured strip near
                        the top of the window and a uniform blank/grey
                        field below, even though "map" panels at the same
                        depths (which don't go through this code path)
                        showed real structure throughout. Fixed by using
                        "pz" directly instead of negating it again in both
                        the "ns" and "ew" branches; the "plane" branch was
                        checked and does not have this bug (it passes
                        _slice_geometry's polys straight through with no
                        second transform). No changes needed to the prior
                        zlim-sign fix, the site-marker elevation-sign fix,
                        or the depth-tick-label formatter above -- all of
                        those were built on the (correct, it turns out)
                        assumption that v = -z_mesh, which is what this
                        fix now actually produces.
    2026-07-27  Claude Sonnet 5   plot_model_slices: added plt.close(fig)
                        after savefig/show (matching plot_ensemble_slices)
                        and now returns fig. Previously the figure was
                        never closed, so per-member loops in
                        femtic_rto_prep.py / femtic_gst_prep.py
                        (_plot_member_slices, called once per VIZ_SAMPLES
                        entry for QC and model plots) leaked one open
                        figure per call, triggering matplotlib's "more
                        than 20 figures opened" RuntimeWarning and
                        growing memory use over long ensemble runs.
    2026-08-10  Claude Sonnet 5   Fixed N-S curtain panels ("ns" kind)
                        plotting mirrored left-right relative to true
                        geography, in both plot_model_slices' and
                        plot_ensemble_slices' copies of the nested
                        _axis_slice_params() helper. cross(n, ref) with
                        the shared ref=[0,0,1] gives u=[0,-1,0] (negative
                        northing) for axis 0 ("ns") but u=[1,0,0]
                        (positive easting) for axis 1 ("ew") -- an
                        artefact never compensated downstream, so
                        increasing real northing plotted left instead of
                        right while the S(left)/N(right) compass labels
                        (plot_model_slices only) assumed the untouched
                        convention. Verified against a real model: a
                        resistive body at positive y/north plotted on
                        the "S" side of the N-S curtain in two ensemble
                        QC figures, and confirmed against its correct
                        position in the corresponding map panels of the
                        same dataset. Fix flips u only for axis 0 (not
                        v, which the already-fixed depth handling
                        relies on being [0,0,-1]). "ew" and "map" panels
                        were unaffected and are unchanged. Also added a
                        tick_decimals parameter to both functions
                        (None -> unchanged formatting) to control the
                        number of decimal digits shown on depth,
                        easting/northing, and (plot_model_slices only)
                        lat/lon tick labels.
    2026-08-12  Claude Sonnet 5 (Anthropic)
                        Added plot_convergence_bar(): standalone bar
                        chart of per-member nRMS (from femtic.cnv),
                        coloured by status ("accepted" / "rejected_nrms"
                        / "missing_cnv" / "missing_model", inferred from
                        a threshold when not supplied explicitly).
                        Accepts members with no usable nRMS (None/NaN)
                        alongside numeric ones so the ensemble scan loop
                        in femtic_ens_post.py doesn't need to filter
                        first; missing members render as a small hatched
                        stub bar annotated "n/a" rather than vanishing.
                        Sortable by nRMS (ascending, missing sort last)
                        or by original scan order; optional dashed
                        threshold line (e.g. NRMS_MAX) and per-bar value
                        labels. No changes to any existing function.
    2026-08-12  Claude Sonnet 5 (Anthropic)
                        Added plot_convergence_histogram(): binned,
                        stacked-by-status companion to
                        plot_convergence_bar for large ensembles where a
                        one-bar-per-member chart becomes a wall of rows.
                        Bins nRMS into "auto" (default, 15) or a fixed
                        number of equal-width bins spanning the finite
                        nRMS range, stacks accepted/rejected_nrms counts
                        per bin, and tallies members with no usable nRMS
                        (None/NaN) into one extra "missing" bar appended
                        after the last numeric bin (split further by
                        missing_cnv/missing_model if both are present)
                        rather than dropping them. Same status ->
                        color/hatch/legend convention as
                        plot_convergence_bar; the shared default map is
                        now factored into a new _conv_status_style_map()
                        module helper, used by both functions (no
                        behaviour change to plot_convergence_bar itself).
                        Optional dashed threshold line, per-bar count
                        labels, log-y option. Now femtic_ens_post.py's
                        default MOD_CONV rendering (MOD_CONV_PER_MEMBER
                        =True switches back to plot_convergence_bar).
    2026-08-12  Claude Sonnet 5 (Anthropic)
                        plot_convergence_histogram(): changed the bin
                        range to cover only members whose status is in
                        the new binned_statuses parameter (default just
                        ("accepted",)) instead of the full finite nRMS
                        range. Rejected members ("rejected_nrms") no
                        longer get real bins at all -- they're always
                        lumped into one aggregate "rejected" bar (new
                        show_rejected_bar parameter, default True),
                        appended after the numeric bins next to the
                        existing "missing" aggregate bar, mirroring how
                        missing members were already handled. Rationale:
                        a single far-over-threshold member could
                        otherwise stretch the shared bin range and
                        compress the entire accepted population into an
                        unreadable sliver at one edge of the plot.
                        Renamed/removed the old status_order parameter
                        (no longer meaningful now that only
                        binned_statuses gets real bins); no other public
                        parameters changed. plot_convergence_bar is
                        unaffected.
    2026-08-25  Claude Sonnet 5 (Anthropic)
                        plot_model_slices: the map/ns/ew panel horizontal
                        axis labels said "x (easting)"/"y (northing)" in
                        every display_coords mode, which was misleading
                        in "latlon" mode -- the plotted/ticked values
                        there (already converted via utm_to_latlon_fn)
                        are geographic longitude/latitude in degrees, not
                        model easting/northing. Replaced with plain
                        "East"/"North" wording (still carrying the
                        existing per-mode unit suffix, e.g. "East [km]",
                        "East [ deg]") via new _elabel/_nlabel, applied
                        uniformly across "model"/"utm"/"latlon" display
                        modes for consistency (not just "latlon").
                        plot_ensemble_slices' hardcoded map/ns/ew
                        xlabel/ylabel strings (it has no display_coords
                        parameter and always plots in model metres)
                        updated the same way: "x (easting) [m]"/
                        "y (northing) [m]" -> "East [m]"/"North [m]".
    2026-09-06  Claude Sonnet 5 (Anthropic)
                        plot_model_slices: added optional model-centre
                        marker on "map" panels. New show_model_centre
                        parameter (default True) draws the model origin
                        (model-local x=0, y=0) whenever display_coords is
                        "utm"/"latlon" (no-op for "model", where the
                        origin is already the trivial (0, 0) point). No
                        legend entry is ever produced for it. Style
                        defaults to black "+", ms=10; overridable via a
                        map_markers entry carrying "is_model_centre":
                        True instead of "latlon" (that entry is filtered
                        out of the regular map_markers loop before
                        per-panel rendering, so it never needs a "latlon"
                        key). plot_ensemble_slices is unaffected (no
                        display_coords support, always model-local).
    2026-09-25  Claude Opus 5.5 (Anthropic)
                        plot_model_slices: new alpha_mode="direct" (raw
                        alpha-file value used as polygon alpha, clipped to
                        [0, 1], NaN -> 0, <= 0 omitted). Fixed inverted
                        "fade" formula: clip(w/thresh) -> clip(1 - w/thresh)
                        for thresh < 0, matching the docstring (w >= 0
                        opaque, w <= thresh transparent). Unknown alpha_mode
                        now raises. New cbar_label (default unchanged) and
                        air_log10_thresh (default 8.0, unchanged behaviour)
                        parameters, so non-resistivity panels can carry
                        their own label and sentinel air value. Auto clim
                        (clim=None) is now computed from raw element values
                        excluding air/ocean/non-positive cells, instead of
                        rho_plot, which forced ocean_value onto region 1
                        even when it is a free land region. Colourbar now
                        built from a plain ScalarMappable so it is never
                        drawn with a faded collection's alpha.
                        Same day, fix: the colourbar ScalarMappable was first
                        named _sm, overwriting the site-marker dict of the
                        same name after the first panel ("TypeError:
                        '_ScalarMappable' object is not iterable" on the next
                        map panel with sites). Renamed to _cb_mappable.
                        Also: legend only drawn when a labelled artist
                        exists (silences "No artists with labels" warning
                        for site_marker label=None).
                        Also: new figure_title_fontsize (default
                        label_fontsize + 6, previously + 2) for the file
                        name shown as figure title.
    2026-09-26  Claude Sonnet 5 (Anthropic)
                        Model-centre marker was being plotted correctly but
                        was effectively invisible in practice: a thin black
                        "+" (ms=10, zorder=12) is easily lost against the
                        axes frame/ticks and the (also black by default)
                        site markers. Default style changed to a large
                        yellow star with a black edge (marker="*",
                        markerfacecolor="yellow", markeredgecolor="black",
                        ms=14, mew=1.2) at zorder=15, above every other
                        map-panel artist including site markers, so it now
                        reads clearly against any colormap. No change to
                        show_model_centre's on/off logic (still "map"
                        panels only, still requires display_coords in
                        ("utm", "latlon")); override via a map_markers entry
                        with "is_model_centre": True as before.
    2026-10-07  Claude Sonnet 5.5 (Anthropic)
                        plot_model_slices: vertical "plane" panels (dip = 90)
                        rewritten as proper vertical sections.
                        _plane_basis() builds u = n x [0,1,0], which for a
                        vertical plane (horizontal normal) is the vertical
                        direction, so elevation was plotted on the horizontal
                        axis and along-strike distance on the vertical one.
                        Vertical planes now use the ns/ew convention:
                        horizontal = along-strike distance from "point"
                        in model km (always, independent of display_coords),
                        vertical = -depth
                        with positive-down depth tick labels, zlim, optional
                        spec-level xlim (along-strike range in m), compass
                        corner labels (e.g. SW / NE), equal aspect, and
                        correctly projected site markers. For dip = 90
                        "strike" is a geographic azimuth clockwise from north
                        (viz frame x = easting, y = northing); dipping planes
                        keep the legacy code path and strike convention
                        unchanged. Auto figure width now handles vertical
                        sections.
                        AI-generated code -- review before production use.
    2026-10-11  Claude Sonnet 5.5 (Anthropic)
                        read_femtic_mesh() removed from this module: the
                        mesh reader now lives only in femtic.py
                        (femtic.read_femtic_mesh). Internal callers use the
                        private wrapper _load_mesh(), which puts its
                        (nodes, conn) result into a FemticMesh. The
                        2026-05-31 x/y column swap is no longer applied by
                        default; it is an option of the femtic reader
                        (swap_xy argument / femtic.MESH_SWAP_XY). Callers
                        outside this file must switch from
                        fviz.read_femtic_mesh(path) -> FemticMesh to
                        nodes, conn = fem.read_femtic_mesh(path).
                        AI-generated code -- review before production use.
    2026-10-22  Claude Sonnet 5.5 (Anthropic)
                        _observe_to_site_list(): VTF / PT stations with 0
                        frequencies (the dummy VTF stations of the
                        OWNER_ELEMENT -1 layout written by
                        femtic_add_dummy_vtf.py) are skipped; they hold no
                        data to plot. The 4-6 token station lines themselves
                        are read by femtic.read_observe_dat (see
                        femtic_readme.md, 2026-10-22). No other change.
                        AI-generated code -- review before production use.
    2026-10-27  Claude Sonnet 5.5 (Anthropic)
                        plot_model_slices: (1) new vert_exag (default None =
                        unchanged behaviour). A number > 0 fixes the aspect of
                        every section panel (ns / ew / vertical "plane") so
                        that the vertical scale is vert_exag times the
                        horizontal one, whatever display_coords and
                        depth_km / horiz_km are: vert_exag=1 is true equal
                        axes, 2 is a 2x vertical exaggeration. The factor is
                        derived from the real axis units, so it also works
                        for display_coords="latlon" (horizontal axis in UTM
                        metres) and for km depth against m horizontal axes,
                        both of which equal_aspect=True silently left alone
                        (its test needs model/utm display and equal units).
                        Map panels stay 1:1 when equal_aspect is True. The
                        automatic column widths use the same factor (spans
                        in metres; None limits fall back to the mesh
                        extents). (2) new reference_file (+ reference_levels,
                        reference_style, reference_label,
                        reference_ocean_value, reference_air_log10_thresh):
                        optional reference model (a block file on the same
                        mesh) drawn as iso-resistivity lines on top of every
                        slice panel. The lines are the exact boundaries
                        between slice polygons lying on different sides of a
                        level (class edges of the piecewise-constant field,
                        found from shared polygon edges), so there is no
                        interpolation across air, ocean or the model
                        boundary; air and ocean cells of the reference are
                        ignored. Levels are log10(Ohm.m), default the integer
                        decades inside the colour range.
                        plot_borehole_logs: new reference_file /
                        reference_style / reference_label draw the reference
                        model's profile at every borehole (same colour as the
                        borehole's own trace, dashed); exported to the npz as
                        reference_rho_<name>. New private helper
                        _class_boundary_segments(). All new arguments default
                        to the previous behaviour (checked pixel-for-pixel
                        against the previous version for display_coords
                        "model" and "latlon").
                        plot_borehole_logs, bug fix: the depth axis was
                        inverted once per borehole, on the same axes (shared
                        mode) or on shared y axes (sharey=True), so it
                        toggled back and forth and depth increased upward
                        whenever the number of boreholes was even; it is now
                        inverted once.
                        AI-generated code -- review before production use.
    2026-11-08  Claude  New section "Ensemble diagnostics" at the end of the
                        module, moved from femtic_ens_post.py when its plotting
                        was split off into femtic_data_misfit.py (method
                        "nrms") / femtic_ens_plot_bh.py: plot_nrms_histogram()
                        (per-member nRMS histogram, accepted / rejected
                        stacked; the title font size is now actually applied
                        when given -- in femtic_ens_post.py it was swallowed
                        by a comment), and the borehole figures
                        plan_borehole_figures() / draw_borehole_figures() /
                        plot_boreholes() with BoreholeFigureOptions and the
                        heat-map helpers heat_display(), heat_style(),
                        heat_norm(), heat_log_ticks(), depth_edges(),
                        borehole_line_style(), borehole_view(). No module-
                        level settings are read; the former MOD_BH_* globals
                        are fields of BoreholeFigureOptions or arguments.
                        AI-generated code -- review before production use.
    2026-11-08  Claude  Batches of single-model figures (for
                        femtic_mod_plot_slice.py / femtic_mod_plot_bh.py):
                        new plot_model_slices_robust() (plot_model_slices()
                        with matplotlib's pdf indexed-colour error handled)
                        and append_catalog_page() (page of a multi-page pdf
                        catalog, same protection). plot_borehole_logs() now
                        also returns its figure (it returned None; the
                        figure is left open exactly as before, so a caller
                        can close it or add it to a catalog).
                        AI-generated code -- review before production use.
    2026-11-09  Claude Sonnet 5.5 (Anthropic)
                        Titles and joint colour bar.
                        plot_model_slices: (1) figure_title = "" or False now
                        draws no title at all (None = file name, a string as
                        given, as before); new panel_titles (default True;
                        False = no panel titles, also not those of the slice
                        specs). (2) new cbar_location (None / "panel" =
                        one colour bar per panel, as before; "right" /
                        "left" / "top" / "bottom" = ONE joint colour bar for
                        the whole panel grid, borehole columns included),
                        cbar_shrink (bar length, fraction of the grid side,
                        default 0.7) and cbar_thickness (inch). The bar
                        lives in a strip taken out of the tight_layout
                        rectangle, so the panel spacing is not squeezed (a
                        plain fig.colorbar(ax=[all axes]) rescales every
                        panel position, and titles / axis labels of
                        neighbouring rows then collide); it is put next to
                        the measured extent of the panel content (falls
                        back to the layout rectangle when that cannot be
                        measured). Invalid cbar_location / cbar_shrink
                        raise ValueError. With the new arguments at their
                        defaults the figure is pixel-identical to the
                        previous version (checked). BoreholeFigureOptions.
                        suptitle: None / False = no figure title (and no
                        source tag). plot_nrms_histogram: docstring only
                        (title=None / False / "" was already "no title").
                        AI-generated code -- review before production use.
    2026-11-09  Claude Sonnet 5.5 (Anthropic)
                        Dipping plane slices (dip != 90) rewritten.
                        The old code used a basis u = n x [0,1,0] that is
                        neither horizontal nor along strike (for strike 325,
                        dip 70 it mixes ~40 % vertical into the "along-strike"
                        axis), measured strike from the +x axis, and plotted
                        metres under a "(km)" label; the panel showed a
                        sheared, mislabelled cut. Now, for every dip, strike
                        is the geographic azimuth (degrees clockwise from
                        north, as for dip = 90), the plane dips towards
                        strike + 90 deg (right-hand rule), and the panel
                        axes are the true in-plane distances from `point`:
                        horizontal = along strike, vertical = down dip
                        (positive down, tick labels positive), both in km
                        if depth_km else m, true (equal) aspect wherever
                        the other sections get a fixed aspect too
                        (equal_aspect conditions, or vert_exag set; the
                        value of vert_exag itself does not apply to a
                        dipping plane), with the column width sized from
                        the real spans. The
                        default extent is the plane cut with the ROI box
                        (xlim x ylim x zlim, mesh extent where None);
                        per-spec xlim = along-strike range and ylim =
                        down-dip range [m, relative to `point`] override it.
                        Corner labels give the compass direction of the
                        left / right edge; site markers are projected
                        in-plane. New module helpers _strike_dip_frame()
                        and _plane_roi_extent(); dip outside [0, 180]
                        raises ValueError. dip = 90 output is unchanged
                        (checked pixel-identical). plot_ensemble_slices uses
                        the same frame (it had the same legacy plane code,
                        also for dip = 90) with axes relative to `point`
                        and the same default extent; there the figure-
                        level limits (easting / northing) were also applied
                        to the plane axes, which overrode the axis
                        inversion and put depth upwards.
                        AI-generated code -- review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                        Polylines on slices; intersection of two slices.
                        (1) plot_model_slices: new `polylines` = dict
                        {name: entry} of 3-D polylines drawn on the map,
                        ns, ew and plane panels. Entry keys: points (n x 2
                        or n x 3, plain / "model" / "utm" / "latlon" tagged
                        like a plane `point`; z = depth, 0 if missing),
                        style (Line2D kwargs), label, kinds, max_dist,
                        z_range. Maps: plan view of the whole polyline (only
                        on maps inside z_range, if given). Vertical panels:
                        the part within max_dist (default projection_dist)
                        of the section plane is projected into it, cut
                        exactly at the slab faces. Added with add_artist, so
                        axis limits are never changed; labelled polylines
                        join the lower-right legend. polylines=None (default)
                        leaves every figure as before.
                        (2) New slice_intersection_polyline(slice_a,
                        slice_b, xlim, ylim, zlim, mesh_file, n): the line
                        in which two slices (map / ns / ew / vertical or
                        dipping plane, resolved specs in model-local m)
                        meet, clipped to the ROI box and to the finite
                        extent the two specs carry (xlim / ylim / zlim);
                        None if parallel, missing the region or touching it
                        in a point. slice_intersection_polylines() returns
                        such lines as ready-made `polylines` entries.
                        New private helpers _slice_frame, _slice_label,
                        _slice_number, _slice_limit, _line_style,
                        _clip_polyline_to_slab, _prepare_polylines.
                        AI-generated code -- review before production use.

    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                        Shared title / colour bar helpers for all plot
                        scripts: check_cbar_location(), resolve_title()
                        ("auto" / none / text with {placeholders} / dict per
                        figure; the former _title_for() of
                        femtic_ens_plot_slices.py) and add_colorbar()
                        (fig.colorbar with location right / left / top /
                        bottom, shrink, thickness; location=None is exactly
                        fig.colorbar(mappable, ax=ax)). Used by the plot
                        scripts from this date.
                        plot_ensemble_slices: new keyword arguments
                        figure_title (None/"auto" = as before, False/"" =
                        none, text with {n_members} / {index} / {file} /
                        {label}, dict per figure), figure_title_fontsize,
                        panel_titles, cbar_location (None/"panel" = one bar
                        per panel as before; right/left/top/bottom = joint
                        bars: one for log10(rho), one for the std row),
                        cbar_shrink, cbar_thickness; new private helpers
                        _cbar_tracks, _joint_cbar_geometry,
                        _place_joint_colorbars. Defaults give pixel-identical
                        figures. Bug fix: the colormap lookup of
                        plot_ensemble_slices used matplotlib.cm.colormaps /
                        .get_cmap, which Matplotlib 3.11 no longer has (the
                        function raised AttributeError there); now
                        plt.get_cmap(name).copy().
                        AI-generated code -- review before production use.
    2026-11-11c Claude Sonnet 5.5 (Anthropic)
                        plot_boreholes: panel placement with a heat-map colour
                        bar at a chosen side (heat_cbar_location top / bottom /
                        left / right, or heat_cbar_thickness). The bar was added
                        after tight_layout and took its space from the panels,
                        which squeezed the rows: the x label of one row ran into
                        the titles of the next, and a wide empty strip was left
                        between the panels and the bar. Now, as in
                        plot_model_slices, a strip for the bar is taken out of
                        the tight_layout rectangle first (_joint_cbar_geometry)
                        and the bar is put into it afterwards
                        (_place_joint_colorbars, which now also takes an
                        "extend" entry). The default placement (bar at the
                        right, no thickness given) is unchanged; an explicit
                        "right" now also uses the strip. The bar thickness
                        defaults to that of the slice figures.
                        AI-generated code -- review before production use.
    2026-11-12  Claude Sonnet 5.5 (Anthropic)
                        Fault planes on slice figures. (1) New
                        slice_overlay_polylines(slices, xlim, ylim, zlim,
                        mesh_file, n): for every slice spec that carries an
                        `overlay` key (True or Line2D keywords, optionally
                        with `label`) it returns `polylines` entries that
                        draw the line in which that slice meets each other
                        panel (a fault plane shows its trace on maps and its
                        dipping line on ns / ew / plane sections), each only
                        on its own panel. (2) plot_model_slices: slices with
                        `overlay` are handled automatically (the entries are
                        added to `polylines`, clipped to the figure-level
                        xlim / ylim / zlim, mesh extent where None; nothing
                        happens without an `overlay` key). (3) Polyline
                        entries: new key `panels` (panel index or sequence of
                        0-based indices into `slices`) restricts an entry to
                        those panels; default None = all, as before; private
                        _prepare_polylines carries it, _overlay_polylines
                        checks it. (4) A slice spec with `panel=False` is not
                        drawn as a panel: it only serves as the source of its
                        `overlay` lines, so a fault trace can be shown in all
                        the slices of a figure without a fault panel of its
                        own (the former behaviour, `panel` default True, is
                        unchanged). New private helper _is_hidden_slice;
                        slice_overlay_polylines numbers its target panels
                        among the displayed slices only. (5)
                        plot_ensemble_slices: slices with `overlay` /
                        `panel=False` are handled in the same way, so the
                        trace appears in every column of the ensemble figure
                        (all member and statistics rows, joint and
                        per-member figures); new private helpers
                        _overlay_piece_xy (the projection of one overlay line
                        into one panel). No `overlay` / `panel` key: figures
                        pixel-identical to before (checked).
                        AI-generated code -- review before production use.
    2026-11-15  Claude Sonnet 5.5 (Anthropic)
                        Fault plane limited to its defining points. A fault
                        from two surface points (resolved kind="profile" with
                        dip != 90, or with `overlay`) carries its end points
                        as p1_model / p2_model; new spec keys `limit_km`
                        (km, default 0.0: the stretch p1-p2, > 0 widens it at
                        both ends, < 0 narrows it, None = off) and
                        `alpha_outside` (default 0.25, 0 = hidden, 1 = no
                        difference) give the part of the plane between the
                        points at full opacity and the rest fainter (first
                        version: a step at the points, the lines split into
                        entries overlay<i>_slice<j> / ..._out<k>; replaced by
                        the fade of the entry below). plot_model_slices and
                        plot_ensemble_slices fade the fault panel itself
                        outside the stretch (white veil, zorder 6, no change
                        of the axis limits). A plain vertical fence section
                        (dip = 90, no overlay) and every other spec are
                        unchanged unless they carry `limit_km`; faults with
                        dip != 90 or `overlay` now show the part outside the
                        points fainter by default (limit_km=None restores the
                        old look). AI-generated code -- review before
                        production use.
    2026-11-15b Claude Sonnet 5.5 (Anthropic)
                        `alpha_outside` acts like alpha_mode="fade": the
                        opacity of the fault falls LINEARLY from 1 at the ends
                        of the stretch to `alpha_outside` over the new spec
                        key `fade_km` (default 2.0 km; 0 or None = the abrupt
                        step of the first version; alpha_outside=0 fades to
                        fully transparent). Lines: slice_overlay_polylines
                        returns ONE entry overlay<i>_slice<j> per panel (no
                        more ..._out<k>), cut at the ends and at the 16 steps
                        of the fade, with the new entry key `alpha_fn`
                        (positions -> opacity factor per segment; the style
                        alpha is multiplied, so alpha_outside is now relative
                        to the line's own alpha, not absolute). New private
                        class _FadeLine2D (Line2D with an opacity per
                        segment, built by _fade_line_class; drawn as stacked
                        layers, one per opacity, so there is no seam where
                        the opacity changes, with a dash pattern that stays
                        continuous across the steps and butt caps),
                        _add_overlay_line (plain Line2D if all factors are 1),
                        _overlay_piece_xy_alpha, _join_pieces,
                        _segment_factors, _strike_frame, _fault_cuts,
                        _refine_polyline_at_strike, _fault_alpha_fn;
                        _split_polyline_by_strike_range removed;
                        _fault_limit_range returns (lo, hi, alpha_outside,
                        fade). Fault panel: the white veil is a stack of
                        overlapping rectangles (no seams), the same 16-step
                        staircase. _prepare_polylines carries `alpha_fn`.
                        Specs without limit are drawn as before (figures
                        byte-identical to the original module). Dash styles
                        of a line with several pieces restart at every break,
                        as for a plain Line2D. AI-generated code -- review
                        before production use.
    2026-11-15c Claude Sonnet 5.5 (Anthropic)
                        plot_model_slices(map_markers=...): point markers (an
                        epicentre, the model centre, ...) now also appear on
                        the vertical sections (ns, ew, vertical and dipping
                        planes). New entry keys `depth` (m, positive down),
                        `depth_err` (+- depth bar, with `err_color`, `err_lw`,
                        `err_cap`), `kinds` (panels; default "all" with a
                        depth, else "map" as before) and `max_dist` (distance
                        from the section, default projection_dist). The
                        `is_model_centre` entry takes the same keys, so the
                        model centre can be a black cross on maps and
                        sections; its `name` is now used as legend label (it
                        was ignored). Section markers are artists of the
                        panel (no change of the axis limits); those whose
                        position is inside the final view are un-clipped.
                        The legend is drawn above the white veil of a limited
                        fault panel (zorder 6.5; it was washed out there).
                        Lat/lon entries without latlon_to_model_fn are
                        skipped with a message (they were drawn at the model
                        origin). New private helper _prepare_point_markers
                        (validation: TypeError / ValueError). Entries with
                        the old keys draw as before (figures byte-identical
                        to the previous module). plot_ensemble_slices has no
                        map_markers (unchanged). AI-generated code -- review
                        before production use.
    2026-11-20  Claude Sonnet 5.5 (Anthropic)
                        plot_data_ensemble: phase curves that leave the +-180
                        deg window are interrupted where they jump by more
                        than half the window, and the two points are joined by
                        a dotted line (data_viz.add_phase, needs the data_viz
                        of the same date). New keywords phase_wrap_mode
                        ("direct" default | "short" | "off"), phase_wrap_style
                        (dict of Matplotlib line properties; None = dotted;
                        False = gap only) and phase_wrap_range, passed to the
                        'phase' panels only. The component markers are not
                        put on the connection lines. AI-generated code --
                        review before production use.
    2026-11-26  Claude Sonnet 5.5 (Anthropic)
                        Borehole figures for single models
                        (femtic_mod_plot_bh.py). BoreholeFigureOptions: new
                        fields shared (one axes per source), markers
                        (annotations, new annotate_borehole_markers(), depths
                        in km), key_labels (legend names of "avg"/"med"/"best"),
                        ref_follows_color and catalog (every figure also a
                        page of an open PdfPages). With the defaults the
                        drawing is as before. plot_borehole_logs() unchanged.
                        AI-generated code -- review before production use.
    2026-11-26b Claude Sonnet 5.5 (Anthropic)
                        Optional single-panel figures (femtic_mod_* scripts).
                        New single_panel_jobs() (one figure per displayed
                        slice, overlay lines kept). draw_borehole_figures():
                        new keyword name_suffix (files "_NN_<name>", common
                        depth range over all figures);
                        BoreholeFigureOptions.depth_range. Defaults draw as
                        before. AI-generated code -- review before production
                        use.
    2026-11-29  Claude Sonnet 5.5 (Anthropic)
                        Geographic CRS tags: "latlon" = [lat, lon], new
                        "lonlat" = [lon, lat]. BREAKING for polyline points
                        tagged "latlon" (read as [lon, lat] before).
                        map_markers entries take "latlon" or "lonlat".
                        Borehole x / y accept both tags. Positions far
                        outside the UTM zone (usually lat / lon exchanged)
                        raise ValueError (util.check_lon_in_zone; for a
                        polyline its median point). Needs util.py and
                        femtic.py of the same date. AI-generated code --
                        review before production use.
    2026-11-30  Claude Sonnet 5.5 (Anthropic)
                        plot_model_slices(): new keywords panel_align
                        (None default, "center", "left", "right", "point")
                        and align_point (position for "point", e.g. an
                        epicentre) -- horizontal alignment of the panels that
                        are stacked in one grid column. The default (None)
                        draws as before. AI-generated code -- review before
                        production use.
    2026-12-02  Claude Sonnet 5.5 (Anthropic)
                        plot_boreholes(): new draw key "isolines" -- isolines
                        of the ensemble density as an alternative to (or on
                        top of) the colour image of "heatmap" and the member
                        curves of "ensemble". It contours the same per-depth
                        histogram as the heat map, in the same units and on
                        the same colour scale (the colour bar then belongs to
                        the isolines when the figure has no heat map).
                        BoreholeFigureOptions: new iso_levels, iso_cmap,
                        iso_smooth, iso_labels, iso_label_fmt (per-entry
                        "iso_levels" / "iso_smooth" win); MOD_BH_STYLE key
                        "isolines" takes contour() keywords. New helpers
                        DENSITY_KEYS, has_density, isoline_levels,
                        smooth_density, isoline_style, draw_isolines.
                        plan_borehole_figures(): panels with isolines count
                        for the colour scale. Without "isolines" in "what"
                        the figures are unchanged. Needs femtic.py of the
                        same date. Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-02b Claude Sonnet 5.5 (Anthropic)
                        The log(pdf) density plot of the borehole figures.
                        heat_display(frac, cs, edges=None): new colour-scale
                        norm "pdf" (fraction / bin width in log10 rho; needs
                        the edges). BoreholeFigureOptions: new heat_floor
                        (empty bins in the lowest colour on a log scale),
                        heat_cbar_log10 (colour bar ticks and label in log10
                        of the values, "log(pdf)" for the norm "pdf"),
                        x_log10 (resistivity axis labelled 0, 1, 2 ...),
                        depth_scale ("linear" default | "log": depth below
                        the top of the profile on a log axis). New
                        rel_depth_view(); depth_edges(depth, log=False).
                        Isolines are now coloured level by level (no log
                        norm is passed to contour(), which masks z <= 0).
                        Defaults draw as before (figures without the new
                        options are byte-identical to the previous version,
                        checked on five synthetic cases). Needs femtic.py of
                        the same date. Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-02c Claude Sonnet 5.5 (Anthropic)
                        BoreholeFigureOptions: new heat_white_bg. On ANY
                        colour scale (log, linear, sqrt) the empty bins and
                        the bins below the lower end of the colour scale
                        are left blank, so the (white) axes background
                        shows. Before, a linear / sqrt scale drew the empty
                        bins in the lowest colour, and on every scale the
                        bins below vmin got the lowest colour; heat_floor
                        had no effect on a linear scale. Takes precedence
                        over heat_floor. Default False: figures are
                        unchanged. Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-02d Claude Sonnet 5.5 (Anthropic)
                        Colour-scale norm "count" (members per bin).
                        heat_display(frac, cs, edges=None, n=None): "count"
                        = fraction x n, rounded (n = number of members, the
                        profile key n_ens of femtic.sample_boreholes();
                        ValueError without it). The colour bar is labelled
                        "members per bin" ("log10(members per bin)" with
                        heat_cbar_log10) and, on a linear / sqrt scale,
                        has integer ticks. Other norms and all defaults
                        are unchanged. Needs femtic.py of the same date.
                        Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-03 Claude Sonnet 5.5 (Anthropic)
                        plot_ensemble_slices: new transpose (default False).
                        True = the models side by side: one COLUMN per model
                        (member file), one row per slice; the model label is
                        the column title, the slice title the y label of the
                        first column. For comparing a few models (reference
                        model, perturbed prior, perturbed initial model);
                        needs stat_rows=() (ValueError otherwise). The
                        default figure is unchanged (byte-identical on a
                        synthetic mesh).
                        Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-03b Claude Sonnet 5.5 (Anthropic)
                        plot_data_ensemble: new layout="site" (default
                        "sample" = the old figure, unchanged). One ROW per MT
                        site, one column per panel: in every axes the ORIGINAL
                        data with errors (solid) and the PERTURBED data with
                        errors (dashed, same colour per component) of that
                        site only; several samples are overlaid. The sites are
                        chosen among those that carry the data of the panels
                        (the old draw took n_sites from the flat list of MT +
                        VTF + PT entries, so n_sites=3 could show fewer than 3
                        MT sites, or none), seeded (site_seed) or given by
                        name (site_names), and matched to the perturbed file
                        by name. New public select_data_sites() makes the
                        same choice once for many figures. error_style 'bar'
                        / 'both' now work in this layout (the data_viz
                        plotters have no such style; 'bar' fell back to
                        'shade' with a warning). The error bands take the
                        colour of their curve; the period axis always runs
                        left to right (the number of plotter calls decided it
                        before). The default layout="sample" is unchanged.
                        Tested on synthetic observe.dat files only.
                        AI-generated code -- review before production use.
    2026-12-12 Claude Sonnet 5.5 (Anthropic)
                        plot_boreholes: draw keys "rad_avg" / "rad_med"
                        (mean / median over a disc around the borehole,
                        femtic.sample_boreholes() radius settings), default
                        styles RADIUS_LINE_STYLE, legend text with the radius;
                        on shared axes these lines take the colour of their
                        borehole (a solid mean is then drawn dotted). Figures without a radius are unchanged.
                        Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-12b Claude Sonnet 5.5 (Anthropic)
                        Repair: a patch had been applied twice. Removed the
                        second copy of _select_sites(), select_data_sites() and
                        _plot_data_by_site() (identical), of two 2026-12-03
                        changelog entries, of the DEFAULT_COMP_COLORS,
                        _PANEL_KEY and _PANEL_TITLE constants and of a docstring
                        paragraph in plot_data_ensemble. No change in behaviour.
                        AI-generated code -- review before production use.
    2026-12-13 Claude Sonnet 5.5 (Anthropic)
                        plot_data_ensemble: the legend names original and
                        perturbed data. layout="site": one entry per component
                        and data set, drawn like its curve; layout="sample":
                        extra solid / dashed entries. New orig_label /
                        pert_label. plot_model_slices: new slice key
                        "model_file" (panel of another model on the same
                        mesh), slice geometry computed once per plane; new
                        compare_panel_slices(). Figures without "model_file"
                        are unchanged. Tested on synthetic data only.
                        AI-generated code -- review before production use.
    2026-12-13 Claude Sonnet 5.5 (Anthropic)
                        plot_data_ensemble: member files identical to the
                        original (data not perturbed) are no longer drawn and
                        labelled as perturbed; only the original data are
                        shown. AI-generated code -- review before production
                        use.
```
