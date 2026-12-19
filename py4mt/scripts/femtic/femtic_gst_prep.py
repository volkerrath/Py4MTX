#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Run the Geostatistical (GST) ensemble algorithm for MT inversion:

    for i = 1 : nsamples do
        Draw perturbed data set: d_pert ~ N(d, Cd)
        Draw log10(rho) values at pilot points, either
            ~ Uniform(rho_min, rho_max)                      [MOD_PP_VALUE_MODE = "uniform"]
            or referencemodel(pilot point) +- delta (log10)  [MOD_PP_VALUE_MODE = "reference"]
        Kriging-interpolate pilot-point values to all mesh cells -> initial model m0_i
        Solve deterministic inversion starting from m0_i to get model m_i = m(m0_i)
    end

The model perturbation follows the geostatistical initial-model ensemble approach
described in:
Suzuki, K.; Assessing inversion uncertainty from initial-model variability in 
    3-D magnetotelluric inversion: Application to a geothermal field
    Journal of Applied Geophysics, 251, 106320
    doi:10.1016/j.jappgeo.2026.106320, 2026


The (optional) data perturbation follows:

    Bardsley, J. M.; Solonen, A.; Haario, H. & Laine, M.
        Randomize-Then-Optimize: a Method for Sampling from Posterior
        Distributions in Nonlinear Inverse Problems.
        SIAM J. Sci. Comp., 2014, 36, A1895-A1910

Pilot points may be placed on a user-supplied grid, drawn randomly inside the
survey bounding box, or mixed (a fixed set supplemented by random points).
Ordinary Kriging (gstools) is used to interpolate from the pilot-point cloud
to all FEMTIC mesh cell centres.  The variogram model (type, range, sill,
nugget, anisotropy) is fully user-configurable.

The low-level Kriging is encapsulated in:
    ensembles.generate_gst_model_ensemble()

Created on Mon Apr 27 00:00:00 2026

@author: vrath

Provenance:
    2026-04-27  vrath / Claude   Created, modelled on femtic_rto_prep.py.
                                 GST model perturbation replaces roughness-matrix
                                 prior draw with pilot-point Ordinary Kriging
                                 (gstools).  Low-level Kriging lives in
                                 ens.generate_gst_model_ensemble().
                                 Data perturbation block unchanged from RTO.
    2026-05-13  Claude           Added PLOT_SLICES_ENS block: ENS_SLICES /
                                 ENS_CMAP / ENS_CLIM / ENS_STAT_ROWS config;
                                 calls fviz.plot_ensemble_slices for exact
                                 tet-plane intersection ensemble figure.
                                 Member file list uses MOD_RESISTIVITY_FILE.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                                 Added QC slice plot step after model ensemble
                                 generation: PLOT_SLICES_QC / QC_* config;
                                 calls fviz.plot_model_slices per member,
                                 saves gst_qc*.pdf in each member's subdir.
    2026-05-31  vrath / Claude Sonnet 4.6   MOD_SLICES updated to use
                "kind" key ("map"/"ns"/"ew") instead of "type".
                depth_km=True, horiz_km=True added to plot_model_slices
                and plot_ensemble_slices QC/ENS calls.
    2026-05-28  Claude Sonnet 4.6 (Anthropic)
                Added RELATIVE_LINKS config variable (default True); passed as
                relative_links to ens.generate_directories.  Relative symlinks
                survive tgz/copy to another machine; set False for legacy
                absolute-path behaviour.
    2026-06-06  Claude Sonnet 4.6 (Anthropic)
                Added "extrema" pilot-point mode: MOD_PP_ROI, MOD_PP_EXTREMA_K,
                MOD_PP_EXTREMA_WHICH config variables; passed to
                ens.generate_gst_model_ensemble as pp_roi, pp_extrema_k,
                pp_extrema_which.  Pilot points are seeded at local log10(rho)
                minima/maxima of the reference model within the ROI, plus
                MOD_N_PP random fill points.  Requires scipy.spatial (KDTree).
    2026-06-07  Claude Sonnet 4.6 (Anthropic)
                Replaced MOD_MODE/MOD_LOG10/MOD_MESH_LINES/MOD_MESH_LW/
                MOD_MESH_COLOR and QC_SLICES/QC_CMAP/QC_CLIM/QC_XLIM/YLIM/
                ZLIM/QC_OCEAN_COLOR/QC_DPI with full femtic_mod_plot_slice
                config block (MOD_UTM_ORIGIN_*, MOD_DISPLAY_COORDS,
                MOD_SITE_DAT, MOD_SITE_NAMES, MOD_SITE_NUMBER,
                MOD_PLOT_SITES_MAPS/SLICES, MOD_PROJECTION_DIST,
                MOD_SITE_MARKER/SLICES, MOD_MAP_MARKERS, MOD_ORIGIN_METHOD,
                MOD_DPI, MOD_OCEAN_COLOR, MOD_AIR_COLOR/BGCOLOR,
                MOD_ALPHA_FILE/MODE/BLANK_THRESH, MOD_EQUAL_ASPECT,
                MOD_DEPTH_KM, MOD_HORIZ_KM, MOD_NROWS/NCOLS,
                MOD_PANEL_HEIGHT/WIDTH/FIGSIZE).
                PLOT_MODEL and PLOT_SLICES_QC execution blocks replaced by a
                shared _plot_member_slices() helper calling
                fviz.plot_model_slices with UTM-origin resolution, CRS-aware
                slice positions (fem.resolve_slice_positions), and site
                overlay — matching the femtic_mod_plot_slice workflow exactly.
                ENS_* variables now default-assigned from MOD_* counterparts.
    2026-07-05  vrath / Claude Sonnet 5 (Anthropic)
                Added MOD_PP_VALUE_MODE / MOD_PP_VALUE_DELTA config
                variables, passed through to ens.generate_gst_model_ensemble
                as pp_value_mode / pp_value_delta.  "uniform" (default)
                preserves the original Uniform(MOD_LOG_RHO_MIN,
                MOD_LOG_RHO_MAX) pilot-point draw; "reference" instead draws
                pilot-point values as referencemodel(nearest free region)
                +- MOD_PP_VALUE_DELTA (log10 Ohm.m), keeping the ensemble
                anchored to the reference structure.
    2026-07-05  vrath / Claude Sonnet 5 (Anthropic)
                Raised default MOD_PP_EXTREMA_K from 9 to 30 - the local
                extremum test (strictly less/greater than all k-1
                neighbours) was flagging too many spurious minima/maxima at
                small k on typical FEMTIC meshes.  Recommended range in
                comments updated from 7-15 to 20-40.
    2026-07-09  vrath / Claude Sonnet 5 (Anthropic)
                Moved MOD_ORIGIN_METHOD next to the MOD_UTM_ORIGIN_*/
                MOD_UTM_ZONE_OVERRIDE block (was previously declared a
                second time, later, next to the site-overlay settings -
                removed that duplicate).  The shared plotting config block
                now has identical variable order and naming to
                femtic_ens_post.py and femtic_nss.py (single MOD_DPI knob
                in all three - femtic_ens_post.py's earlier MOD_QC_DPI/
                MOD_STATS_DPI split was also removed), so a config block
                can be copied between all three scripts with no renaming
                or reordering, and the fviz.plot_model_slices() call is
                byte-for-byte identical in every visual-affecting argument
                across all three - only the models plotted differ.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added RANDOM_SEED (default None): when set to an integer,
                rng = np.random.default_rng(RANDOM_SEED) instead of a fresh
                OS-entropy generator, giving a fully reproducible ensemble
                (pilot-point locations/values, PERTURB_DAT data
                perturbations, and the VIZ_SAMPLES draw all derive from the
                same shared rng, now threaded through
                ens.generate_data_ensemble as well — see ensembles.py
                provenance). Added MOD_SAVE_PILOT_POINTS (default True) /
                MOD_PILOT_POINTS_FILE: writes every member's pilot-point
                coordinates and drawn log10(rho) values to a single
                compressed pilot_points.npz (default
                "<ENSEMBLE_DIR><ENSEMBLE_NAME>pilot_points.npz"), with
                RANDOM_SEED and the pilot-point/variogram config recorded
                alongside for a self-describing archive.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_TICK_FONTSIZE / MOD_LABEL_FONTSIZE (defaults 7/8,
                matching fviz.plot_model_slices' own defaults) and
                ENS_TICK_FONTSIZE / ENS_LABEL_FONTSIZE (defaults 6/7,
                matching fviz.plot_ensemble_slices' own defaults, and
                independent of the MOD_* pair since the joint member x
                slice grid needs smaller text to stay readable). Wired into
                the PLOT_SLICES_QC/PLOT_MODEL call (_plot_member_slices)
                and the PLOT_SLICES_ENS call respectively. Also removed
                depth_km=True/horiz_km=True from the plot_ensemble_slices
                call — that function does not accept those parameters (no
                km-scaling support), so the call would have raised
                TypeError the first time PLOT_SLICES_ENS was set True;
                dormant until now since it defaults to False.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_IN_SPYDER (default True): when this script
                is running inside Spyder (detected once via
                utl.runtime_env() == "spyder"), every saved figure (QC,
                model, ensemble slice plots) is also displayed inline via
                plt.show() (fviz.plot_model_slices' / plot_ensemble_
                slices' new show= parameter), without changing what gets
                saved to disk. No effect outside Spyder. Set
                MOD_SHOW_IN_SPYDER=False to disable even under Spyder.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Homogenized spatial config parameters to km: MOD_XLIM /
                MOD_YLIM / MOD_ZLIM, ENS_XLIM / ENS_YLIM / ENS_ZLIM, and
                MOD_PROJECTION_DIST are now specified in km instead of
                metres (values and comments updated accordingly, e.g.
                MOD_XLIM = [-15., 15.] instead of [-15000., 15000.]).
                femtic_viz.py itself is unchanged and still expects
                metres (matching mesh.dat); new module-level helpers
                _km_to_m() / _lim_km_to_m() convert these config values
                to metres at each fviz.plot_model_slices /
                plot_ensemble_slices call site. MOD_UTM_ORIGIN_E/N left
                in metres (absolute UTM geodetic convention, not a
                model-local span).
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the geostatistical
                (pilot-point/variogram) parameters, which were missed
                in the earlier pass: MOD_PP_BBOX, MOD_PP_ROI, and
                MOD_PP_COORDS are now specified in km (model-local,
                same convention as MOD_XLIM/YLIM/ZLIM); MOD_VARIO_RANGE
                (horizontal, vertical correlation lengths) likewise.
                New helpers _range_km_to_m() (scalar-or-tuple) and
                _coords_km_to_m() ((N,3) array) convert these to the
                metres expected by ensembles.py at the
                ens.generate_gst_model_ensemble call site, alongside
                the existing _lim_km_to_m() (reused for the bbox/ROI
                6-element lists). MOD_PP_EXTREMA_K (a neighbour count,
                not a distance) and MOD_VARIO_SILL/NUGGET (variance
                units, not distances) are unaffected.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the MOD_SLICES /
                ENS_SLICES slice-spec dicts, which were missed in the
                earlier passes: numeric x0/y0/z0 values (e.g.
                dict(kind="map", z0=5.0)) are now km instead of metres.
                New helper _slices_km_to_m() walks the list of dicts,
                scaling any plain-numeric x0/y0/z0 by 1000 and leaving
                (value, "latlon") tuples / other keys untouched;
                applied right before
                fem.resolve_slice_positions(MOD_SLICES, ...) and at the
                plot_ensemble_slices(slices=ENS_SLICES, ...) call.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Fixed a crash when MOD_ORIGIN_METHOD is set but
                MOD_SITE_DAT is unavailable/empty *and* no hard-coded
                MOD_UTM_ORIGIN_LAT/LON was actually provided: the
                script printed a "using hard-coded origin" warning but
                then unconditionally called
                utl.utm_zone_from_latlon(None, None, ...), raising
                TypeError: float() argument must be ... 'NoneType'
                deep inside util.py. Now guarded exactly like the
                equivalent block in femtic_ens_post.py /
                femtic_nss.py: the call only runs if both lat and lon
                resolved to real values; otherwise
                _mod_utm_zone/_mod_utm_northern stay None (any
                ("latlon")-tuple MOD_SLICES/ENS_SLICES entries are
                then skipped downstream by
                fem.resolve_slice_positions, same as in those two
                scripts) and a clear warning is printed naming the fix
                (set MOD_UTM_ORIGIN_LAT/LON or fix MOD_SITE_DAT).
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_gst_prep_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-08-24  Claude Sonnet 5 (Anthropic)
                Added PLOT_ONLY mode: when True, PERTURB_MOD (Kriging) and
                PERTURB_DAT (data perturbation) are forced off regardless of
                their config value, and PLOT_DATA / PLOT_MODEL /
                PLOT_SLICES_QC / PLOT_SLICES_ENS instead re-plot the
                already-existing member files on disk. This required two
                structural changes: (1) MOD_MESH, MOD_RESISTIVITY_FILE, and
                MOD_REFERENCE_FILE — previously defined only inside
                `if PERTURB_MOD:` — are now always defined, since the
                plotting code needs them independent of whether Kriging
                ran; (2) the PLOT_DATA block was pulled out from inside
                `if PERTURB_DAT:` into its own independent block (it never
                actually used the `data_ensemble` return value, only file
                paths, so this is behaviour-preserving when PERTURB_DAT is
                True) and the `and PERTURB_MOD` gate on the per-member
                PLOT_MODEL loop was removed. Missing per-member files are
                warned about and skipped (same behaviour as the pre-existing
                PLOT_SLICES_QC loop), never a hard error.
    2026-08-25  Claude Sonnet 5 (Anthropic)
                MOD_PP_BBOX default changed from a fixed generic km box to
                None. MOD_PP_BBOX and MOD_PP_ROI may now each be None or an
                explicit 6-list; both are resolved inside
                ens.generate_gst_model_ensemble against the model's actual
                free-region extent: None -> full extent on every axis;
                an explicit box has each of its six bounds clamped,
                axis-wise, to that same extent, so a box wider than the
                true model on some axis (e.g. reused from another survey)
                is truncated to the model's actual size on that axis
                instead of placing pilot points outside the free-region
                domain. See ensembles.py provenance for the implementation
                (_resolve_pp_box helper in generate_gst_model_ensemble).
                No config plumbing changed here — MOD_PP_BBOX/MOD_PP_ROI
                still pass through _lim_km_to_m() and ens.
                generate_gst_model_ensemble(pp_bbox=..., pp_roi=...)
                exactly as before; only the default value and the
                in-comment documentation changed.
    2026-09-06  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_MODEL_CENTRE (default True): marks the
                model origin on "map" panels whenever MOD_DISPLAY_COORDS
                is "utm"/"latlon" via fviz.plot_model_slices'
                show_model_centre parameter; override style with a
                MOD_MAP_MARKERS entry carrying "is_model_centre": True.
    2026-09-09  Claude Sonnet 5 (Anthropic)
                Added MOD_PP_REGEN_EVERY (default None = unchanged
                behaviour): threads through to ensembles.
                generate_gst_model_ensemble()'s new pp_regen_every
                parameter, which regenerates the *random* pilot-point
                component (the whole point set for MOD_PP_MODE="random";
                the random-fill portion of "mixed"/"extrema") only once
                every MOD_PP_REGEN_EVERY consecutive members instead of
                every member -- pilot-point values are still redrawn
                every member regardless, so blocked members still
                differ. Useful for separating value-randomness spread
                from location-randomness spread. See ensembles_readme.md
                for the full parameter documentation.
                Also fixed a pre-existing bug in the
                ens.generate_gst_model_ensemble() call:
                output_target=MOD_OUTPUFalseT_TARGET referenced a
                variable that was never defined anywhere (the actual
                config variable is MOD_OUTPUT_TARGET), so PERTURB_MOD=True
                runs raised a NameError before reaching Kriging. Corrected
                to output_target=MOD_OUTPUT_TARGET; unrelated to the
                MOD_PP_REGEN_EVERY change but found and fixed in the same
                pass since it blocked testing the call site at all.
    2026-09-19  Claude Sonnet 5 (Anthropic)
                Made the plot extent consistent with femtic_ens_post.py:
                added MOD_ROI_AUTO / MOD_ROI_PAD_XY / MOD_ROI_ZLIM (same
                names, defaults and semantics). With MOD_ROI_AUTO=True and
                site positions available, MOD_XLIM/MOD_YLIM are derived from
                the site bounding box + MOD_ROI_PAD_XY and MOD_ZLIM from
                MOD_ROI_ZLIM, overriding the literal MOD_XLIM/YLIM/ZLIM;
                applied once, right after the site positions are read, and
                picked up by every plot_model_slices call (QC and model
                plots). ENS_XLIM/YLIM/ZLIM were plain config-time aliases of
                MOD_*, so they would have kept the literal values; they are
                now re-linked to the ROI result unless they were given their
                own separate value. Widened the origin/site-resolution gate
                to also run for PLOT_SLICES_ENS, so the ensemble-slice plot
                sees the same extent even when PLOT_MODEL/PLOT_SLICES_QC are
                off. Falls back to the literal limits if no sites are found.
                MOD_PP_ROI (extrema-search region) is deliberately NOT
                touched: it stays independent of the plot extent and is
                never derived from, or overridden by, the site-bbox ROI.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_gst_prep_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-11  Claude Sonnet 5.5 (Anthropic)
                Titles and colour bar position of the slice figures. New
                settings MOD_TITLE / ENS_TITLE ("auto" = as before: the model
                file name / "Ensemble (N members)"; None, False or "" = no
                title; text with {placeholders}; dict per figure),
                MOD_PANEL_TITLES / ENS_PANEL_TITLES, MOD_CBAR_LOCATION /
                ENS_CBAR_LOCATION (None = one colour bar per panel as before;
                "right", "left", "top", "bottom" = joint bar(s)),
                MOD_CBAR_SHRINK / ENS_CBAR_SHRINK, MOD_CBAR_THICKNESS /
                ENS_CBAR_THICKNESS [cm]; passed to fviz.plot_model_slices and
                (new arguments, femtic_viz.py of the same date)
                fviz.plot_ensemble_slices. Defaults give the same figures as
                before. _plot_member_slices() got the arguments kind and
                index for the title placeholders.
                AI-generated; review before production use.
    2026-11-12  Claude Sonnet 5.5 (Anthropic)
                Fault trace in the slice figures. ENS_SLICES (like
                MOD_SLICES) may contain a fault from two surface points:
                dict(kind="profile", p1=..., p2=..., dip=70.0, overlay=True,
                panel=False) -- the line in which the fault plane meets every
                other slice is drawn in all panels (trace on maps, dipping
                line on sections); without panel=False the fault is a panel
                too. The ensemble figure (plot_ensemble_slices) needs
                resolved positions for that: ENS_SLICES are now resolved with
                fem.resolve_slice_positions(), like MOD_SLICES, but ONLY if an
                entry is a "profile" or has `overlay` / `panel=False`;
                otherwise the call is unchanged. Needs femtic.py and
                femtic_viz.py of the same date. Not run here (syntax and a
                synthetic-mesh test of the plot function only).
                AI-generated; review before production use.
    2026-11-20  Claude Sonnet 5.5 (Anthropic)
                Data plots: phase curves that leave the +-180 deg window are
                interrupted and the two points joined by a dotted line (new
                DAT_PHASE_WRAP_MODE / DAT_PHASE_WRAP_STYLE, passed to
                fviz.plot_data_ensemble; default "direct" / dotted; "off" =
                as before). Needs the femtic_viz.py / data_viz.py of the same
                date. AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N, MOD_SLICES / ENS_SLICES and MOD_MAP_MARKERS. The local
              slice converter is replaced by fem.slices_km_to_m(), which
              also converts a plane 'point' and profile entries (before:
              left in km). Pilot-point box / coordinates, variogram range,
              plot limits and projection distance were km already and are
              now checked in the same way. Needs femtic.py of the same date.
              Tested on synthetic files only. AI-generated; review before
              production use.

2026-12-01  Claude Sonnet 5.5 (Anthropic)
              Shift and scale of the initial model: new MOD_ITER0_SHIFT
              (log10 Ohm.m, default 0.0) and MOD_ITER0_SCALE (>= 0, default
              1.0), passed to ens.generate_gst_model_ensemble(iter0_shift=...,
              iter0_scale=...). log10(rho0) = ref + shift + scale *
              (m_krig - ref), clipped to [MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX];
              applied to MOD_RESISTIVITY_FILE only. Defaults leave the output
              unchanged. Needs the ensembles.py of the same date, which also
              stops linked member files (referencemodel.dat in LINK_LIST) from
              being written through to the template. Library tested on
              synthetic files with a stand-in for gstools; this script was not
              run end to end. AI-generated; review before production use.

2026-12-03  Claude Sonnet 5.5 (Anthropic)
              Data plots: new DAT_LAYOUT (default "site"), VIZ_SITE_NAMES and
              VIZ_SITE_SEED, as in femtic_rto_prep.py. Layout "site": per
              selected member one figure with one ROW per MT site (VIZ_N_SITES
              rows, or the VIZ_SITE_NAMES) and one column per panel (DAT_WHAT);
              each axes shows one site, its original data with errors (solid)
              and its perturbed data with errors (dashed), same colour per
              component. Before, VIZ_N_SITES indices were drawn from the flat
              list of the MT, VTF and PT entries of observe.dat, so a figure
              could show fewer than VIZ_N_SITES MT sites (or none), all sites
              sat in one axes and every member figure had other sites. Now the
              sites are chosen ONCE per run (fviz.select_data_sites; seed
              VIZ_SITE_SEED, else RANDOM_SEED) among the sites with MT data and
              are the same in all member figures; a perturbed site is found by
              its station name. DAT_ERROR_STYLE_* "bar" / "both" draw error
              bars in this layout (before: fell back to "shade" with a
              warning). VIZ_N_SITES = 10 now gives 10 rows per figure; set
              DAT_LAYOUT = "sample" for the earlier figure. Needs the
              femtic_viz.py of the same date. Tested on synthetic observe.dat
              files only (the script itself was not run end to end).
              AI-generated; review before production use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Repair: a patch had been applied twice. Removed the second copy of
              the DAT_LAYOUT / VIZ_SITE_* settings block, of a paragraph in the
              data-plot docstring and of the site selection before the data plots.
              No change in results. AI-generated; review before production use.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
              New PLOT_SLICES_COMPARE (default False), as in
              femtic_rto_prep.py: reference model, Kriged prior and initial
              model side by side (maps 1, 3, 5 km, W-E section through IDDP1),
              saved as gst_compare<PLOT_STR>.pdf; it replaces the gst_qc /
              gst_model figures. Equal models share one column. Data plots:
              unperturbed data are drawn once, as original data only
              (PLOT_DIR/gst_data<PLOT_STR>.pdf). PLOT_SLICES_QC / _ENS moved
              up to PLOT_DATA / PLOT_MODEL (fixes the NameError with both
              False); the member draw is made for any switch setting. Needs
              femtic_viz.py and ensembles.py of the same date (the latter
              stops PERTURB_DAT = True from overwriting
              TEMPLATES/observe.dat through the member links). Tested on a
              synthetic mesh with a stand-in for gstools. Memory: each slice
              figure is freed before the next one. AI-generated; review
              before production use.

2026-12-15  Claude Sonnet 5.5 (Anthropic)
              RESET_ERRORS: new ERR_FLOOR, ERR_CEIL and ERR_LIMIT_REF, a lower
              and an upper limit of the errors (MT: fraction of sqrt(|Zxy*Zyx|)
              or ohm; VTF, PT: absolute), applied after the reset and before the
              perturbation; passed to ens.generate_data_ensemble. Default: no
              limits, results unchanged. A note is printed when RESET_ERRORS =
              True but PERTURB_DAT = False (the reset only runs together with the
              perturbation, so with the usual PERTURB_DAT = False the errors of
              the members are not reset). Needs femtic.py and ensembles.py of
              the same date. Tested on synthetic observe.dat files only.
              AI-generated; review before production use.
"""

import filecmp
import gc
import os
import sys
from pathlib import Path
import numpy as np
import inspect
import matplotlib.pyplot as plt

"""
Py4MTX-specific settings and imports.
"""
PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

from version import versionstrg
import util as utl
import femtic as fem
import ensembles as ens
import femtic_viz as fviz

from util import stop


def _km_to_m(val, name="length"):
    """Convert a scalar distance in km to metres; None passes through.

    Used for MOD_PROJECTION_DIST (and similar scalar spatial config
    parameters, given in km): femtic_viz.py works in model-local/UTM metres
    (matching mesh.dat). A value that looks like metres raises
    fem.KmUnitError (see fem.km_to_m).
    """
    return fem.km_to_m(val, name=name)


def _lim_km_to_m(lim, name="limit"):
    """Convert a km limit list to metres; None passes through.

    Used for MOD_XLIM / MOD_YLIM / MOD_ZLIM (and ENS_* / pilot-point boxes
    where present), given in km. Values that look like metres raise
    fem.KmUnitError (see fem.lim_km_to_m).
    """
    return fem.lim_km_to_m(lim, name=name)


def _range_km_to_m(rng, name="variogram range"):
    """Convert a scalar or (horizontal, vertical) km range to metres.

    Used for the variogram correlation length, which may be a single scalar
    (isotropic) or a 2-tuple (horizontal, vertical). None passes through.
    A value that looks like metres raises fem.KmUnitError.
    """
    if rng is None:
        return None
    if isinstance(rng, (int, float)):
        return fem.km_to_m(rng, name=name)
    return tuple(fem.km_to_m(v, name=name) for v in rng)


def _coords_km_to_m(coords, name="pilot-point coordinates"):
    """Convert an (N, 3) array of km pilot-point coordinates to metres.

    Used for explicit pilot-point easting/northing/depth, model-local km like
    the pilot-point box. None passes through. Values that look like metres
    raise fem.KmUnitError.
    """
    if coords is None:
        return None
    arr = np.asarray(coords, dtype=float)
    if arr.size:
        fem.check_km(np.nanmax(np.abs(arr)), name=name,
                     limit=fem.KM_LIMIT_RANGE)
    return arr * 1000.0


N_THREADS = "32"
os.environ["OMP_NUM_THREADS"] = N_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = N_THREADS
os.environ["MKL_NUM_THREADS"] = N_THREADS

nan = np.nan
version, _ = versionstrg()
fname = inspect.getfile(inspect.currentframe())

titstrng = utl.print_title(version=version, fname=fname, out=False)
print(titstrng + "\n\n")

OUT = True

#: When True (default) and this script is running inside Spyder, every
#: saved figure (QC, model, ensemble slice plots) is also displayed
#: inline (Spyder's Plots pane) via plt.show(), in addition to being
#: written to disk -- no change to what gets saved. Has no effect outside
#: Spyder; set False to disable even under Spyder.
MOD_SHOW_IN_SPYDER = True

#: Detected once at import time; utl.runtime_env() returns 'spyder' when
#: running inside Spyder's IPython console (SPYDER_KERNEL env var /
#: spyder_kernels module), 'jupyter'/'ipython-*'/'python' otherwise.
_IN_SPYDER = (utl.runtime_env() == "spyder")
_SHOW_PLOTS = MOD_SHOW_IN_SPYDER and _IN_SPYDER
if _IN_SPYDER:
    print(f"Detected Spyder — inline figure display {'enabled' if _SHOW_PLOTS else 'disabled (MOD_SHOW_IN_SPYDER=False)'}.\n")

"""
Reproducibility (optional).
-----------------------------------------------------------------------
Set RANDOM_SEED to an integer for a fully reproducible ensemble: same
pilot-point locations/values, same data perturbations (if PERTURB_DAT),
and same VIZ_SAMPLES draw, given identical templates/config. None
(default) uses fresh OS entropy — a different ensemble every run, as
before. The resolved seed is also recorded in pilot_points.npz (see
MOD_SAVE_PILOT_POINTS below) so a given ensemble's provenance is
self-describing even if this script's config changes later.
"""
RANDOM_SEED = None   # e.g. 20260725 for a reproducible run; None = fresh entropy

rng = np.random.default_rng(RANDOM_SEED)
print(f"RNG seed: {RANDOM_SEED if RANDOM_SEED is not None else '(fresh entropy — not reproducible)'}\n")


"""
Plot-only mode.
-----------------------------------------------------------------------
Set PLOT_ONLY = True to skip both ensemble-generation steps entirely
(Kriged initial models via PERTURB_MOD, perturbed data via PERTURB_DAT)
and jump straight to the plotting sections (PLOT_DATA / PLOT_MODEL /
PLOT_SLICES_QC / PLOT_SLICES_ENS / PLOT_SLICES_COMPARE), which then re-plot
the already-
existing member files on disk. Use this to retune plot styling (cmap,
slices, site overlay, stat rows, ...) without re-running Kriging or
redrawing perturbed data. PERTURB_MOD and PERTURB_DAT below are forced
to False when PLOT_ONLY = True, regardless of how they are set.
Per-member files missing on disk are warned about and skipped, not a
hard error.
"""
PLOT_ONLY = False

"""
Base setup.
"""
N_SAMPLES = 64
# ENSEMBLE_DIR = r"/home/vrath/Py4MTX/py4mt/data/rto/ubinas/ensemble/"
# ENSEMBLE_NAME = "ubinas_gst_suzuki_"
# ENSEMBLE_DIR = r"/home/vrath/Py4MTX/py4mt/data/ensembles/misti/ensemble/"
# ENSEMBLE_DIR = r"/home/vrath/work/Ensembles/annecy2026/ensembles/"
# ENSEMBLE_NAME = "annecy_rnd_2_"

ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/GST/ann_gst_256_reset-err/"
ENSEMBLE_NAME = "ann_gst256_"

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/misti2026/misti_gst_rndx/"
# ENSEMBLE_NAME = "misti_rnd_1_xxx"

TEMPLATES = ENSEMBLE_DIR + "/templates/"
if not os.path.isdir(TEMPLATES):
    sys.exit(" Directory: %s does not exist, needs to be copied !" % TEMPLATES)

# For GST
COPY_LIST = ["resistivity_block_iter0.dat",]
LINK_LIST = ["control.dat",
             "mesh.dat",
             "referencemodel.dat",
             "observe.dat",
             "distortion_iter0.dat", "site.dat",
             "run_femtic_dias.sh","run_femtic_kraken.sh"]


RELATIVE_LINKS = True   # True: portable relative symlinks (default, survives tgz);
                        # False: absolute symlinks (legacy behaviour)


"""
Control number of ensemble members for increase of sample number or restart
of badly converged samples (see femtic_gst_post.py).
"""
FROM_TO = np.arange(64)

"""
Set up mode of model perturbations.
-----------------------------------------------------------------------
The GST method generates a distinct initial model m0 for each ensemble
member by:
    (1) Assigning log10(rho) values at a set of pilot points covering the
        survey area and depth range of interest, either drawn uniformly
        at random or as a perturbation of the reference model
        (see MOD_PP_VALUE_MODE).
    (2) Kriging-interpolating those values to every mesh cell centre.
    (3) Clamping the result to [MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX].
    (4) Writing the result as resistivity_block_iter0.dat and/or
        referencemodel.dat for that member.

No roughness matrix is required.
Low-level Kriging: ens.generate_gst_model_ensemble()
-----------------------------------------------------------------------
"""
PERTURB_MOD = True

#: MOD_MESH / MOD_RESISTIVITY_FILE / MOD_REFERENCE_FILE are needed by the
#: plotting sections (QC plots, per-member model plots, ensemble slice
#: plot) regardless of whether Kriging actually runs this session, so
#: they are defined unconditionally here rather than inside the
#: PERTURB_MOD block below.
MOD_MESH              = TEMPLATES + "mesh.dat"
MOD_RESISTIVITY_FILE  = "resistivity_block_iter0.dat"
MOD_REFERENCE_FILE    = "referencemodel.dat"

if PLOT_ONLY:
    if PERTURB_MOD:
        print("PLOT_ONLY = True: forcing PERTURB_MOD = False "
              "(no Kriging this run).")
    PERTURB_MOD = False

if PERTURB_MOD:
    MOD_REF = TEMPLATES + "referencemodel.dat"
    MOD_REF_BASE = os.path.basename(MOD_REF)
    # ------------------------------------------------------------------
    # Pilot-point configuration
    # ------------------------------------------------------------------
    # MOD_PP_MODE controls how pilot-point locations are determined:
    #   "random"  : MOD_N_PP points drawn uniformly inside MOD_PP_BBOX.
    #   "fixed"   : use the explicit list in MOD_PP_COORDS (Nx3 array,
    #               columns = easting, northing, depth [km]).
    #   "mixed"   : start with MOD_PP_COORDS and add MOD_N_PP random points.
    #   "extrema" : seed pilot points at local log10(rho) minima and/or
    #               maxima of the reference model within MOD_PP_ROI, then
    #               add MOD_N_PP random fill points inside MOD_PP_BBOX.
    #               Structural skeleton is the same every member; values
    #               and fill locations change.  Requires scipy.spatial.
    MOD_PP_MODE = "random" # "random"     # "random" | "fixed" | "mixed" | "extrema"

    # Number of randomly drawn pilot points per member.
    # Used when MOD_PP_MODE = "random", "mixed", or "extrema" (fill).
    # Recommended: 50–200 for typical 3-D MT survey volumes.
    MOD_N_PP = 64

    # Bounding box for random pilot-point placement:
    #   [x_min, x_max, y_min, y_max, z_min, z_max]  (km, model-local, z positive-down)
    #
    #   None (default)  : use the full free-region extent of the model
    #                      (axis-wise min/max of the free-region
    #                      barycentres — i.e. the actual model domain,
    #                      excluding fixed air/ocean regions).
    #   explicit 6-list : each of the six bounds is independently clamped,
    #                      axis-wise, to that same full extent — a bound
    #                      wider than the true model size on some axis
    #                      (e.g. a box copied over from a different
    #                      survey) is simply truncated to the model's
    #                      actual size on that axis; a bound already
    #                      inside the model is left unchanged. Clamping
    #                      (and the resolved None case) happens inside
    #                      ens.generate_gst_model_ensemble, which prints a
    #                      one-line message whenever a supplied box is
    #                      actually narrowed.
    MOD_PP_BBOX = None
    # e.g. [-20., 20.,   # easting  range (km)
    #       -20., 20.,   # northing range (km)
    #        0.3, 20.]   # depth     range (km, positive-down)
    # e.g. [-2000., 2000.,   # easting  range (km)
    #       -2000., 2000.,   # northing range (km)
    #        -0.3,  50.]   # depth     range (km, positive-down)
    # Explicit pilot-point coordinates used when MOD_PP_MODE = "fixed"
    # or "mixed".  Shape: (N, 3) — columns: [easting, northing, depth],
    # km, same model-local convention as MOD_PP_BBOX.
    MOD_PP_COORDS = None  # e.g. np.array([[x, y, z], ...])  (km)

    # ------------------------------------------------------------------
    # "extrema" mode — pilot points seeded at local resistivity extrema
    # ------------------------------------------------------------------
    # MOD_PP_ROI: bounding box [x_min, x_max, y_min, y_max, z_min, z_max]
    #   (km, model-local) restricting which free regions are eligible as
    #   extremum seeds.
    #   None = full free-region extent (same resolution rule as
    #   MOD_PP_BBOX above). An explicit 6-list is likewise clamped
    #   axis-wise to that full extent, so a ROI wider than the true model
    #   on some axis is truncated to it rather than accepted as-is.
    #   z positive-down (FEMTIC convention).
    #   Tip: tighten to the survey footprint to exclude deep/lateral padding.
    #
    # MOD_PP_EXTREMA_K: neighbourhood size (number of nearest neighbours,
    #   including self) for the local extremum test.  Larger k → smoother
    #   field, fewer extrema.  Recommended: 20-40 for typical FEMTIC
    #   meshes; increase further (e.g. 30+) if too many spurious local
    #   minima/maxima are being detected.
    #
    # MOD_PP_EXTREMA_WHICH: which extrema to use as seeds.
    #   "both"   — conductive and resistive anomaly cores (recommended).
    #   "minima" — conductive anomalies only (low resistivity).
    #   "maxima" — resistive anomalies only (high resistivity).
    MOD_PP_ROI           = None   # None = full extent; or [xmn,xmx,ymn,ymx,zmn,zmx] (km)
    MOD_PP_EXTREMA_K     = 33     # neighbourhood size for extremum detection
    MOD_PP_EXTREMA_WHICH = "both" # "both" | "minima" | "maxima"

    # ------------------------------------------------------------------
    # Optional: regenerate the random pilot-point component only every
    # nth member, instead of every member
    # ------------------------------------------------------------------
    # MOD_PP_REGEN_EVERY controls how often the *random* pilot-point
    # component (the whole point set for MOD_PP_MODE="random"; only the
    # random-fill points for "mixed"/"extrema" -- MOD_PP_COORDS / the
    # extrema skeleton are never affected) is redrawn:
    #   None    : redraw every member (default, original behaviour).
    #   integer : redraw once every MOD_PP_REGEN_EVERY consecutive
    #             members, reusing the same locations for the rest of
    #             that block. Pilot-point VALUES are still drawn fresh
    #             every member regardless, so members sharing a block
    #             still differ from each other -- only the geometry is
    #             held in common. Useful for separating "spread from
    #             pilot-point value randomness" (within a block) from
    #             "spread from pilot-point location randomness" (across
    #             blocks), e.g. for GST parameter diagnostics. No effect
    #             when MOD_PP_MODE = "fixed" (nothing random to
    #             regenerate; a warning is printed if set anyway).
    MOD_PP_REGEN_EVERY = None  # e.g. 10 -> new random layout every 10 members

    # ------------------------------------------------------------------
    # Resistivity range for pilot-point values
    # ------------------------------------------------------------------
    # Pilot-point values are drawn Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX)
    # in log10(Ohm.m).  After Kriging the interpolated field is clamped to
    # the same interval.
    MOD_LOG_RHO_MIN = 0.0    # log10(1 Ohm.m)
    MOD_LOG_RHO_MAX = 4.0    # log10(10000 Ohm.m)

    # ------------------------------------------------------------------
    # Pilot-point value mode
    # ------------------------------------------------------------------
    # MOD_PP_VALUE_MODE controls how pilot-point log10(rho) values are drawn:
    #   "uniform"   : Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX) at every
    #                 pilot point, independent of location (default,
    #                 original behaviour).
    #   "reference" : referencemodel(pilot point) +- MOD_PP_VALUE_DELTA
    #                 (log10 Ohm.m).  The reference log10(rho) is looked up
    #                 at the free region nearest each pilot point and
    #                 perturbed by Uniform(-MOD_PP_VALUE_DELTA,
    #                 +MOD_PP_VALUE_DELTA).  Result is still clamped to
    #                 [MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX].  Use this to keep
    #                 the ensemble anchored to the reference structure
    #                 instead of exploring the full resistivity range at
    #                 each pilot point.
    MOD_PP_VALUE_MODE = "reference"  # "uniform" | "reference"

    # Half-width (log10 Ohm.m) of the symmetric perturbation around the
    # reference value.  Only used when MOD_PP_VALUE_MODE = "reference".
    # Typical: 0.3-1.0 (factor ~2-10 in resistivity).
    MOD_PP_VALUE_DELTA = 1.0

    # ------------------------------------------------------------------
    # Variogram model
    # ------------------------------------------------------------------
    # MOD_VARIO_MODEL: gstools covariance model class name (string).
    #   Common choices: "Spherical", "Gaussian", "Exponential",
    #                   "Matern", "Linear", "PowerLaw".
    #
    # MOD_VARIO_RANGE: correlation length (km).  A 2-tuple
    #   (horizontal_range, vertical_range) sets geometric anisotropy.
    #   A scalar applies isotropically.
    #   Recommended: h_range ≈ half survey aperture; v_range ≈ half target depth.
    #
    # MOD_VARIO_SILL: sill (variance) in (log10 Ohm.m)^2.
    #   Recommended: 0.25–0.5  (≈ ±0.5–0.7 log10 units 1-sigma).
    #
    # MOD_VARIO_NUGGET: nugget in (log10 Ohm.m)^2.
    #   Keep ≤ 10% of sill for spatial coherence.
    #
    # MOD_VARIO_ANGLES: rotation [α, β, γ] in degrees (optional).
    #   None = axis-aligned anisotropy.
    MOD_VARIO_MODEL   = "Spherical"     # gstools covariance model class
    MOD_VARIO_RANGE   = (8., 4.)        # (horizontal, vertical) ranges in km
    MOD_VARIO_SILL    = 0.5             # sill in (log10 Ohm.m)^2
    MOD_VARIO_NUGGET  = 0.01            # nugget in (log10 Ohm.m)^2
    MOD_VARIO_ANGLES  = None            # [alpha, beta, gamma] deg; None = axis-aligned

    # ------------------------------------------------------------------
    # Output target: which file(s) receive the Kriged initial model?
    # ------------------------------------------------------------------
    # "resistivity_block" — writes resistivity_block_iter0.dat only.
    # "referencemodel"    — writes referencemodel.dat only.
    # "both"              — writes both (recommended).
    #: MOD_RESISTIVITY_FILE / MOD_REFERENCE_FILE are now set unconditionally
    #: above (needed by plotting even when PERTURB_MOD is False); only
    #: MOD_OUTPUT_TARGET (which controls what generate_gst_model_ensemble
    #: writes) stays local to this block.
    MOD_OUTPUT_TARGET    = "both"

    # ------------------------------------------------------------------
    # Shift and scale of the initial model (MOD_RESISTIVITY_FILE only)
    # ------------------------------------------------------------------
    #   log10(rho0) = ref + MOD_ITER0_SHIFT + MOD_ITER0_SCALE * (m_krig - ref)
    # ref    : template reference model (MOD_REF), per free region;
    # m_krig : Kriged field of the member.
    # The result is clipped again to [MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX].
    # SHIFT [log10 Ohm.m]: constant offset (+1 = factor 10 in rho).
    # SCALE [-], >= 0    : amplitude of the departure from ref (0 = shifted
    #                      reference only, 1 = as Kriged).
    # MOD_REFERENCE_FILE always receives the unchanged m_krig, so with
    # MOD_OUTPUT_TARGET = "both" the two files differ for other than the
    # defaults (0.0, 1.0), which change nothing. Needs MOD_OUTPUT_TARGET
    # "resistivity_block" or "both".
    MOD_ITER0_SHIFT = 0.0
    MOD_ITER0_SCALE = 1.0

    # --- check now (fail before any directory is touched) -------------
    try:
        MOD_ITER0_SHIFT = float(MOD_ITER0_SHIFT)
        MOD_ITER0_SCALE = float(MOD_ITER0_SCALE)
    except (TypeError, ValueError):
        sys.exit(" MOD_ITER0_SHIFT and MOD_ITER0_SCALE must be numbers; got %r, %r."
                 % (MOD_ITER0_SHIFT, MOD_ITER0_SCALE))
    if not (np.isfinite(MOD_ITER0_SHIFT) and np.isfinite(MOD_ITER0_SCALE)
            and MOD_ITER0_SCALE >= 0.0):
        sys.exit(" MOD_ITER0_SHIFT must be finite, MOD_ITER0_SCALE finite and >= 0; got %r, %r."
                 % (MOD_ITER0_SHIFT, MOD_ITER0_SCALE))
    if MOD_ITER0_SHIFT != 0.0 or MOD_ITER0_SCALE != 1.0:
        if MOD_OUTPUT_TARGET not in ("resistivity_block", "both"):
            sys.exit(" MOD_ITER0_SHIFT / MOD_ITER0_SCALE act on the initial model: set "
                     "MOD_OUTPUT_TARGET to 'resistivity_block' or 'both', or reset them "
                     "to 0.0 / 1.0.")
        print(f"Initial model: shift = {MOD_ITER0_SHIFT:g} (log10 Ohm.m), "
              f"scale = {MOD_ITER0_SCALE:g}, applied to {MOD_RESISTIVITY_FILE} only.")

    # ------------------------------------------------------------------
    # Pilot-point coordinates and perturbations — optional .npz export
    # ------------------------------------------------------------------
    # When True, every member's pilot-point coordinates (easting,
    # northing, depth) and drawn log10(rho) perturbation values are
    # written to a single compressed .npz alongside the ensemble
    # directories (default: ENSEMBLE_DIR/ENSEMBLE_NAME + "pilot_points.npz").
    # Useful for reproducibility audits, GST parameter diagnostics, or
    # re-plotting the pilot-point cloud without re-running Kriging. Arrays
    # are shaped (n_members, n_pp_total); RANDOM_SEED is recorded alongside
    # them for a self-describing archive. See ensembles_readme.md for the
    # full key list.
    MOD_SAVE_PILOT_POINTS = True
    MOD_PILOT_POINTS_FILE = None  # None = "<ENSEMBLE_DIR><ENSEMBLE_NAME>pilot_points.npz"

else:
    MOD_REF      = None
    MOD_REF_BASE = None


"""
Set up mode of data perturbations.
(Identical to the RTO data-perturbation block.)
"""
PERTURB_DAT = False

if PLOT_ONLY:
    if PERTURB_DAT:
        print("PLOT_ONLY = True: forcing PERTURB_DAT = False "
              "(no data perturbation this run).")
    PERTURB_DAT = False

if PERTURB_DAT:
    DAT_METHOD = "add"
    DAT_PDF = ["normal", 0., 1.]

RESET_ERRORS = True
if RESET_ERRORS:
    # MT/VTF columns are interleaved (Re, Im) pairs per complex component
    # (Zxx,Zxy,Zyx,Zyy / Tzx,Tzy). Each entry below is duplicated (not
    # concatenated) so the Re and Im column of a pair share the SAME
    # relative error, e.g. [0.15,.05,.05,0.15] -> [.15,.15,.05,.05,.05,.05,.15,.15].
    # femtic.modify_data then applies that shared value to the pair's
    # complex magnitude, giving Re and Im the same sigma. Using
    # `[...] * 2` here instead (list concatenation, not duplication) would
    # silently give Re and Im of the same component different, mismatched
    # relative errors -- do not do that.
    _mt_rel = [0.15, .05, .05, 0.15]         # Zxx, Zxy, Zyx, Zyy
    _vtf_rel = [0.05, 0.05]                  # Tzx, Tzy
    ERRORS = [
        [v for v in _mt_rel for _ in range(2)],    # Impedance (8 = 4 pairs x Re/Im)
        [v for v in _vtf_rel for _ in range(2)],   # VTF (4 = 2 pairs x Re/Im)
        [.15, .05, .05, .15],                      # PT: PTxx,PTxy,PTyx,PTyy (no Re/Im split)
    ]

    # Error floor / ceiling: lower and upper limit of the errors written to the
    # members' observe.dat. They act on the errors set above, before the data are
    # perturbed (modify_data: err_floor, err_ceil, err_limit_ref).
    # Layout as ERRORS: [MT, VTF, PT]; each entry is [] (no limit), [x] (all
    # components) or one value per column (Re and Im of a pair: the same value);
    # None for a column = no limit there. sigma := min(max(sigma, floor), ceil).
    #   MT      : fraction of sqrt(|Zxy|*|Zyx|) of the same site and frequency
    #             (ERR_LIMIT_REF = "offdiag"), e.g. [0.03] = 3 % of that amplitude
    #             for every component; or ohm (ERR_LIMIT_REF = "abs"; observe.dat
    #             holds SI impedance, 1 mV/km/nT = 4*pi*1e-4 ohm)
    #   VTF, PT : absolute (dimensionless)
    # Errors <= 0 (data that FEMTIC does not use) are never changed.
    # Examples:  ERR_FLOOR = ([0.03], [0.02], [0.02])   ERR_CEIL = ([0.50], [0.20], [])
    ERR_FLOOR = ([], [], [])     # [MT, VTF, PT]; no floor
    ERR_CEIL = ([], [], [])      # [MT, VTF, PT]; no ceiling
    ERR_LIMIT_REF = "offdiag"    # unit of the MT limits: "offdiag" or "abs"
else:
    ERRORS = ([], [], [])   # must stay a length-3 [MT, VTF, PT] sequence --
                             # femtic.modify_data indexes errors[0..2] by
                             # obs_type regardless of RESET_ERRORS; a bare
                             # [] here previously raised IndexError as soon
                             # as any block was read (fixed defensively in
                             # modify_data too, but keep this correct).
    ERR_FLOOR = ERR_CEIL = ([], [], [])   # error floor / ceiling belong to RESET_ERRORS
    ERR_LIMIT_REF = "offdiag"

if RESET_ERRORS and not PERTURB_DAT and not PLOT_ONLY:
    print("NOTE: RESET_ERRORS = True (with ERR_FLOOR / ERR_CEIL), but PERTURB_DAT = False: "
          "the errors are reset only while the data are perturbed, so the observe.dat "
          "of the members is not changed.\n")

"""
Visualization config.
---------------------
All diagnostic-plot settings in one place.  Both plot_data_ensemble and
plot_model_ensemble use the same randomly drawn set of ensemble members
(VIZ_N_SAMPLES).  plot_data_ensemble additionally sub-samples a fixed number
of MT sites (VIZ_N_SITES; None = all sites): DAT_LAYOUT = "site" shows each of
them in its own row (one site per axes, original and perturbed data with
errors), "sample" overlays them in one axes per member.
"""
PLOT_DATA  = True  # True
PLOT_MODEL = True  # True
#: Slice figures: PLOT_SLICES_QC = one figure per selected member (QC of the
#: Kriged initial models); PLOT_SLICES_ENS = one joint member x slice figure.
PLOT_SLICES_QC  = True
PLOT_SLICES_ENS = False
#: Reference model, Kriged prior and initial model side by side: per selected
#: member one figure, one column per model, one row per slice (COMPARE_SLICES),
#: saved as gst_compare<PLOT_STR>.pdf in the member's subdirectory. It REPLACES
#: the single-model slice figures: with PLOT_SLICES_COMPARE = True, PLOT_MODEL
#: and PLOT_SLICES_QC are switched off. A model that equals another one gets no
#: column of its own (with MOD_OUTPUT_TARGET = "both", shift 0 and scale 1, the
#: prior and the initial model are the same: two columns).
PLOT_SLICES_COMPARE = False

if PLOT_SLICES_COMPARE and (PLOT_MODEL or PLOT_SLICES_QC):
    print("PLOT_SLICES_COMPARE = True: the compare figure replaces the "
          "single-model slice figures (PLOT_MODEL / PLOT_SLICES_QC off).\n")
    PLOT_MODEL = PLOT_SLICES_QC = False

# Number of ensemble members to include in the diagnostic plots (drawn without
# replacement from 0 ... N_SAMPLES-1). The draw of VIZ_SAMPLES below is made
# also when all plots are off: it consumes the random generator, and skipping
# it would change the Kriged models of a given RANDOM_SEED with the switches.
VIZ_N_SAMPLES = N_SAMPLES

PLOT_ANY = (PLOT_DATA or PLOT_MODEL or PLOT_SLICES_QC or PLOT_SLICES_ENS
            or PLOT_SLICES_COMPARE)

if PLOT_ANY:
    PLOT_STR = ""
    PLOT_DIR = ENSEMBLE_DIR + "/plots/"
    if PLOT_DIR is not None:
        print(" Plots written to: %s" % PLOT_DIR)
        if not os.path.isdir(PLOT_DIR):
            print(" Directory: %s does not exist, but will be created" % PLOT_DIR)
            os.makedirs(PLOT_DIR, exist_ok=True)

    # Number of MT sites to include in each data-plot row.
    # Set to None to show all available sites.
    VIZ_N_SITES = 10

    # Layout of the data plots (gst_data<PLOT_STR>.pdf of each selected member):
    #   "site"   : one ROW per MT site, one column per panel (DAT_WHAT). Each
    #              axes shows ONE site: its original data with errors (solid)
    #              and its perturbed data with errors (dashed, same colour per
    #              component). VIZ_N_SITES rows (or the sites of VIZ_SITE_NAMES).
    #   "sample" : the earlier figure: the chosen sites overlaid in one axes.
    DAT_LAYOUT = "site"
    # Sites of the "site" layout. VIZ_SITE_NAMES = station names as strings (first
    # token of the station line in observe.dat), e.g. ["12", "40", "77"], or None
    # = draw VIZ_N_SITES among the sites with MT data. The draw is seeded with
    # VIZ_SITE_SEED (None = RANDOM_SEED; if that is None too: a fresh draw per
    # run). It is made ONCE per run: every member figure shows the same sites.
    VIZ_SITE_NAMES = None
    VIZ_SITE_SEED = None
    if str(DAT_LAYOUT).lower() not in ("site", "sample"):
        sys.exit(" DAT_LAYOUT must be 'site' or 'sample'; got %r." % (DAT_LAYOUT,))

    # --- data plot ---
    DAT_WHAT  = ["rho", "phase"]
    DAT_COMPS = ["xy,yx",
                 "xy,yx"]

    DAT_SHOW_ERRORS_ORIG = False
    DAT_SHOW_ERRORS_PERT = True
    DAT_ALPHA_ORIG = 0.5
    DAT_ALPHA_PERT = 1.

    # 'ii'  → diagonal components (xx, yy)    — circles
    # 'ij'  → off-diagonal components (xy, yx) — squares
    # 'inv' → invariants                       — triangles up
    DAT_COMP_MARKERS = None
    DAT_MARKERSIZE   = 3.0
    DAT_MARKEVERY    = 2

    # 'shade' | 'bar' | 'both'
    # 'bar' / 'both' are drawn for rho and phase panels of DAT_LAYOUT = "site";
    # the "sample" layout always draws 'shade' (data_viz has no bar style).
    DAT_ERROR_STYLE_ORIG = "bar"
    DAT_ERROR_STYLE_PERT = "shade"

    # Axis limits.  None = Matplotlib auto-scaling.
    DAT_PERLIMS = (1.e-4, 1.e4)
    DAT_RHOLIMS = None
    DAT_PHSLIMS = (-180., 180.)
    DAT_VTFLIMS = (-1.,   +1.)
    DAT_PTLIMS  = None

    # Phase curves that leave the +-180 deg window (jump of more than 180 deg
    # between two periods): the line is interrupted and the two points are
    # joined by a separate line. Mode: "direct" (straight line), "short" (the
    # short way through the window edge), "off" (no handling). Style: dict of
    # Matplotlib line properties merged over the dotted default, e.g.
    # {"linestyle": "--", "alpha": 0.5}; None = dotted; False = gap only.
    DAT_PHASE_WRAP_MODE = "direct"
    DAT_PHASE_WRAP_STYLE = None

    #: MOD_MESH is already defined unconditionally above (needed regardless
    #: of PERTURB_MOD); no need to redefine it here.

    # --- Ocean / air handling (must match the inversion setup) ---------------
    #: None = auto-infer; True / False = force ocean-present / ocean-absent.
    MOD_OCEAN     = None
    MOD_AIR_RHO   = 1.0e9   # Ohm.m  (region 0)
    MOD_OCEAN_RHO = 0.25    # Ohm.m  (region 1 when treated as ocean)

    # --- Geographic / UTM origin of the mesh centre --------------------------
    #: Set to None when MOD_ORIGIN_METHOD will estimate the origin from MOD_SITE_DAT.
    MOD_UTM_ORIGIN_LAT = None   # decimal degrees, positive = North
    MOD_UTM_ORIGIN_LON = None   # decimal degrees, positive = East
    MOD_UTM_ORIGIN_E   = None   # UTM easting  [km]
    MOD_UTM_ORIGIN_N   = None   # UTM northing [km]
    MOD_UTM_ZONE_OVERRIDE = None  # override auto-derived zone; None = auto

    #: "box"     = midpoint of UTM bounding box of all sites in MOD_SITE_DAT.
    #: "average" = arithmetic mean of UTM coordinates in MOD_SITE_DAT.
    #: None      = use the hard-coded literals above.
    MOD_ORIGIN_METHOD = "box"   # None | "box" | "average"

    # --- Display coordinate system -------------------------------------------
    #: "model"  — axis ticks in model-local coordinates (default)
    #: "utm"    — axis ticks in absolute UTM coordinates
    #: "latlon" — axis ticks in decimal degrees
    MOD_DISPLAY_COORDS = "latlon"

    # --- Site overlay ---------------------------------------------------------
    #: Primary source: mt_make_sitelist.py CSV (name,lat,lon,elev,sitenum,E,N).
    #: Set to None to fall back to observe.dat / MOD_SITE_NUMBER.
    MOD_SITE_DAT   = TEMPLATES + "site.dat"   # set to None to disable
    MOD_SITE_NAMES = None   # list of names to plot, or None = all sites
    #: Fallback: site number(s) from observe.dat (int or list of ints).
    MOD_SITE_NUMBER = None
    MOD_PLOT_SITES_MAPS   = True   # show markers on map panels
    MOD_PLOT_SITES_SLICES = True   # show markers on curtain / plane panels
    #: Max distance [km] from a curtain plane for a site to appear on it.
    MOD_PROJECTION_DIST = .5   # km; None = show all sites on every panel
    MOD_SITE_MARKER = dict(marker="v", color="black", ms=4, zorder=10, label=None)
    MOD_SITE_MARKER_SLICES = dict(marker="v", color="black", ms=4, zorder=10, label=None)
    #: Extra point markers on map panels only (each dict: latlon, marker, color, ms, name).
    MOD_MAP_MARKERS = []
    #: Mark the model origin on every "map" panel whenever MOD_DISPLAY_COORDS
    #: is "utm"/"latlon" (no effect for "model"). Override style via a
    #: MOD_MAP_MARKERS entry with "is_model_centre": True.
    MOD_SHOW_MODEL_CENTRE = True

    # --- Plotting -----------------------------------------------------------
    MOD_DPI       = 300
    MOD_CMAP      = "turbo_r"
    MOD_CLIM      = [0.0, 4.0]     # [log10_min, log10_max] Ω·m; None = auto
    MOD_OCEAN_COLOR  = "lightgrey" # flat colour for ocean cells; None = colormap
    MOD_AIR_COLOR    = "whitesmoke"
    MOD_AIR_BGCOLOR  = None

    # --- Alpha / blanking by second block file (optional) -------------------
    MOD_ALPHA_FILE        = None   # path to sensitivity block; None = disabled
    MOD_ALPHA_MODE        = "fade" # "fade" | "blank"
    MOD_ALPHA_BLANK_THRESH = 0.0

    # --- Slice specification -------------------------------------------------
    #: All lengths are km (UTM coordinates too). Slice positions x0 / y0
    #: accept plain floats (model-local km) or CRS-tagged tuples:
    #:   (value, "utm") [km] | (value, "latlon") [degrees]
    #: z0 is the depth in km, positive down (no CRS tagging).
    MOD_SLICES = [
        dict(kind="map", z0=0.0),    # km
        dict(kind="map", z0=1.0),   # km
        dict(kind="ns",  x0=0.0),    # km
        dict(kind="ew",  y0=0.0),    # km
    ]
    MOD_XLIM = [-10., 10.]   # [xmin, xmax] model-local km; None = auto
    MOD_YLIM = [-10., 10.]   # [ymin, ymax] model-local km; None = auto
    MOD_ZLIM = [-1.,  5.]   # [zmin, zmax] model-local km; None = auto

    # --- Region of interest (auto xlim/ylim/zlim from site positions) --------
    #: Identical to the block in femtic_ens_post.py, so prep-time and post-time
    #: figures share one plot extent.
    #: When True and site positions are available (MOD_SITE_DAT / MOD_SITE_NUMBER,
    #: subject to MOD_PLOT_SITES_MAPS/SLICES as usual), MOD_XLIM/MOD_YLIM are
    #: derived automatically from the site bounding box + MOD_ROI_PAD_XY, and
    #: MOD_ZLIM is set from MOD_ROI_ZLIM -- overriding the literal MOD_XLIM/
    #: MOD_YLIM/MOD_ZLIM values above. Falls back to those literals (or to
    #: full-mesh auto-scaling if they're also None) when no sites are found.
    #: ENS_XLIM/YLIM/ZLIM below follow the result automatically, unless they
    #: have been given their own, separate values.
    #: Also drives the per-panel aspect-ratio sizing below (MOD_PANEL_WIDTH),
    #: since that sizing needs an actual extent to compute widths from.
    #: NOTE: this is the *plot* extent only. It is unrelated to MOD_PP_ROI
    #: (pilot-point extrema search region, see above), which is left exactly
    #: as configured and is never derived from, or overridden by, this block.
    MOD_ROI_AUTO   = True
    MOD_ROI_PAD_XY = 2.0             # km of padding around the site bbox
    MOD_ROI_ZLIM   = [-1.0, 7.0]
    #: depth range (km, positive-down) for ns/ew/plane panels; None = leave MOD_ZLIM as-is
    #: Lower bound is negative (above the z=0 datum) to give ~1 km of headroom
    #: so topography (mesh cells with z < 0) is not clipped out of the ns/ew/
    #: plane panels.

    # --- Figure layout -------------------------------------------------------
    MOD_EQUAL_ASPECT  = True
    MOD_DEPTH_KM      = True
    MOD_HORIZ_KM      = True
    MOD_NROWS         = 3   # None = auto (1 row)
    MOD_NCOLS         = 2   # None = auto (len(MOD_SLICES) cols)
    MOD_PANEL_HEIGHT  = 18.0   # cm
    MOD_PANEL_WIDTH   = None   # cm; None = auto from aspect ratio
    MOD_FIGSIZE       = None   # [w, h] cm; overrides auto when set

    #: Axis annotation font sizes, passed through to fviz.plot_model_slices
    #: (used by both PLOT_SLICES_QC and PLOT_MODEL below). Defaults match
    #: plot_model_slices' own defaults.
    MOD_TICK_FONTSIZE  = 10    # axis tick labels, colourbar ticks
    MOD_LABEL_FONTSIZE = 11    # axis labels, panel titles, colourbar label

    #: Figure title of the slice figures (PLOT_SLICES_QC and PLOT_MODEL):
    #:   "auto" or True   the file name of the model (as before);
    #:   None, False, ""  no title;
    #:   a string         used as given; {label} (member directory name),
    #:                    {index} (member number), {file} (model file name),
    #:                    {key} ("qc" or "model") are filled in. Text with other
    #:                    braces is used as it stands;
    #:   a dict           {"qc": spec, "model": spec, 0: spec, "default": spec}
    #:                    per kind of figure ("qc" / "model"); "default" (else
    #:                    "auto") covers the rest.
    MOD_TITLE         = "auto"
    #: Panel titles ("Map  z = 1.0 km", ...): True = as before, False = none.
    MOD_PANEL_TITLES  = True
    #: Colour bar: None or "panel" = one next to every panel (as before);
    #: "right", "left", "top", "bottom" = ONE joint bar for all panels, at that
    #: side of the panel grid.
    MOD_CBAR_LOCATION  = None
    MOD_CBAR_SHRINK    = 0.7    # joint bar: length / side of the panel grid
    MOD_CBAR_THICKNESS = None   # joint bar: thickness in cm; None = automatic

    # --- Ensemble slice plot (femtic_viz.plot_ensemble_slices) ---------------
    #: Switched by PLOT_SLICES_ENS above.
    ENS_SLICES      = MOD_SLICES   # reuse same slice specs; override if needed
    ENS_CMAP        = MOD_CMAP
    ENS_CLIM        = MOD_CLIM
    #: ENS_XLIM/YLIM/ZLIM follow MOD_XLIM/YLIM/ZLIM, including the automatic
    #: MOD_ROI_AUTO override applied later, unless set to separate values here.
    ENS_XLIM        = MOD_XLIM
    ENS_YLIM        = MOD_YLIM
    ENS_ZLIM        = MOD_ZLIM
    ENS_OCEAN_COLOR = MOD_OCEAN_COLOR
    ENS_STAT_ROWS   = ["mean", "std"]   # subset of "mean", "std", "median"
    ENS_PER_MEMBER  = False
    ENS_PLOT_DPI    = 300
    ENS_PLOT_FILE   = PLOT_DIR + "gst_ensemble_slices" + PLOT_STR + ".pdf"
    #: Axis annotation font sizes for plot_ensemble_slices (independent of
    #: MOD_TICK_FONTSIZE/MOD_LABEL_FONTSIZE above -- plot_ensemble_slices'
    #: joint member x slice grid uses smaller defaults so more rows fit).
    ENS_TICK_FONTSIZE  = 10
    ENS_LABEL_FONTSIZE = 11
    #: Title / colour bars of the joint ensemble figure (and the per-member
    #: figures, ENS_PER_MEMBER), same forms as MOD_TITLE etc. above.
    #: ENS_TITLE: "auto" = "Ensemble (N members)" / "Ensemble member i -- file";
    #: None, False, "" = none; text with {n_members} ({index}, {label}, {file}
    #: for the per-member figures); dict {"joint": spec, 0: spec, "default":
    #: spec}. ENS_CBAR_LOCATION: joint bars = one for log10(rho) (member and
    #: mean / median rows) and one for the std row.
    ENS_TITLE          = "auto"
    ENS_PANEL_TITLES   = True
    ENS_CBAR_LOCATION  = None
    ENS_CBAR_SHRINK    = 0.7
    ENS_CBAR_THICKNESS = None   # cm; None = automatic

    # --- Reference model | Kriged prior | initial model (PLOT_SLICES_COMPARE) --
    #: One row per slice, one column per model. Drawn like the single-model
    #: slice figures: limits, colour map and range, sites, fonts, panel height
    #: and axes are those of MOD_*. Slice specs and km units as in MOD_SLICES;
    #: an optional "title" names the row. The IDDP1 section and marker are for
    #: Krafla: for another survey use e.g. y0=0.0 and COMPARE_MARKERS = [].
    COMPARE_SLICES     = [
        dict(kind="map", z0=1.0),   # depth km below model z = 0
        dict(kind="map", z0=3.0),
        dict(kind="map", z0=5.0),
        dict(kind="ew",  y0=(65.71588, "latlon"),   # W-E through IDDP1
             title="W-E section through IDDP1"),
    ]
    #: Markers of the compare figure only (added to MOD_MAP_MARKERS; same keys).
    #: depth [km] places the marker on the section; -0.75 is just above ground
    #: (it points at the well position, not at a drilled depth). [] = none.
    COMPARE_MARKERS    = [
        dict(latlon=[65.71588, -16.76452], name="IDDP1", marker="v",
             color="white", markeredgecolor="black", ms=10,
             kinds=["map", "ew"], depth=-0.75),
    ]
    #: Members to draw: None = the VIZ_SAMPLES of the other per-member plots, or a
    #: list of member numbers, e.g. [0, 5, 17].
    COMPARE_MEMBERS    = None
    #: Column titles [reference, prior, initial]; None = automatic.
    COMPARE_LABELS     = None
    #: Figure title: "auto" = "<ensemble name><member>"; None / False / "" = none;
    #: text with {label} ("<ensemble name><member>") and {index} (member number).
    COMPARE_TITLE      = "auto"
    #: Colour bar: "panel" / None = one next to every panel; "right", "left",
    #: "top", "bottom" = ONE joint bar (default: at the bottom).
    COMPARE_CBAR_LOCATION = "bottom"
    COMPARE_DPI        = MOD_DPI


"""
Generate ensemble directories and copy template files.

Skipped entirely when PLOT_ONLY = True: generate_directories re-copies
COPY_LIST (including resistivity_block_iter0.dat) fresh from TEMPLATES
into every member directory, which would silently overwrite already-
Kriged member models with the plain template file — exactly the files
PLOT_ONLY is meant to re-plot without touching.
"""
if PLOT_ONLY:
    print("PLOT_ONLY = True: skipping generate_directories() — member "
          "directories and files are assumed to already exist.\n")
else:
    dir_list = ens.generate_directories(alg="gst",
                                        dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
                                        templates=TEMPLATES,
                                        copy_list=COPY_LIST,
                                        link_list=LINK_LIST,
                                        n_samples=N_SAMPLES,
                                        fromto=FROM_TO,
                                        relative_links=RELATIVE_LINKS,
                                        out=True)
    print("\n")

"""
Draw a random subset of ensemble members for visualization.
Used by both the data plot and the model plot.
"""
_n_viz = min(VIZ_N_SAMPLES, N_SAMPLES)
if _n_viz > 0:
    VIZ_SAMPLES = sorted(rng.choice(
        N_SAMPLES, size=_n_viz, replace=False).tolist())
    print(f"Visualization members: {VIZ_SAMPLES}\n")
else:
    VIZ_SAMPLES = []


if PERTURB_DAT:
    """
    Draw perturbed data sets: d̃ ∼ N(d, Cd)
    (Same as RTO — the GST method changes only the model perturbation.)
    """
    data_ensemble = ens.generate_data_ensemble(alg="gst",
                                               dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
                                               n_samples=N_SAMPLES,
                                               fromto=FROM_TO,
                                               file_in="observe.dat",
                                               draw_from=DAT_PDF,
                                               method=DAT_METHOD,
                                               errors=ERRORS,
                                               err_floor=ERR_FLOOR,
                                               err_ceil=ERR_CEIL,
                                               err_limit_ref=ERR_LIMIT_REF,
                                               rng=rng,
                                               out=True)
    print("data ensemble ready!")
    print("\n")

"""
Data visualization
------------------
Joint plot of original vs. perturbed observe.dat for the selected samples.
Helper: femtic_viz.plot_data_ensemble

DAT_LAYOUT = "site" (default): per selected member one figure, one ROW per MT
site and one column per panel; each axes shows ONE site, its original data with
errors (solid) and its perturbed data with errors (dashed). The sites
(VIZ_N_SITES of them, or VIZ_SITE_NAMES) are chosen once per run among the
sites with MT data and are the same in all member figures.
DAT_LAYOUT = "sample": the earlier figure, one row per sample with the sites
overlaid on the same axes (drawn from the flat list of the observe.dat entries,
differently for every figure).

Data usually are NOT perturbed in GST: a member whose observe.dat equals the
template's needs no figure of its own. One figure with the original data only
is written for all such members, PLOT_DIR/gst_data<PLOT_STR>.pdf. Members with
perturbed data get gst_data<PLOT_STR>.pdf in their subdirectory, as before.
The test is on the files, so it also holds with PLOT_ONLY = True.

Independent of PERTURB_DAT: only reads observe.dat files from disk (never
touches the `data_ensemble` return value above), so it works equally well
right after generation or later in a PLOT_ONLY = True run against files
generated in a previous session. Members missing observe.dat are warned
about and skipped.
"""
if PLOT_DATA:
    dat_orig_file = TEMPLATES + "observe.dat"
    dat_ens_files = [
        ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/observe.dat"
        for i in range(N_SAMPLES)
    ]

    _dat_layout = str(DAT_LAYOUT).lower()
    _dat_sites = None
    if _dat_layout == "site":
        # the same sites in every member figure: chosen once, from the original
        _dat_sites = fviz.select_data_sites(
            dat_orig_file, DAT_WHAT, n_sites=VIZ_N_SITES,
            site_names=VIZ_SITE_NAMES,
            seed=(VIZ_SITE_SEED if VIZ_SITE_SEED is not None else RANDOM_SEED),
            out=True)

    _dat_jobs, _dat_same = [], []       # (member, plot file), unperturbed
    for i_samp in VIZ_SAMPLES:
        if not os.path.isfile(dat_ens_files[i_samp]):
            print(f"  data: {dat_ens_files[i_samp]} not found — skipped.")
            continue
        if filecmp.cmp(dat_orig_file, dat_ens_files[i_samp], shallow=False):
            _dat_same.append(i_samp)
        else:
            _dat_jobs.append((i_samp, ENSEMBLE_DIR + ENSEMBLE_NAME
                              + f"{i_samp}/gst_data{PLOT_STR}.pdf"))
    if _dat_same:
        print(f"  data: not perturbed in {len(_dat_same)} member(s): one "
              f"figure of the original data for all of them.")
        _dat_jobs.insert(0, (_dat_same[0],
                             PLOT_DIR + "gst_data" + PLOT_STR + ".pdf"))

    for i_samp, plot_path in _dat_jobs:
        fig_dat, axs_dat = fviz.plot_data_ensemble(
            orig_file=dat_orig_file,
            ens_files=dat_ens_files,
            sample_indices=[i_samp],
            what=DAT_WHAT,
            comps=DAT_COMPS,
            show_errors_orig=DAT_SHOW_ERRORS_ORIG,
            show_errors_pert=DAT_SHOW_ERRORS_PERT,
            error_style_orig=DAT_ERROR_STYLE_ORIG,
            error_style_pert=DAT_ERROR_STYLE_PERT,
            n_sites=VIZ_N_SITES,
            layout=_dat_layout,
            site_names=_dat_sites,
            alpha_orig=DAT_ALPHA_ORIG,
            alpha_pert=DAT_ALPHA_PERT,
            comp_markers=DAT_COMP_MARKERS,
            markersize=DAT_MARKERSIZE,
            markevery=DAT_MARKEVERY,
            perlims=DAT_PERLIMS,
            rholims=DAT_RHOLIMS,
            phslims=DAT_PHSLIMS,
            vtflims=DAT_VTFLIMS,
            ptlims=DAT_PTLIMS,
            phase_wrap_mode=DAT_PHASE_WRAP_MODE,
            phase_wrap_style=DAT_PHASE_WRAP_STYLE,
            out=True,
        )
        fig_dat.savefig(plot_path, bbox_inches="tight")
        plt.close(fig_dat)
        print(f"  data plot saved: {plot_path}")
    print("data ensemble plots saved.")



"""
Generate geostatistical initial models: m0_i via pilot-point Kriging
--------------------------------------------------------------------
For each ensemble member i:
    (1) Determine pilot-point locations (random / fixed / mixed).
    (2) Draw log10(rho) values at pilot points, per MOD_PP_VALUE_MODE:
        "uniform"   ~ Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX)
        "reference" = referencemodel(nearest free region) +- MOD_PP_VALUE_DELTA
    (3) Ordinary-Krig values to all mesh cell centres (gstools).
    (4) Clamp to [MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX].
    (5) Write to member directory (controlled by MOD_OUTPUT_TARGET).

Low-level Kriging: ens.generate_gst_model_ensemble()
--------------------------------------------------------------------
"""
if PERTURB_MOD:
    model_ensemble = ens.generate_gst_model_ensemble(
        alg="gst",
        dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
        n_samples=N_SAMPLES,
        fromto=FROM_TO,
        ref_mod_file=MOD_REF,
        mesh_file=MOD_MESH,
        pp_mode=MOD_PP_MODE,
        n_pp=MOD_N_PP,
        pp_bbox=_lim_km_to_m(MOD_PP_BBOX, "MOD_PP_BBOX"),
        pp_coords=_coords_km_to_m(MOD_PP_COORDS, "MOD_PP_COORDS"),
        pp_roi=_lim_km_to_m(MOD_PP_ROI, "MOD_PP_ROI"),
        pp_extrema_k=MOD_PP_EXTREMA_K,
        pp_extrema_which=MOD_PP_EXTREMA_WHICH,
        pp_regen_every=MOD_PP_REGEN_EVERY,
        log_rho_min=MOD_LOG_RHO_MIN,
        log_rho_max=MOD_LOG_RHO_MAX,
        pp_value_mode=MOD_PP_VALUE_MODE,
        pp_value_delta=MOD_PP_VALUE_DELTA,
        vario_model=MOD_VARIO_MODEL,
        vario_range=_range_km_to_m(MOD_VARIO_RANGE, "MOD_VARIO_RANGE"),
        vario_sill=MOD_VARIO_SILL,
        vario_nugget=MOD_VARIO_NUGGET,
        vario_angles=MOD_VARIO_ANGLES,
        output_target=MOD_OUTPUT_TARGET,
        resistivity_file=MOD_RESISTIVITY_FILE,
        reference_file=MOD_REFERENCE_FILE,
        iter0_shift=MOD_ITER0_SHIFT,       # offset of the initial model, log10(Ohm.m)
        iter0_scale=MOD_ITER0_SCALE,       # factor on its departure from the reference
        rng=rng,
        out=True,
        save_pilot_points=MOD_SAVE_PILOT_POINTS,
        pilot_points_file=MOD_PILOT_POINTS_FILE,
        seed=RANDOM_SEED,
    )
    print("\nmodel ensemble (geostatistical initial models) ready!")
    print("\n")

"""
QC and model slice plots of Kriged initial models
--------------------------------------------------
Uses fviz.plot_model_slices (exact tetrahedron-plane intersection) with the
full femtic_mod_plot_slice config: geographic CRS support, site overlay,
display-coordinate system, alpha/blanking.

PLOT_SLICES_QC: one figure per selected member, saved as gst_qc<PLOT_STR>.pdf
                in each member's subdirectory.
PLOT_MODEL:     same call for the final-iterate (or iter0) model file.
                Saved as gst_model<PLOT_STR>.pdf.
Both flags are independent; set either or both to True.
"""
if PLOT_MODEL or PLOT_SLICES_QC or PLOT_SLICES_ENS or PLOT_SLICES_COMPARE:

    # --- resolve UTM origin --------------------------------------------------
    _mod_utm_origin_lat = MOD_UTM_ORIGIN_LAT
    _mod_utm_origin_lon = MOD_UTM_ORIGIN_LON
    _mod_utm_origin_e, _mod_utm_origin_n = fem.utm_km_to_m(   # metres
        MOD_UTM_ORIGIN_E, MOD_UTM_ORIGIN_N, name="MOD_UTM_ORIGIN_E / _N")

    if MOD_ORIGIN_METHOD is not None:
        _mod_site_dat_path = MOD_SITE_DAT if MOD_SITE_DAT and os.path.isfile(MOD_SITE_DAT) else None
        if _mod_site_dat_path is None:
            print("  WARNING: MOD_ORIGIN_METHOD set but MOD_SITE_DAT not available "
                  "— using hard-coded origin.")
        else:
            _sdat = fem.read_site_dat(_mod_site_dat_path)
            if _sdat:
                _Es = np.array([d["easting"]  for d in _sdat])
                _Ns = np.array([d["northing"] for d in _sdat])
                if MOD_ORIGIN_METHOD == "box":
                    _mod_utm_origin_e = 0.5 * (_Es.min() + _Es.max())
                    _mod_utm_origin_n = 0.5 * (_Ns.min() + _Ns.max())
                elif MOD_ORIGIN_METHOD == "average":
                    _mod_utm_origin_e = float(_Es.mean())
                    _mod_utm_origin_n = float(_Ns.mean())
                _lats = np.array([d["lat"] for d in _sdat])
                _lons = np.array([d["lon"] for d in _sdat])
                _mod_utm_zone, _mod_utm_northern = utl.utm_zone_from_latlon(
                    float(_lats.mean()), float(_lons.mean()),
                    override=MOD_UTM_ZONE_OVERRIDE)
                _mod_utm_origin_lat, _mod_utm_origin_lon = utl.utm_to_latlon_zn(
                    _mod_utm_origin_e, _mod_utm_origin_n,
                    _mod_utm_zone, _mod_utm_northern)
                print(f"  Model plot origin ({MOD_ORIGIN_METHOD}): "
                      f"E={_mod_utm_origin_e / 1000.0:.4f} km, "
                      f"N={_mod_utm_origin_n / 1000.0:.4f} km, "
                      f"lat={_mod_utm_origin_lat:.5f}°, lon={_mod_utm_origin_lon:.5f}°")

    _mod_utm_zone, _mod_utm_northern = None, None
    if _mod_utm_origin_lat is not None and _mod_utm_origin_lon is not None:
        _mod_utm_zone, _mod_utm_northern = utl.utm_zone_from_latlon(
            _mod_utm_origin_lat, _mod_utm_origin_lon,
            override=MOD_UTM_ZONE_OVERRIDE)
    else:
        print("  WARNING: no valid UTM origin resolved (MOD_SITE_DAT "
              "unavailable/empty and MOD_UTM_ORIGIN_LAT/LON not set) — "
              "UTM zone/hemisphere left unresolved; any (\"latlon\")-tuple "
              "slice specs in MOD_SLICES/ENS_SLICES will be skipped. Set "
              "MOD_UTM_ORIGIN_LAT/LON (or fix MOD_SITE_DAT) to resolve this.")

    # --- resolve slice positions ---------------------------------------------
    _mod_slices_resolved = fem.resolve_slice_positions(
        fem.slices_km_to_m(MOD_SLICES),
        _mod_utm_zone, _mod_utm_northern,
        _mod_utm_origin_e, _mod_utm_origin_n,
        _mod_utm_origin_lat, _mod_utm_origin_lon,
        verbose=OUT,
    )

    # --- read site positions for overlay ------------------------------------
    _mod_site_xys = []
    _mod_sites_from_obs = False
    _mod_need_sites = MOD_PLOT_SITES_MAPS or MOD_PLOT_SITES_SLICES
    if _mod_need_sites and MOD_SITE_DAT is not None and os.path.isfile(MOD_SITE_DAT):
        _rows = fem.read_site_dat(MOD_SITE_DAT, site_names=MOD_SITE_NAMES)
        for row in _rows:
            sx_m, sy_m = fem.utm_to_model(row["easting"], row["northing"],
                                          _mod_utm_origin_e, _mod_utm_origin_n)
            _mod_site_xys.append((row["name"], sx_m, sy_m,
                                  float(row.get("elev", 0.0))))
    elif _mod_need_sites and MOD_SITE_NUMBER is not None:
        _obs_file = TEMPLATES + "observe.dat"
        _site_nums = (MOD_SITE_NUMBER if isinstance(MOD_SITE_NUMBER, (list, tuple))
                      else [MOD_SITE_NUMBER])
        for _sn in _site_nums:
            sx_m, sy_m = fem.read_site_position(_obs_file, _sn)
            _mod_site_xys.append((_sn, sx_m, sy_m, 0.0))
        _mod_sites_from_obs = True

    # --- Region of interest: override MOD_XLIM/YLIM/ZLIM from site bbox -------
    #: Same logic as femtic_ens_post.py. ENS_XLIM/YLIM/ZLIM are plain aliases of
    #: MOD_XLIM/YLIM/ZLIM (set at config time); remember which of them are
    #: still untouched aliases *before* MOD_* is rebound, so that a deliberately
    #: separate ENS_* value is not clobbered.
    _ens_x_follows = ENS_XLIM is MOD_XLIM
    _ens_y_follows = ENS_YLIM is MOD_YLIM
    _ens_z_follows = ENS_ZLIM is MOD_ZLIM
    if MOD_ROI_AUTO and _mod_site_xys:
        _sx = np.array([s[1] for s in _mod_site_xys])   # model-local metres
        _sy = np.array([s[2] for s in _mod_site_xys])   # model-local metres
        MOD_XLIM = [float(_sx.min() / 1000.0 - MOD_ROI_PAD_XY),
                    float(_sx.max() / 1000.0 + MOD_ROI_PAD_XY)]
        MOD_YLIM = [float(_sy.min() / 1000.0 - MOD_ROI_PAD_XY),
                    float(_sy.max() / 1000.0 + MOD_ROI_PAD_XY)]
        if MOD_ROI_ZLIM is not None:
            MOD_ZLIM = list(MOD_ROI_ZLIM)
        if _ens_x_follows:
            ENS_XLIM = MOD_XLIM
        if _ens_y_follows:
            ENS_YLIM = MOD_YLIM
        if _ens_z_follows:
            ENS_ZLIM = MOD_ZLIM
        print(f"\nROI (from {len(_mod_site_xys)} sites, pad={MOD_ROI_PAD_XY:.2f} km):")
        print(f"  MOD_XLIM = {MOD_XLIM} km")
        print(f"  MOD_YLIM = {MOD_YLIM} km")
        print(f"  MOD_ZLIM = {MOD_ZLIM} km")
    elif MOD_ROI_AUTO:
        print("\nROI: MOD_ROI_AUTO=True but no sites available -- "
              "using literal MOD_XLIM/MOD_YLIM/MOD_ZLIM instead.")

    # --- helper: call plot_model_slices for one model file -------------------
    def _plot_member_slices(mod_file, out_pdf, kind="model", index=None,
                            **overrides):
        # kind: "qc" or "model" (key of a MOD_TITLE dict); index: member number;
        # overrides: keywords of plot_model_slices that replace the MOD_* ones.
        _title = fviz.resolve_title(
            MOD_TITLE, kind, None, name="MOD_TITLE", label=(
                f"{ENSEMBLE_NAME}{index}" if index is not None else ""),
            index="" if index is None else index,
            file=os.path.basename(str(mod_file)))
        _kwargs = dict(
            model_file      = mod_file,
            mesh_file       = MOD_MESH,
            slices          = _mod_slices_resolved,
            cmap            = MOD_CMAP,
            clim            = MOD_CLIM,
            xlim            = _lim_km_to_m(MOD_XLIM, "MOD_XLIM"),
            ylim            = _lim_km_to_m(MOD_YLIM, "MOD_YLIM"),
            zlim            = _lim_km_to_m(MOD_ZLIM, "MOD_ZLIM"),
            ocean_color     = MOD_OCEAN_COLOR,
            ocean_value     = MOD_OCEAN_RHO,
            air_color       = MOD_AIR_COLOR,
            air_bgcolor     = MOD_AIR_BGCOLOR,
            site_xys        = _mod_site_xys,
            obs_coords_only = _mod_sites_from_obs,
            projection_dist = _km_to_m(MOD_PROJECTION_DIST, "MOD_PROJECTION_DIST"),
            sites_in_maps   = MOD_PLOT_SITES_MAPS,
            sites_in_slices = MOD_PLOT_SITES_SLICES,
            site_marker     = MOD_SITE_MARKER,
            site_marker_slices = MOD_SITE_MARKER_SLICES,
            map_markers     = fem.markers_km_to_m(MOD_MAP_MARKERS),
            show_model_centre = MOD_SHOW_MODEL_CENTRE,
            display_coords  = MOD_DISPLAY_COORDS,
            utm_origin_e    = _mod_utm_origin_e,
            utm_origin_n    = _mod_utm_origin_n,
            utm_zone        = _mod_utm_zone,
            utm_northern    = _mod_utm_northern,
            utm_to_latlon_fn   = utl.utm_to_latlon_zn,
            latlon_to_model_fn = fem.latlon_to_model,
            plot_file       = out_pdf,
            dpi             = MOD_DPI,
            show            = _SHOW_PLOTS,
            equal_aspect    = MOD_EQUAL_ASPECT,
            depth_km        = MOD_DEPTH_KM,
            horiz_km        = MOD_HORIZ_KM,
            nrows           = MOD_NROWS,
            ncols           = MOD_NCOLS,
            tick_fontsize   = MOD_TICK_FONTSIZE,
            label_fontsize  = MOD_LABEL_FONTSIZE,
            panel_height    = MOD_PANEL_HEIGHT / 2.54,
            panel_width     = MOD_PANEL_WIDTH / 2.54 if MOD_PANEL_WIDTH is not None else None,
            figsize         = [v / 2.54 for v in MOD_FIGSIZE] if MOD_FIGSIZE is not None else None,
            alpha_file      = MOD_ALPHA_FILE,
            alpha_mode      = MOD_ALPHA_MODE,
            alpha_blank_thresh = MOD_ALPHA_BLANK_THRESH,
            figure_title    = _title,
            panel_titles    = bool(MOD_PANEL_TITLES),
            cbar_location   = MOD_CBAR_LOCATION,
            cbar_shrink     = MOD_CBAR_SHRINK,
            cbar_thickness  = (MOD_CBAR_THICKNESS / 2.54
                               if MOD_CBAR_THICKNESS is not None else None),
            out             = OUT,
        )
        _kwargs.update(overrides)
        fviz.plot_model_slices(**_kwargs)
        # closed figures are only freed by the cycle collector; without
        # this they pile up over the members (GB each at high dpi)
        gc.collect()

    # --- QC plots of Kriged initial models (iter0) --------------------------
    if PLOT_SLICES_QC:
        _qc_files = [
            ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_RESISTIVITY_FILE}"
            for i in range(N_SAMPLES)
        ]
        for i_samp in VIZ_SAMPLES:
            if not os.path.isfile(_qc_files[i_samp]):
                print(f"  QC: {_qc_files[i_samp]} not found — skipped.")
                continue
            _qc_pdf = (ENSEMBLE_DIR + ENSEMBLE_NAME
                       + f"{i_samp}/gst_qc{PLOT_STR}.pdf")
            _plot_member_slices(_qc_files[i_samp], _qc_pdf, "qc", i_samp)
            print(f"  QC slice plot saved: {_qc_pdf}")
        print("QC slice plots done.")

    # --- Per-member model slice plots -----------------------------------------
    #: Reads MOD_RESISTIVITY_FILE from disk for each member — independent of
    #: whether PERTURB_MOD ran this session, so PLOT_ONLY = True can re-plot
    #: models Kriged in a previous run. Missing files are warned and skipped.
    if PLOT_MODEL:
        _mod_files = [
            ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_RESISTIVITY_FILE}"
            for i in range(N_SAMPLES)
        ]
        for i_samp in VIZ_SAMPLES:
            if not os.path.isfile(_mod_files[i_samp]):
                print(f"  Model: {_mod_files[i_samp]} not found — skipped.")
                continue
            _mod_pdf = (ENSEMBLE_DIR + ENSEMBLE_NAME
                        + f"{i_samp}/gst_model{PLOT_STR}.pdf")
            _plot_member_slices(_mod_files[i_samp], _mod_pdf, "model", i_samp)
            print(f"  model slice plot saved: {_mod_pdf}")
        print("model slice plots done.")

"""
Ensemble slice plot
-------------------
Joint figure of all ensemble members using exact tetrahedron-plane intersection.
One row per member, columns = slices defined by ENS_SLICES.
Optional stat rows (mean, std, median of log10(ρ)) are appended at the bottom.

Helper: femtic_viz.plot_ensemble_slices

Reads MOD_RESISTIVITY_FILE per member from disk (MOD_MESH/MOD_RESISTIVITY_
FILE are always defined regardless of PERTURB_MOD), so this also works
unchanged under PLOT_ONLY = True. Unlike the QC/per-member loops above,
missing member files are not individually checked here — any handling of
absent files is left to fviz.plot_ensemble_slices itself.
"""
if PLOT_ANY:
    if PLOT_SLICES_ENS:
        # Build the list of initial-model files for all members.
        # Uses MOD_RESISTIVITY_FILE so the filename matches the one written by
        # generate_gst_model_ensemble.  Change to a converged-iterate filename
        # (e.g. "resistivity_block_iter10.dat") after inversion has run.
        _ens_block_files = [
            ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_RESISTIVITY_FILE}"
            for i in range(N_SAMPLES)
        ]
        _ens_labels = [f"{ENSEMBLE_NAME}{i}" for i in range(N_SAMPLES)]

        # ENS_SLICES go to plot_ensemble_slices as km -> m converted specs, as
        # before. A fault from two surface points (kind="profile", dip) or an
        # `overlay` / `panel=False` entry needs resolved positions, so the
        # list is resolved like MOD_SLICES in that case only (2026-11-12).
        _ens_slices = fem.slices_km_to_m(ENS_SLICES)
        if _ens_slices and any(
                sp.get("kind") == "profile" or sp.get("overlay")
                or sp.get("panel") is False for sp in _ens_slices):
            _ens_slices = fem.resolve_slice_positions(
                _ens_slices,
                _mod_utm_zone, _mod_utm_northern,
                _mod_utm_origin_e, _mod_utm_origin_n,
                _mod_utm_origin_lat, _mod_utm_origin_lon,
                verbose=False,
            )

        fviz.plot_ensemble_slices(
            member_files    = _ens_block_files,
            mesh_file       = MOD_MESH,
            slices          = _ens_slices,
            labels          = _ens_labels,
            stat_rows       = ENS_STAT_ROWS,
            cmap            = ENS_CMAP,
            clim            = ENS_CLIM,
            xlim            = _lim_km_to_m(ENS_XLIM, "ENS_XLIM"),
            ylim            = _lim_km_to_m(ENS_YLIM, "ENS_YLIM"),
            zlim            = _lim_km_to_m(ENS_ZLIM, "ENS_ZLIM"),
            ocean_color     = ENS_OCEAN_COLOR,
            ocean_value     = 0.25,
            tick_fontsize   = ENS_TICK_FONTSIZE,
            label_fontsize  = ENS_LABEL_FONTSIZE,
            figure_title    = False if ENS_TITLE is None else ENS_TITLE,   # None = no title here
            panel_titles    = bool(ENS_PANEL_TITLES),
            cbar_location   = ENS_CBAR_LOCATION,
            cbar_shrink     = ENS_CBAR_SHRINK,
            cbar_thickness  = (ENS_CBAR_THICKNESS / 2.54
                               if ENS_CBAR_THICKNESS is not None else None),
            per_member_file = ENS_PER_MEMBER,
            plot_file       = ENS_PLOT_FILE,
            dpi             = ENS_PLOT_DPI,
            show            = _SHOW_PLOTS,
            out             = True,
        )
        print("ensemble slice plot saved.")


"""
Reference model | Kriged prior | initial model, side by side
-----------------------------------------------------------
Per selected member one figure, one column per model, one row per slice of
COMPARE_SLICES (femtic_viz.compare_panel_slices + plot_model_slices):
  reference model   TEMPLATES/referencemodel.dat (the same for all members)
  Kriged prior      <member>/referencemodel.dat
  initial model     <member>/resistivity_block_iter0.dat
A model with the same resistivities as another one gets no column of its own.
Saved as <member>/gst_compare<PLOT_STR>.pdf. All columns use one colour scale.
"""
if PLOT_SLICES_COMPARE:

    def _same_model(a, b):
        # same element -> region map and same region resistivities
        return (np.array_equal(a.region_of_elem, b.region_of_elem)
                and a.region_rho.shape == b.region_rho.shape
                and np.allclose(a.region_rho, b.region_rho, rtol=1.e-5, atol=0.))

    _cmp_ref = TEMPLATES + MOD_REFERENCE_FILE
    _cmp_tmpl0 = TEMPLATES + MOD_RESISTIVITY_FILE
    _cmp_members = VIZ_SAMPLES if COMPARE_MEMBERS is None else list(COMPARE_MEMBERS)
    if not os.path.isfile(_cmp_ref):
        print(f"  Compare: reference model {_cmp_ref} not found -- skipped.")
        _cmp_members = []
    else:
        _m_ref = fviz.read_resistivity_block(_cmp_ref)
    _m_tmpl0 = (fviz.read_resistivity_block(_cmp_tmpl0)
                if os.path.isfile(_cmp_tmpl0) else None)

    # slices as MOD_SLICES: km -> m, then CRS-tagged positions -> model-local
    _cmp_slices = fem.resolve_slice_positions(
        fem.slices_km_to_m(COMPARE_SLICES),
        _mod_utm_zone, _mod_utm_northern,
        _mod_utm_origin_e, _mod_utm_origin_n,
        _mod_utm_origin_lat, _mod_utm_origin_lon,
        verbose=OUT,
    )
    _cmp_markers = fem.markers_km_to_m(
        list(MOD_MAP_MARKERS or []) + list(COMPARE_MARKERS or []))

    for i_cmp in _cmp_members:
        _mdir = ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i_cmp}/"
        _f_prior = _mdir + MOD_REFERENCE_FILE
        _f_init = _mdir + MOD_RESISTIVITY_FILE
        _miss = [f for f in (_f_prior, _f_init) if not os.path.isfile(f)]
        if _miss:
            print(f"  Compare: member {i_cmp}: {_miss[0]} not found -- skipped.")
            continue

        _m_pri = fviz.read_resistivity_block(_f_prior)
        _m_ini = fviz.read_resistivity_block(_f_init)
        _pri_is_ref = _same_model(_m_pri, _m_ref)
        _ini_is_ref = _same_model(_m_ini, _m_ref)
        _ini_is_pri = _same_model(_m_ini, _m_pri)

        _names = (["reference model", "Kriged prior", "initial model"]
                  if COMPARE_LABELS is None else list(COMPARE_LABELS))
        _files, _cmp_labels = [_cmp_ref], [_names[0]]
        if not _pri_is_ref:
            _files.append(_f_prior)
            _cmp_labels.append(_names[1])
        if not (_ini_is_ref or _ini_is_pri):
            _files.append(_f_init)
            _cmp_labels.append(_names[2])
        if COMPARE_LABELS is None:        # say which models a column stands for
            _also = ([] + (["prior"] if _pri_is_ref else [])
                     + (["initial"] if _ini_is_ref else []))
            if _also:
                _cmp_labels[0] += f" (= {', '.join(_also)})"
            if _ini_is_pri and not _pri_is_ref:
                _cmp_labels[1] = "Kriged model (prior = initial)"
            elif (not (_ini_is_ref or _ini_is_pri) and _m_tmpl0 is not None
                  and _same_model(_m_ini, _m_tmpl0)):
                _cmp_labels[-1] = "initial (unperturbed template)"
        if len(_files) == 1:
            print(f"  Compare: member {i_cmp}: prior and initial model equal "
                  f"the reference model.")

        if COMPARE_TITLE is None or COMPARE_TITLE is False or COMPARE_TITLE == "":
            _cmp_title = False
        elif COMPARE_TITLE == "auto":
            _cmp_title = f"{ENSEMBLE_NAME}{i_cmp}"
        else:
            _cmp_title = str(COMPARE_TITLE).format(
                label=f"{ENSEMBLE_NAME}{i_cmp}", index=i_cmp)
        _cmp_pdf = _mdir + f"gst_compare{PLOT_STR}.pdf"
        _panels, _nrows, _ncols = fviz.compare_panel_slices(
            _cmp_slices, _files, _cmp_labels)
        _plot_member_slices(
            _cmp_ref, _cmp_pdf, "compare", i_cmp,
            slices        = _panels,
            nrows         = _nrows,
            ncols         = _ncols,
            figsize       = None,      # MOD_FIGSIZE is for the MOD_SLICES grid
            map_markers   = _cmp_markers,
            figure_title  = _cmp_title,
            panel_titles  = True,      # they name the columns
            cbar_location = COMPARE_CBAR_LOCATION,
            dpi           = COMPARE_DPI,
        )
        print(f"  compare plot saved: {_cmp_pdf}")
    print("compare plots done.")


# ---------------------------------------------------------------------------
# Parameter summary
# ---------------------------------------------------------------------------
utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR)
