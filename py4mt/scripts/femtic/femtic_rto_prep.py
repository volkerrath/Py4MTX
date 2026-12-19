#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Run the randomize-then-optimize (RTO) algorithm:

    for i = 1 : nsamples do
        Draw perturbed data set: d_pert∼ N (d, Cd)
        Draw prior model: m̃ ∼ N (0, 1/mu (LT L)^−1 )
        Solve determistic problem  to get the model m_i
    end

See:
    
Oliver, D.S.; Reynolds, A.C. & Liu, N.
    Inverse Theory for Petroleum Reservoir Characterization and 
    History Matching, Cambridge Un versity Press, 2008

Bardsley, J. M.; Solonen, A.; Haario, H. & Laine, M.
    Randomize-Then-Optimize: a Method for Sampling from Posterior
    Distributions in Nonlinear Inverse Problems
    SIAM J. Sci. Comp., 2014, 36, A1895-A1910

Wang, K.; Bui-Thanh, T. & Ghattas, O.
    A randomized maximum a posteriori method for posterior
    sampling of high dimensional nonlinear Bayesian inverse 
    problems. 
    SIAM Journal on Scientific Computing, 40, A142–A171. 
    doi:10.1137/16M1060625, 2018
 
Blatter, D.; Morzfeld, M.; Key, K. & Constable, S.
    Uncertainty quantification for regularized inversion of electromagnetic
    geophysical data. Part I: Motivation and Theory
    Geophysical Journal International, doi:10.1093/gji/ggac241, 2022

Blatter, D.; Morzfeld, M.; Key, K. & Constable, S.
    Uncertainty quantification for regularized inversion of electromagnetic
    geophysical data – Part II: application in 1-D and 2-D problems
    Geophysical Journal International, doi:10.1093/gji/ggac242, 2022

Created on Wed Apr 30 16:33:13 2025

@author: vrath

Provenance:
    2025-04-30  vrath   Created.
    2026-03-03  Claude  Renamed user-set parameters to UPPERCASE.
    2026-03-24  Claude  Added visualization config blocks (data + model
                        ensemble plots); helper functions live in
                        femtic_viz.plot_data_ensemble and
                        femtic_viz.plot_model_ensemble.
    2026-03-28  Claude  Moved visualization blocks into their respective
                        perturbation sections; matplotlib imported at top
                        level; VIZ_SAMPLES moved to base setup.
    2026-03-29  Claude  Consolidated all visualization parameters into a
                        single Visualization config section; replaced fixed
                        VIZ_SAMPLES list with VIZ_N_SAMPLES (random draw);
                        added VIZ_N_SITES for random site sub-sampling in
                        plot_data_ensemble.
    2026-03-30  Claude  Fixed rho_a unit mismatch (Z in SI Ohm vs mV/km/nT);
                        changed DAT_SHOW_ERRORS to False (raw template errors
                        are noisy at long periods); switched to per-curve
                        show_errors_orig/show_errors_pert flags so perturbed
                        curves show reset relative-error envelopes only.
    2026-03-31  Claude  Pass R directly (not Q=R^T R); randomized SVD replaces
                eigsh in low-rank branch; new MOD_N_EIG / MOD_N_OVERSAMPLING /
                MOD_N_POWER_ITER / MOD_SIGMA2_RESIDUAL config params; full-rank
                params MOD_LAM / MOD_LAM_MODE / MOD_LAM_ALPHA / MOD_SOLVER /
                MOD_PRECOND exposed; MOD_R sentinel variable removed.
    2026-04-01  Claude  Moved MOD_REF_BASE inside PERTURB_MOD block; added
                MOD_REF = MOD_REF_BASE = None in else-branch to prevent
                NameError when PERTURB_MOD = False.
    2026-04-02  Claude  Added MOD_XLIM / MOD_YLIM / MOD_ZLIM to visualization
                config; wired into plot_model_ensemble call.
    2026-04-03  Claude  Added DAT_ALPHA_ORIG / DAT_ALPHA_PERT to data-plot
                config; added MOD_MESH_LINES / MOD_MESH_LW / MOD_MESH_COLOR
                to model-plot config; wired all into their respective
                plot_data_ensemble / plot_model_ensemble calls.
    2026-04-12  Claude  Added DAT_COMP_MARKERS / DAT_MARKERSIZE / DAT_MARKEVERY
                to data-plot config (different symbols for ii, ij and invariant
                components); added DAT_ERROR_STYLE_ORIG / DAT_ERROR_STYLE_PERT
                for independent control of error rendering (shade / bar / both)
                on original vs. perturbed curves (no shared fallback variable).
                DAT_WHAT changed to a list to support multi-panel layouts
                (e.g. ["rho", "phase", "tipper"]); DAT_COMPS changed to a
                parallel list (one entry per panel; single string still
                accepted and broadcast to all rho/phase panels).
    2026-04-12  Claude  Per-sample plot loop: both PLOT_DATA and PLOT_MODEL
                now iterate over VIZ_SAMPLES, calling plot_data_ensemble /
                plot_model_ensemble with sample_indices=[i] and saving
                rto_data<PLOT_STR>.pdf / rto_model<PLOT_STR>.pdf into each
                member's own subdirectory (not the shared plots/ dir).
                Removed shared PLOT_DIR save paths for these figures.
                Fixed PLOT_DIR path (os.makedirs replacing os.mkdir).
    2026-04-12  Claude  Added DAT_PERLIMS / DAT_RHOLIMS / DAT_PHSLIMS /
                DAT_VTFLIMS / DAT_PTLIMS to data-plot config; wired into
                plot_data_ensemble call (perlims / rholims / phslims /
                vtflims / ptlims kwargs).
    2026-04-12  Claude  Replaced DAT_SHOW_ERRORS with DAT_SHOW_ERRORS_ORIG /
                DAT_SHOW_ERRORS_PERT for independent per-curve error-envelope
                control; removed hardcoded show_errors_orig=True from the
                plot_data_ensemble call; fixed PLOT_DIR path (was erroneously
                prepended with ENSEMBLE_DIR).
    2026-04-27  Claude  Renamed ens.generate_model_ensemble call to
                ens.generate_rto_model_ensemble for consistency with the
                new ens.generate_gst_model_ensemble.
    2026-05-13  Claude  Added ensemble slice plot block (PLOT_SLICES_ENS):
                ENS_SLICES / ENS_CMAP / ENS_CLIM / ENS_STAT_ROWS config;
                calls fviz.plot_ensemble_slices for exact tet-plane
                intersection figure.  Requires PLOT_DATA or PLOT_MODEL True.
    2026-05-27  vrath / Claude Sonnet 4.6 (Anthropic)
                Added QC slice plot step after model ensemble generation:
                PLOT_SLICES_QC / QC_SLICES / QC_CMAP / QC_CLIM / QC_XLIM /
                QC_YLIM / QC_ZLIM / QC_OCEAN_COLOR / QC_DPI config vars;
                calls fviz.plot_model_slices per member, saves rto_qc*.pdf
                in each member's subdirectory.
    2026-05-31  vrath / Claude Sonnet 4.6   MOD_SLICES updated to use
                "kind" key ("map"/"ns"/"ew") instead of "type".
                depth_km=True, horiz_km=True added to plot_model_slices
                and plot_ensemble_slices QC/ENS calls.
    2026-05-28  Claude Sonnet 4.6 (Anthropic)
                Added RELATIVE_LINKS config variable (default True); passed as
                relative_links to ens.generate_directories.  Relative symlinks
                survive tgz/copy to another machine; set False for legacy
                absolute-path behaviour.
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
    2026-06-10  Claude Sonnet 4.6 (Anthropic)
                Renamed FROM_TO → ENS_LIST; semantics: None = all members,
                list = explicit member indices.  Range semantics ([start, stop])
                removed.  Matching change in ensembles.py (_resolve_fromto).
    2026-06-10  Claude Sonnet 4.6 (Anthropic)
                Fixed bug: VIZ_SAMPLES was drawn from range(N_SAMPLES) instead
                of the active member index set, causing FileNotFoundError when
                ENS_LIST restricts the run to a subset of members.
                ENS_MEMBERS computed via ens._resolve_fromto(ENS_LIST, N_SAMPLES)
                immediately after generate_directories; VIZ_SAMPLES now drawn
                from ENS_MEMBERS.  File lists (dat_ens_files, _qc_files,
                _mod_files, _ens_block_files/_ens_labels) all changed to cover
                ENS_MEMBERS only: _qc_files/_mod_files are now dicts keyed by
                member index (direct lookup replaces positional indexing);
                dat_ens_files is an ordered list over ENS_MEMBERS with a
                companion _ens_pos dict for sample_indices translation.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added RANDOM_SEED (default None): when set to an integer,
                rng = np.random.default_rng(RANDOM_SEED) instead of a fresh
                OS-entropy generator. The model-perturbation path
                (generate_rto_model_ensemble) already accepted and used
                rng; the data-perturbation call (generate_data_ensemble)
                did not forward it at all, so PERTURB_DAT draws were never
                reproducible even when the model draws were — fixed by
                passing rng=rng there too (ensembles.generate_data_ensemble
                gained an rng parameter for this, forwarded to
                femtic.modify_data). VIZ_SAMPLES also derives from the
                same shared rng, as before. Resolved seed is echoed to the
                console at startup.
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
                MOD_XLIM = [-25., 25.] instead of [-25000., 25000.]).
                femtic_viz.py itself is unchanged and still expects
                metres (matching mesh.dat); new module-level helpers
                _km_to_m() / _lim_km_to_m() convert these config values
                to metres at each fviz.plot_model_slices /
                plot_ensemble_slices call site. MOD_UTM_ORIGIN_E/N left
                in metres (absolute UTM geodetic convention, not a
                model-local span).
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the MOD_SLICES /
                ENS_SLICES slice-spec dicts, which were missed in the
                earlier passes: numeric x0/y0/z0 values (e.g.
                dict(kind="map", z0=1.0)) are now km instead of metres.
                (value, "latlon")-tuple entries (e.g. x0=(-71.5,
                "latlon")) are unaffected -- those are degrees, resolved
                by fem.resolve_slice_positions(). New helper
                _slices_km_to_m() walks the list of dicts, scaling any
                plain-numeric x0/y0/z0 by 1000 and leaving tuples/other
                keys untouched; applied right before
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
                Added femtic_rto_prep_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-09-02  Claude Sonnet 5 (Anthropic)
                Fixed PLOT_SLICES_QC / PLOT_SLICES_ENS: both hardcoded the
                literal filename "resistivity_block_iter0.dat" for the
                per-member file to plot, but generate_rto_model_ensemble()
                writes the actual RTO-perturbed model to
                {member_dir}/{MOD_REF_BASE} (i.e. referencemodel.dat, per
                the refmod=MOD_REF_BASE argument). Since
                resistivity_block_iter0.dat is a shared, unperturbed
                symlink (LINK_LIST) identical across every member, QC
                plots and the ensemble slice panel were showing the same
                unperturbed prior N times over -- never the actual
                perturbation. Both now use {MOD_REF_BASE}, matching the
                pattern PLOT_MODEL already used correctly. Confirms (per
                Volker, 2026-09-02) that the reference model file itself
                must never be modified in place: this fix does not touch
                that invariant -- referencemodel.dat is in COPY_LIST (a
                real per-member file, not a symlink to the shared
                template), so generate_rto_model_ensemble's per-member
                perturbation writes only ever land on that member's own
                copy, never on TEMPLATES/referencemodel.dat.
    2026-09-06  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_MODEL_CENTRE (default True): marks the
                model origin on "map" panels whenever MOD_DISPLAY_COORDS
                is "utm"/"latlon" via fviz.plot_model_slices'
                show_model_centre parameter; override style with a
                MOD_MAP_MARKERS entry carrying "is_model_centre": True.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Fixed RESET_ERRORS/ERRORS: the MT relative-error row used
                [0.15,.05,.05,0.15] * 2 (list concatenation), which does
                NOT duplicate each value onto its (Re, Im) pair -- given
                the interleaved Zxx_re,Zxx_im,Zxy_re,Zxy_im,... column
                order, it silently gave the Re and Im column of the same
                complex component different, mismatched relative errors
                (e.g. Zxx: re=0.15, im=0.05). Replaced with
                [v for v in _mt_rel for _ in range(2)], which duplicates
                each value so Re and Im of a pair share one relative
                error; same fix applied to the VTF row (numerically inert
                there since both original VTF values were 0.05, but the
                same trap applies if they ever differ). PT is unaffected
                -- its 4 columns (PTxx,PTxy,PTyx,PTyy) are independent
                real numbers, not Re/Im pairs. Companion fix in
                femtic.modify_data (see femtic_readme.md) now derives the
                MT/VTF reset sigma from each pair's complex magnitude and
                applies it to both columns, and warns if a caller still
                passes mismatched Re/Im values for a pair.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Added DERIVE_PT_FROM_Z (default False), wired through
                ens.generate_data_ensemble's new derive_pt_from_z parameter
                to femtic.modify_data. When True and observe.dat has both
                an MT and a PT block, each member's PT data is overridden
                by the phase tensor of that same member's own
                already-perturbed Z (matched by site name and frequency)
                rather than being perturbed independently of Z; PT's error
                column is unaffected. Picked up automatically by the
                existing UPPERCASE parameter summary (utl.write_param_
                summary) -- no separate wiring needed there.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Fixed RESET_ERRORS=False branch: ERRORS = [] crashed
                femtic.modify_data with IndexError as soon as it read any
                data block (errors[0]/[1]/[2] indexed unconditionally by
                obs_type). ERRORS is now set to ([], [], []) in that
                branch -- the length-3 [MT, VTF, PT] shape modify_data
                actually expects for "no reset". modify_data itself was
                also hardened to fetch each slot defensively rather than
                indexing directly, so a bare [] no longer crashes even if
                passed here again by mistake.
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
    2026-10-21  Claude Sonnet 5.5 (Anthropic)
                RTO prior perturbation corrected (ensemble spreads were far
                too small compared with GST). Removed the dead MOD_MU /
                MOD_PDF (defined, never passed on: the draw used an implicit
                alpha = 1) and the randomized-SVD options MOD_N_EIG /
                MOD_N_OVERSAMPLING / MOD_N_POWER_ITER / MOD_SIGMA2_RESIDUAL
                (that sampler kept the roughest instead of the smoothest
                modes, ~0.1-0.5 % of the prior variance). New REQUIRED
                MOD_ALPHA = regularisation weight of the member inversions
                (prior covariance (alpha R^T R)^-1), or MOD_ALPHA_CNV = a
                femtic.cnv whose last-row Alpha is used (the script prints
                a check of ObjFunc = Misfit + Alpha*Roughness); the script
                exits before touching any directory if neither is given.
                MOD_ALGO is now "auto" | "splu" | "cg"; new MOD_LAM_ALPHA,
                MOD_RTOL, MOD_START_FROM_PERTURBED (default False),
                MOD_REMOVE_MEAN (default False; drops the global-offset mode
                whose variance is set by the arbitrary shift lam).
                ens.generate_rto_model_ensemble now prints the RMS std and
                the energy ratio of the prior draws (expect ~1).
                See RTO_AUDIT_2026-10-21.md.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_rto_prep_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-01  Claude Sonnet 5.5 (Anthropic)
                Fixed crash in fem.resolve_slice_positions():
                "resolve_pos_point: 'point' must have 3 elements, got 2".
                The kind="plane" entry in MOD_SLICES now has a 3-element
                point [x, y, z] (km). _slices_km_to_m() also converts
                point, p1, p2 (kind="profile") and z_top, z_bot from km
                to m (CRS-tagged utm/latlon: only z is scaled); before,
                only x0/y0/z0 were converted, so a plane point would have
                been 1000x too small.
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
    2026-11-16  Claude Sonnet 5.5 (Anthropic)
                Optional independent perturbation of the starting model.
                New MOD_PERTURB_ITER0 (default False) and MOD_ITER0_FILE
                (default "resistivity_block_iter0.dat"), passed to
                ens.generate_rto_model_ensemble(perturb_iter0=..., iter0_file=...).
                With MOD_PERTURB_ITER0 = True every member's iter0 file gets
                its own RTO prior draw x0 ~ N(0, (MOD_ALPHA R^T R)^-1) --
                same procedure, alpha, lam and solver as the draw of
                referencemodel.dat, but statistically INDEPENDENT of it --
                added to the template iter0 model; the shared symlink is
                replaced by a real file (template untouched), the
                unperturbed model is kept as <iter0>_orig.dat.  Exclusive
                with MOD_START_FROM_PERTURBED (which copies the SAME draw);
                checked, with the file name and the template, before any
                directory is touched.  The reference-model draws do not
                depend on the option for a given RANDOM_SEED.  Needs
                ensembles.py of the same date (also: put_files no longer
                fails when it re-links an iter0 file that an earlier run had
                replaced by a real file).  The QC / model plots still show
                {MOD_REF_BASE}, not the perturbed iter0 file.
                Fixed a SyntaxError in the file as uploaded:
                "ENS_LIST = np.arange{50)" -> "np.arange(50)" (members 0-49
                of N_SAMPLES = 128; check that this is what you want).
                AI-generated; review before production use.
    2026-11-16  Claude Sonnet 5.5 (Anthropic)
                Second starting-model option: homogeneous random iter0.
                New MOD_ITER0_HOMOGENEOUS (default False) and MOD_ITER0_RANGE
                = [lo, hi] (log10 Ohm.m), passed to
                ens.generate_rto_model_ensemble(iter0_const_range=...).  With
                MOD_ITER0_HOMOGENEOUS = True the iter0 file of every member is
                filled with ONE constant (all free regions; air / ocean / fixed
                regions kept), drawn independently per member, uniformly in
                log10(rho) in [lo, hi].  Same file handling as
                MOD_PERTURB_ITER0.  Exclusive with MOD_PERTURB_ITER0 and
                MOD_START_FROM_PERTURBED; range, file and template checked
                before any directory is touched.  The constants are drawn
                after the prior draws, so the draws for referencemodel.dat do
                not depend on the option for a given RANDOM_SEED.  Needs the
                ensembles.py of the same date.
                AI-generated; review before production use.
    2026-11-17  Claude Sonnet 5.5 (Anthropic)
                Fixed NameError (VIZ_N_SAMPLES, then PLOT_STR, DAT_*, MOD_*, ...)
                when plots are switched off.  The switches PLOT_DATA, PLOT_MODEL,
                PLOT_SLICES_QC, PLOT_SLICES_ENS and VIZ_N_SAMPLES (default
                N_SAMPLES) are now defined once, at the top of the plot section,
                before anything reads them (PLOT_SLICES_QC / PLOT_SLICES_ENS had
                been defined only inside the PLOT_DATA/PLOT_MODEL block).  The
                model-plot block runs if PLOT_MODEL or PLOT_SLICES_QC or
                PLOT_SLICES_ENS is set; the ensemble slice figure only if
                PLOT_SLICES_ENS.  The draw of VIZ_SAMPLES stays unconditional, so
                the random-number stream, and with it every perturbed file for a
                given RANDOM_SEED, does not depend on the plot switches.
                Also guarded: PERTURB_DAT = False and PERTURB_MOD = False now
                run through (no data / model ensemble is generated; data_ensemble
                and model_ensemble are None); with PERTURB_MOD = False MOD_REF /
                MOD_REF_BASE point to <TEMPLATES>/referencemodel.dat (they were
                None) so the slice plots can find the model.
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
              _N, MOD_SLICES / ENS_SLICES (UTM positions, profiles,
              per-panel limits) and MOD_MAP_MARKERS. The local slice
              converter is replaced by fem.slices_km_to_m(). Needs femtic.py
              of the same date. Tested on synthetic files only.
              AI-generated; review before production use.

2026-11-29  Claude Sonnet 5.5 (Anthropic)
              Geographic CRS tags: "latlon" = [lat, lon], new "lonlat" =
              [lon, lat]. BREAKING: [lon, lat] pairs or triples tagged
              "latlon" in MOD_SLICES / ENS_SLICES need "lonlat". Comments
              only here; needs femtic.py, femtic_viz.py, util.py of the same
              date. AI-generated; review before production use.

2026-12-02  Claude Sonnet 5.5 (Anthropic)
              Added PLOT_ONLY (default False), as in femtic_gst_prep.py
              (2026-08-24). With PLOT_ONLY = True PERTURB_MOD and PERTURB_DAT
              are forced off (with a note), generate_directories() is
              skipped (it would re-copy COPY_LIST, i.e. referencemodel.dat
              and observe.dat, from TEMPLATES over the perturbed member
              files), and PLOT_DATA / PLOT_MODEL / PLOT_SLICES_QC /
              PLOT_SLICES_ENS re-plot the member files already on disk. The
              checks of the PERTURB_MOD block (MOD_ALPHA, R_FILE, iter0
              options) are not run then. Missing member files are warned
              about and skipped: also in PLOT_DATA (observe.dat; was an
              error inside fviz.plot_data_ensemble) and PLOT_SLICES_ENS
              (the joint figure is made from the members found; was an error
              in fviz.plot_ensemble_slices). PLOT_ONLY = False: nothing
              changes when all member files exist. The VIZ_SAMPLES draw is
              the first use of rng, so with the RANDOM_SEED of the
              generating run (and the same N_SAMPLES, ENS_LIST,
              VIZ_N_SAMPLES) a plot-only run plots the same members.
              AI-generated; review before production use.

2026-12-03  Claude Sonnet 5.5 (Anthropic)
              New PLOT_SLICES_COMPARE (default False): per selected member
              one figure with the reference model (TEMPLATES/
              referencemodel.dat), the perturbed prior (the member's
              referencemodel.dat) and the initial model (the member's
              MOD_ITER0_FILE: the perturbed initial model with
              MOD_PERTURB_ITER0 / MOD_START_FROM_PERTURBED /
              MOD_ITER0_HOMOGENEOUS; the shared template otherwise) side by
              side, one column per model, one row per slice
              (COMPARE_SLICES), saved as rto_compare<PLOT_STR>.pdf in the
              member's subdirectory. Settings COMPARE_*; limits, colour map,
              ocean colour, fonts and colour-bar thickness are those of
              ENS_*. Works with PLOT_ONLY (labels from the files: a symlink
              = shared template, a copy of the perturbed prior, else
              perturbed). Uses fviz.plot_ensemble_slices(transpose=True):
              needs femtic_viz.py of the same date. Default False: nothing
              changes. Tested on a mock mesh only.
              AI-generated; review before production use.

2026-12-03 (b)  Claude Sonnet 5.5 (Anthropic)
              Data plots: new DAT_LAYOUT (default "site"), VIZ_SITE_NAMES and
              VIZ_SITE_SEED. Layout "site": per selected member one figure with
              one ROW per MT site (VIZ_N_SITES rows, or the VIZ_SITE_NAMES) and
              one column per panel (DAT_WHAT); each axes shows one site, its
              original data with errors (solid) and its perturbed data with
              errors (dashed), same colour per component. Before, VIZ_N_SITES
              indices were drawn from the flat list of the MT, VTF and PT
              entries of observe.dat, so a figure could show fewer than
              VIZ_N_SITES MT sites (or none), all sites sat in one axes and
              every member figure had other sites. Now the sites are chosen
              ONCE per run (fviz.select_data_sites; seed VIZ_SITE_SEED, else
              RANDOM_SEED) among the sites with MT data and are the same in all
              member figures; a perturbed site is found by its station name.
              DAT_ERROR_STYLE_* "bar" / "both" draw error bars in this layout
              (before: fell back to "shade" with a warning). DAT_LAYOUT =
              "sample" gives the earlier figure. Needs the femtic_viz.py of the
              same date. Tested on synthetic observe.dat files only.
              AI-generated; review before production use.

2026-12-12  Claude Sonnet 5.5 (Anthropic)
              Repair: patches had been applied twice. Removed the second copy of
              the two 2026-12-03 changelog entries, of the COMPARE_* settings
              block, of the site selection before the data plots and of the whole
              PLOT_SLICES_COMPARE plot section (with PLOT_SLICES_COMPARE = True
              every compare figure was computed and written twice). Figures are
              unchanged. AI-generated; review before production use.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
              PLOT_SLICES_COMPARE = True now replaces the single-model slice
              figures (PLOT_MODEL / PLOT_SLICES_QC are switched off). The
              compare figure is drawn like them (km axes, equal aspect, sites;
              MOD_* settings instead of ENS_*; COMPARE_DPI = MOD_DPI), with
              fviz.compare_panel_slices + plot_model_slices. COMPARE_SLICES:
              maps at 1, 3, 5 km and the W-E section through IDDP1; new
              COMPARE_MARKERS (IDDP1). Fixed: a lat/lon position in
              COMPARE_SLICES raised TypeError (positions were resolved only
              for faults / overlays). Data plots: legend names original and
              perturbed data (femtic_viz.py of the same date). Tested on a
              synthetic mesh only. AI-generated; review before production use.

2026-12-13  Claude Sonnet 5.5 (Anthropic)
              Memory: gc.collect() after each slice figure; closed figures
              piled up over the members. AI-generated; review before
              production use.

2026-12-15  Claude Sonnet 5.5 (Anthropic)
              RESET_ERRORS: new ERR_FLOOR, ERR_CEIL and ERR_LIMIT_REF, a lower
              and an upper limit of the errors (MT: fraction of sqrt(|Zxy*Zyx|)
              or ohm; VTF, PT: absolute), applied after the reset and before the
              perturbation; passed to ens.generate_data_ensemble. Default: no
              limits, results unchanged. A note is printed when RESET_ERRORS =
              True but PERTURB_DAT = False (the reset only runs together with the
              perturbation). Needs femtic.py and ensembles.py of the same date.
              Tested on synthetic observe.dat files only. AI-generated; review
              before production use.
"""

import gc
import os
import sys
from pathlib import Path
import numpy as np
import inspect
import matplotlib.pyplot as plt

"""
Specialized toolboxes settings and imports.
"""
import scipy.sparse as scs

"""
Py4MTX-specific settings and imports.
"""
PY4MTX_DATA = os.environ["PY4MTX_DATA"]
PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

# import modules
from version import versionstrg
import util as utl
import femtic as fem
import ensembles as ens
import femtic_viz as fviz

# from util import stop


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


N_THREADS = "50"
os.environ["OMP_NUM_THREADS"] = N_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = N_THREADS
os.environ["MKL_NUM_THREADS"] = N_THREADS

nan = np.nan  # float("NaN")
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
perturbed data sets, same roughness-matrix model draws (low-rank or
full-rank), and same VIZ_SAMPLES draw, given identical templates/config.
None (default) uses fresh OS entropy — a different ensemble every run,
as before.
"""
RANDOM_SEED = None   # e.g. 20260725 for a reproducible run; None = fresh entropy

rng = np.random.default_rng(RANDOM_SEED)
print(f"RNG seed: {RANDOM_SEED if RANDOM_SEED is not None else '(fresh entropy — not reproducible)'}\n")

"""
Plot-only mode.
-----------------------------------------------------------------------
Set PLOT_ONLY = True to skip both ensemble-generation steps entirely
(perturbed models via PERTURB_MOD, perturbed data via PERTURB_DAT) and
jump straight to the plotting sections (PLOT_DATA / PLOT_MODEL /
PLOT_SLICES_QC / PLOT_SLICES_ENS / PLOT_SLICES_COMPARE), which then re-plot the already-
existing member files on disk. Use this to retune plot styling (cmap,
slices, site overlay, stat rows, ...) without redrawing the ensemble.
PERTURB_MOD and PERTURB_DAT below are forced to False when
PLOT_ONLY = True, regardless of how they are set; generate_directories()
is not called either (it would re-copy COPY_LIST from TEMPLATES over the
perturbed member files). The checks of the PERTURB_MOD block (MOD_ALPHA,
R_FILE, starting-model options) are not run then.
Per-member files missing on disk are warned about and skipped, not a
hard error.
Set the same N_SAMPLES / ENS_LIST / ENSEMBLE_NAME as in the generating
run. With the RANDOM_SEED of that run (and the same VIZ_N_SAMPLES) the
same members are plotted; with RANDOM_SEED = None a new random subset.
"""
PLOT_ONLY = True
# Plot switches. All of them (and VIZ_N_SAMPLES) are defined here, outside the
# conditional config block below, so that the rest of the script runs with any
# combination, including all four False.
PLOT_DATA = False #True
PLOT_MODEL = False #True
#: perturbed prior = the member's referencemodel.dat; the initial model = the
#: member's MOD_ITER0_FILE (the perturbed initial model with MOD_PERTURB_ITER0,
#: MOD_START_FROM_PERTURBED or MOD_ITER0_HOMOGENEOUS, else the shared template).
PLOT_SLICES_COMPARE = True

"""
Base setup.
"""
N_SAMPLES = 128
# ENSEMBLE_DIR = r"/home/vrath/Py4MTX/py4mt/data/rto/ubinas/ensemble/"
# ENSEMBLE_NAME = "ubinas_rto_"

# ENSEMBLE_DIR = r"/home/vrath/Py4MTX/py4mt/data/rto/misti/ensemble/"

# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_reset-err/"
# ENSEMBLE_NAME = "ann_rto_reset-err_"
# ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/ann_rto_orig-err/"
# ENSEMBLE_NAME = "ann_rto_orig-err_"
ENSEMBLE_DIR = r"/media/vrath/LargeBack/Ensembles/krafla2026/krafla_fine/krafla_ens_fine_paired_1.0/"
ENSEMBLE_NAME = "kra_"


TEMPLATES = ENSEMBLE_DIR + "/templates/"
if not os.path.isdir(TEMPLATES):
     sys.exit(" Directory: %s does not exist, needs to be copied !" % TEMPLATES)
     
COPY_LIST = ["observe.dat",
             "referencemodel.dat",
             "resistivity_block_iter0.dat",]
LINK_LIST = ["control.dat",
             "mesh.dat",
             "distortion_iter0.dat", 
             "site.dat",
             "run_femtic_dias.sh","run_femtic_kraken.sh"]
RELATIVE_LINKS = True   # True: portable relative symlinks (default, survives tgz);
                        # False: absolute symlinks (legacy behaviour)


"""
Control which ensemble members are (re-)generated.

ENS_LIST accepts two forms:
  None              — process all members 0 … N_SAMPLES-1 (default)
  [i, j, k, …]     — explicit list of member indices to process
"""
ENS_LIST = np.arange(50)


"""
Set up mode of model perturbations.
"""
PERTURB_MOD = True

if PLOT_ONLY:
    if PERTURB_MOD:
        print("PLOT_ONLY = True: forcing PERTURB_MOD = False "
              "(no model perturbation this run).")
    PERTURB_MOD = False

if PERTURB_MOD:
    MOD_REF = TEMPLATES + "referencemodel.dat"
    # filename only — used inside ensemble dirs
    MOD_REF_BASE = os.path.basename(MOD_REF)
    MOD_METHOD = "add"
    # --- regularisation weight alpha: REQUIRED -----------------------------------
    # The reference model is perturbed by x ~ N(0, (alpha R^T R)^-1)
    # (Bardsley et al. 2014; Blatter et al. 2022, Eq. 5), so the perturbation std
    # scales as alpha^(-1/2).  alpha MUST be the regularisation weight with which
    # the member inversions are run (cost = misfit + alpha*|R(m - m_ref)|^2) --
    # ONE fixed value for all members, run to convergence.
    # There is deliberately no default: the former implicit alpha = 1
    # (MOD_MU / MOD_PDF were defined but never passed on) gave ensemble spreads
    # far too small.
    MOD_ALPHA = 0.5 #None        # float > 0; or None to read it from MOD_ALPHA_CNV
    MOD_ALPHA_CNV = None    # femtic.cnv (file or its directory): Alpha of its LAST row
                            # is used if MOD_ALPHA is None, e.g. ENSEMBLE_DIR + "tmpl/femtic.cnv"
    # ["exp", L], ["gauss", L], ["matern", L, MatPars], ["femtic"], None
    R_FILE = TEMPLATES + r"/R_coo"

    # Solver for Q = R^T R + lam I (exact sampling, no rank truncation):
    #   "auto": sparse LU up to 60000 unknowns, Jacobi-CG above; "splu"; "cg".
    MOD_ALGO = "auto"
    MOD_LAM = 0.0           # >0: fixed diagonal shift; 0: MOD_LAM_ALPHA * median(diag(R^T R))
    MOD_LAM_ALPHA = 1.0e-4  # R^T R is singular (constants); the shift does not enter the inversion
    MOD_RTOL = 1.0e-8       # CG only. Keep tight: CG converges last on the smoothest
                            # modes, which carry the largest prior variance.

    # False: all members start from the shared (unperturbed) resistivity_block_iter0.dat
    #        and only referencemodel.dat is perturbed.
    # True : the perturbed model is also written to resistivity_block_iter0.dat (real
    #        file; the shared symlink is replaced, the template is never modified), so
    #        every inversion starts at its own prior draw as in Blatter et al. (2022).
    MOD_START_FROM_PERTURBED = False

    # True: ALSO perturb the starting model MOD_ITER0_FILE of every member, with its OWN prior
    #       draw x0 ~ N(0, (MOD_ALPHA R^T R)^-1): same procedure, alpha, lam and solver as the
    #       draw for referencemodel.dat, but statistically INDEPENDENT of it (both come from one
    #       factorisation of R^T R + lam I; the draws for referencemodel.dat are the same with
    #       and without this option for a given RANDOM_SEED). The perturbation is added to the
    #       template iter0 model; the member's symlink is replaced by a real file (the template
    #       is never modified) and the unperturbed model is kept as <name>_orig.dat.
    # False (default): iter0 is left as configured by MOD_START_FROM_PERTURBED above.
    # Exclusive with MOD_START_FROM_PERTURBED = True (which would give the SAME draw) and
    # with MOD_ITER0_HOMOGENEOUS.
    # NOTE: unlike for referencemodel.dat, a global offset in the draw DOES matter for the
    # starting model (it shifts the whole model that the inversion starts from). The offset
    # comes from the arbitrary shift lam of the singular R^T R (see MOD_REMOVE_MEAN below;
    # the printout gives the RMS std with and without it). MOD_REMOVE_MEAN = True is the
    # sensible setting together with MOD_PERTURB_ITER0 = True.
    MOD_PERTURB_ITER0 = True
    MOD_ITER0_FILE = "resistivity_block_iter0.dat"   # must be in COPY_LIST or LINK_LIST

    # True: fill MOD_ITER0_FILE of every member with ONE homogeneous constant (all free regions;
    #       air / ocean / fixed regions are kept), drawn independently for each member,
    #       uniformly in log10(rho) in MOD_ITER0_RANGE = [lo, hi] [log10 Ohm.m], e.g. [1.0, 3.0]
    #       = 10 ... 1000 Ohm.m (lo == hi: the same constant for all members). The file handling
    #       is as for MOD_PERTURB_ITER0 (symlink replaced by a real file, template untouched,
    #       unperturbed model kept as <name>_orig.dat); the draws for referencemodel.dat do not
    #       depend on this option for a given RANDOM_SEED. Choose the range yourself: it
    #       sets how far from the data the inversions start.
    # False (default): iter0 as configured by MOD_START_FROM_PERTURBED / MOD_PERTURB_ITER0.
    # Exclusive with MOD_PERTURB_ITER0 and MOD_START_FROM_PERTURBED.
    MOD_ITER0_HOMOGENEOUS = False
    MOD_ITER0_RANGE = [1.0, 3.0]

    # True: subtract each draw's global mean. The constant mode of R^T R carries a variance
    # set by the arbitrary shift lam (per-cell std ~ 1/sqrt(n*alpha*lam)); |R x|^2 and
    # hence the member inversion do not see it (if FEMTIC's objective depends on the
    # reference model only through R(m - m_ref)), but it inflates the printed RMS std and,
    # with MOD_START_FROM_PERTURBED, shifts the whole starting model. The energy ratio is
    # unchanged. Default False = exact sampler output.
    MOD_REMOVE_MEAN = False

    # --- resolve alpha now (fail before any directory is touched) -------------------
    if MOD_ALPHA is None and MOD_ALPHA_CNV is not None:
        _cnv_rows = fem.read_cnv(MOD_ALPHA_CNV)["rows"]
        if not _cnv_rows or "Alpha" not in _cnv_rows[-1]:
            sys.exit(" MOD_ALPHA_CNV = %s has no 'Alpha' column / rows." % MOD_ALPHA_CNV)
        _row = _cnv_rows[-1]
        MOD_ALPHA = float(_row["Alpha"])
        print(f"MOD_ALPHA = {MOD_ALPHA:g}  (Alpha of the last row, iteration "
              f"{int(_row.get('Iter', -1))}, of {MOD_ALPHA_CNV})")
        if all(_k in _row for _k in ("Misfit", "Roughness", "ObjFunc")):
            _obj = _row["Misfit"] + MOD_ALPHA * _row["Roughness"]
            _rel = abs(_obj - _row["ObjFunc"]) / max(abs(_row["ObjFunc"]), 1.0e-300)
            print(f"  check: Misfit + Alpha*Roughness = {_obj:.6g}, ObjFunc = {_row['ObjFunc']:.6g} "
                  f"(rel. diff {_rel:.1e})")
            if _rel > 1.0e-3:
                print("  WARNING: ObjFunc != Misfit + Alpha*Roughness. Verify FEMTIC's convention "
                      "(Alpha^2? factor 1/2? extra Beta/Damp/Distortion terms?) before trusting "
                      "MOD_ALPHA: the prior covariance must be (weight of |R(m-m_ref)|^2 * R^T R)^-1.")
    if MOD_ALPHA is None or not (float(MOD_ALPHA) > 0.0):
        sys.exit(" Set MOD_ALPHA (> 0) or MOD_ALPHA_CNV in the PERTURB_MOD block: the prior "
                 "covariance is (alpha R^T R)^-1 and alpha must equal the regularisation weight "
                 "of the member inversions (Alpha column of femtic.cnv).")
    MOD_ALPHA = float(MOD_ALPHA)

    # --- starting-model options: check now (fail before any directory is touched) --
    if MOD_PERTURB_ITER0 and MOD_ITER0_HOMOGENEOUS:
        sys.exit(" MOD_PERTURB_ITER0 and MOD_ITER0_HOMOGENEOUS are mutually exclusive: the first "
                 "adds an independent prior draw to the iter0 model, the second replaces the "
                 "iter0 model by a homogeneous constant. Set one of them False.")
    if MOD_PERTURB_ITER0 or MOD_ITER0_HOMOGENEOUS:
        _opt = "MOD_PERTURB_ITER0" if MOD_PERTURB_ITER0 else "MOD_ITER0_HOMOGENEOUS"
        if MOD_START_FROM_PERTURBED:
            sys.exit(" %s and MOD_START_FROM_PERTURBED are mutually exclusive: "
                     "the latter copies the draw for referencemodel.dat to iter0 (identical), "
                     "the former makes iter0 differ from it. Set one of them False." % _opt)
        if os.path.basename(MOD_ITER0_FILE) == MOD_REF_BASE:
            sys.exit(" MOD_ITER0_FILE must differ from the reference model file (%s)." % MOD_REF_BASE)
        if MOD_ITER0_FILE not in COPY_LIST and MOD_ITER0_FILE not in LINK_LIST:
            sys.exit(" MOD_ITER0_FILE = %s is in neither COPY_LIST nor LINK_LIST, so the member "
                     "directories will not contain it." % MOD_ITER0_FILE)
        if not os.path.isfile(TEMPLATES + MOD_ITER0_FILE):
            sys.exit(" %s: %s does not exist." % (_opt, TEMPLATES + MOD_ITER0_FILE))
    if MOD_PERTURB_ITER0:
        print(f"MOD_PERTURB_ITER0: {MOD_ITER0_FILE} of every member gets its own RTO prior draw, "
              f"independent of the draw for {MOD_REF_BASE} (same alpha = {MOD_ALPHA:g}).")
    if MOD_ITER0_HOMOGENEOUS:
        try:
            _c_lo, _c_hi = [float(_v) for _v in MOD_ITER0_RANGE]
        except (TypeError, ValueError):
            sys.exit(" MOD_ITER0_RANGE must be [lo, hi], two numbers in log10(Ohm.m); got %r."
                     % (MOD_ITER0_RANGE,))
        if not (np.isfinite(_c_lo) and np.isfinite(_c_hi) and _c_lo <= _c_hi):
            sys.exit(" MOD_ITER0_RANGE = [lo, hi] needs finite lo <= hi; got [%r, %r]." % (_c_lo, _c_hi))
        print(f"MOD_ITER0_HOMOGENEOUS: {MOD_ITER0_FILE} of every member is filled with one constant, "
              f"uniform in log10(rho) in [{_c_lo:g}, {_c_hi:g}] (rho {10.0**_c_lo:.3g} ... {10.0**_c_hi:.3g} Ohm.m).")

else:
    R_FILE = None
    # No perturbation: the members keep the unperturbed copy of the template; the names
    # are still set so that the slice plots (PLOT_MODEL / PLOT_SLICES_QC / PLOT_SLICES_ENS)
    # find it.
    MOD_REF = TEMPLATES + "referencemodel.dat"
    MOD_REF_BASE = os.path.basename(MOD_REF)
    MOD_PERTURB_ITER0 = False
    MOD_ITER0_FILE = "resistivity_block_iter0.dat"
    MOD_ITER0_HOMOGENEOUS = False
    MOD_ITER0_RANGE = None

"""
Set up mode of data perturbations.
"""
PERTURB_DAT = True

if PLOT_ONLY:
    if PERTURB_DAT:
        print("PLOT_ONLY = True: forcing PERTURB_DAT = False "
              "(no data perturbation this run).")
    PERTURB_DAT = False

if PERTURB_DAT:
    DAT_METHOD = "add"
    DAT_PDF = ["normal", 0., 1.]

RESET_ERRORS = False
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

# If the observation file has both an MT and a PT block, optionally replace
# each PT site's perturbed data with the phase tensor of that same member's
# own already-perturbed Z (matched by site name and frequency), instead of
# perturbing PT independently of Z. PT's error column is unaffected either
# way -- see femtic.modify_data's derive_pt_from_z docstring. Sites or
# frequencies with no matching MT counterpart keep their
# independently-perturbed PT value.
DERIVE_PT_FROM_Z = True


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

#: Slice figures, configured in the block below: PLOT_SLICES_QC = one figure per
#: selected member (QC of the perturbed initial models); PLOT_SLICES_ENS = one
#: joint member x slice figure.
PLOT_SLICES_QC = False
PLOT_SLICES_ENS = False
#: Reference model, perturbed prior and initial model side by side: per selected
#: member one figure, one column per model, one row per slice (COMPARE_SLICES),
#: saved as rto_compare<PLOT_STR>.pdf in the member's subdirectory. It REPLACES
#: the single-model slice figures: with PLOT_SLICES_COMPARE = True, PLOT_MODEL
#: and PLOT_SLICES_QC are switched off. The models:
#: the reference model = TEMPLATES/referencemodel.dat (unperturbed); the

if PLOT_SLICES_COMPARE and (PLOT_MODEL or PLOT_SLICES_QC):
    print("PLOT_SLICES_COMPARE = True: the compare figure replaces the "
          "single-model slice figures (PLOT_MODEL / PLOT_SLICES_QC off).\n")
    PLOT_MODEL = PLOT_SLICES_QC = False

# Number of ensemble members to include in the diagnostic plots (drawn without
# replacement from the active members). The draw of VIZ_SAMPLES below is made
# also when all plots are off: it consumes the random generator, and skipping it
# would change the perturbed data / models for a given RANDOM_SEED depending on
# the plot switches.
VIZ_N_SAMPLES = N_SAMPLES

PLOT_ANY = (PLOT_DATA or PLOT_MODEL or PLOT_SLICES_QC or PLOT_SLICES_ENS
            or PLOT_SLICES_COMPARE)

if PLOT_ONLY and not PLOT_ANY:
    print("WARNING: PLOT_ONLY = True, but PLOT_DATA, PLOT_MODEL, PLOT_SLICES_QC, "
          "PLOT_SLICES_ENS and PLOT_SLICES_COMPARE are all False: nothing will be "
          "generated or plotted.\n")

if PLOT_ANY:
    PLOT_STR = ""
    PLOT_DIR = ENSEMBLE_DIR + "/results/"
    if PLOT_DIR is not None:
        print(" Plots written to: %s" % PLOT_DIR)
        if not os.path.isdir(PLOT_DIR):
            print(" Directory: %s does not exist, but will be created" % PLOT_DIR)
            os.makedirs(PLOT_DIR, exist_ok=True)
    
    
    # VIZ_N_SAMPLES (number of members in the diagnostic plots) is set above, with
    # the plot switches.

    # Number of MT sites to include in each data-plot row.
    # Sites are drawn without replacement from the full site list.
    # Set to None to show all available sites.
    VIZ_N_SITES = 3

    # Layout of the data plots (<script>_data<PLOT_STR>.pdf of each selected member):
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
    # what:  list of panel types — one subplot column per entry.
    #        Allowed values: 'rho', 'phase', 'tipper', 'pt'.
    # comps: list of component strings, one per entry in what.
    #        Ignored for 'tipper' and 'pt' panels (use None or '' there).
    #        A single string is also accepted and is broadcast to all panels.
    DAT_WHAT = ["rho", "phase"]            # e.g. ["rho", "phase", "tipper"]
    DAT_COMPS = ["xx,xy,yx,yy",            # rho   — all four components
                 "xx,xy,yx,yy"]            # phase — all four components
    DAT_COMPS = ["xy,yx",            # rho   — all four components
                 "xy,yx"]
    
    # Shorter alternative (single string broadcast to every rho/phase column):
    # DAT_COMPS = "xy,yx"
    DAT_SHOW_ERRORS_ORIG = True     # show error envelopes on original curves
    # (raw template errors can be noisy at long
    # periods — set False to hide them)
    DAT_SHOW_ERRORS_PERT = True    # show error envelopes on perturbed curves
    # (reset relative errors are compact; set True
    # to display ±σ bands on perturbed curves)
    # 0.6        # opacity for original curves (1 = fully opaque)
    DAT_ALPHA_ORIG = 0.5
    # 1.        # opacity for perturbed curves (< 1 lets original show through)
    DAT_ALPHA_PERT = 1.
    
    # Marker symbols per component class.
    # 'ii'  → diagonal components (xx, yy)   — circles
    # 'ij'  → off-diagonal components (xy, yx) — squares
    # 'inv' → invariants (det, bahr, …)      — triangles up
    # Set to None to use the DEFAULT_COMP_MARKERS from femtic_viz.
    # Set to {} to disable markers entirely (lines only).
    DAT_COMP_MARKERS = None
    DAT_MARKERSIZE = 3.0        # marker size in points
    DAT_MARKEVERY = 2        # plot marker every N-th period; None = every period
    
    # Error rendering style — applies when show_errors_orig / show_errors_pert is True.
    # 'shade' : semi-transparent fill_between band (default, existing behaviour)
    # 'bar'   : discrete errorbar caps at each period
    # 'both'  : shade AND bar simultaneously
    # 'bar' / 'both' are drawn for rho and phase panels of DAT_LAYOUT = "site";
    # the "sample" layout always draws 'shade' (data_viz has no bar style).
    DAT_ERROR_STYLE_ORIG = "bar"
    DAT_ERROR_STYLE_PERT = "shade"
    
    # Axis limits for data plots.
    # DAT_PERLIMS applies to the period (x) axis of every panel type.
    # The remaining limits apply to the y-axis of the indicated panel type only.
    # Set any to None for Matplotlib auto-scaling.
    DAT_PERLIMS = (1.e-4, 1.e4)     # (T_min, T_max) in seconds; None = auto
    DAT_RHOLIMS = None              # (rho_min, rho_max) Ω·m (or log₁₀); None = auto
    DAT_PHSLIMS = (-180., 180.)     # (phs_min, phs_max) degrees; None = auto
    DAT_VTFLIMS = (-1.,    +1.)     # (vtf_min, vtf_max); None = auto
    DAT_PTLIMS = None               # (pt_min,  pt_max);  None = auto
    # Phase curves that leave the +-180 deg window (jump of more than 180 deg
    # between two periods): the line is interrupted and the two points are
    # joined by a separate line. Mode: "direct" (straight line), "short" (the
    # short way through the window edge), "off" (no handling). Style: dict of
    # Matplotlib line properties merged over the dotted default, e.g.
    # {"linestyle": "--", "alpha": 0.5}; None = dotted; False = gap only.
    DAT_PHASE_WRAP_MODE = "direct"
    DAT_PHASE_WRAP_STYLE = None
    
    
    MOD_MESH = TEMPLATES + "mesh.dat"

    # --- Ocean / air handling (must match the inversion setup) ---------------
    #: None → auto-infer; True / False → force ocean-present / ocean-absent.
    MOD_OCEAN     = None
    MOD_AIR_RHO   = 1.0e9   # Ω·m  (region 0)
    MOD_OCEAN_RHO = 0.25    # Ω·m  (region 1 when treated as ocean)

    # --- Geographic / UTM origin of the mesh centre --------------------------
    #: Set to None when ORIGIN_METHOD will estimate the origin from SITE_DAT.
    MOD_UTM_ORIGIN_LAT = None   # decimal degrees, positive = North
    MOD_UTM_ORIGIN_LON = None   # decimal degrees, positive = East
    MOD_UTM_ORIGIN_E   = None   # UTM easting  [km]
    MOD_UTM_ORIGIN_N   = None   # UTM northing [km]
    MOD_UTM_ZONE_OVERRIDE = None  # override auto-derived zone; None = auto

    # --- Display coordinate system -------------------------------------------
    #: "model"  — axis ticks in model-local coordinates (default)
    #: "utm"    — axis ticks in absolute UTM coordinates
    #: "latlon" — axis ticks in decimal degrees
    MOD_DISPLAY_COORDS = "model"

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
    MOD_PROJECTION_DIST = 1.0   # km; None = show all sites on every panel
    MOD_SITE_MARKER = dict(marker="v", color="black", ms=4, zorder=10, label=None)
    MOD_SITE_MARKER_SLICES = dict(marker="v", color="black", ms=4, zorder=10, label=None)
    #: Extra point markers on map panels only (each dict: latlon, marker, color, ms, name).
    MOD_MAP_MARKERS = [
    dict(is_model_centre=True,
         marker="+", markeredgecolor="magenta", ms=16, mew=2.2,
         kinds="all",           # maps and sections
         depth=0.0,             # km, positive down
         name="model centre"
         ),  # legend label
                        ]
    #: Mark the model origin on every "map" panel whenever MOD_DISPLAY_COORDS
    #: is "utm"/"latlon" (no effect for "model"). Override style via a
    #: MOD_MAP_MARKERS entry with "is_model_centre": True.
    MOD_SHOW_MODEL_CENTRE = True

    # --- Mesh-centre estimation from site.dat (optional) ---------------------
    #: None → use hard-coded values above.
    #: "box"     → midpoint of UTM bounding box of all sites in MOD_SITE_DAT.
    #: "average" → arithmetic mean of UTM coordinates in MOD_SITE_DAT.
    MOD_ORIGIN_METHOD = "box"   # None | "box" | "average"

    # --- Plotting -----------------------------------------------------------
    MOD_DPI       = 400
    MOD_CMAP      = "turbo_r"
    MOD_CLIM      = [0.0, 3.0]     # [log10_min, log10_max] Ω·m; None = auto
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
    #: Plane slices need a 3-element point [x, y, z] (km), or
    #: ([E, N, z], "utm") / ([lat, lon, z], "latlon") /
    #: ([lon, lat, z], "lonlat") with z in km.
    # MOD_SLICES = [
    #     dict(kind="map", z0=1.0),    # km
    #     dict(kind="map", z0=25.0),   # km
    #     # dict(kind="ns",  x0=0.0),   # km
    #     # dict(kind="ew",  y0=0.0),   # km
    #     dict(kind="ns",  x0=(-71.536322, "latlon")),
    #     dict(kind="ew",  y0=(-16.196900, "latlon")),
    # ]
    MOD_SLICES = [    
    dict(kind="map", z0=-0.25),    # km
    dict(kind="map", z0=0.0),    # km
    dict(kind="map", z0=0.5),   # km
    dict(kind="map", z0=1.0),   # km
    dict(kind="map", z0=2.0),   # km
    dict(kind="map", z0=2.5),   # km
    dict(kind="map", z0=3.0),   # km
    dict(kind="map", z0=4.0),   # km
    dict(kind="map", z0=5.0),   # km
    dict(kind="ns",  x0=0.),    # km
    dict(kind="ew",  y0=0.),    # km
    dict(kind="plane", point=[0.0, 0.0, 0.0], strike=45.0, dip=90.0),  # km [x, y, z]; z irrelevant for dip=90
    #dict(kind="ns",  x0=(-71.40723, 'latlon')),    # km
    #dict(kind="ew",  y0=(-16.299593, 'latlon')),    # km
]
    MOD_XLIM = [-25., 25.]   # [xmin, xmax] model-local km; None = auto
    MOD_YLIM = [-25., 25.]   # [ymin, ymax] model-local km; None = auto
    MOD_ZLIM = [-10., 30.]   # [zmin, zmax] model-local km; None = auto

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
    MOD_NROWS         = 4   # None = auto (1 row)
    MOD_NCOLS         = 3   # None = auto (len(MOD_SLICES) cols)
    MOD_PANEL_HEIGHT  = 16.0   # cm
    MOD_PANEL_WIDTH   = None   # cm; None = auto from aspect ratio
    MOD_FIGSIZE       = None   # [w, h] cm; overrides auto when set

    #: Axis annotation font sizes, passed through to fviz.plot_model_slices
    #: (used by both PLOT_SLICES_QC and PLOT_MODEL below). Defaults match
    #: plot_model_slices' own defaults.
    MOD_TICK_FONTSIZE  = 20    # axis tick labels, colourbar ticks
    MOD_LABEL_FONTSIZE = 20    # axis labels, panel titles, colourbar label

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
    #: PLOT_SLICES_ENS (True = joint member x slice figure after generation) is set
    #: above, with the other plot switches.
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
    ENS_PLOT_FILE   = PLOT_DIR + "rto_ensemble_slices" + PLOT_STR + ".pdf"
    #: Axis annotation font sizes for plot_ensemble_slices (independent of
    #: MOD_TICK_FONTSIZE/MOD_LABEL_FONTSIZE above -- plot_ensemble_slices'
    #: joint member x slice grid uses smaller defaults so more rows fit).
    ENS_TICK_FONTSIZE  = 20
    ENS_LABEL_FONTSIZE = 20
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

    # --- Reference model | perturbed prior | initial model (PLOT_SLICES_COMPARE) --
    #: One row per slice, one column per model. Drawn like the single-model
    #: slice figures: limits, colour map and range, sites, fonts, panel height
    #: and axes are those of MOD_*. Slice specs and km units as in MOD_SLICES;
    #: an optional "title" names the row.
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
    #: Column titles [reference, prior, initial]; None = automatic: "reference
    #: model", "perturbed prior" and, for the member's MOD_ITER0_FILE, "perturbed
    #: initial" (a real file), "initial (= perturbed prior)" (a copy of the
    #: perturbed prior, MOD_START_FROM_PERTURBED) or "initial (unperturbed
    #: template)" (the shared symlink).
    COMPARE_LABELS     = None
    #: Figure title: "auto" = "<ensemble name><member>"; None / False / "" = none;
    #: text with {label} ("<ensemble name><member>") and {index} (member number).
    COMPARE_TITLE      = "auto"
    #: Colour bar: "panel" / None = one next to every panel; "right", "left",
    #: "top", "bottom" = ONE joint bar (default: at the bottom).
    COMPARE_CBAR_LOCATION = "bottom"
    COMPARE_DPI        = MOD_DPI

    # --- QC slice plot of perturbed initial models ---------------------------
    #: PLOT_SLICES_QC (True = one slice figure per selected member) is set above,
    #: with the other plot switches.


"""
Generate ensemble directories and copy template files.

Skipped entirely when PLOT_ONLY = True: generate_directories re-copies
COPY_LIST (referencemodel.dat, observe.dat) fresh from TEMPLATES into every
member directory, which would silently overwrite the already-perturbed
member files -- exactly the files PLOT_ONLY is meant to re-plot untouched.
"""
if PLOT_ONLY:
    print("PLOT_ONLY = True: skipping generate_directories() -- member "
          "directories and files are assumed to already exist.\n")
else:
    dir_list = ens.generate_directories(alg="rto",
                                        dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
                                        templates=TEMPLATES,
                                        copy_list=COPY_LIST,
                                        link_list=LINK_LIST,
                                        n_samples=N_SAMPLES,
                                        fromto=ENS_LIST,
                                        relative_links=RELATIVE_LINKS,
                                        out=True)
    print("\n")

"""
Resolve the set of active member indices from ENS_LIST.
All downstream loops (data perturbation, model perturbation, visualization)
work exclusively from ENS_MEMBERS so that a restricted ENS_LIST never causes
plots to reach non-existent member directories.
"""
ENS_MEMBERS = ens._resolve_fromto(ENS_LIST, N_SAMPLES)
print(f"Active members ({len(ENS_MEMBERS)}): {ENS_MEMBERS.tolist()}\n")

if PLOT_ONLY:
    _n_found = sum(os.path.isdir(ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}")
                   for i in ENS_MEMBERS)
    print(f"PLOT_ONLY: {_n_found} of {len(ENS_MEMBERS)} active member directories "
          f"found under {ENSEMBLE_DIR + ENSEMBLE_NAME}<i>.")
    if _n_found == 0:
        print("  WARNING: none found -- check ENSEMBLE_DIR, ENSEMBLE_NAME, N_SAMPLES "
              "and ENS_LIST against the generating run; every plot below will be skipped.")
    print("")

"""
Draw a random subset of ensemble members for visualization.
Used by both the data plot and the model plot.
Drawn from ENS_MEMBERS (the active index set), not from range(N_SAMPLES).
"""
_n_viz = min(VIZ_N_SAMPLES, len(ENS_MEMBERS))
VIZ_SAMPLES = sorted(rng.choice(
    ENS_MEMBERS, size=_n_viz, replace=False).tolist())
print(f"Visualization members: {VIZ_SAMPLES}\n")

"""
Draw perturbed data sets: d̃ ∼ N(d, Cd)
"""
if PERTURB_DAT:
    data_ensemble = ens.generate_data_ensemble(alg="rto",
                                               dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
                                               n_samples=N_SAMPLES,
                                               fromto=ENS_LIST,
                                               file_in="observe.dat",
                                               draw_from=DAT_PDF,
                                               method=DAT_METHOD,
                                               errors=ERRORS,
                                               err_floor=ERR_FLOOR,
                                               err_ceil=ERR_CEIL,
                                               err_limit_ref=ERR_LIMIT_REF,
                                               rng=rng,
                                               out=True,
                                               derive_pt_from_z=DERIVE_PT_FROM_Z)
    print("data ensemble ready!")
elif PLOT_ONLY:
    print("PLOT_ONLY = True: observe.dat of the members is not touched (existing files are plotted).")
    data_ensemble = None
else:
    print("PERTURB_DAT = False: observe.dat of the members is not perturbed (copy of the template).")
    data_ensemble = None
print("\n")

"""
Data visualization
------------------
Joint plot of original vs. perturbed observe.dat for the selected samples.
DAT_LAYOUT = "site" (default): per selected member one figure, one ROW per MT
site and one column per panel; each axes shows ONE site, its original data with
errors (solid) and its perturbed data with errors (dashed). The sites
(VIZ_N_SITES of them, or VIZ_SITE_NAMES) are chosen once per run among the
sites with MT data and are the same in all member figures.
DAT_LAYOUT = "sample": the earlier figure, one row per sample with the sites
overlaid on the same axes (drawn from the flat list of the observe.dat entries,
differently for every figure).

Helper: femtic_viz.plot_data_ensemble

Independent of PERTURB_DAT: only reads observe.dat files from disk, so it
works right after generation as well as in a PLOT_ONLY = True run against
files generated earlier. Members missing observe.dat are warned about and
skipped.
"""
if PLOT_DATA:
    dat_orig_file = TEMPLATES + "observe.dat"
    # Build file list and position map over the *active* members only.
    # VIZ_SAMPLES contains member indices drawn from ENS_MEMBERS, so we
    # translate each to a positional offset into dat_ens_files for
    # plot_data_ensemble (which indexes its ens_files list positionally).
    dat_ens_files = [
        ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/observe.dat"
        for i in ENS_MEMBERS
    ]
    _ens_pos = {m: p for p, m in enumerate(ENS_MEMBERS)}

    _dat_layout = str(DAT_LAYOUT).lower()
    _dat_sites = None
    if _dat_layout == "site":
        # the same sites in every member figure: chosen once, from the original
        _dat_sites = fviz.select_data_sites(
            dat_orig_file, DAT_WHAT, n_sites=VIZ_N_SITES,
            site_names=VIZ_SITE_NAMES,
            seed=(VIZ_SITE_SEED if VIZ_SITE_SEED is not None else RANDOM_SEED),
            out=True)

    for i_samp in VIZ_SAMPLES:
        if not os.path.isfile(dat_ens_files[_ens_pos[i_samp]]):
            print(f"  data: {dat_ens_files[_ens_pos[i_samp]]} not found -- skipped.")
            continue
        fig_dat, axs_dat = fviz.plot_data_ensemble(
            orig_file=dat_orig_file,
            ens_files=dat_ens_files,
            sample_indices=[_ens_pos[i_samp]],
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
        member_dir = ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i_samp}/"
        plot_path = member_dir + "rto_data" + PLOT_STR + ".pdf"
        fig_dat.savefig(plot_path, bbox_inches="tight")
        plt.close(fig_dat)
        print(f"  data plot saved: {plot_path}")
    print("data ensemble plots saved.")

"""
Draw perturbed model sets: m̃ ∼ N(m, Cm)

R is passed directly — the sparse Q = R^T R + lam I is formed inside
ens.sample_rto_prior (exact draws from N(0, (MOD_ALPHA R^T R)^-1), no rank truncation).
With MOD_PERTURB_ITER0 a second, independent set of draws perturbs the starting model
resistivity_block_iter0.dat (same procedure); with MOD_ITER0_HOMOGENEOUS the starting
model is instead replaced by a homogeneous constant, uniform in log10(rho) in MOD_ITER0_RANGE.
"""
if PERTURB_MOD:
    R = scs.load_npz(R_FILE + ".npz")
    print("roughness R loaded with shape:", np.shape(R))

    model_ensemble = ens.generate_rto_model_ensemble(
        alg="rto",
        dir_base=ENSEMBLE_DIR + ENSEMBLE_NAME,
        n_samples=N_SAMPLES,
        fromto=ENS_LIST,
        refmod=MOD_REF_BASE,
        method=MOD_METHOD,
        algo=MOD_ALGO,
        q=R,                          # roughness matrix R (not R^T R)
        alpha=MOD_ALPHA,              # regularisation weight of the member inversions
        lam=MOD_LAM,
        lam_alpha=MOD_LAM_ALPHA,
        solver_rtol=MOD_RTOL,
        start_from_perturbed=MOD_START_FROM_PERTURBED,
        perturb_iter0=MOD_PERTURB_ITER0,   # independent second draw for the iter0 file
        iter0_const_range=(MOD_ITER0_RANGE if MOD_ITER0_HOMOGENEOUS else None),  # homogeneous random iter0
        iter0_file=MOD_ITER0_FILE,
        remove_mean=MOD_REMOVE_MEAN,
        rng=rng,
        out=True,
    )
    print("\n")
    print("model ensemble ready!")
elif PLOT_ONLY:
    print("PLOT_ONLY = True: the models of the members are not touched (existing files are plotted).")
    model_ensemble = None
else:
    print("PERTURB_MOD = False: the reference models of the members are not perturbed (copies of the template).")
    model_ensemble = None

"""
QC and model slice plots of perturbed initial models
----------------------------------------------------
Uses fviz.plot_model_slices (exact tetrahedron-plane intersection) with the
full femtic_mod_plot_slice config: geographic CRS support, site overlay,
display-coordinate system, alpha/blanking.

PLOT_SLICES_QC: one figure per selected member, saved as rto_qc<PLOT_STR>.pdf
                in each member's subdirectory.
PLOT_MODEL:     same call but for the ensemble member's final-iterate model
                (or iter0 before inversion).  Saved as rto_model<PLOT_STR>.pdf.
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

    # --- QC plots of perturbed initial models -------------------------------
    if PLOT_SLICES_QC:
        _qc_files = {
            i: ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_REF_BASE}"
            for i in ENS_MEMBERS
        }
        for i_samp in VIZ_SAMPLES:
            if not os.path.isfile(_qc_files[i_samp]):
                print(f"  QC: {_qc_files[i_samp]} not found — skipped.")
                continue
            _qc_pdf = (ENSEMBLE_DIR + ENSEMBLE_NAME
                       + f"{i_samp}/rto_qc{PLOT_STR}.pdf")
            _plot_member_slices(_qc_files[i_samp], _qc_pdf, "qc", i_samp)
            print(f"  QC slice plot saved: {_qc_pdf}")
        print("QC slice plots done.")

    # --- Per-member model slice plots ----------------------------------------
    if PLOT_MODEL:
        _mod_files = {
            i: ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_REF_BASE}"
            for i in ENS_MEMBERS
        }
        for i_samp in VIZ_SAMPLES:
            if not os.path.isfile(_mod_files[i_samp]):
                print(f"  Model: {_mod_files[i_samp]} not found — skipped.")
                continue
            _mod_pdf = (ENSEMBLE_DIR + ENSEMBLE_NAME
                        + f"{i_samp}/rto_model{PLOT_STR}.pdf")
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
"""
if PLOT_SLICES_ENS:
    # Build the list of perturbed model files for all active members.
    # Members whose file is missing on disk are warned about and left out
    # (fviz.plot_ensemble_slices would stop with an error on the first one).
    _ens_block_files = []
    _ens_labels = []
    for i in ENS_MEMBERS:
        _f = ENSEMBLE_DIR + ENSEMBLE_NAME + f"{i}/{MOD_REF_BASE}"
        if not os.path.isfile(_f):
            print(f"  Ensemble: {_f} not found -- member left out.")
            continue
        _ens_block_files.append(_f)
        _ens_labels.append(f"{ENSEMBLE_NAME}{i}")
    if not _ens_block_files:
        print("  Ensemble: no member model found -- ensemble slice plot skipped.")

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
    if _ens_block_files:
        print("ensemble slice plot saved.")


"""
Reference model | perturbed prior | initial model, side by side
-----------------------------------------------------------
Per selected member one figure, one column per model, one row per slice of
COMPARE_SLICES (femtic_viz.compare_panel_slices + plot_model_slices):
  reference model   TEMPLATES/referencemodel.dat (unperturbed, the same for all)
  perturbed prior   <member>/referencemodel.dat
  initial model     <member>/MOD_ITER0_FILE
Saved as <member>/rto_compare<PLOT_STR>.pdf. All three use one colour scale.
"""
if PLOT_SLICES_COMPARE:
    import filecmp

    _cmp_members = VIZ_SAMPLES if COMPARE_MEMBERS is None else list(COMPARE_MEMBERS)
    if not os.path.isfile(MOD_REF):
        print(f"  Compare: reference model {MOD_REF} not found -- skipped.")
        _cmp_members = []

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
        _f_prior = _mdir + MOD_REF_BASE
        _f_init = _mdir + MOD_ITER0_FILE
        _miss = [f for f in (_f_prior, _f_init) if not os.path.isfile(f)]
        if _miss:
            print(f"  Compare: member {i_cmp}: {_miss[0]} not found -- skipped.")
            continue
        if COMPARE_LABELS is not None:
            _cmp_labels = list(COMPARE_LABELS)
        else:
            if os.path.islink(_f_init):
                _l_init = "initial (unperturbed template)"
            elif filecmp.cmp(_f_prior, _f_init, shallow=False):
                _l_init = "initial (= perturbed prior)"
            else:
                _l_init = "perturbed initial"
            _cmp_labels = ["reference model", "perturbed prior", _l_init]
        if COMPARE_TITLE is None or COMPARE_TITLE is False or COMPARE_TITLE == "":
            _cmp_title = False
        elif COMPARE_TITLE == "auto":
            _cmp_title = f"{ENSEMBLE_NAME}{i_cmp}"
        else:
            _cmp_title = str(COMPARE_TITLE).format(
                label=f"{ENSEMBLE_NAME}{i_cmp}", index=i_cmp)
        _cmp_pdf = _mdir + f"rto_compare{PLOT_STR}.pdf"
        _panels, _nrows, _ncols = fviz.compare_panel_slices(
            _cmp_slices, [MOD_REF, _f_prior, _f_init], _cmp_labels)
        _plot_member_slices(
            MOD_REF, _cmp_pdf, "compare", i_cmp,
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
