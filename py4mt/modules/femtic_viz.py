"""femtic_viz_new.py

Visualisation utilities for FEMTIC resistivity models.

This module focuses on two complementary workflows:

1. **Direct-from-FEMTIC files (no intermediate NPZ)**:
   - ``mesh.dat`` + ``resistivity_block_iterX.dat`` -> NumPy arrays / PyVista grid
   - Matplotlib map slices (XY at depth) and curtain slices (profile vs depth)
   - PyVista sampling on explicit slice surfaces

2. **Convenience wrappers for NPZ-based workflows** (optional):
   - Uses functions from ``femtic.py`` if you already work with NPZ models.

The direct workflow is usually preferred for quick inspection because it avoids
writing any temporary model files.

Author: Volker Rath (DIAS)
Created with the help of ChatGPT (GPT-5 Thinking) on 2025-12-23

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
    """

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union, Literal

import numpy as np

# Optional scientific helpers
try:
    from scipy.spatial import cKDTree  # type: ignore
except Exception:  # pragma: no cover
    cKDTree = None  # type: ignore

# Optional plotting / 3-D visualisation
try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None  # type: ignore

try:
    import pyvista as pv  # type: ignore
except Exception:  # pragma: no cover
    pv = None  # type: ignore


# =============================================================================
# Data structures
# =============================================================================

@dataclass(frozen=True)
class FemticMesh:
    """Container for a FEMTIC tetrahedral mesh.

    Parameters
    ----------
    nodes
        Node coordinates of shape ``(nn, 3)`` as ``[x, y, z]``.
    conn
        Tetra connectivity of shape ``(nelem, 4)`` with **0-based** node indices.
    """

    nodes: np.ndarray
    conn: np.ndarray


@dataclass(frozen=True)
class FemticResistivityBlock:
    """Container for a FEMTIC resistivity block.

    Notes
    -----
    FEMTIC block files usually contain:

    - a mapping ``region_of_elem`` (length ``nelem``) that assigns each element
      to a region index (often 0-based in the file, but not guaranteed)
    - region properties (one line per region), including a nominal resistivity

    The first two region entries often have special meaning in workflows:

    - ``region_rho[0]``: air
    - ``region_rho[1]``: ocean

    This module does *not* enforce any special treatment automatically; use
    :func:`prepare_rho_for_plotting`.
    """

    region_of_elem: np.ndarray
    region_rho: np.ndarray
    region_rho_lower: Optional[np.ndarray] = None
    region_rho_upper: Optional[np.ndarray] = None
    region_n: Optional[np.ndarray] = None
    region_flag: Optional[np.ndarray] = None


# =============================================================================
# FEMTIC parsing helpers (direct, no NPZ)
# =============================================================================

def _load_mesh(mesh_path: Union[str, Path]) -> FemticMesh:
    """Read a FEMTIC ``mesh.dat`` through ``femtic.read_femtic_mesh``.

    The mesh reader lives only in femtic.py; this wrapper just puts its
    ``(nodes, conn)`` result into a :class:`FemticMesh`. The optional x/y
    column swap is controlled there (``femtic.MESH_SWAP_XY`` or the
    ``swap_xy`` argument of ``femtic.read_femtic_mesh``); with the default
    (no swap) ``nodes`` holds the coordinates exactly as stored in the file.
    """
    try:
        import femtic as _fem  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("Could not import femtic.py for read_femtic_mesh.") from e
    nodes, conn = _fem.read_femtic_mesh(str(mesh_path))
    return FemticMesh(nodes=nodes, conn=conn)


def read_resistivity_block(block_path: Union[str, Path]) -> FemticResistivityBlock:
    """Read a FEMTIC ``resistivity_block_iterX.dat`` file.

    Parameters
    ----------
    block_path
        Path to the resistivity block file.

    Returns
    -------
    block
        Parsed resistivity block (element->region and region properties).

    Notes
    -----
    FEMTIC's exact block format can vary slightly across versions. This reader
    follows the common structure:

    - First line: ``nelem nreg`` (integers)
    - Next ``nelem`` lines: ``ielem region`` (integers)
    - Next ``nreg`` lines: ``ireg rho rho_min rho_max n flag``

    If your file deviates, consider using the robust reader in ``femtic.py`` and
    pass the arrays to :func:`unstructured_grid_from_arrays`.
    """
    block_path = Path(block_path)

    with block_path.open("r", errors="ignore") as f:
        first = f.readline().split()
        if len(first) < 2:
            raise ValueError("Block file must start with two integers: nelem nreg.")
        nelem = int(first[0])
        nreg = int(first[1])

        region_of_elem = np.empty(nelem, dtype=int)
        for _ in range(nelem):
            parts = f.readline().split()
            if len(parts) < 2:
                raise ValueError(f"Malformed element->region line: {parts!r}")
            ie   = int(parts[0])
            ireg = int(parts[1])
            if not (0 <= ie < nelem):
                raise ValueError(f"Element index {ie} out of range 0..{nelem-1}.")
            region_of_elem[ie] = ireg

        region_rho       = np.empty(nreg, dtype=float)
        region_rho_lower = np.empty(nreg, dtype=float)
        region_rho_upper = np.empty(nreg, dtype=float)
        region_n         = np.empty(nreg, dtype=float)
        region_flag      = np.empty(nreg, dtype=int)

        for _ in range(nreg):
            line = f.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading region lines.")
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(f"Region line has too few columns: {line!r}")
            ireg = int(parts[0])
            if not (0 <= ireg < nreg):
                raise ValueError(f"Region index {ireg} out of range 0..{nreg-1}.")
            region_rho[ireg]       = float(parts[1])
            region_rho_lower[ireg] = float(parts[2])
            region_rho_upper[ireg] = float(parts[3])
            region_n[ireg]         = float(parts[4])
            region_flag[ireg]      = int(parts[5])

    return FemticResistivityBlock(
        region_of_elem=region_of_elem,
        region_rho=region_rho,
        region_rho_lower=region_rho_lower,
        region_rho_upper=region_rho_upper,
        region_n=region_n,
        region_flag=region_flag,
    )


def map_regions_to_element_rho(
    region_of_elem: np.ndarray,
    region_rho: np.ndarray,
    *,
    region_index_base: Literal["auto", "0", "1"] = "auto",
) -> np.ndarray:
    """Map region resistivities onto elements.

    Parameters
    ----------
    region_of_elem
        Region index for each element, shape ``(nelem,)``.
    region_rho
        Resistivity per region, shape ``(nreg,)``.
    region_index_base
        How region indices are stored in ``region_of_elem``.

        - ``"auto"``: infer 0-based vs 1-based from min/max values.
        - ``"0"``: treat as 0-based indices.
        - ``"1"``: treat as 1-based indices.

    Returns
    -------
    rho_elem
        Element-wise resistivity of shape ``(nelem,)``.
    """
    region_of_elem = np.asarray(region_of_elem).astype(int, copy=False)
    region_rho = np.asarray(region_rho, dtype=float)

    if region_index_base == "auto":
        rmin = int(region_of_elem.min())
        rmax = int(region_of_elem.max())
        if rmin >= 1 and rmax == len(region_rho):
            base = 1
        else:
            base = 0
    elif region_index_base == "0":
        base = 0
    else:
        base = 1

    idx = region_of_elem - base
    if idx.min() < 0 or idx.max() >= len(region_rho):
        raise ValueError(
            "Region indices are out of bounds after applying base "
            f"{base}: min={idx.min()}, max={idx.max()}, nreg={len(region_rho)}"
        )
    return region_rho[idx]


def prepare_rho_for_plotting(
    rho_elem: np.ndarray,
    *,
    air_is_nan: bool = True,
    ocean_value: Optional[float] = 3.0e-1,
    air_region_index: int = 0,
    ocean_region_index: int = 1,
    region_of_elem: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Prepare element-wise resistivity for plotting.

    Parameters
    ----------
    rho_elem
        Element-wise resistivity values, shape ``(nelem,)``.
    air_is_nan
        If True, set all elements belonging to air region to NaN.
    ocean_value
        If not None, set all ocean-region elements to this value (Ohm*m).
        Default is 0.3 Ohm*m (typical seawater resistivity).
        Set to None to keep original values.
    air_region_index, ocean_region_index
        Indices identifying air / ocean *in the region numbering*.
    region_of_elem
        Region index for each element. If provided, air/ocean modifications
        are applied by matching region indices. If omitted, no special
        handling is applied.

    Returns
    -------
    rho_plot
        Modified copy of resistivity values.
    """
    rho_plot = np.asarray(rho_elem, dtype=float).copy()

    if region_of_elem is None:
        return rho_plot

    region_of_elem = np.asarray(region_of_elem).astype(int, copy=False)

    if air_is_nan:
        rho_plot[region_of_elem == air_region_index] = np.nan
    if ocean_value is not None:
        rho_plot[region_of_elem == ocean_region_index] = float(ocean_value)
    return rho_plot


# =============================================================================
# PyVista grids (direct, no NPZ)
# =============================================================================

def element_centroids(mesh: FemticMesh) -> np.ndarray:
    """Compute tetrahedron centroids.

    Parameters
    ----------
    mesh
        FEMTIC mesh.

    Returns
    -------
    centroids
        Array of shape ``(nelem, 3)`` with ``[x, y, z]`` centroids.
    """
    return mesh.nodes[mesh.conn].mean(axis=1)


def unstructured_grid_from_arrays(
    nodes: np.ndarray,
    conn: np.ndarray,
    *,
    rho_elem: Optional[np.ndarray] = None,
    region_of_elem: Optional[np.ndarray] = None,
    add_log10: bool = True,
) -> "pv.UnstructuredGrid":
    """Build a PyVista unstructured grid from arrays.

    Parameters
    ----------
    nodes
        Node coordinates of shape ``(nn, 3)``.
    conn
        Tetra connectivity of shape ``(nelem, 4)`` (0-based).
    rho_elem
        Optional element-wise resistivity, shape ``(nelem,)``.
    region_of_elem
        Optional element->region mapping, shape ``(nelem,)`` (0- or 1-based).
        This will be attached as cell-data under the name ``"region"``.
    add_log10
        If True and ``rho_elem`` is provided, also attach ``"log10_resistivity"``.

    Returns
    -------
    grid
        PyVista unstructured grid.

    Raises
    ------
    ImportError
        If PyVista is not available.
    """
    if pv is None:  # pragma: no cover
        raise ImportError("pyvista is required for unstructured grid creation.")

    nodes = np.asarray(nodes, dtype=float)
    conn = np.asarray(conn, dtype=int)

    nelem = conn.shape[0]
    cells = np.hstack([np.full((nelem, 1), 4, dtype=np.int64), conn.astype(np.int64)]).ravel()
    celltypes = np.full(nelem, pv.CellType.TETRA, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, celltypes, nodes)

    if rho_elem is not None:
        rho_elem = np.asarray(rho_elem, dtype=float)
        if rho_elem.shape[0] != nelem:
            raise ValueError(f"rho_elem length mismatch: {rho_elem.shape[0]} vs nelem={nelem}")
        grid.cell_data["resistivity"] = rho_elem
        if add_log10:
            with np.errstate(divide="ignore", invalid="ignore"):
                grid.cell_data["log10_resistivity"] = np.log10(rho_elem)

    if region_of_elem is not None:
        region_of_elem = np.asarray(region_of_elem).astype(int, copy=False)
        if region_of_elem.shape[0] != nelem:
            raise ValueError(
                f"region_of_elem length mismatch: {region_of_elem.shape[0]} vs nelem={nelem}"
            )
        grid.cell_data["region"] = region_of_elem

    return grid


def unstructured_grid_from_femtic(
    mesh_path: Union[str, Path],
    block_path: Union[str, Path],
    *,
    region_index_base: Literal["auto", "0", "1"] = "auto",
    apply_plotting_conventions: bool = True,
    air_is_nan: bool = True,
    ocean_value: Optional[float] = 3.0e-1,
    air_region_index: int = 0,
    ocean_region_index: int = 1,
) -> "pv.UnstructuredGrid":
    """Create a PyVista grid directly from FEMTIC files (no NPZ).

    Parameters
    ----------
    mesh_path, block_path
        Paths to ``mesh.dat`` and ``resistivity_block_iterX.dat``.
    region_index_base
        See :func:`map_regions_to_element_rho`.
    apply_plotting_conventions
        If True, apply :func:`prepare_rho_for_plotting` using air/ocean region indices.
    air_is_nan, ocean_value, air_region_index, ocean_region_index
        Passed to :func:`prepare_rho_for_plotting`.

    Returns
    -------
    grid
        PyVista unstructured grid with cell-data:

        - ``resistivity``
        - ``log10_resistivity`` (if possible)
        - ``region``
    """
    mesh = _load_mesh(mesh_path)
    block = read_resistivity_block(block_path)

    rho_elem = map_regions_to_element_rho(
        block.region_of_elem, block.region_rho, region_index_base=region_index_base
    )

    if apply_plotting_conventions:
        rho_elem = prepare_rho_for_plotting(
            rho_elem,
            air_is_nan=air_is_nan,
            ocean_value=ocean_value,
            air_region_index=air_region_index,
            ocean_region_index=ocean_region_index,
            region_of_elem=block.region_of_elem,
        )

    return unstructured_grid_from_arrays(
        mesh.nodes,
        mesh.conn,
        rho_elem=rho_elem,
        region_of_elem=block.region_of_elem,
        add_log10=True,
    )


# =============================================================================
# Slice surfaces (PyVista sampling)
# =============================================================================

def sample_polyline(
    polyline_xy: np.ndarray,
    *,
    n: int = 501,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a polyline (XY) and return points and cumulative distance.

    Parameters
    ----------
    polyline_xy
        Polyline vertices, shape ``(m, 2)``.
    n
        Number of resampled points.

    Returns
    -------
    pts
        Resampled polyline points, shape ``(n, 2)``.
    s
        Along-profile distance (same length as ``pts``), starting at 0.
    """
    polyline_xy = np.asarray(polyline_xy, dtype=float)
    if polyline_xy.ndim != 2 or polyline_xy.shape[1] != 2:
        raise ValueError("polyline_xy must have shape (m, 2).")
    if polyline_xy.shape[0] < 2:
        raise ValueError("polyline_xy must contain at least two points.")

    seg = np.diff(polyline_xy, axis=0)
    seglen = np.sqrt((seg ** 2).sum(axis=1))
    s0 = np.hstack([[0.0], np.cumsum(seglen)])
    total = s0[-1]
    if total <= 0:
        raise ValueError("Polyline has zero length.")
    s = np.linspace(0.0, total, int(n))

    x = np.interp(s, s0, polyline_xy[:, 0])
    y = np.interp(s, s0, polyline_xy[:, 1])
    return np.column_stack([x, y]), s


def build_curtain_surface(
    polyline_xy: np.ndarray,
    *,
    zmin: float,
    zmax: float,
    nz: int = 201,
    ns: int = 501,
) -> "pv.StructuredGrid":
    """Create a vertical curtain surface as a PyVista StructuredGrid.

    Parameters
    ----------
    polyline_xy
        Polyline in XY, shape ``(m, 2)``.
    zmin, zmax
        Vertical bounds (same units as mesh z).
    nz, ns
        Grid resolution in z and along profile.

    Returns
    -------
    grid
        PyVista StructuredGrid surface.

    Raises
    ------
    ImportError
        If PyVista is not available.
    """
    if pv is None:  # pragma: no cover
        raise ImportError("pyvista is required for curtain surface construction.")

    poly_s, s = sample_polyline(polyline_xy, n=ns)
    z = np.linspace(zmin, zmax, int(nz))

    X = np.repeat(poly_s[:, 0][:, None], z.size, axis=1)
    Y = np.repeat(poly_s[:, 1][:, None], z.size, axis=1)
    Z = np.repeat(z[None, :], poly_s.shape[0], axis=0)

    grid = pv.StructuredGrid(X, Y, Z)
    grid.point_data["s"] = np.repeat(s[:, None], z.size, axis=1).ravel(order="F")
    grid.point_data["z"] = Z.ravel(order="F")
    return grid


def build_map_surface(
    x: np.ndarray,
    y: np.ndarray,
    *,
    z0: float,
) -> "pv.StructuredGrid":
    """Create an XY map surface at constant z as a PyVista StructuredGrid.

    Parameters
    ----------
    x, y
        1-D arrays defining the grid coordinates. The mesh is ``len(y) x len(x)``.
    z0
        Constant z value for the surface.

    Returns
    -------
    grid
        PyVista StructuredGrid.

    Raises
    ------
    ImportError
        If PyVista is not available.
    """
    if pv is None:  # pragma: no cover
        raise ImportError("pyvista is required for map surface construction.")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X, Y = np.meshgrid(x, y, indexing="xy")
    Z = np.full_like(X, float(z0))

    grid = pv.StructuredGrid(X, Y, Z)
    grid.point_data["x"] = X.ravel(order="F")
    grid.point_data["y"] = Y.ravel(order="F")
    grid.point_data["z"] = Z.ravel(order="F")
    return grid


def sample_grid_on_surface(
    grid: "pv.UnstructuredGrid",
    surface: "pv.StructuredGrid",
    *,
    scalar: str = "log10_resistivity",
) -> "pv.StructuredGrid":
    """Sample an unstructured grid on a structured surface.

    Parameters
    ----------
    grid
        Unstructured FEMTIC grid.
    surface
        Structured surface grid (curtain or map).
    scalar
        Name of the scalar in ``grid.cell_data`` (or ``grid.point_data``) to sample.

    Returns
    -------
    sampled
        StructuredGrid with sampled scalar in ``point_data``.

    Notes
    -----
    PyVista will convert cell-data to point samples on the fly.
    """
    if pv is None:  # pragma: no cover
        raise ImportError("pyvista is required for sampling.")

    if scalar not in grid.cell_data and scalar not in grid.point_data:
        raise KeyError(f"Scalar {scalar!r} not found in grid (cell_data/point_data).")

    return surface.sample(grid)


# =============================================================================
# Matplotlib slices (with/without interpolation)
# =============================================================================

def _require_mpl() -> Any:
    """Internal helper: ensure Matplotlib is available."""
    if plt is None:  # pragma: no cover
        raise ImportError("matplotlib is required for Matplotlib plotting functions.")
    return plt



def _apply_log10(values: np.ndarray, *, log10: bool) -> Tuple[np.ndarray, str]:
    """Apply optional base-10 logarithm to values for plotting.

    Parameters
    ----------
    values
        Input values.
    log10
        If True, compute ``log10(values)`` with non-positive values mapped to NaN.

    Returns
    -------
    plotted
        Values to plot.
    label
        Suggested colourbar label.
    """
    v = np.asarray(values, dtype=float)
    if not log10:
        return v, "resistivity"
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(v)
    return out, "log10(resistivity)"


def map_slice_points_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    *,
    z0: float,
    dz: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract point samples for an XY map slice from cell centroids.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity, shape ``(nelem,)``.
    z0
        Target slice depth in the **FEMTIC model frame** (z positive
        downward).  A surface slice at 500 m elevation above datum would be
        requested as ``z0 = -500``.  To convert from geodetic elevation:
        ``z0 = -elev_m``.
    dz
        Half-thickness of the depth window. Cells with centroid z in
        ``[z0 - dz, z0 + dz]`` are selected.

    Returns
    -------
    x, y, rho
        Arrays of equal length with centroid coordinates and resistivity.

    Notes
    -----
    These are *samples* (centroid picks), not a true geometric intersection of
    the slice plane with each tetrahedron. For fast inspection, this is often
    sufficient; for exact patch geometry you would need tetra/plane intersection.
    """
    rho_elem = np.asarray(rho_elem, dtype=float)
    ctr = element_centroids(mesh)
    sel = np.isfinite(rho_elem) & (ctr[:, 2] >= z0 - dz) & (ctr[:, 2] <= z0 + dz)
    return ctr[sel, 0], ctr[sel, 1], rho_elem[sel]


def curtain_points_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    polyline_xy: np.ndarray,
    *,
    width: float = 500.0,
    n_profile: int = 1001,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract point samples for a curtain section from nearby cell centroids.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity, shape ``(nelem,)``.
    polyline_xy
        Profile polyline in XY, shape ``(m, 2)``.
    width
        Maximum lateral distance from profile (same units as x/y). Only cell
        centroids within this distance are kept.
    n_profile
        Number of points used to resample the polyline for nearest-distance
        mapping to the along-profile coordinate ``s``.

    Returns
    -------
    s, z, rho
        Arrays of equal length, where ``s`` is distance along the profile and
        ``z`` is the centroid z-coordinate in the **FEMTIC model frame**
        (z positive downward).  To display depth on a conventional plot
        (positive depth axis pointing down), use ``z`` directly as the
        vertical axis with an inverted y-axis.  To display elevation (positive
        up), plot ``-z`` instead.

    Raises
    ------
    ImportError
        If SciPy is not available (uses :class:`scipy.spatial.cKDTree`).
    """
    if cKDTree is None:  # pragma: no cover
        raise ImportError("scipy is required for curtain point extraction (cKDTree).")

    rho_elem = np.asarray(rho_elem, dtype=float)
    ctr = element_centroids(mesh)

    prof_xy, prof_s = sample_polyline(polyline_xy, n=n_profile)
    tree = cKDTree(prof_xy)
    dist, idx = tree.query(ctr[:, :2], k=1)

    sel = np.isfinite(rho_elem) & (dist <= float(width))
    return prof_s[idx[sel]], ctr[sel, 2], rho_elem[sel]


def _triangulation_mask(
    x: np.ndarray,
    y: np.ndarray,
    triangles: np.ndarray,
    *,
    max_edge: Optional[float] = None,
    max_area: Optional[float] = None,
) -> np.ndarray:
    """Compute a boolean mask for triangles based on simple geometric criteria.

    Parameters
    ----------
    x, y
        Point coordinates.
    triangles
        Triangle connectivity, shape ``(ntri, 3)``.
    max_edge
        If not None, mask triangles where *any* edge length exceeds this threshold.
    max_area
        If not None, mask triangles where absolute area exceeds this threshold.

    Returns
    -------
    mask
        Boolean mask of length ``ntri`` (True means triangle is masked).

    Notes
    -----
    For point-based sections, Delaunay triangulation can create long triangles
    across gaps. ``max_edge`` is a practical way to suppress such artefacts.
    """
    mask = np.zeros(triangles.shape[0], dtype=bool)

    if max_edge is None and max_area is None:
        return mask

    tri = triangles
    x0, y0 = x[tri[:, 0]], y[tri[:, 0]]
    x1, y1 = x[tri[:, 1]], y[tri[:, 1]]
    x2, y2 = x[tri[:, 2]], y[tri[:, 2]]

    if max_edge is not None:
        e01 = np.hypot(x1 - x0, y1 - y0)
        e12 = np.hypot(x2 - x1, y2 - y1)
        e20 = np.hypot(x0 - x2, y0 - y2)
        mask |= (e01 > max_edge) | (e12 > max_edge) | (e20 > max_edge)

    if max_area is not None:
        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        area = 0.5 * np.abs(area2)
        mask |= area > max_area

    return mask


def plot_points_matplotlib(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    mode: Literal["scatter", "tri"] = "tri",
    log10: bool = True,
    ax: Optional[Any] = None,
    s: int = 6,
    mask_max_edge: Optional[float] = None,
    mask_max_area: Optional[float] = None,
    title: Optional[str] = None,
    xlabel: str = "x",
    ylabel: str = "y",
    invert_yaxis: bool = False,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
    mesh_lines: bool = False,
    mesh_lw: float = 0.3,
    mesh_color: str = "k",
) -> Any:
    """Plot scattered samples as either markers or filled triangle patches.

    Parameters
    ----------
    x, y
        Coordinates of samples.
    values
        Scalar values at samples.
    mode
        Plot style:

        - ``"scatter"``: marker plot (no connectivity).
        - ``"tri"``: Delaunay triangulation + ``tripcolor`` (patch-like).
    log10
        If True, colour by ``log10(values)``.
    ax
        Axes to draw on. If None, create a new figure/axes.
    s
        Marker size for ``mode="scatter"``.
    mask_max_edge, mask_max_area
        Optional masking criteria for ``mode="tri"`` to suppress long/bridging
        triangles and/or very large triangles.
    title
        Optional plot title.
    xlabel, ylabel
        Axis labels.
    invert_yaxis
        If True, invert the y-axis (useful for depth sections).
    ocean_color : str or None, optional
        If not None, cells whose value (before log10) equals ``ocean_value``
        are coloured with this flat colour (default ``'lightgrey'``), keeping
        them visually distinct from the resistivity colour scale.
        Set to None to let ocean cells follow the normal colormap.
    ocean_value : float, optional
        Resistivity value (Ohm*m) used to identify ocean cells.
        Should match the value passed to :func:`prepare_rho_for_plotting`
        (default 0.3 Ohm*m).
    mesh_lines : bool, optional
        If ``True`` and ``mode="tri"``, overlay the triangulation edges
        (``ax.triplot``) on top of the filled patches.  Default ``False``.
    mesh_lw : float, optional
        Line width for mesh edge overlay (default 0.3).
    mesh_color : str, optional
        Colour for mesh edge overlay (default ``'k'``).

    Returns
    -------
    ax
        Matplotlib axes.

    Raises
    ------
    ImportError
        If Matplotlib is not available.
    """
    plt_ = _require_mpl()

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.asarray(values, dtype=float)

    # Identify ocean cells before log10 transformation
    _ocean_mask: Optional[np.ndarray] = None
    if ocean_color is not None and ocean_value is not None:
        _ocean_mask = np.isclose(values, float(ocean_value), rtol=1e-6, atol=0.0)

    v_plot, label = _apply_log10(values, log10=log10)

    if ax is None:
        _, ax = plt_.subplots()

    if mode == "scatter":
        sc = ax.scatter(x, y, c=v_plot, s=int(s))
        plt_.colorbar(sc, ax=ax, label=label)
        # Overlay ocean cells in flat colour
        if _ocean_mask is not None and np.any(_ocean_mask):
            ax.scatter(x[_ocean_mask], y[_ocean_mask],
                       c=ocean_color, s=int(s), zorder=sc.get_zorder() + 1)
    elif mode == "tri":
        import matplotlib.tri as mtri  # local import (optional dependency)

        tri = mtri.Triangulation(x, y)
        mask = _triangulation_mask(
            x, y, tri.triangles, max_edge=mask_max_edge, max_area=mask_max_area
        )
        # Also mask triangles whose centroid falls in the ocean
        if _ocean_mask is not None and np.any(_ocean_mask):
            ocean_tri_mask = _ocean_mask[tri.triangles].any(axis=1)
            mask = mask | ocean_tri_mask if np.any(mask) else ocean_tri_mask
        if np.any(mask):
            tri.set_mask(mask)

        pc = ax.tripcolor(tri, v_plot, shading="flat")
        plt_.colorbar(pc, ax=ax, label=label)

        # Optional mesh edge overlay
        if mesh_lines:
            ax.triplot(tri, color=mesh_color, lw=mesh_lw, zorder=pc.get_zorder() + 0.5)

        # Draw ocean triangles as flat-coloured patches on top
        if _ocean_mask is not None and np.any(_ocean_mask):
            tri_ocean = mtri.Triangulation(x, y)
            ocean_only_mask = ~_ocean_mask[tri_ocean.triangles].all(axis=1)
            tri_ocean.set_mask(ocean_only_mask)
            ax.tripcolor(tri_ocean, np.ones(len(x)),
                         shading="flat", cmap=None,
                         facecolor=ocean_color, edgecolors="none",
                         zorder=pc.get_zorder() + 1)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if invert_yaxis:
        ax.invert_yaxis()
    return ax


def map_slice_grid_idw(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    *,
    z0: float,
    dz: float = 50.0,
    nx: int = 301,
    ny: int = 301,
    k: int = 8,
    power: float = 2.0,
    pad: float = 0.0,
    max_dist: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a regular (x, y) map grid at depth using inverse-distance weighting.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity.
    z0, dz
        Slice window definition (see :func:`map_slice_points_from_cells`).
    nx, ny
        Output grid size.
    k
        Number of nearest neighbours for IDW.
    power
        IDW power.
    pad
        Optional padding added to the (x, y) bounds before gridding.
    max_dist
        If not None, grid points where all neighbours are farther than this are set to NaN.

    Returns
    -------
    xg, yg, V
        ``xg`` and ``yg`` are 1-D coordinate vectors, and ``V`` is a 2-D array of
        shape ``(ny, nx)`` suitable for :func:`matplotlib.axes.Axes.pcolormesh`.

    Raises
    ------
    ImportError
        If SciPy is not available.
    """
    if cKDTree is None:  # pragma: no cover
        raise ImportError("scipy is required for IDW map grids (cKDTree).")

    x, y, rho = map_slice_points_from_cells(mesh, rho_elem, z0=z0, dz=dz)
    ok = np.isfinite(rho)
    x = x[ok]
    y = y[ok]
    rho = rho[ok]

    if x.size < 3:
        raise ValueError("Too few points in slice to build an IDW grid.")

    xmin, xmax = float(x.min()) - pad, float(x.max()) + pad
    ymin, ymax = float(y.min()) - pad, float(y.max()) + pad

    xg = np.linspace(xmin, xmax, int(nx))
    yg = np.linspace(ymin, ymax, int(ny))
    X, Y = np.meshgrid(xg, yg, indexing="xy")

    tree = cKDTree(np.column_stack([x, y]))
    dist, idx = tree.query(np.column_stack([X.ravel(), Y.ravel()]), k=int(k))

    dist = np.asarray(dist, dtype=float)
    idx = np.asarray(idx, dtype=int)
    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    if max_dist is not None:
        mask_far = np.all(dist > float(max_dist), axis=1)
    else:
        mask_far = np.zeros(dist.shape[0], dtype=bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        w = 1.0 / np.maximum(dist, 1.0e-12) ** float(power)
    wsum = np.sum(w, axis=1)
    V = np.sum(w * rho[idx], axis=1) / np.maximum(wsum, 1.0e-30)
    V[mask_far] = np.nan

    V = V.reshape((yg.size, xg.size))
    return xg, yg, V


def plot_map_grid_matplotlib(
    x: np.ndarray,
    y: np.ndarray,
    V: np.ndarray,
    *,
    log10: bool = True,
    ax: Optional[Any] = None,
    cmap: Optional[str] = None,
    title: Optional[str] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
) -> Any:
    """Plot a regular (x, y) grid produced by :func:`map_slice_grid_idw`.

    Parameters
    ----------
    x, y
        1-D grid coordinates.
    V
        2-D values of shape ``(ny, nx)``.
    log10
        If True, display ``log10(V)``.
    ax
        Axes to draw on. If None, create a new figure/axes.
    cmap
        Optional Matplotlib colormap name (default: Matplotlib default).
    title
        Optional plot title.
    ocean_color : str or None, optional
        Flat colour for ocean cells (default ``'lightgrey'``).
        Ocean cells are identified by ``ocean_value`` before log10.
        Set to None to let them follow the colormap.
    ocean_value : float, optional
        Resistivity (Ohm*m) marking ocean cells (default 0.3).

    Returns
    -------
    ax
        Matplotlib axes.
    """
    plt_ = _require_mpl()

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    V = np.asarray(V, dtype=float)

    # Mask ocean cells so they are rendered separately
    _ocean_2d: Optional[np.ndarray] = None
    if ocean_color is not None and ocean_value is not None:
        _ocean_2d = np.isclose(V, float(ocean_value), rtol=1e-6, atol=0.0)
        V = np.where(_ocean_2d, np.nan, V)

    Vp, label = _apply_log10(V, log10=log10)

    if ax is None:
        _, ax = plt_.subplots()

    import matplotlib.colors as mcolors  # local import
    _cmap_obj = plt_.get_cmap(cmap) if cmap else plt_.get_cmap()
    _cmap_obj = _cmap_obj.copy()
    if ocean_color is not None:
        _cmap_obj.set_bad(color=ocean_color)

    im = ax.pcolormesh(x, y, Vp, shading="auto", cmap=_cmap_obj)
    plt_.colorbar(im, ax=ax, label=label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    if title is not None:
        ax.set_title(title)
    return ax



def map_slice_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    *,
    z0: float,
    dz: float = 50.0,
    mode: Literal["scatter", "tri", "grid"] = "tri",
    log10: bool = True,
    ax: Optional[Any] = None,
    s: int = 8,
    mask_max_edge: Optional[float] = None,
    mask_max_area: Optional[float] = None,
    grid_nx: int = 301,
    grid_ny: int = 301,
    grid_k: int = 8,
    grid_power: float = 2.0,
    grid_pad: float = 0.0,
    grid_max_dist: Optional[float] = None,
    cmap: Optional[str] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
    mesh_lines: bool = False,
    mesh_lw: float = 0.3,
    mesh_color: str = "k",
) -> Any:
    """Plot an XY map slice from cell-centroid samples.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity, shape ``(nelem,)``.
    z0
        Target slice depth.
    dz
        Half-thickness of the depth window. Cells with centroid z in
        ``[z0 - dz, z0 + dz]`` are selected.
    mode
        Plot style:

        - ``"scatter"``: marker plot (fast, no connectivity).
        - ``"tri"``: Delaunay triangulation + ``tripcolor`` (patch-like).
        - ``"grid"``: regular grid via IDW + ``pcolormesh`` (requires SciPy).

    log10
        If True, colour by log10(resistivity).
    ax
        Matplotlib axes to plot into. If None, a new figure/axes is created.
    s
        Marker size for ``mode="scatter"``.
    mask_max_edge, mask_max_area
        Masking criteria for ``mode="tri"`` to avoid long triangles bridging gaps.
        See :func:`plot_points_matplotlib`.
    grid_nx, grid_ny, grid_k, grid_power, grid_pad, grid_max_dist
        Parameters for ``mode="grid"``. See :func:`map_slice_grid_idw`.
    cmap
        Optional Matplotlib colormap name.
    ocean_color : str or None, optional
        Flat colour for ocean cells (default ``'lightgrey'``).
        Forwarded to :func:`plot_points_matplotlib` or
        :func:`plot_map_grid_matplotlib`.  Set to None to use the colormap.
    ocean_value : float, optional
        Resistivity (Ohm*m) identifying ocean cells (default 0.3).

    Returns
    -------
    ax
        Matplotlib axes.

    Notes
    -----
    The input data are cell-centroid samples in a depth window. This is not a
    geometric slice through the tetrahedra; it is designed for quick inspection.
    """
    if mode in ("scatter", "tri"):
        x, y, rho = map_slice_points_from_cells(mesh, rho_elem, z0=z0, dz=dz)
        title = f"Map slice at z={z0} +/- {dz} ({mode})"
        ax = plot_points_matplotlib(
            x,
            y,
            rho,
            mode=("scatter" if mode == "scatter" else "tri"),
            log10=log10,
            ax=ax,
            s=s,
            mask_max_edge=mask_max_edge,
            mask_max_area=mask_max_area,
            title=title,
            xlabel="x",
            ylabel="y",
            invert_yaxis=False,
            ocean_color=ocean_color,
            ocean_value=ocean_value,
            mesh_lines=mesh_lines,
            mesh_lw=mesh_lw,
            mesh_color=mesh_color,
        )
        ax.set_aspect("equal")
        return ax

    if mode == "grid":
        xg, yg, V = map_slice_grid_idw(
            mesh,
            rho_elem,
            z0=z0,
            dz=dz,
            nx=grid_nx,
            ny=grid_ny,
            k=grid_k,
            power=grid_power,
            pad=grid_pad,
            max_dist=grid_max_dist,
        )
        title = f"Map slice at z={z0} +/- {dz} (IDW grid)"
        ax = plot_map_grid_matplotlib(
            xg, yg, V, log10=log10, ax=ax, cmap=cmap, title=title,
            ocean_color=ocean_color, ocean_value=ocean_value,
        )
        return ax

    raise ValueError(f"Unsupported mode: {mode!r}")


def map_slice_scatter_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    *,
    z0: float,
    dz: float = 50.0,
    log10: bool = True,
    ax: Optional[Any] = None,
    s: int = 8,
) -> Any:
    """Backward-compatible wrapper for map slice scatter.

    This calls :func:`map_slice_from_cells` with ``mode="scatter"``.
    """
    return map_slice_from_cells(
        mesh,
        rho_elem,
        z0=z0,
        dz=dz,
        mode="scatter",
        log10=log10,
        ax=ax,
        s=s,
    )




def curtain_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    polyline_xy: np.ndarray,
    *,
    width: float = 500.0,
    n_profile: int = 1001,
    mode: Literal["scatter", "tri", "grid"] = "tri",
    log10: bool = True,
    ax: Optional[Any] = None,
    s: int = 6,
    mask_max_edge: Optional[float] = None,
    mask_max_area: Optional[float] = None,
    grid_zmin: Optional[float] = None,
    grid_zmax: Optional[float] = None,
    grid_nz: int = 201,
    grid_ns: int = 501,
    grid_k: int = 8,
    grid_power: float = 2.0,
    grid_max_dist: Optional[float] = None,
    cmap: Optional[str] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
    mesh_lines: bool = False,
    mesh_lw: float = 0.3,
    mesh_color: str = "k",
) -> Any:
    """Plot a curtain section along a polyline from cell-centroid samples.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity, shape ``(nelem,)``.
    polyline_xy
        Profile polyline in XY, shape ``(m, 2)``.
    width
        Maximum lateral distance from profile (same units as x/y) for point sampling.
    n_profile
        Resampling density for mapping centroids to along-profile distance ``s``.
    mode
        Plot style:

        - ``"scatter"``: marker plot (no connectivity).
        - ``"tri"``: Delaunay triangulation in (s, z) + ``tripcolor`` (patch-like).
        - ``"grid"``: regular (s, z) grid via IDW + ``pcolormesh`` (requires SciPy).

    log10
        If True, colour by log10(resistivity).
    ax
        Matplotlib axes to plot into. If None, a new figure/axes is created.
    s
        Marker size for ``mode="scatter"``.
    mask_max_edge, mask_max_area
        Masking criteria for ``mode="tri"`` to avoid long triangles bridging gaps.
        In curtain coordinates, ``mask_max_edge`` is measured in the same units as
        ``s`` and ``z``.
    grid_zmin, grid_zmax
        Depth range for ``mode="grid"``. If omitted, it is inferred from the sampled
        point cloud.
    grid_nz, grid_ns, grid_k, grid_power, grid_max_dist
        Parameters for ``mode="grid"``. See :func:`curtain_grid_idw`.
    cmap
        Optional Matplotlib colormap name.
    ocean_color : str or None, optional
        Flat colour for ocean cells (default ``'lightgrey'``).
        Forwarded to :func:`plot_points_matplotlib` or
        :func:`plot_curtain_matplotlib`.  Set to None to use the colormap.
    ocean_value : float, optional
        Resistivity (Ohm*m) identifying ocean cells (default 0.3).

    Returns
    -------
    ax
        Matplotlib axes.

    Notes
    -----
    - ``mode="tri"`` produces the "coloured patches" look using triangulated points.
      It does not compute exact tetra/plane intersection polygons.
    - If your section has gaps, consider setting ``mask_max_edge`` (e.g. a few times
      the median point spacing in ``s``) to suppress bridging triangles.
    """
    if mode in ("scatter", "tri"):
        scoord, z, rho = curtain_points_from_cells(
            mesh,
            rho_elem,
            polyline_xy,
            width=width,
            n_profile=n_profile,
        )
        title = f"Curtain section (width <= {width}) ({mode})"
        ax = plot_points_matplotlib(
            scoord,
            z,
            rho,
            mode=("scatter" if mode == "scatter" else "tri"),
            log10=log10,
            ax=ax,
            s=s,
            mask_max_edge=mask_max_edge,
            mask_max_area=mask_max_area,
            title=title,
            xlabel="s (along profile)",
            ylabel="z",
            invert_yaxis=True,
            ocean_color=ocean_color,
            ocean_value=ocean_value,
            mesh_lines=mesh_lines,
            mesh_lw=mesh_lw,
            mesh_color=mesh_color,
        )
        return ax

    if mode == "grid":
        # Infer depth range if needed from sampled points (fast, avoids extra args).
        if grid_zmin is None or grid_zmax is None:
            scoord, z, rho = curtain_points_from_cells(
                mesh,
                rho_elem,
                polyline_xy,
                width=width,
                n_profile=n_profile,
            )
            if grid_zmin is None:
                grid_zmin = float(np.nanmin(z))
            if grid_zmax is None:
                grid_zmax = float(np.nanmax(z))

        s1, z1, V = curtain_grid_idw(
            mesh,
            rho_elem,
            polyline_xy,
            zmin=float(grid_zmin),
            zmax=float(grid_zmax),
            nz=grid_nz,
            ns=grid_ns,
            k=grid_k,
            power=grid_power,
            max_dist=grid_max_dist,
        )
        title = "Curtain slice (IDW grid)"
        ax = plot_curtain_matplotlib(
            s1, z1, V, log10=log10, ax=ax, cmap=cmap,
            ocean_color=ocean_color, ocean_value=ocean_value,
        )
        ax.set_title(title)
        return ax

    raise ValueError(f"Unsupported mode: {mode!r}")


def curtain_scatter_from_cells(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    polyline_xy: np.ndarray,
    *,
    width: float = 500.0,
    n_profile: int = 1001,
    log10: bool = True,
    ax: Optional[Any] = None,
    s: int = 6,
) -> Any:
    """Backward-compatible wrapper for curtain scatter.

    This calls :func:`curtain_from_cells` with ``mode="scatter"``.
    """
    return curtain_from_cells(
        mesh,
        rho_elem,
        polyline_xy,
        width=width,
        n_profile=n_profile,
        mode="scatter",
        log10=log10,
        ax=ax,
        s=s,
    )



def curtain_grid_idw(
    mesh: FemticMesh,
    rho_elem: np.ndarray,
    polyline_xy: np.ndarray,
    *,
    zmin: float,
    zmax: float,
    nz: int = 201,
    ns: int = 501,
    k: int = 8,
    power: float = 2.0,
    max_dist: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a regular (s, z) curtain grid using inverse-distance weighting.

    Parameters
    ----------
    mesh
        FEMTIC mesh.
    rho_elem
        Element-wise resistivity, shape ``(nelem,)``.
    polyline_xy
        Profile polyline in XY, shape ``(m, 2)``.
    zmin, zmax, nz, ns
        Curtain grid definition.
    k
        Number of nearest neighbours used for IDW.
    power
        IDW power.
    max_dist
        Optional maximum neighbour distance; if given, query points with all
        neighbours farther than this are set to NaN.

    Returns
    -------
    s
        1-D along-profile coordinates, shape ``(ns,)``.
    z
        1-D z coordinates, shape ``(nz,)``.
    V
        2-D array of sampled values, shape ``(nz, ns)``.

    Raises
    ------
    ImportError
        If SciPy is not available.
    """
    if cKDTree is None:  # pragma: no cover
        raise ImportError("scipy is required for IDW curtain grids (cKDTree).")

    rho_elem = np.asarray(rho_elem, dtype=float)
    ctr = element_centroids(mesh)
    ok = np.isfinite(rho_elem)
    pts = ctr[ok, :]
    vals = rho_elem[ok]

    prof_xy, s = sample_polyline(polyline_xy, n=ns)
    z = np.linspace(zmin, zmax, int(nz))

    X = np.repeat(prof_xy[:, 0][:, None], z.size, axis=1)
    Y = np.repeat(prof_xy[:, 1][:, None], z.size, axis=1)
    Z = np.repeat(z[None, :], prof_xy.shape[0], axis=0)
    Q = np.column_stack([X.ravel(order="C"), Y.ravel(order="C"), Z.ravel(order="C")])

    tree = cKDTree(pts)
    dist, idx = tree.query(Q, k=int(k))

    dist = np.asarray(dist, dtype=float)
    idx = np.asarray(idx, dtype=int)

    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    if max_dist is not None:
        mask_far = np.all(dist > float(max_dist), axis=1)
    else:
        mask_far = np.zeros(dist.shape[0], dtype=bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        w = 1.0 / np.maximum(dist, 1.0e-12) ** float(power)
    wsum = np.sum(w, axis=1)
    V = np.sum(w * vals[idx], axis=1) / np.maximum(wsum, 1.0e-30)
    V[mask_far] = np.nan

    V = V.reshape((ns, z.size)).T  # (nz, ns)
    return s, z, V


def plot_curtain_matplotlib(
    s: np.ndarray,
    z: np.ndarray,
    V: np.ndarray,
    *,
    log10: bool = True,
    ax: Optional[Any] = None,
    cmap: Optional[str] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
) -> Any:
    """Plot a regular curtain grid produced by :func:`curtain_grid_idw`.

    Parameters
    ----------
    s, z
        1-D grid coordinates.
    V
        2-D values of shape ``(nz, ns)``.
    log10
        If True, display ``log10(V)``.
    ax
        Axes to draw on. If None, create a new figure/axes.
    cmap
        Optional Matplotlib colormap name (default: Matplotlib default).
    ocean_color : str or None, optional
        Flat colour for ocean cells (default ``'lightgrey'``).
        Ocean cells are identified by ``ocean_value`` before log10.
        Set to None to let them follow the colormap.
    ocean_value : float, optional
        Resistivity (Ohm*m) marking ocean cells (default 0.3).

    Returns
    -------
    ax
        Matplotlib axes.
    """
    plt_ = _require_mpl()

    s = np.asarray(s, dtype=float)
    z = np.asarray(z, dtype=float)
    V = np.asarray(V, dtype=float)

    # Mask ocean cells before log10 so they render in ocean_color
    if ocean_color is not None and ocean_value is not None:
        _ocean_2d = np.isclose(V, float(ocean_value), rtol=1e-6, atol=0.0)
        V = np.where(_ocean_2d, np.nan, V)

    if log10:
        with np.errstate(divide="ignore", invalid="ignore"):
            Vp = np.log10(V)
        label = "log10(resistivity)"
    else:
        Vp = V
        label = "resistivity"

    if ax is None:
        _, ax = plt_.subplots()

    _cmap_obj = plt_.get_cmap(cmap) if cmap else plt_.get_cmap()
    _cmap_obj = _cmap_obj.copy()
    if ocean_color is not None:
        _cmap_obj.set_bad(color=ocean_color)

    im = ax.pcolormesh(s, z, Vp, shading="auto", cmap=_cmap_obj)
    plt_.colorbar(im, ax=ax, label=label)
    ax.set_xlabel("s (along profile)")
    ax.set_ylabel("z")
    ax.set_title("Curtain slice (IDW)")
    ax.invert_yaxis()
    return ax


# =============================================================================
# Optional NPZ wrappers (use femtic.py if present)
# =============================================================================

def npz_to_unstructured_grid(
    npz_path: Union[str, Path],
) -> "pv.UnstructuredGrid":
    """Load an NPZ model as a PyVista unstructured grid using femtic.py.

    Parameters
    ----------
    npz_path
        Path to NPZ produced by FEMTIC conversion tools.

    Returns
    -------
    grid
        PyVista grid.

    Raises
    ------
    ImportError
        If ``femtic.py`` cannot be imported or PyVista is unavailable.
    """
    if pv is None:  # pragma: no cover
        raise ImportError("pyvista is required for NPZ->grid conversion.")

    try:
        import femtic  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("Could not import femtic.py for NPZ helpers.") from e

    return femtic.npz_to_unstructured_grid(str(npz_path))


# =============================================================================
# RTO ensemble diagnostic plots
# =============================================================================

_MU0 = 4.0e-7 * np.pi          # H/m
_Z_SI_TO_MT = 1.0 / (_MU0 * 1.0e3)   # SI Ohm -> mV/km/nT

# ---------------------------------------------------------------------------
# Component classification for marker differentiation
# ---------------------------------------------------------------------------

#: Default marker symbols per component class.
#: Keys: ``'ii'`` (diagonal: xx, yy), ``'ij'`` (off-diagonal: xy, yx),
#: ``'inv'`` (invariants: det, bahr, ssq, ...).
#: Pass ``comp_markers=None`` to :func:`plot_data_ensemble` to disable markers.
DEFAULT_COMP_MARKERS: dict = {
    "ii":  "o",   # diagonal -- circles
    "ij":  "s",   # off-diagonal -- squares
    "inv": "^",   # invariants -- triangles-up
}

#: Default colour per impedance component in ``layout="site"`` of
#: :func:`plot_data_ensemble` (original and perturbed curve of a component share
#: it). Components not listed (invariants) take the Matplotlib colour cycle.
DEFAULT_COMP_COLORS: dict = {
    "xy": "tab:blue",
    "yx": "tab:red",
    "xx": "tab:green",
    "yy": "tab:orange",
}

# data key a panel type needs in the dicts of _observe_to_site_list
_PANEL_KEY = {"rho": "Z", "phase": "Z", "tipper": "T", "pt": "P"}
_PANEL_TITLE = {"rho": "apparent resistivity", "phase": "phase",
                "tipper": "tipper", "pt": "phase tensor"}

#: Default colour per impedance component in ``layout="site"`` of
#: :func:`plot_data_ensemble` (original and perturbed curve of a component share
#: it). Components not listed (invariants) take the Matplotlib colour cycle.
DEFAULT_COMP_COLORS: dict = {
    "xy": "tab:blue",
    "yx": "tab:red",
    "xx": "tab:green",
    "yy": "tab:orange",
}

# data key a panel type needs in the dicts of _observe_to_site_list
_PANEL_KEY = {"rho": "Z", "phase": "Z", "tipper": "T", "pt": "P"}
_PANEL_TITLE = {"rho": "apparent resistivity", "phase": "phase",
                "tipper": "tipper", "pt": "phase tensor"}

# Set of recognised diagonal component labels (lowercase).
_DIAG_COMPS = {"xx", "yy"}
# Set of recognised off-diagonal component labels (lowercase).
_OFFDIAG_COMPS = {"xy", "yx"}


def _comp_class(comp: str) -> str:
    """Return the class label (``'ii'``, ``'ij'``, or ``'inv'``) for *comp*.

    Parameters
    ----------
    comp : str
        Component name, e.g. ``'xx'``, ``'xy'``, ``'zx'``, ``'det'``.
        Comparison is case-insensitive.
    """
    c = comp.strip().lower()
    if c in _DIAG_COMPS:
        return "ii"
    if c in _OFFDIAG_COMPS:
        return "ij"
    return "inv"


def _observe_to_site_list(
    observe_path: Union[str, Path],
    fem_mod: Any,
) -> list:
    """Return a list of per-site dicts from a FEMTIC ``observe.dat`` file,
    ready for passing to ``data_viz.add_*`` plotters.

    Uses :func:`femtic.observe_to_site_viz_list` as the single authoritative
    reader so that apparent-resistivity computation uses the correct FEMTIC
    unit convention (Z in SI Ohm; ``rho_a = |Z|^2 / (mu0omega)``).

    The returned dicts contain ``Z`` scaled to MT field units (mV/km/nT) so
    that :func:`data_viz.datadict_to_plot_df` -- which assumes field-unit Z
    and applies ``rho = |Z|^2 x mu0 x 10^6 / omega`` -- produces the right answer.
    For VTF sites ``T`` is built from the raw data columns; for PT sites ``P``
    is built similarly.

    Parameters
    ----------
    observe_path : str or Path
        Path to ``observe.dat``.
    fem_mod : module
        The already-imported ``femtic`` module.

    Returns
    -------
    list of dict
        One dict per site.
    """
    # observe_to_site_viz_list returns Z in SI Ohm and pre-computed rhoa/phase_deg.
    raw_sites = fem_mod.observe_to_site_viz_list(
        observe_path,
        obs_type="MT",
        add_rhoa_phase=True,
        mc_n=0,            # skip MC errors for speed in diagnostic plots
    )

    result = []
    for s in raw_sites:
        d: dict = {
            "freq":    s["freq"],
            "obs_type": s["obs_type"],
            "name":    s.get("name", ""),
        }

        # Convert Z from SI Ohm to mV/km/nT so datadict_to_plot_df gives
        # correct rho_a values (it assumes field-unit Z).
        Z_si = np.asarray(s["Z"], dtype=np.complex128)   # (nfreq, 2, 2)
        d["Z"] = Z_si * _Z_SI_TO_MT

        Zerr = s.get("Zerr")
        if Zerr is not None:
            d["Z_err"] = np.asarray(Zerr, dtype=np.complex128) * _Z_SI_TO_MT

        result.append(d)

    # Also read VTF and PT sites via the raw parser (observe_to_site_viz_list
    # only returns MT sites in the current call above).
    parsed = fem_mod.read_observe_dat(str(observe_path))
    for s in fem_mod.sites_as_dict_list(parsed):
        obs = str(s.get("obs_type", "")).upper()
        if obs == "MT":
            continue   # already handled above
        if int(s.get("nfreq", 1)) == 0:
            continue   # dummy station (OWNER_ELEMENT -1 layout): no data
        d = {"freq": np.asarray(s["freq"], dtype=float), "obs_type": obs,
             "name": s.get("site_header_tokens", [""])[0]}
        raw = np.asarray(s["data"], dtype=float)
        err = np.asarray(s["error"], dtype=float)
        if obs == "VTF" and raw.shape[1] >= 4:
            T = np.empty((raw.shape[0], 2), dtype=np.complex128)
            T[:, 0] = raw[:, 0] + 1j * raw[:, 1]
            T[:, 1] = raw[:, 2] + 1j * raw[:, 3]
            Terr = np.empty_like(T)
            Terr[:, 0] = err[:, 0] + 1j * err[:, 1]
            Terr[:, 1] = err[:, 2] + 1j * err[:, 3]
            d["T"] = T
            d["T_err"] = Terr
        elif obs == "PT" and raw.shape[1] >= 4:
            d["P"] = raw[:, :4].reshape(-1, 2, 2)
            d["P_err"] = err[:, :4].reshape(-1, 2, 2)
        result.append(d)

    return result


def plot_data_ensemble(
    orig_file: Union[str, Path],
    ens_files: Sequence[Union[str, Path]],
    sample_indices: Sequence[int],
    *,
    what: Union[str, Sequence[str]] = "rho",
    comps: Union[str, Sequence[str]] = "xy,yx",
    show_errors: bool = False,
    show_errors_orig: Optional[bool] = None,
    show_errors_pert: Optional[bool] = None,
    error_style_orig: str = "shade",
    error_style_pert: str = "shade",
    n_sites: Optional[int] = None,
    alpha_orig: float = 1.0,
    alpha_pert: float = 0.6,
    comp_markers: Optional[dict] = None,
    markersize: float = 4.0,
    markevery: Optional[int] = None,
    perlims: Optional[Tuple[float, float]] = None,
    rholims: Optional[Tuple[float, float]] = None,
    phslims: Optional[Tuple[float, float]] = None,
    vtflims: Optional[Tuple[float, float]] = None,
    ptlims: Optional[Tuple[float, float]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    fig: Optional[Any] = None,
    axs: Optional[Any] = None,
    tick_fontsize: int = 8,
    label_fontsize: int = 9,
    phase_wrap_mode: str = "direct",
    phase_wrap_style: Optional[Union[dict, bool]] = None,
    phase_wrap_range: Tuple[float, float] = (-180.0, 180.0),
    layout: str = "sample",
    site_names: Optional[Sequence[Union[str, int]]] = None,
    site_seed: Optional[int] = None,
    comp_colors: Optional[dict] = None,
    out: bool = True,
) -> Tuple[Any, np.ndarray]:
    """Joint plot of original and perturbed MT data for a fixed list of samples.

    Produces a 2-D grid of axes: **rows** = ensemble members (one per entry in
    *sample_indices*); **columns** = plot panels (one per entry in *what*).
    Within each cell the original curves (solid) and the perturbed curves
    (dashed) for a randomly drawn subset of MT sites are overlaid on the same
    axes.

    With ``layout="site"`` the figure is organised by site instead: **rows**
    = MT sites, **columns** = panels, and every axes shows ONE site, its
    original data with errors (solid) and its perturbed data with errors
    (dashed, the same colour per component); with several *sample_indices* the
    perturbed curves of all samples are overlaid. Only sites that carry the
    data of the panels are candidates (``'rho'`` / ``'phase'``: MT
    impedances), so ``n_sites=3`` always gives 3 rows (fewer only if the file
    has fewer such sites), and a perturbed site is found by its station name.

    With ``layout="site"`` the figure is organised by site instead: **rows**
    = MT sites, **columns** = panels, and every axes shows ONE site, its
    original data with errors (solid) and its perturbed data with errors
    (dashed, the same colour per component); with several *sample_indices* the
    perturbed curves of all samples are overlaid. Only sites that carry the
    data of the panels are candidates (``'rho'`` / ``'phase'``: MT
    impedances), so ``n_sites=3`` always gives 3 rows (fewer only if the file
    has fewer such sites), and a perturbed site is found by its station name.

    Follows the ``data_viz`` philosophy: if *fig* / *axs* are provided they
    are used directly; otherwise a new figure is created.  ``(fig, axs)`` is
    always returned so the caller can annotate or save.

    Parameters
    ----------
    orig_file : str or Path
        Path to the reference ``observe.dat`` (template / original data).
    ens_files : sequence of str or Path
        Paths to the perturbed ``observe.dat`` files, one per ensemble member.
    sample_indices : sequence of int
        Indices into ``ens_files`` that should be plotted (e.g. ``[0, 3, 7]``).
    what : str or sequence of str, optional
        Which MT quantity (or quantities) to plot.  Each entry must be one of
        ``'rho'``, ``'phase'``, ``'tipper'``, ``'pt'``.  A plain string is
        treated as a single-panel request.  A list produces one column per
        entry, e.g. ``['rho', 'phase']`` gives a two-column layout with
        apparent resistivity on the left and phase on the right.
        Default is ``'rho'``.
    comps : str or sequence of str, optional
        Impedance components for ``'rho'`` / ``'phase'`` columns.
        A single string (e.g. ``'xy,yx'``) is used for every ``'rho'`` /
        ``'phase'`` column.  A sequence of the same length as *what* provides
        per-column control; use ``None`` or ``''`` for ``'tipper'`` /
        ``'pt'`` columns (the value is ignored for those plotters anyway).
        Default is ``'xy,yx'``.
    show_errors : bool, optional
        Shorthand for both ``show_errors_orig`` and ``show_errors_pert``.
        Default ``False``.
    show_errors_orig : bool or None, optional
        If ``True``, draw error envelopes on the **original** curves.
        Overrides ``show_errors``.  Default ``None`` (falls back to
        ``show_errors``).
    show_errors_pert : bool or None, optional
        If ``True``, draw error envelopes on the **perturbed** curves.
        Overrides ``show_errors``.  Default ``None``.
    error_style_orig : str, optional
        Error rendering for the **original** curves: ``'shade'`` (default),
        ``'bar'``, or ``'both'``.
    error_style_pert : str, optional
        Error rendering for the **perturbed** curves: ``'shade'`` (default),
        ``'bar'``, or ``'both'``.
    n_sites : int or None, optional
        Number of MT sites drawn (without replacement) per row.  The same
        random subset is used across all columns in a row.  ``None`` = all
        sites.  ``layout="sample"``: drawn from the flat list of all entries
        of the file (MT, VTF and PT), unseeded.  ``layout="site"``: the number
        of ROWS, drawn from the sites that have the data of the panels, with
        ``site_seed``.
    alpha_orig : float, optional
        Opacity for the **original** curves (default ``1.0``).
    alpha_pert : float, optional
        Opacity for the **perturbed** curves (default ``0.6``).
    comp_markers : dict or None, optional
        Marker symbols keyed by component class (``'ii'``, ``'ij'``,
        ``'inv'``).  ``None`` uses :data:`DEFAULT_COMP_MARKERS`; ``{}``
        disables markers.  Partial dicts are merged with the defaults.
    markersize : float, optional
        Marker size in points (default ``4.0``).
    markevery : int or None, optional
        Mark every *N*-th period; ``None`` = every period.
    perlims : (float, float) or None, optional
        Period-axis limits ``(T_min, T_max)`` in seconds applied to every
        panel via ``ax.set_xlim``.  ``None`` = Matplotlib auto-scaling.
    rholims : (float, float) or None, optional
        y-axis limits for ``'rho'`` panels (apparent resistivity, Ohm*m or
        log10(Ohm*m) depending on the plotter).  ``None`` = auto.
    phslims : (float, float) or None, optional
        y-axis limits for ``'phase'`` panels (degrees).  ``None`` = auto.
    vtflims : (float, float) or None, optional
        y-axis limits for ``'tipper'`` panels.  ``None`` = auto.
    ptlims : (float, float) or None, optional
        y-axis limits for ``'pt'`` panels.  ``None`` = auto.
    figsize : (float, float) or None, optional
        Figure size.  Auto-sized if ``None``:
        width ~ 5 x n_panels, height ~ 3 x n_samples.
    fig : matplotlib.figure.Figure or None, optional
        Pre-existing figure.  If ``None`` a new one is created.
    axs : array-like of Axes or None, optional
        Pre-allocated axes of shape ``(n_samples, n_panels)`` (or ravelled
        equivalent).  If ``None``, subplots are created automatically.
    tick_fontsize : int, optional
        Font size for axis tick labels.  Default ``8``.
    label_fontsize : int, optional
        Font size for panel titles and legends.  Default ``9``.
    phase_wrap_mode : {"direct", "short", "off"}, optional
        ``'phase'`` panels only.  A phase curve that leaves the +-180 deg
        window (a jump of more than half the window between two periods) is
        interrupted there and the two points are joined by a separate line:
        ``"direct"`` (default) a straight line between the two points,
        ``"short"`` the short way through the window edge, ``"off"`` no
        handling (as before).  See :func:`data_viz.add_phase`.
    phase_wrap_style : dict or bool or None, optional
        Matplotlib line properties of that connection, merged over
        ``data_viz.PHASE_WRAP_STYLE`` (dotted); colour, width and opacity of
        the curve are inherited.  ``None`` = the default style, ``False`` =
        gap only, no connection.
    phase_wrap_range : (float, float), optional
        The phase window, default ``(-180, 180)``.
    layout : {"sample", "site"}, optional
        ``"sample"`` (default): one row per sample, the chosen sites overlaid
        in one axes (the figure of earlier versions, unchanged). ``"site"``:
        one row per site, one site per axes; see above. Added 2026-12-03.
    site_names : sequence of str or int, optional
        ``layout="site"`` only: the stations to show, by name (first token of
        the station line of the MT block), in this order; overrides
        *n_sites*. ``ValueError`` if a name is not in the original file.
        Use :func:`select_data_sites` to choose once for many figures.
    site_seed : int or None, optional
        ``layout="site"`` only: seed of the draw of *n_sites* sites;
        ``None`` = a different choice per call.
    comp_colors : dict or None, optional
        ``layout="site"`` only: colour per component, merged over
        :data:`DEFAULT_COMP_COLORS` (xy blue, yx red, xx green, yy orange).
        Original and perturbed curve of a component share the colour, and so
        does its error band or bar.
    out : bool, optional
        Print progress messages.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axs : numpy.ndarray of matplotlib.axes.Axes
        Shape ``(n_samples, n_panels)`` (``layout="site"``: ``(n_sites,
        n_panels)``, rows in the order of *site_names* / the file).  When
        *what* is a single string the shape is ``(n_samples, 1)`` -- index
        with ``axs[:, 0]`` if you need the 1-D array of rows.

    Notes
    -----
    **Component markers** are applied post-hoc (snapshot ``ax.lines`` before
    each plotter call, patch the new ``Line2D`` objects after) to avoid a
    ``TypeError`` from any hardcoded ``marker=`` argument inside ``data_viz``.

    **Error styles** ``'bar'`` / ``'both'`` require the ``data_viz`` plotter
    to accept an ``error_style`` kwarg; otherwise falls back to ``'shade'``
    with a one-time ``warnings.warn``. The ``data_viz`` plotters have none, so
    in ``layout="sample"`` these styles always give ``'shade'``. In
    ``layout="site"`` the bars are drawn here (``'rho'`` and ``'phase'``
    panels, +-1 sigma of the impedance errors, every ``markevery``-th period);
    ``'tipper'`` / ``'pt'`` panels show ``'shade'``.

    Data files are read via :func:`femtic.observe_to_site_viz_list` (through
    ``_observe_to_site_list``).  FEMTIC stores Z in SI Ohm; the helper converts
    to mV/km/nT before passing to ``data_viz.datadict_to_plot_df``.
    """
    _lay = str(layout).lower()
    if _lay not in ("sample", "site"):
        raise ValueError(
            f"plot_data_ensemble: layout must be 'sample' or 'site', got {layout!r}.")
    if _lay == "site":
        return _plot_data_by_site(
            orig_file, ens_files, sample_indices,
            what=what, comps=comps, show_errors=show_errors,
            show_errors_orig=show_errors_orig, show_errors_pert=show_errors_pert,
            error_style_orig=error_style_orig, error_style_pert=error_style_pert,
            n_sites=n_sites, site_names=site_names, site_seed=site_seed,
            alpha_orig=alpha_orig, alpha_pert=alpha_pert,
            comp_markers=comp_markers, comp_colors=comp_colors,
            markersize=markersize, markevery=markevery,
            perlims=perlims, rholims=rholims, phslims=phslims,
            vtflims=vtflims, ptlims=ptlims, figsize=figsize, fig=fig, axs=axs,
            tick_fontsize=tick_fontsize, label_fontsize=label_fontsize,
            phase_wrap_mode=phase_wrap_mode, phase_wrap_style=phase_wrap_style,
            phase_wrap_range=phase_wrap_range, out=out)
    if site_names is not None or site_seed is not None or comp_colors is not None:
        raise ValueError(
            "plot_data_ensemble: site_names, site_seed and comp_colors belong "
            "to layout='site'.")

    plt_ = _require_mpl()

    try:
        import femtic as fem  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("femtic.py is required for plot_data_ensemble.") from e

    try:
        import data_viz  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("data_viz.py is required for plot_data_ensemble.") from e

    _plotter_map = {
        "rho":    data_viz.add_rho,
        "phase":  data_viz.add_phase,
        "tipper": data_viz.add_tipper,
        "pt":     data_viz.add_pt,
    }

    # phase wraps: keywords of add_phase only (the other plotters would pass
    # them on to Matplotlib and fail)
    if str(phase_wrap_mode).lower() not in ("direct", "short", "off"):
        raise ValueError(
            "plot_data_ensemble: phase_wrap_mode must be 'direct', 'short' or "
            f"'off', got {phase_wrap_mode!r}.")
    _wrap_kw = dict(wrap_mode=str(phase_wrap_mode).lower(),
                    wrap_style=phase_wrap_style,
                    wrap_range=tuple(phase_wrap_range))
    _wrap_gid = getattr(data_viz, "PHASE_WRAP_GID", None)

    # ------------------------------------------------------------------
    # Normalise 'what' -> list of panel names; validate each entry.
    # ------------------------------------------------------------------
    if isinstance(what, str):
        what_list = [what]
    else:
        what_list = list(what)
    for w in what_list:
        if str(w).lower() not in _plotter_map:
            raise ValueError(
                f"plot_data_ensemble: unknown panel type {w!r}. "
                f"Choose from {list(_plotter_map)}."
            )
    n_panels = len(what_list)

    # ------------------------------------------------------------------
    # Normalise 'comps' -> list of length n_panels.
    # For tipper/pt entries the value is ignored but must be present.
    # ------------------------------------------------------------------
    _needs_comps = {"rho", "phase"}
    if isinstance(comps, str):
        comps_list = [comps] * n_panels
    else:
        comps_list = list(comps)
        if len(comps_list) != n_panels:
            raise ValueError(
                f"plot_data_ensemble: 'comps' has {len(comps_list)} entries "
                f"but 'what' has {n_panels}."
            )

    n_samples = len(sample_indices)
    if n_samples == 0:
        raise ValueError("plot_data_ensemble: sample_indices is empty.")

    # ------------------------------------------------------------------
    # Figure / axes setup.
    # axs_arr shape: (n_samples, n_panels)
    # ------------------------------------------------------------------
    if figsize is None:
        figsize = (5 * n_panels, 3 * n_samples)

    if fig is None or axs is None:
        fig, _axs = plt_.subplots(
            n_samples, n_panels,
            figsize=figsize,
            squeeze=False,
        )
        axs_arr = _axs                       # shape (n_samples, n_panels)
    else:
        axs_arr = np.asarray(axs).reshape(n_samples, n_panels)

    # ------------------------------------------------------------------
    # Shared flags.
    # ------------------------------------------------------------------
    _show_orig = show_errors if show_errors_orig is None else show_errors_orig
    _show_pert = show_errors if show_errors_pert is None else show_errors_pert

    _valid_styles = {"shade", "bar", "both"}
    _style_orig = error_style_orig if error_style_orig in _valid_styles else "shade"
    _style_pert = error_style_pert if error_style_pert in _valid_styles else "shade"

    # ------------------------------------------------------------------
    # Marker dict resolution.
    # ------------------------------------------------------------------
    _use_markers = True
    if comp_markers is None:
        _markers = dict(DEFAULT_COMP_MARKERS)
    elif len(comp_markers) == 0:
        _use_markers = False
        _markers = {}
    else:
        _markers = {**DEFAULT_COMP_MARKERS, **comp_markers}

    # ------------------------------------------------------------------
    # Per-panel component lists (empty list -> tipper/pt, no per-comp loop).
    # ------------------------------------------------------------------
    _panel_comp_lists = []
    for w, c in zip(what_list, comps_list):
        if str(w).lower() in _needs_comps and c:
            _panel_comp_lists.append([s.strip() for s in c.split(",")])
        else:
            _panel_comp_lists.append([])

    # ------------------------------------------------------------------
    # Per-panel y-axis limit lookup.
    # Maps panel type -> the caller-supplied limit (or None = auto).
    # ------------------------------------------------------------------
    _ylim_map = {
        "rho":    rholims,
        "phase":  phslims,
        "tipper": vtflims,
        "pt":     ptlims,
    }

    # ------------------------------------------------------------------
    # error_style probe (once per panel plotter, shared warning state).
    # ------------------------------------------------------------------
    _es_warned: dict = {}   # plotter_name -> bool

    def _error_style_kw(plotter: Any, style: str) -> dict:
        if style == "shade":
            return {}
        pname = getattr(plotter, "__name__", str(plotter))
        try:
            import inspect as _insp
            if "error_style" in _insp.signature(plotter).parameters:
                return {"error_style": style}
            if not _es_warned.get(pname, False):
                import warnings
                warnings.warn(
                    f"data_viz.{pname} does not accept 'error_style'; "
                    f"falling back to 'shade'.",
                    stacklevel=5,
                )
                _es_warned[pname] = True
        except Exception:
            pass
        return {}

    # ------------------------------------------------------------------
    # Post-hoc marker helpers.
    # ------------------------------------------------------------------
    def _apply_markers(ax: Any, lines_before: list, marker: str) -> None:
        for line in ax.lines:
            if line not in lines_before:
                if _wrap_gid is not None and line.get_gid() == _wrap_gid:
                    continue            # connection of a phase wrap: no marker
                line.set_marker(marker)
                line.set_markersize(markersize)
                if markevery is not None:
                    line.set_markevery(markevery)

    def _marker_for(comp: str) -> str:
        if not _use_markers:
            return "none"
        return _markers.get(_comp_class(comp), "none")

    # ------------------------------------------------------------------
    # Helper: plot one panel (one (sample_row, panel_col) cell).
    # ------------------------------------------------------------------
    def _plot_panel(
        ax: Any,
        plotter: Any,
        comp_list: list,
        sites: list,
        site_idx: list,
        show_err: bool,
        style: str,
        alpha: float,
        linestyle: str,
        add_to_legend: bool,        # True only for the original curves
        legend_done: set,
        plot_kw: Optional[dict] = None,   # extra keywords of the plotter
    ) -> None:
        """Draw all sites onto *ax* for one panel."""
        plot_kw = dict(plot_kw or {})

        def _need_legend(key: str) -> bool:
            if not add_to_legend or key in legend_done:
                return False
            legend_done.add(key)
            return True

        es_kw = _error_style_kw(plotter, style)

        if comp_list:
            for si in site_idx:
                if si >= len(sites):
                    continue
                site = sites[si]
                for comp in comp_list:
                    lb = list(ax.lines)
                    plotter(site, ax=ax, show_errors=show_err,
                            legend=_need_legend(comp),
                            alpha=alpha, linestyle=linestyle,
                            comps=comp, **es_kw, **plot_kw)
                    _apply_markers(ax, lb, _marker_for(comp))
        else:
            # tipper / pt: one call per site
            for si in site_idx:
                if si >= len(sites):
                    continue
                site = sites[si]
                lb = list(ax.lines)
                plotter(site, ax=ax, show_errors=show_err,
                        legend=_need_legend("_panel_"),
                        alpha=alpha, linestyle=linestyle, **es_kw, **plot_kw)
                _apply_markers(ax, lb, _marker_for("inv"))

    # ------------------------------------------------------------------
    # Read original sites once (shared across all rows and columns).
    # ------------------------------------------------------------------
    orig_sites = _observe_to_site_list(orig_file, fem)
    if out:
        print(f"plot_data_ensemble: original read from {orig_file} "
              f"({len(orig_sites)} sites)")

    _rng = np.random.default_rng()
    n_total = len(orig_sites)
    if n_sites is not None and n_total > 0:
        _n = min(n_sites, n_total)
        _site_idx = sorted(_rng.choice(n_total, size=_n, replace=False).tolist())
    else:
        _site_idx = list(range(n_total))

    # ------------------------------------------------------------------
    # Main loop: rows = samples, columns = panels.
    # ------------------------------------------------------------------
    for row, idx in enumerate(sample_indices):

        # Read perturbed sites once per row (shared across columns).
        pert_sites = _observe_to_site_list(ens_files[idx], fem)

        for col, (w, plotter) in enumerate(
            zip(what_list, [_plotter_map[str(w).lower()] for w in what_list])
        ):
            ax = axs_arr[row, col]
            comp_list = _panel_comp_lists[col]
            _legend_done: set = set()
            _pkw = _wrap_kw if str(w).lower() == "phase" else None

            # original curves (solid, alpha_orig)
            _plot_panel(ax, plotter, comp_list,
                        orig_sites, _site_idx,
                        _show_orig, _style_orig, alpha_orig,
                        linestyle="-",
                        add_to_legend=True,
                        legend_done=_legend_done, plot_kw=_pkw)

            # perturbed curves (dashed, alpha_pert, no legend entries)
            _plot_panel(ax, plotter, comp_list,
                        pert_sites, _site_idx,
                        _show_pert, _style_pert, alpha_pert,
                        linestyle="--",
                        add_to_legend=False,
                        legend_done=_legend_done, plot_kw=_pkw)

            # Deduplicated legend (removes duplicates from internal calls).
            handles, labels = ax.get_legend_handles_labels()
            seen: dict = {}
            for h, l in zip(handles, labels):
                if l not in seen:
                    seen[l] = h
            if seen:
                ax.legend(seen.values(), seen.keys(), fontsize=tick_fontsize)

            # Axis limits -- applied post-hoc so plotters can't override them.
            if perlims is not None:
                ax.set_xlim(perlims)
            _yl = _ylim_map.get(str(w).lower())
            if _yl is not None:
                ax.set_ylim(_yl)

            # Column header on first row only.
            if row == 0:
                ax.set_title(f"{w.capitalize()} -- sample {idx}", fontsize=label_fontsize)
            else:
                ax.set_title(f"Sample {idx}", fontsize=label_fontsize)

        if out:
            print(f"  sample {idx} done ({len(_site_idx)} sites, "
                  f"{n_panels} panel(s))")

    fig.tight_layout()
    return fig, axs_arr


def _select_sites(
    sites: list,
    what_list: Sequence[str],
    n_sites: Optional[int],
    site_names: Optional[Sequence[Union[str, int]]],
    seed: Optional[int],
    out: bool = False,
) -> list:
    """Site names for the rows of ``layout="site"`` (see select_data_sites)."""
    keys = [_PANEL_KEY[str(w).lower()] for w in what_list]
    per_key: dict = {}
    for k in dict.fromkeys(keys):
        per_key[k] = list(dict.fromkeys(
            str(s.get("name", "")) for s in sites if k in s))
    first = per_key[keys[0]]
    both = [nm for nm in first if all(nm in per_key[k] for k in per_key)]
    pool = both if both else first
    if out and not both and len(per_key) > 1:
        print("  sites: no station name carries the data of all panels "
              f"({', '.join(sorted(per_key))}); the rows are taken from the "
              f"first panel type, the other panels stay empty where the name "
              f"is missing.")

    if site_names is not None:
        names = [str(n) for n in site_names]
        if not names:
            raise ValueError("site_names is empty.")
        known = set(nm for lst in per_key.values() for nm in lst)
        missing = [n for n in names if n not in known]
        if missing:
            avail = sorted(known, key=lambda s: (len(s), s))
            more = " ..." if len(avail) > 30 else ""
            raise ValueError(
                f"site_names {missing} not found in the original data "
                f"(panels {list(what_list)}); available: {avail[:30]}{more}.")
        return names

    if not pool:
        raise ValueError(
            f"no site with the data of the panels {list(what_list)} in the "
            f"original file.")
    if n_sites is None or int(n_sites) >= len(pool):
        chosen = list(pool)
    else:
        if int(n_sites) < 1:
            raise ValueError(f"n_sites must be >= 1 or None, got {n_sites!r}.")
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(pool), size=int(n_sites),
                                replace=False).tolist())
        chosen = [pool[i] for i in idx]
    if out:
        print(f"  sites ({len(chosen)} of {len(pool)}): {', '.join(chosen)}")
    return chosen


def select_data_sites(
    orig_file: Union[str, Path],
    what: Union[str, Sequence[str]] = "rho",
    *,
    n_sites: Optional[int] = None,
    site_names: Optional[Sequence[Union[str, int]]] = None,
    seed: Optional[int] = None,
    out: bool = False,
) -> list:
    """Choose the MT sites for the data figures, once, from the original file.

    The same rule as ``plot_data_ensemble(..., layout="site")``: only sites that
    carry the data of the panels in *what* (``'rho'`` / ``'phase'`` need MT
    impedances, ``'tipper'`` a VTF block, ``'pt'`` a PT block) are candidates,
    and a station name present in all panel types is preferred. Call it once
    and pass the result as ``site_names`` to every figure, so that all
    members show the same sites.

    Parameters
    ----------
    orig_file : str or Path
        The original ``observe.dat``.
    what : str or sequence of str
        Panel types, as in :func:`plot_data_ensemble`.
    n_sites : int or None
        Number of sites drawn (without replacement) from the candidates, in
        file order; ``None`` or more than available = all candidates.
    site_names : sequence of str or int, optional
        Explicit station names (first token of the station line); overrides
        *n_sites*. ``ValueError`` if one is not in the file.
    seed : int or None
        Seed of the draw; ``None`` = fresh entropy (a different choice per
        call, so choose once and reuse the result).
    out : bool
        Print the choice.

    Returns
    -------
    list of str
        Station names, one per row.
    """
    try:
        import femtic as fem  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("femtic.py is required for select_data_sites.") from e
    what_list = [what] if isinstance(what, str) else list(what)
    for w in what_list:
        if str(w).lower() not in _PANEL_KEY:
            raise ValueError(f"select_data_sites: unknown panel type {w!r}. "
                             f"Choose from {list(_PANEL_KEY)}.")
    sites = _observe_to_site_list(orig_file, fem)
    return _select_sites(sites, what_list, n_sites, site_names, seed, out)


def _plot_data_by_site(
    orig_file, ens_files, sample_indices, *,
    what, comps, show_errors, show_errors_orig, show_errors_pert,
    error_style_orig, error_style_pert, n_sites, site_names, site_seed,
    alpha_orig, alpha_pert, comp_markers, comp_colors, markersize, markevery,
    perlims, rholims, phslims, vtflims, ptlims, figsize, fig, axs,
    tick_fontsize, label_fontsize, phase_wrap_mode, phase_wrap_style,
    phase_wrap_range, out,
):
    """``layout="site"`` of :func:`plot_data_ensemble` (one row per site)."""
    import warnings
    plt_ = _require_mpl()
    from matplotlib.lines import Line2D
    try:
        import femtic as fem  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("femtic.py is required for plot_data_ensemble.") from e
    try:
        import data_viz  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("data_viz.py is required for plot_data_ensemble.") from e

    _plotter_map = {"rho": data_viz.add_rho, "phase": data_viz.add_phase,
                    "tipper": data_viz.add_tipper, "pt": data_viz.add_pt}
    if str(phase_wrap_mode).lower() not in ("direct", "short", "off"):
        raise ValueError(
            "plot_data_ensemble: phase_wrap_mode must be 'direct', 'short' or "
            f"'off', got {phase_wrap_mode!r}.")
    _wrap_kw = dict(wrap_mode=str(phase_wrap_mode).lower(),
                    wrap_style=phase_wrap_style,
                    wrap_range=tuple(phase_wrap_range))
    _wrap_gid = getattr(data_viz, "PHASE_WRAP_GID", None)

    what_list = [what] if isinstance(what, str) else list(what)
    for w in what_list:
        if str(w).lower() not in _plotter_map:
            raise ValueError(
                f"plot_data_ensemble: unknown panel type {w!r}. "
                f"Choose from {list(_plotter_map)}.")
    what_list = [str(w).lower() for w in what_list]
    n_panels = len(what_list)
    if isinstance(comps, str):
        comps_list = [comps] * n_panels
    else:
        comps_list = list(comps)
        if len(comps_list) != n_panels:
            raise ValueError(
                f"plot_data_ensemble: 'comps' has {len(comps_list)} entries "
                f"but 'what' has {n_panels}.")
    panel_comps = []
    for w, c in zip(what_list, comps_list):
        if w in ("rho", "phase") and c:
            panel_comps.append([s.strip() for s in c.split(",") if s.strip()])
        else:
            panel_comps.append([])

    n_samples = len(sample_indices)
    if n_samples == 0:
        raise ValueError("plot_data_ensemble: sample_indices is empty.")

    _show_orig = show_errors if show_errors_orig is None else show_errors_orig
    _show_pert = show_errors if show_errors_pert is None else show_errors_pert
    _valid = ("shade", "bar", "both")
    _style_orig = error_style_orig if error_style_orig in _valid else "shade"
    _style_pert = error_style_pert if error_style_pert in _valid else "shade"

    _use_markers = True
    if comp_markers is None:
        _markers = dict(DEFAULT_COMP_MARKERS)
    elif len(comp_markers) == 0:
        _use_markers, _markers = False, {}
    else:
        _markers = {**DEFAULT_COMP_MARKERS, **comp_markers}
    _colors = {**DEFAULT_COMP_COLORS,
               **{str(k).lower(): v for k, v in (comp_colors or {}).items()}}
    _ylim = {"rho": rholims, "phase": phslims, "tipper": vtflims, "pt": ptlims}

    # ---- the data: sites by (data key, name) --------------------------------
    def _table(sites):
        tab: dict = {}
        for s in sites:
            for k in ("Z", "T", "P"):
                if k in s:
                    tab.setdefault(k, {}).setdefault(str(s.get("name", "")), s)
        return tab

    orig_sites = _observe_to_site_list(orig_file, fem)
    if out:
        print(f"plot_data_ensemble (layout 'site'): original read from "
              f"{orig_file} ({len(orig_sites)} sites)")
    rows = _select_sites(orig_sites, what_list, n_sites, site_names,
                         site_seed, out)
    orig_tab = _table(orig_sites)
    pert_tabs = [_table(_observe_to_site_list(ens_files[i], fem))
                 for i in sample_indices]
    n_rows = len(rows)

    # ---- figure -------------------------------------------------------------
    if figsize is None:
        figsize = (5 * n_panels, 3 * n_rows)
    if fig is None or axs is None:
        fig, _axs = plt_.subplots(n_rows, n_panels, figsize=figsize,
                                  squeeze=False)
        axs_arr = _axs
    else:
        axs_arr = np.asarray(axs)
        if axs_arr.size != n_rows * n_panels:
            raise ValueError(
                f"plot_data_ensemble: axs has {axs_arr.size} axes, layout "
                f"'site' needs {n_rows} (sites) x {n_panels} (panels).")
        axs_arr = axs_arr.reshape(n_rows, n_panels)

    # ---- helpers ------------------------------------------------------------
    _warned: set = set()

    def _warn_once(key, msg):
        if key not in _warned:
            _warned.add(key)
            warnings.warn(msg, stacklevel=4)

    def _marker_for(comp):
        return _markers.get(_comp_class(comp), "none") if _use_markers else "none"

    def _new_lines(ax, before):
        return [ln for ln in ax.lines if ln not in before
                and not (_wrap_gid is not None and ln.get_gid() == _wrap_gid)]

    def _bars(ax, w, site, comp, colour, alpha):
        """Error bars (rho / phase panels) from the 1-sigma errors of Z."""
        df = data_viz.datadict_to_plot_df(site)
        ycol = ("rho_" if w == "rho" else "phi_") + comp.lower()
        ecol = ycol + "_err"
        if ycol not in df.columns or ecol not in df.columns:
            return
        x = df["period"].to_numpy(float)
        y = df[ycol].to_numpy(float)
        e = np.abs(df[ecol].to_numpy(float))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0.0)
        if not ok.any():
            return
        x, y, e = x[ok], y[ok], e[ok]
        lo = np.minimum(e, 0.999 * y) if w == "rho" else e   # stay > 0 on log y
        kw = {}
        if isinstance(markevery, (int, np.integer)) and markevery > 1:
            kw["errorevery"] = int(markevery)
        ax.errorbar(x, y, yerr=[lo, e], fmt="none", color=colour,
                    ecolor=colour, elinewidth=0.9, capsize=2.0,
                    alpha=min(1.0, alpha + 0.3), **kw)

    def _draw_cell(ax, col, site, show_err, style, alpha, ls, collect):
        w = what_list[col]
        plotter = _plotter_map[w]
        pkw = dict(_wrap_kw) if w == "phase" else {}
        use_shade = bool(show_err) and style in ("shade", "both")
        use_bar = bool(show_err) and style in ("bar", "both")
        if use_bar and w not in ("rho", "phase"):
            _warn_once("bar_" + w, f"plot_data_ensemble: error_style 'bar' / "
                       f"'both' is available for 'rho' and 'phase' panels; the "
                       f"{w!r} panel shows 'shade'.")
            use_bar, use_shade = False, True
        comp_list = panel_comps[col]
        if comp_list:
            for comp in comp_list:
                lb, lc = list(ax.lines), list(ax.collections)
                kw = dict(pkw)
                c0 = _colors.get(comp.lower())
                if c0 is not None:
                    kw["color"] = c0
                plotter(site, ax=ax, show_errors=use_shade, legend=False,
                        alpha=alpha, linestyle=ls, comps=comp, **kw)
                new = _new_lines(ax, lb)
                colour = new[0].get_color() if new else c0
                for cl in ax.collections:          # band = colour of its curve
                    if cl not in lc and colour is not None:
                        cl.set_facecolor(colour)
                for ln in new:
                    ln.set_marker(_marker_for(comp))
                    ln.set_markersize(markersize)
                    if markevery is not None:
                        ln.set_markevery(markevery)
                if use_bar and colour is not None:
                    _bars(ax, w, site, comp, colour, alpha)
                if collect is not None and new:
                    collect.append(new[0])
        else:
            lb = list(ax.lines)
            plotter(site, ax=ax, show_errors=use_shade, legend=False,
                    alpha=alpha, linestyle=ls)
            new = _new_lines(ax, lb)
            for ln in new:
                ln.set_marker(_marker_for("inv"))
                ln.set_markersize(markersize)
                if markevery is not None:
                    ln.set_markevery(markevery)
            if collect is not None:
                collect.extend(new)

    # ---- main loop: rows = sites, columns = panels ----------------------------
    for r, nm in enumerate(rows):
        for c, w in enumerate(what_list):
            ax = axs_arr[r, c]
            key = _PANEL_KEY[w]
            ax.set_title(f"site {nm} -- {_PANEL_TITLE[w]}", fontsize=label_fontsize)
            so = orig_tab.get(key, {}).get(nm)
            if so is None:
                ax.text(0.5, 0.5, f"no {w} data for site {nm}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=label_fontsize)
                continue
            handles: list = []
            ax.set_prop_cycle(None)
            _draw_cell(ax, c, so, _show_orig, _style_orig, alpha_orig, "-",
                       handles)
            n_pert = 0
            for j, tab in enumerate(pert_tabs):
                sp = tab.get(key, {}).get(nm)
                if sp is None:
                    _warn_once(("pert", sample_indices[j], key, nm),
                               f"plot_data_ensemble: site {nm!r} has no "
                               f"{w} data in sample {sample_indices[j]}.")
                    continue
                ax.set_prop_cycle(None)      # same colours as the original
                _draw_cell(ax, c, sp, _show_pert, _style_pert, alpha_pert,
                           "--", None)
                n_pert += 1

            hs = [h for h in handles if not str(h.get_label()).startswith("_")]
            sig = " +/- 1 sigma"
            hs.append(Line2D([0], [0], color="0.25", ls="-", lw=1.2,
                             label="original" + (sig if _show_orig else "")))
            hs.append(Line2D([0], [0], color="0.25", ls="--", lw=1.2,
                             label=("perturbed" if n_pert <= 1
                                    else f"perturbed ({n_pert} samples)")
                             + (sig if _show_pert else "")))
            ax.legend(handles=hs, fontsize=tick_fontsize)
            ax.tick_params(labelsize=tick_fontsize)

            if ax.xaxis_inverted():     # period increases to the right
                ax.invert_xaxis()
            if perlims is not None:
                ax.set_xlim(perlims)
            if _ylim.get(w) is not None:
                ax.set_ylim(_ylim[w])

    _si = [str(i) for i in sample_indices]
    _txt = ("sample " + _si[0]) if len(_si) == 1 else (
        "samples " + ", ".join(_si[:8]) + (" ..." if len(_si) > 8 else ""))
    _h = float(fig.get_figheight())       # keep a fixed gap (inch) for the title
    fig.suptitle(f"{_txt}: original (solid) and perturbed (dashed) data",
                 fontsize=label_fontsize + 1, y=1.0 - 0.1 / _h, va="top")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.55 / _h))
    if out:
        print(f"  {_txt} done ({n_rows} sites, {n_panels} panel(s))")
    return fig, axs_arr


def _select_sites(
    sites: list,
    what_list: Sequence[str],
    n_sites: Optional[int],
    site_names: Optional[Sequence[Union[str, int]]],
    seed: Optional[int],
    out: bool = False,
) -> list:
    """Site names for the rows of ``layout="site"`` (see select_data_sites)."""
    keys = [_PANEL_KEY[str(w).lower()] for w in what_list]
    per_key: dict = {}
    for k in dict.fromkeys(keys):
        per_key[k] = list(dict.fromkeys(
            str(s.get("name", "")) for s in sites if k in s))
    first = per_key[keys[0]]
    both = [nm for nm in first if all(nm in per_key[k] for k in per_key)]
    pool = both if both else first
    if out and not both and len(per_key) > 1:
        print("  sites: no station name carries the data of all panels "
              f"({', '.join(sorted(per_key))}); the rows are taken from the "
              f"first panel type, the other panels stay empty where the name "
              f"is missing.")

    if site_names is not None:
        names = [str(n) for n in site_names]
        if not names:
            raise ValueError("site_names is empty.")
        known = set(nm for lst in per_key.values() for nm in lst)
        missing = [n for n in names if n not in known]
        if missing:
            avail = sorted(known, key=lambda s: (len(s), s))
            more = " ..." if len(avail) > 30 else ""
            raise ValueError(
                f"site_names {missing} not found in the original data "
                f"(panels {list(what_list)}); available: {avail[:30]}{more}.")
        return names

    if not pool:
        raise ValueError(
            f"no site with the data of the panels {list(what_list)} in the "
            f"original file.")
    if n_sites is None or int(n_sites) >= len(pool):
        chosen = list(pool)
    else:
        if int(n_sites) < 1:
            raise ValueError(f"n_sites must be >= 1 or None, got {n_sites!r}.")
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(pool), size=int(n_sites),
                                replace=False).tolist())
        chosen = [pool[i] for i in idx]
    if out:
        print(f"  sites ({len(chosen)} of {len(pool)}): {', '.join(chosen)}")
    return chosen


def select_data_sites(
    orig_file: Union[str, Path],
    what: Union[str, Sequence[str]] = "rho",
    *,
    n_sites: Optional[int] = None,
    site_names: Optional[Sequence[Union[str, int]]] = None,
    seed: Optional[int] = None,
    out: bool = False,
) -> list:
    """Choose the MT sites for the data figures, once, from the original file.

    The same rule as ``plot_data_ensemble(..., layout="site")``: only sites that
    carry the data of the panels in *what* (``'rho'`` / ``'phase'`` need MT
    impedances, ``'tipper'`` a VTF block, ``'pt'`` a PT block) are candidates,
    and a station name present in all panel types is preferred. Call it once
    and pass the result as ``site_names`` to every figure, so that all
    members show the same sites.

    Parameters
    ----------
    orig_file : str or Path
        The original ``observe.dat``.
    what : str or sequence of str
        Panel types, as in :func:`plot_data_ensemble`.
    n_sites : int or None
        Number of sites drawn (without replacement) from the candidates, in
        file order; ``None`` or more than available = all candidates.
    site_names : sequence of str or int, optional
        Explicit station names (first token of the station line); overrides
        *n_sites*. ``ValueError`` if one is not in the file.
    seed : int or None
        Seed of the draw; ``None`` = fresh entropy (a different choice per
        call, so choose once and reuse the result).
    out : bool
        Print the choice.

    Returns
    -------
    list of str
        Station names, one per row.
    """
    try:
        import femtic as fem  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("femtic.py is required for select_data_sites.") from e
    what_list = [what] if isinstance(what, str) else list(what)
    for w in what_list:
        if str(w).lower() not in _PANEL_KEY:
            raise ValueError(f"select_data_sites: unknown panel type {w!r}. "
                             f"Choose from {list(_PANEL_KEY)}.")
    sites = _observe_to_site_list(orig_file, fem)
    return _select_sites(sites, what_list, n_sites, site_names, seed, out)


def _plot_data_by_site(
    orig_file, ens_files, sample_indices, *,
    what, comps, show_errors, show_errors_orig, show_errors_pert,
    error_style_orig, error_style_pert, n_sites, site_names, site_seed,
    alpha_orig, alpha_pert, comp_markers, comp_colors, markersize, markevery,
    perlims, rholims, phslims, vtflims, ptlims, figsize, fig, axs,
    tick_fontsize, label_fontsize, phase_wrap_mode, phase_wrap_style,
    phase_wrap_range, out,
):
    """``layout="site"`` of :func:`plot_data_ensemble` (one row per site)."""
    import warnings
    plt_ = _require_mpl()
    from matplotlib.lines import Line2D
    try:
        import femtic as fem  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("femtic.py is required for plot_data_ensemble.") from e
    try:
        import data_viz  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("data_viz.py is required for plot_data_ensemble.") from e

    _plotter_map = {"rho": data_viz.add_rho, "phase": data_viz.add_phase,
                    "tipper": data_viz.add_tipper, "pt": data_viz.add_pt}
    if str(phase_wrap_mode).lower() not in ("direct", "short", "off"):
        raise ValueError(
            "plot_data_ensemble: phase_wrap_mode must be 'direct', 'short' or "
            f"'off', got {phase_wrap_mode!r}.")
    _wrap_kw = dict(wrap_mode=str(phase_wrap_mode).lower(),
                    wrap_style=phase_wrap_style,
                    wrap_range=tuple(phase_wrap_range))
    _wrap_gid = getattr(data_viz, "PHASE_WRAP_GID", None)

    what_list = [what] if isinstance(what, str) else list(what)
    for w in what_list:
        if str(w).lower() not in _plotter_map:
            raise ValueError(
                f"plot_data_ensemble: unknown panel type {w!r}. "
                f"Choose from {list(_plotter_map)}.")
    what_list = [str(w).lower() for w in what_list]
    n_panels = len(what_list)
    if isinstance(comps, str):
        comps_list = [comps] * n_panels
    else:
        comps_list = list(comps)
        if len(comps_list) != n_panels:
            raise ValueError(
                f"plot_data_ensemble: 'comps' has {len(comps_list)} entries "
                f"but 'what' has {n_panels}.")
    panel_comps = []
    for w, c in zip(what_list, comps_list):
        if w in ("rho", "phase") and c:
            panel_comps.append([s.strip() for s in c.split(",") if s.strip()])
        else:
            panel_comps.append([])

    n_samples = len(sample_indices)
    if n_samples == 0:
        raise ValueError("plot_data_ensemble: sample_indices is empty.")

    _show_orig = show_errors if show_errors_orig is None else show_errors_orig
    _show_pert = show_errors if show_errors_pert is None else show_errors_pert
    _valid = ("shade", "bar", "both")
    _style_orig = error_style_orig if error_style_orig in _valid else "shade"
    _style_pert = error_style_pert if error_style_pert in _valid else "shade"

    _use_markers = True
    if comp_markers is None:
        _markers = dict(DEFAULT_COMP_MARKERS)
    elif len(comp_markers) == 0:
        _use_markers, _markers = False, {}
    else:
        _markers = {**DEFAULT_COMP_MARKERS, **comp_markers}
    _colors = {**DEFAULT_COMP_COLORS,
               **{str(k).lower(): v for k, v in (comp_colors or {}).items()}}
    _ylim = {"rho": rholims, "phase": phslims, "tipper": vtflims, "pt": ptlims}

    # ---- the data: sites by (data key, name) --------------------------------
    def _table(sites):
        tab: dict = {}
        for s in sites:
            for k in ("Z", "T", "P"):
                if k in s:
                    tab.setdefault(k, {}).setdefault(str(s.get("name", "")), s)
        return tab

    orig_sites = _observe_to_site_list(orig_file, fem)
    if out:
        print(f"plot_data_ensemble (layout 'site'): original read from "
              f"{orig_file} ({len(orig_sites)} sites)")
    rows = _select_sites(orig_sites, what_list, n_sites, site_names,
                         site_seed, out)
    orig_tab = _table(orig_sites)
    pert_tabs = [_table(_observe_to_site_list(ens_files[i], fem))
                 for i in sample_indices]
    n_rows = len(rows)

    # ---- figure -------------------------------------------------------------
    if figsize is None:
        figsize = (5 * n_panels, 3 * n_rows)
    if fig is None or axs is None:
        fig, _axs = plt_.subplots(n_rows, n_panels, figsize=figsize,
                                  squeeze=False)
        axs_arr = _axs
    else:
        axs_arr = np.asarray(axs)
        if axs_arr.size != n_rows * n_panels:
            raise ValueError(
                f"plot_data_ensemble: axs has {axs_arr.size} axes, layout "
                f"'site' needs {n_rows} (sites) x {n_panels} (panels).")
        axs_arr = axs_arr.reshape(n_rows, n_panels)

    # ---- helpers ------------------------------------------------------------
    _warned: set = set()

    def _warn_once(key, msg):
        if key not in _warned:
            _warned.add(key)
            warnings.warn(msg, stacklevel=4)

    def _marker_for(comp):
        return _markers.get(_comp_class(comp), "none") if _use_markers else "none"

    def _new_lines(ax, before):
        return [ln for ln in ax.lines if ln not in before
                and not (_wrap_gid is not None and ln.get_gid() == _wrap_gid)]

    def _bars(ax, w, site, comp, colour, alpha):
        """Error bars (rho / phase panels) from the 1-sigma errors of Z."""
        df = data_viz.datadict_to_plot_df(site)
        ycol = ("rho_" if w == "rho" else "phi_") + comp.lower()
        ecol = ycol + "_err"
        if ycol not in df.columns or ecol not in df.columns:
            return
        x = df["period"].to_numpy(float)
        y = df[ycol].to_numpy(float)
        e = np.abs(df[ecol].to_numpy(float))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0.0)
        if not ok.any():
            return
        x, y, e = x[ok], y[ok], e[ok]
        lo = np.minimum(e, 0.999 * y) if w == "rho" else e   # stay > 0 on log y
        kw = {}
        if isinstance(markevery, (int, np.integer)) and markevery > 1:
            kw["errorevery"] = int(markevery)
        ax.errorbar(x, y, yerr=[lo, e], fmt="none", color=colour,
                    ecolor=colour, elinewidth=0.9, capsize=2.0,
                    alpha=min(1.0, alpha + 0.3), **kw)

    def _draw_cell(ax, col, site, show_err, style, alpha, ls, collect):
        w = what_list[col]
        plotter = _plotter_map[w]
        pkw = dict(_wrap_kw) if w == "phase" else {}
        use_shade = bool(show_err) and style in ("shade", "both")
        use_bar = bool(show_err) and style in ("bar", "both")
        if use_bar and w not in ("rho", "phase"):
            _warn_once("bar_" + w, f"plot_data_ensemble: error_style 'bar' / "
                       f"'both' is available for 'rho' and 'phase' panels; the "
                       f"{w!r} panel shows 'shade'.")
            use_bar, use_shade = False, True
        comp_list = panel_comps[col]
        if comp_list:
            for comp in comp_list:
                lb, lc = list(ax.lines), list(ax.collections)
                kw = dict(pkw)
                c0 = _colors.get(comp.lower())
                if c0 is not None:
                    kw["color"] = c0
                plotter(site, ax=ax, show_errors=use_shade, legend=False,
                        alpha=alpha, linestyle=ls, comps=comp, **kw)
                new = _new_lines(ax, lb)
                colour = new[0].get_color() if new else c0
                for cl in ax.collections:          # band = colour of its curve
                    if cl not in lc and colour is not None:
                        cl.set_facecolor(colour)
                for ln in new:
                    ln.set_marker(_marker_for(comp))
                    ln.set_markersize(markersize)
                    if markevery is not None:
                        ln.set_markevery(markevery)
                if use_bar and colour is not None:
                    _bars(ax, w, site, comp, colour, alpha)
                if collect is not None and new:
                    collect.append(new[0])
        else:
            lb = list(ax.lines)
            plotter(site, ax=ax, show_errors=use_shade, legend=False,
                    alpha=alpha, linestyle=ls)
            new = _new_lines(ax, lb)
            for ln in new:
                ln.set_marker(_marker_for("inv"))
                ln.set_markersize(markersize)
                if markevery is not None:
                    ln.set_markevery(markevery)
            if collect is not None:
                collect.extend(new)

    # ---- main loop: rows = sites, columns = panels ----------------------------
    for r, nm in enumerate(rows):
        for c, w in enumerate(what_list):
            ax = axs_arr[r, c]
            key = _PANEL_KEY[w]
            ax.set_title(f"site {nm} -- {_PANEL_TITLE[w]}", fontsize=label_fontsize)
            so = orig_tab.get(key, {}).get(nm)
            if so is None:
                ax.text(0.5, 0.5, f"no {w} data for site {nm}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=label_fontsize)
                continue
            handles: list = []
            ax.set_prop_cycle(None)
            _draw_cell(ax, c, so, _show_orig, _style_orig, alpha_orig, "-",
                       handles)
            n_pert = 0
            for j, tab in enumerate(pert_tabs):
                sp = tab.get(key, {}).get(nm)
                if sp is None:
                    _warn_once(("pert", sample_indices[j], key, nm),
                               f"plot_data_ensemble: site {nm!r} has no "
                               f"{w} data in sample {sample_indices[j]}.")
                    continue
                ax.set_prop_cycle(None)      # same colours as the original
                _draw_cell(ax, c, sp, _show_pert, _style_pert, alpha_pert,
                           "--", None)
                n_pert += 1

            hs = [h for h in handles if not str(h.get_label()).startswith("_")]
            sig = " +/- 1 sigma"
            hs.append(Line2D([0], [0], color="0.25", ls="-", lw=1.2,
                             label="original" + (sig if _show_orig else "")))
            hs.append(Line2D([0], [0], color="0.25", ls="--", lw=1.2,
                             label=("perturbed" if n_pert <= 1
                                    else f"perturbed ({n_pert} samples)")
                             + (sig if _show_pert else "")))
            ax.legend(handles=hs, fontsize=tick_fontsize)
            ax.tick_params(labelsize=tick_fontsize)

            if ax.xaxis_inverted():     # period increases to the right
                ax.invert_xaxis()
            if perlims is not None:
                ax.set_xlim(perlims)
            if _ylim.get(w) is not None:
                ax.set_ylim(_ylim[w])

    _si = [str(i) for i in sample_indices]
    _txt = ("sample " + _si[0]) if len(_si) == 1 else (
        "samples " + ", ".join(_si[:8]) + (" ..." if len(_si) > 8 else ""))
    _h = float(fig.get_figheight())       # keep a fixed gap (inch) for the title
    fig.suptitle(f"{_txt}: original (solid) and perturbed (dashed) data",
                 fontsize=label_fontsize + 1, y=1.0 - 0.1 / _h, va="top")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.55 / _h))
    if out:
        print(f"  {_txt} done ({n_rows} sites, {n_panels} panel(s))")
    return fig, axs_arr


def plot_model_ensemble(
    orig_mod_file: Union[str, Path],
    ens_mod_files: Sequence[Union[str, Path]],
    mesh_file: Union[str, Path],
    sample_indices: Sequence[int],
    slices: Sequence[dict],
    *,
    mode: Literal["scatter", "tri", "grid"] = "tri",
    log10: bool = True,
    cmap: Optional[str] = "jet_r",
    clim: Optional[Tuple[float, float]] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: Optional[float] = 3.0e-1,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    zlim: Optional[Tuple[float, float]] = None,
    mesh_lines: bool = False,
    mesh_lw: float = 0.3,
    mesh_color: str = "k",
    figsize: Optional[Tuple[float, float]] = None,
    fig: Optional[Any] = None,
    axs: Optional[Any] = None,
    tick_fontsize: int = 8,
    label_fontsize: int = 8,
    out: bool = True,
) -> Tuple[Any, np.ndarray]:
    """Joint plot of original and perturbed resistivity models.

    Produces a grid of Matplotlib axes: **rows** = 2 x number of selected
    samples (original row then perturbed row per block); **columns** = number
    of slices.  Original and perturbed models are placed directly above/below
    each other for easy visual comparison across all requested slices.

    Follows the ``data_viz`` philosophy: if *fig* / *axs* are provided they
    are used directly; otherwise a new figure is created.  ``(fig, axs)`` is
    always returned.

    Parameters
    ----------
    orig_mod_file : str or Path
        Path to the reference (template) ``resistivity_block_iterX.dat``.
    ens_mod_files : sequence of str or Path
        Paths to the perturbed resistivity block files, one per ensemble member.
    mesh_file : str or Path
        Path to the shared ``mesh.dat``.
    sample_indices : sequence of int
        Indices into ``ens_mod_files`` to visualise (e.g. ``[0, 2, 5]``).
    slices : sequence of dict
        Between 1 and 5 slice descriptors.  Each dict must have a ``'kind'``
        key (preferred) or legacy ``'type'`` key identifying the panel type:

        - ``'map'``     – horizontal depth slice; position key: ``z0`` (m, positive-down).
        - ``'ns'``      – N-S vertical section;   position key: ``x0`` (easting, m).
        - ``'ew'``      – E-W vertical section;   position key: ``y0`` (northing, m).
        - ``'curtain'`` – arbitrary profile;       position key: ``'polyline'`` array.

        Examples::

            dict(kind='map', z0=5000.)
            dict(kind='ns',  x0=0.)
            dict(kind='ew',  y0=0.)
            {'type': 'curtain',
             'polyline': np.array([[x0, y0], [x1, y1]]),
             'width': 500}

    mode : {'scatter', 'tri', 'grid'}, optional
        Slice rendering mode forwarded to the slicer functions.  Default
        is ``'tri'``.
    log10 : bool, optional
        Plot log10(rho) if ``True`` (default).
    cmap : str or None, optional
        Matplotlib colormap (default ``'jet_r'``).
    clim : (float, float) or None, optional
        Colour limits ``(vmin, vmax)`` in log10(Ohm*m).
        If ``None``, limits are derived from the original model.
    xlim : (float, float) or None, optional
        x-axis limits applied to **map** slices (easting range, metres).
        If ``None``, Matplotlib auto-scales.  Individual slice dicts may
        also carry an ``'xlim'`` key to override per-slice.
    ylim : (float, float) or None, optional
        y-axis limits applied to **map** slices (northing range, metres).
        For **curtain** slices this sets the along-profile distance axis
        (horizontal axis).  Individual slice dicts may carry a ``'ylim'`` key.
    zlim : (float, float) or None, optional
        Depth-axis limits applied to **curtain** slices (vertical axis, metres,
        negative-down convention).  Individual slice dicts may carry a
        ``'zlim'`` key.
    mesh_lines : bool, optional
        If ``True``, overlay the Delaunay triangulation edges (``ax.triplot``)
        on top of the filled patches in ``mode='tri'`` panels.  Useful for
        inspecting mesh resolution in ensemble diagnostics.  Default ``False``.
        Per-slice dicts may carry a ``'mesh_lines'`` key to override per-slice.
    mesh_lw : float, optional
        Line width for the mesh edge overlay (default ``0.3``).
    mesh_color : str, optional
        Colour for the mesh edge overlay (default ``'k'``).
    ocean_color : str or None, optional
        Flat colour for ocean cells across all panels (default ``'lightgrey'``).
        Forwarded to the slicer functions.  Set to None to use the colormap.
    ocean_value : float, optional
        Resistivity (Ohm*m) identifying ocean cells (default 0.3).
    figsize : (float, float) or None, optional
        Figure size in inches.  If ``None``, a sensible default is chosen.
    fig : matplotlib.figure.Figure or None, optional
        Pre-existing figure.
    axs : array-like of Axes or None, optional
        Pre-allocated axes of shape
        ``(2 * len(sample_indices), len(slices))``.
        If ``None``, subplots are created automatically.
    tick_fontsize : int, optional
        Font size for axis tick labels.  Default ``8``.
    label_fontsize : int, optional
        Font size for panel titles and row labels.  Default ``8``.
    out : bool, optional
        If ``True``, print progress messages.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axs : numpy.ndarray of matplotlib.axes.Axes
        Shape ``(2 * len(sample_indices), len(slices))``.

    Notes
    -----
    The mesh is read once and shared across all samples and slices.
    Colour limits are optionally set globally from the original model so that
    all panels are directly comparable.
    """
    plt_ = _require_mpl()

    n_samples = len(sample_indices)
    n_slices = len(slices)
    if n_samples == 0:
        raise ValueError("plot_model_ensemble: sample_indices is empty.")
    if not (1 <= n_slices <= 5):
        raise ValueError("plot_model_ensemble: slices must have 1-5 entries.")

    n_rows = 2 * n_samples
    if figsize is None:
        figsize = (4 * n_slices, 3 * n_rows)

    if fig is None or axs is None:
        fig, _axs = plt_.subplots(n_rows, n_slices, figsize=figsize, squeeze=False)
        axs_arr = _axs
    else:
        axs_arr = np.asarray(axs)
        if axs_arr.shape != (n_rows, n_slices):
            raise ValueError(
                f"plot_model_ensemble: axs shape {axs_arr.shape} != "
                f"expected ({n_rows}, {n_slices})."
            )

    # Read mesh once -- shared by all runs
    mesh = _load_mesh(mesh_file)
    if out:
        print(f"plot_model_ensemble: mesh read from {mesh_file}")

    # Read original block and build element-wise rho
    orig_block = read_resistivity_block(orig_mod_file)
    rho_orig = map_regions_to_element_rho(
        orig_block.region_of_elem, orig_block.region_rho
    )
    rho_orig = prepare_rho_for_plotting(
        rho_orig, region_of_elem=orig_block.region_of_elem,
        ocean_value=ocean_value,
    )

    # Derive colour limits from original model if not supplied
    if clim is None:
        vals = np.log10(rho_orig[np.isfinite(rho_orig) & (rho_orig > 0)])
        clim = (float(vals.min()), float(vals.max())) if vals.size > 0 else (0.0, 4.0)
    vmin, vmax = clim

    def _draw_slice(ax: Any, rho: np.ndarray, slc_spec: dict, title: str = "") -> None:
        """Dispatch one slice descriptor to the appropriate slicer and draw on ax.

        Accepts both the new ``'kind'`` key (``'map'``, ``'ns'``, ``'ew'``,
        ``'curtain'``) and the legacy ``'type'`` key for backward compatibility.

        Map slices use ``z0`` (depth, metres, positive-down).
        NS slices use ``x0`` (easting, metres).
        EW slices use ``y0`` (northing, metres).
        Curtain slices use a ``'polyline'`` key (shape (m, 2) array).
        """
        slc = dict(slc_spec)  # shallow copy — we pop routing keys before forwarding

        # Accept both 'kind' (new) and 'type' (legacy), with 'kind' taking priority.
        slc_kind = slc.pop("kind", None)
        if slc_kind is None:
            slc_kind = slc.pop("type", "map")
        else:
            slc.pop("type", None)   # discard legacy key if both were present
        slc_kind = slc_kind.lower()

        # Normalise reversed-direction aliases before dispatch.
        if slc_kind in ("sn", "we"):
            slc_kind = "ns" if slc_kind == "sn" else "ew"
            slc["invert_x"] = not slc.get("invert_x", False)

        # Per-slice axis-limit overrides (consumed here, not forwarded to slicer).
        slc_xlim = slc.pop("xlim", xlim)
        slc_ylim = slc.pop("ylim", ylim)
        slc_zlim = slc.pop("zlim", zlim)

        # Strip routing/geometry keys that are not accepted by the slicer functions.
        slc.pop("invert_x", None)
        slc.pop("title", None)

        # Inject shared plot defaults (caller may override per-slice via slc_spec).
        slc.setdefault("mode", mode)
        slc.setdefault("log10", log10)
        slc.setdefault("cmap", cmap)
        slc.setdefault("ocean_color", ocean_color)
        slc.setdefault("ocean_value", ocean_value)
        slc.setdefault("mesh_lines", mesh_lines)
        slc.setdefault("mesh_lw", mesh_lw)
        slc.setdefault("mesh_color", mesh_color)

        if "map" in slc_kind:
            z0 = slc.pop("z0", 0.0)
            map_slice_from_cells(mesh, rho, ax=ax, z0=z0, **slc)
            if slc_xlim is not None:
                ax.set_xlim(slc_xlim)
            if slc_ylim is not None:
                ax.set_ylim(slc_ylim)

        elif slc_kind in ("ns", "ew"):
            # Build a 2-point polyline spanning the mesh bounding box.
            # NS section: constant easting x0, profile runs N–S (y varies).
            # EW section: constant northing y0, profile runs E–W (x varies).
            node_xyz = mesh.nodes   # shape (nnodes, 3): [easting, northing, depth]
            x_min, x_max = float(node_xyz[:, 0].min()), float(node_xyz[:, 0].max())
            y_min, y_max = float(node_xyz[:, 1].min()), float(node_xyz[:, 1].max())
            # Remove position keys before forwarding to curtain_from_cells.
            slc.pop("x0", None)
            slc.pop("y0", None)
            if slc_kind == "ns":
                x0 = float(slc_spec.get("x0", 0.0))
                poly = np.array([[x0, y_min], [x0, y_max]])
            else:  # "ew"
                y0 = float(slc_spec.get("y0", 0.0))
                poly = np.array([[x_min, y0], [x_max, y0]])
            curtain_from_cells(mesh, rho, poly, ax=ax, **slc)
            # Curtain: horizontal axis = along-profile distance, vertical = depth.
            if slc_ylim is not None:
                ax.set_xlim(slc_ylim)
            if slc_zlim is not None:
                ax.set_ylim(slc_zlim)

        else:
            # Legacy 'curtain' or 'plane' kinds: expect a 'polyline' key in slc_spec.
            poly = slc.pop("polyline", None)
            slc.pop("x0", None); slc.pop("y0", None); slc.pop("z0", None)
            if poly is None:
                ax.set_visible(False)
                return
            curtain_from_cells(mesh, rho, poly, ax=ax, **slc)
            if slc_ylim is not None:
                ax.set_xlim(slc_ylim)
            if slc_zlim is not None:
                ax.set_ylim(slc_zlim)

        # Apply shared colour limits after plotting.
        for img in ax.get_images():
            img.set_clim(vmin, vmax)
        for coll in ax.collections:
            coll.set_clim(vmin, vmax)

        if title:
            ax.set_title(title, fontsize=label_fontsize)

    for block_row, idx in enumerate(sample_indices):
        pert_block = read_resistivity_block(ens_mod_files[idx])
        rho_pert = map_regions_to_element_rho(
            pert_block.region_of_elem, pert_block.region_rho
        )
        rho_pert = prepare_rho_for_plotting(
            rho_pert, region_of_elem=pert_block.region_of_elem,
            ocean_value=ocean_value,
        )

        for col, slc_spec in enumerate(slices):
            row_orig = 2 * block_row
            row_pert = 2 * block_row + 1

            # Column header (first block only)
            col_label = f"slice {col}" if block_row == 0 else ""

            ax_orig = axs_arr[row_orig, col]
            _draw_slice(ax_orig, rho_orig, slc_spec, title=col_label)
            if col == 0:
                ax_orig.set_ylabel(f"orig\n(sample {idx})", fontsize=label_fontsize)

            ax_pert = axs_arr[row_pert, col]
            _draw_slice(ax_pert, rho_pert, slc_spec)
            if col == 0:
                ax_pert.set_ylabel(f"pert {idx}", fontsize=label_fontsize)

        if out:
            print(f"  sample {idx} done")

    fig.tight_layout()
    return fig, axs_arr


# =============================================================================
# 3-D interactive / static model plot  (PyVista)
# =============================================================================

def plot_model_3d(
    mesh_file: Union[str, Path],
    block_file: Union[str, Path],
    *,
    # --- scalar field ---
    scalar: str = "log10_resistivity",
    clim: Optional[Tuple[float, float]] = None,
    cmap: str = "turbo_r",
    # --- orthogonal axis-aligned slices ---
    slice_x: Optional[Sequence[float]] = None,
    slice_y: Optional[Sequence[float]] = None,
    slice_z: Optional[Sequence[float]] = None,
    # --- arbitrary plane slices ---
    slice_planes: Optional[Sequence[dict]] = None,
    # --- iso-surfaces ---
    isovalues: Optional[Sequence[float]] = None,
    iso_opacity: float = 0.4,
    iso_cmap: str = "turbo_r",
    # --- display options ---
    show_edges: bool = False,
    edge_color: str = "k",
    edge_lw: float = 0.3,
    background: str = "white",
    window_size: Tuple[int, int] = (1600, 900),
    # --- ocean / air ---
    ocean_value: Optional[float] = 3.0e-1,
    air_region_index: int = 0,
    ocean_region_index: int = 1,
    # --- spatial clipping ---
    xlim: Optional[Sequence[float]] = None,
    ylim: Optional[Sequence[float]] = None,
    zlim: Optional[Sequence[float]] = None,
    # --- output ---
    plot_file: Optional[Union[str, Path]] = None,
    vtu_file: Optional[Union[str, Path]] = None,
    screenshot_scale: int = 2,
    out: bool = True,
) -> Optional["pv.Plotter"]:
    """Render a FEMTIC resistivity model in 3-D using PyVista.

    Produces axis-aligned slices (any combination of x, y, z planes),
    arbitrary oblique planes, and iso-surfaces of ``log10_resistivity``
    (or any other cell-data scalar).

    Parameters
    ----------
    mesh_file, block_file
        Paths to ``mesh.dat`` and ``resistivity_block_iterX.dat``.
    scalar
        Cell-data scalar to display.  ``"log10_resistivity"`` (default) or
        ``"resistivity"``.  Must be present on the PyVista grid -- both are
        attached by :func:`unstructured_grid_from_femtic`.
    clim
        Colour limits ``(vmin, vmax)`` for the scalar.
        ``None`` -> PyVista auto.
    cmap
        Matplotlib / PyVista colormap name for slices (default ``"turbo_r"``).
    slice_x
        List of x-positions (model-local metres) at which to cut YZ planes.
        ``None`` or empty -> no x-slices.
    slice_y
        List of y-positions (model-local metres) at which to cut XZ planes.
        ``None`` or empty -> no y-slices.
    slice_z
        List of z-positions (model-local metres, z positive-down) at which
        to cut XY planes.  ``None`` or empty -> no z-slices.
    slice_planes
        List of dicts for arbitrary oblique planes.  Each dict may contain:

        - ``"origin"`` : ``[x, y, z]`` -- point on the plane (model-local m).
          Defaults to mesh centre.
        - ``"normal"`` : ``[nx, ny, nz]`` -- plane normal vector.
          Defaults to ``[0, 1, 0]`` (YZ plane).

        Example::

            slice_planes = [
                dict(origin=[0., 0., 10000.], normal=[1., 1., 0.]),
            ]

    isovalues
        Scalar values at which to draw iso-surfaces.  For
        ``scalar="log10_resistivity"`` these are in log10(Ohm*m) -- e.g.
        ``[1.0, 2.0, 3.0]`` for 10 / 100 / 1000 Ohm*m boundaries.
        ``None`` or empty -> no iso-surfaces.
    iso_opacity
        Opacity for iso-surfaces (0 = transparent, 1 = opaque).
    iso_cmap
        Colormap for iso-surface colouring (defaults to same as ``cmap``).
    show_edges
        Overlay mesh edges on slices (slow for large meshes).
    edge_color, edge_lw
        Colour and line-width for mesh edges when ``show_edges=True``.
    background
        Background colour string (default ``"white"``).
    window_size
        Plotter window resolution ``(width, height)`` in pixels.
    ocean_value
        Resistivity (Ohm*m) used to sentinel-mark ocean cells in
        :func:`prepare_rho_for_plotting`.
    air_region_index, ocean_region_index
        Region indices for air and ocean masking.
    xlim, ylim, zlim
        Optional spatial clipping bounds in model-local metres
        ``[min, max]``.  When set, both the VTU export and the PyVista
        scene are clipped to the box defined by these limits (using
        ``pv.UnstructuredGrid.clip_box``).  Air / padding cells outside
        the box are removed, keeping the exported volume consistent with
        the 2-D slice panels (which use the same ``PLOT_XLIM`` /
        ``PLOT_YLIM`` / ``PLOT_ZLIM`` limits).  ``None`` = no clipping
        along that axis (full mesh extent used).
    plot_file
        Output path for the rendered view.  Recognised extensions:

        - ``.vtu`` / ``.vtk``  -> VTK unstructured-grid file of the full 3-D
          volume (no rendering; same as setting ``vtu_file``).
        - ``.html``  -> interactive WebGL scene (requires ``pyvista[jupyter]``
          / ``trame_vtk``; falls back to ``.png`` if unavailable).
        - ``.png`` / ``.jpg`` / ``.svg`` -> static screenshot.
        - ``None``  -> open an interactive PyVista window.

    vtu_file
        If given, the full unstructured grid (all cell-data arrays, including
        ``resistivity`` and ``log10_resistivity``) is saved as a VTK XML
        unstructured-grid (``.vtu``) or legacy VTK (``.vtk``) file **in
        addition to** any ``plot_file`` output.  Suitable for ParaView,
        Zenodo data deposits, or publication supplementary material.
        ``None`` -> no grid export.

    screenshot_scale
        Anti-aliasing scale factor for screenshot modes (default 2 = 2x resolution).
    out
        Print progress messages when ``True``.

    Returns
    -------
    pl : pv.Plotter or None
        The PyVista Plotter object (already closed / exported when ``plot_file``
        is set).  Returns ``None`` when PyVista is unavailable.

    Raises
    ------
    ImportError
        If PyVista is not importable and ``plot_file`` is not ``None`` (i.e. when
        an output file was requested; interactive use silently returns ``None``).
    """
    if pv is None:
        if plot_file is not None:
            raise ImportError(
                "pyvista is required for plot_model_3d.  "
                "Install with:  conda install -c conda-forge pyvista"
            )
        if out:
            print("  plot_model_3d: pyvista not available -- skipped.")
        return None

    plot_file = Path(plot_file) if plot_file is not None else None

    # -- Build grid ------------------------------------------------------------
    if out:
        print(f"  3-D: building PyVista grid from {Path(block_file).name} ...")
    grid = unstructured_grid_from_femtic(
        mesh_file,
        block_file,
        air_is_nan=True,
        ocean_value=ocean_value,
        air_region_index=air_region_index,
        ocean_region_index=ocean_region_index,
    )
    if scalar not in grid.cell_data:
        raise KeyError(
            f"Scalar {scalar!r} not found in grid.  "
            f"Available: {list(grid.cell_data.keys())}"
        )

    # -- Spatial clipping (cell-data grid, before save and rendering) ----------
    if any(lim is not None for lim in (xlim, ylim, zlim)):
        _gb = list(grid.bounds)   # [xmin,xmax, ymin,ymax, zmin,zmax]
        if xlim is not None:
            _gb[0], _gb[1] = float(xlim[0]), float(xlim[1])
        if ylim is not None:
            _gb[2], _gb[3] = float(ylim[0]), float(ylim[1])
        if zlim is not None:
            _gb[4], _gb[5] = float(zlim[0]), float(zlim[1])
        if out:
            print(f"  3-D: clipping to box x=[{_gb[0]:.0f},{_gb[1]:.0f}] "
                  f"y=[{_gb[2]:.0f},{_gb[3]:.0f}] z=[{_gb[4]:.0f},{_gb[5]:.0f}] m")
        grid = grid.clip_box(_gb, invert=False)
        if out:
            print(f"  3-D: {grid.n_cells} cells after clipping")

    # -- Optional VTK export (full 3-D volume, cell-centred) -------------------
    _vtu_suffixes = {".vtu", ".vtk"}
    vtu_file = Path(vtu_file) if vtu_file is not None else None
    if vtu_file is not None:
        grid.save(str(vtu_file))
        if out:
            print(f"  3-D: VTK grid saved -> {vtu_file}")

    if plot_file is not None and plot_file.suffix.lower() in _vtu_suffixes:
        if vtu_file is None or vtu_file.resolve() != plot_file.resolve():
            grid.save(str(plot_file))
            if out:
                print(f"  3-D: VTK grid saved -> {plot_file}")
        return None
    grid = grid.cell_data_to_point_data()

    # -- Plotter ---------------------------------------------------------------
    off_screen = plot_file is not None
    pl = pv.Plotter(
        off_screen=off_screen,
        window_size=list(window_size),
    )
    pl.background_color = background

    scalar_bar_args = dict(
        title=scalar.replace("_", " "),
        n_labels=5,
        fmt="%.1f",
        vertical=True,
    )

    _slice_kwargs = dict(
        scalars=scalar,
        cmap=cmap,
        clim=list(clim) if clim is not None else None,
        show_edges=show_edges,
        edge_color=edge_color,
        line_width=float(edge_lw),
        scalar_bar_args=scalar_bar_args,
    )

    # -- Axis-aligned slices ---------------------------------------------------
    n_slices = 0

    def _add_slice(origin, normal):
        """Add one plane slice to the plotter."""
        nonlocal n_slices
        try:
            slc = grid.slice(normal=normal, origin=origin)
            if slc.n_points > 0:
                pl.add_mesh(slc, **_slice_kwargs)
                n_slices += 1
        except Exception as exc:
            if out:
                print(f"    3-D: slice at origin={origin} normal={normal} failed: {exc}")

    bounds = grid.bounds   # (xmin, xmax, ymin, ymax, zmin, zmax)
    cx = 0.5 * (bounds[0] + bounds[1])
    cy = 0.5 * (bounds[2] + bounds[3])
    cz = 0.5 * (bounds[4] + bounds[5])

    for xpos in (slice_x or []):
        if out:
            print(f"    3-D: YZ slice at x = {xpos:.0f} m ...")
        _add_slice([float(xpos), cy, cz], [1, 0, 0])

    for ypos in (slice_y or []):
        if out:
            print(f"    3-D: XZ slice at y = {ypos:.0f} m ...")
        _add_slice([cx, float(ypos), cz], [0, 1, 0])

    for zpos in (slice_z or []):
        if out:
            print(f"    3-D: XY slice at z = {zpos:.0f} m ...")
        _add_slice([cx, cy, float(zpos)], [0, 0, 1])

    # -- Arbitrary planes ------------------------------------------------------
    for spec in (slice_planes or []):
        origin = spec.get("origin", [cx, cy, cz])
        normal = spec.get("normal", [0, 1, 0])
        if out:
            print(f"    3-D: oblique slice origin={origin} normal={normal} ...")
        _add_slice(origin, normal)

    # -- Iso-surfaces ----------------------------------------------------------
    for ival in (isovalues or []):
        if out:
            print(f"    3-D: iso-surface {scalar} = {ival:.2f} ...")
        try:
            iso = grid.contour([float(ival)], scalars=scalar)
            if iso.n_points > 0:
                pl.add_mesh(
                    iso,
                    scalars=scalar,
                    cmap=iso_cmap,
                    clim=list(clim) if clim is not None else None,
                    opacity=float(iso_opacity),
                    show_scalar_bar=False,
                )
        except Exception as exc:
            if out:
                print(f"    3-D: iso-surface {ival} failed: {exc}")

    if n_slices == 0 and not isovalues:
        if out:
            print("  3-D: no slices or iso-surfaces defined -- adding orthogonal default.")
        slc = grid.slice_orthogonal()
        for s in slc:
            pl.add_mesh(s, **_slice_kwargs)

    pl.add_axes()

    # -- Output ----------------------------------------------------------------
    if plot_file is None:
        pl.show()
        return pl

    suffix = plot_file.suffix.lower()
    if suffix == ".html":
        try:
            pl.export_html(str(plot_file))
            if out:
                print(f"  3-D: interactive HTML saved -> {plot_file}")
        except ImportError:
            import warnings
            fallback = plot_file.with_suffix(".png")
            warnings.warn(
                "trame_vtk not available (pyvista[jupyter] not installed); "
                f"falling back to screenshot -> {fallback}",
                ImportWarning,
                stacklevel=2,
            )
            pl.screenshot(str(fallback), scale=screenshot_scale)
            if out:
                print(f"  3-D: screenshot saved -> {fallback}")
    else:
        pl.screenshot(str(plot_file), scale=screenshot_scale)
        if out:
            print(f"  3-D: screenshot saved -> {plot_file}")

    pl.close()
    return pl


# =============================================================================
# 2-D slice figure  (exact tetrahedron-plane intersection)
# =============================================================================

# =============================================================================
# Private helper: borehole sampling (shared by plot_model_slices and
# plot_borehole_logs so the mesh is loaded only once when boreholes are
# embedded in the slice figure).
# =============================================================================

def _sample_borehole_logs(
    nodes: np.ndarray,
    conn: np.ndarray,
    rho_plot: np.ndarray,
    borehole_sites: list,
    *,
    resolve_xy_fn=None,
    utm_zone: int = 1,
    utm_northern: bool = True,
    utm_origin_e: float = 0.0,
    utm_origin_n: float = 0.0,
    out: bool = True,
) -> list:
    """Sample resistivity along vertical boreholes and return log dicts.

    Parameters
    ----------
    nodes, conn, rho_plot
        Mesh arrays as returned by ``read_femtic_mesh`` /
        ``prepare_rho_for_plotting``.
    borehole_sites
        List of spec dicts (see ``plot_borehole_logs`` for full key docs).
        ``"x"`` and ``"y"`` accept:

        - plain ``float``          → model-local metres
        - ``(value, "model")``     → model-local metres
        - ``(E_m, "utm")``         → UTM easting / northing (both must be utm)
        - ``(lon, "latlon")``      → geographic lon for x, lat for y; the
          tag ``"lonlat"`` means the same here (one number has no order).
          Both keys must be geographic; joint conversion via
          ``femtic.latlon_to_model``

        The CRS tags on ``"x"`` and ``"y"`` **must match**; mixing tags
        across the two keys raises ``ValueError``.

        When ``"lat"`` / ``"lon"`` keys are explicitly in the spec they take
        priority for the legend.  When the CRS is geographic or ``"utm"``
        the geographic position is inferred automatically for the legend
        (lon from ``"x"``, lat from ``"y"``; back-converted from UTM for
        utm).
    resolve_xy_fn
        Optional ``(spec) -> (x_m, y_m)`` override.  When provided it takes
        complete precedence over the built-in CRS logic; ``"lat"``/``"lon"``
        spec keys are still used for the legend if present.
    utm_zone, utm_northern
        UTM zone and hemisphere — required for ``"utm"`` and geographic
        conversions.
    utm_origin_e, utm_origin_n
        UTM coordinates of the mesh centre [m] — required for ``"utm"`` and
        geographic conversions.
    out
        Print progress.

    Returns
    -------
    list of dicts, one per borehole, with keys:
        name, pos_str, x_m, y_m, z_top, z_bot, dz, lat, lon,
        depths (ndarray), rho (ndarray), trace_style (dict).
    """
    try:
        import femtic as _fem
    except ImportError:
        raise ImportError("_sample_borehole_logs: femtic module not available.")

    _LINE2D_KEYS = frozenset({
        "color", "c", "ls", "linestyle", "lw", "linewidth",
        "marker", "markersize", "ms", "markeredgecolor", "mec",
        "markeredgewidth", "mew", "markerfacecolor", "mfc",
        "alpha", "zorder", "solid_capstyle", "solid_joinstyle",
        "dash_capstyle", "dash_joinstyle",
    })

    _node_xy   = nodes[:, :2]
    _node_z    = nodes[:, 2]
    _kdtree_xy = None

    def _surface_z_at(x_m: float, y_m: float, k: int = 8) -> float:
        nonlocal _kdtree_xy
        if _kdtree_xy is None:
            if cKDTree is None:
                raise ImportError(
                    "scipy.spatial.cKDTree is required for z_top='surface'.")
            _kdtree_xy = cKDTree(_node_xy)
        _, idxs = _kdtree_xy.query([x_m, y_m], k=k)
        return float(_node_z[idxs].min())

    def _parse_crs(raw):
        """Return (value, crs_str)."""
        if isinstance(raw, (int, float)):
            return float(raw), "model"
        try:
            val, crs = raw
            return val, str(crs).lower().strip()
        except (TypeError, ValueError):
            raise ValueError(
                f"Borehole position {raw!r} must be a scalar or "
                "(value, 'crs') tuple where crs is 'model'/'utm'/'latlon'/"
                "'lonlat'.")

    logs = []
    for spec in borehole_sites:
        name = spec.get("name", "?")

        # ---- resolve (x_m, y_m) and infer legend lat/lon --------------------
        leg_lat = spec.get("lat")   # explicit override always wins
        leg_lon = spec.get("lon")

        if resolve_xy_fn is not None:
            # Caller-supplied converter — use it as-is.
            x_m, y_m = resolve_xy_fn(spec)
            # If no explicit lat/lon provided we leave them None
            # (model-local metres shown in legend).
        else:
            x_raw = spec["x"]
            y_raw = spec["y"]
            x_val, x_crs = _parse_crs(x_raw)
            y_val, y_crs = _parse_crs(y_raw)
            # one number has no order: both geographic tags mean the same
            x_crs, y_crs = ("latlon" if c == "lonlat" else c
                            for c in (x_crs, y_crs))

            if x_crs != y_crs:
                raise ValueError(
                    f"Borehole {name!r}: x CRS ({x_crs!r}) and y CRS "
                    f"({y_crs!r}) must match.")

            crs = x_crs

            if crs == "model":
                x_m, y_m = float(x_val), float(y_val)
                # leg_lat/lon stay as explicit spec values (or None)

            elif crs == "utm":
                # x_val = UTM easting, y_val = UTM northing
                x_m, y_m = _fem.utm_to_model(
                    float(x_val), float(y_val),
                    utm_origin_e, utm_origin_n)
                if leg_lat is None or leg_lon is None:
                    # Back-convert to lat/lon for legend
                    try:
                        import util as _utl
                        _lat, _lon = _utl.utm_to_latlon_zn(
                            float(x_val), float(y_val),
                            utm_zone, utm_northern)
                        leg_lat, leg_lon = _lat, _lon
                    except Exception:
                        pass   # legend falls back to model-local

            elif crs == "latlon":
                # x_val = longitude, y_val = latitude
                import util as _utl
                lat_v, lon_v = _utl.geo_to_latlon(
                    (x_val, y_val), "lonlat", utm_zone)
                x_m, y_m = _fem.latlon_to_model(
                    lat_v, lon_v,
                    utm_zone, utm_northern,
                    utm_origin_e, utm_origin_n)
                if leg_lat is None:
                    leg_lat = lat_v
                if leg_lon is None:
                    leg_lon = lon_v
            else:
                raise ValueError(
                    f"Borehole {name!r}: unknown CRS {crs!r}. "
                    f"Choose 'model', 'utm', 'latlon' or 'lonlat'.")

        # ---- z_top ----------------------------------------------------------
        z_top_raw = spec.get("z_top", 0.0)
        if isinstance(z_top_raw, str) and z_top_raw.strip().lower() == "surface":
            z_top = _surface_z_at(x_m, y_m)
            if out:
                print(f"  borehole {name!r}: z_top='surface' resolved to "
                      f"{z_top:.1f} m (mesh node minimum near borehole)")
        else:
            z_top = float(z_top_raw)

        z_bot = float(spec.get("z_bot", 20000.0))
        dz    = float(spec.get("dz", 200.0))
        if out:
            print(f"  borehole {name!r}  x={x_m:.0f} m  y={y_m:.0f} m  "
                  f"z=[{z_top:.0f}..{z_bot:.0f}]  dz={dz:.0f} m")

        depths, rho = _fem.extract_borehole_log(
            nodes, conn, rho_plot, x_m, y_m, z_top, z_bot, dz, out=out)

        # ---- legend annotation ----------------------------------------------
        elev_m = -z_top   # z positive-down → elevation positive-up
        if leg_lat is not None and leg_lon is not None:
            pos_str = (f"lat={float(leg_lat):.4f}°, lon={float(leg_lon):.4f}°, "
                       f"elev={elev_m:+.0f} m")
        else:
            pos_str = f"x={x_m:.0f} m, y={y_m:.0f} m, elev={elev_m:+.0f} m"

        trace_style = {k: v for k, v in spec.items() if k in _LINE2D_KEYS}

        logs.append(dict(
            name=name, pos_str=pos_str,
            x_m=x_m, y_m=y_m, z_top=z_top, z_bot=z_bot, dz=dz,
            lat=leg_lat, lon=leg_lon,
            depths=depths, rho=rho,
            trace_style=trace_style,
        ))
    return logs


def _class_boundary_segments(polys, cls) -> np.ndarray:
    """Edges shared by two slice polygons of different class.

    Used for the reference-model contour lines of ``plot_model_slices``: the
    slice is a set of small polygons (tetrahedron / plane intersections)
    carrying one value each, so the iso-line of a level is the set of polygon
    edges that separate a polygon below the level from one above it. Nothing
    is interpolated, hence nothing is drawn across gaps (air, ocean, outside
    of the mesh) either.

    Parameters
    ----------
    polys
        List of polygons, each a list of ``(u, v)`` vertices in display
        coordinates (any units; the tolerance is relative to the data span).
    cls
        ``(n_poly,)`` integer class per polygon (e.g. ``np.digitize`` of the
        values against the contour levels); a negative class marks a polygon
        that takes no part (air, ocean, NaN).

    Returns
    -------
    segments : ``(n_seg, 2, 2)`` float array of ``[(u0, v0), (u1, v1)]``
        segments, ready for ``matplotlib.collections.LineCollection``. Two
        polygon edges are the same edge if their end points agree to 1e-9 of
        the data span (floating-point noise of the plane intersection is
        ~1e-16).
    """
    n = len(polys)
    cls = np.asarray(cls)
    if n == 0 or cls.shape[0] != n:
        return np.empty((0, 2, 2), dtype=float)
    counts = np.fromiter((len(p) for p in polys), dtype=np.int64, count=n)
    if counts.sum() == 0:
        return np.empty((0, 2, 2), dtype=float)
    verts = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 2)
                            for p in polys if len(p)])
    # polygons with < 3 vertices are degenerate: they own no edges
    start = np.concatenate(([0], np.cumsum(counts)[:-1]))
    poly_of_vert = np.repeat(np.arange(n), counts)
    nxt = np.arange(verts.shape[0]) + 1
    has = counts > 0
    nxt[(start + counts - 1)[has]] = start[has]          # close each ring
    keep = (counts >= 3)[poly_of_vert]
    a, b, pid = verts[keep], verts[nxt][keep], poly_of_vert[keep]
    if a.shape[0] == 0:
        return np.empty((0, 2, 2), dtype=float)

    # edge identity: integer-rounded end points, canonical (sorted) order
    span = np.ptp(verts, axis=0)
    tol = np.where(span > 0.0, span, 1.0) * 1.0e-9
    ia = np.round(a / tol).astype(np.int64)
    ib = np.round(b / tol).astype(np.int64)
    swap = (ia[:, 0] > ib[:, 0]) | ((ia[:, 0] == ib[:, 0]) & (ia[:, 1] > ib[:, 1]))
    lo = np.where(swap[:, None], ib, ia)
    hi = np.where(swap[:, None], ia, ib)
    key = np.concatenate((lo, hi), axis=1)
    order = np.lexsort((key[:, 3], key[:, 2], key[:, 1], key[:, 0]))
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    first = np.nonzero(same)[0]
    e1, e2 = order[first], order[first + 1]

    c1, c2 = cls[pid[e1]], cls[pid[e2]]
    sel = (c1 >= 0) & (c2 >= 0) & (c1 != c2)
    e1 = e1[sel]
    return np.stack((a[e1], b[e1]), axis=1)


def _strike_dip_frame(strike_deg, dip_deg):
    """Return ``(normal, u_strike, v_down)`` of a plane (unit 3-vectors).

    Frame of the viz code: x = easting, y = northing, z = depth (positive
    down). ``strike_deg`` is the geographic azimuth of the strike line,
    degrees clockwise from north; the plane dips towards ``strike + 90``
    (right-hand rule) by ``dip_deg`` below the horizontal. ``u_strike`` is
    the horizontal unit vector along strike, ``v_down`` the unit vector
    down the dip line (z component sin(dip) >= 0) and ``normal`` =
    u_strike x v_down. For dip = 90 this is the vertical-section frame
    (normal = [cos s, -sin s, 0], v_down = [0, 0, 1]).

    Added 2026-11-09, Claude Sonnet 5.5 (Anthropic).
    """
    s = math.radians(float(strike_deg))
    d = math.radians(float(dip_deg))
    u = np.array([math.sin(s), math.cos(s), 0.0])
    v = np.array([math.cos(d) * math.cos(s), -math.cos(d) * math.sin(s),
                  math.sin(d)])
    return np.cross(u, v), u, v


def _plane_roi_extent(point, normal, u_ax, v_ax, lo, hi):
    """Extent of (plane  cut with  box) in plane coordinates.

    ``lo`` / ``hi`` are the box corners (x, y, z); the plane passes through
    ``point`` with unit ``normal``. Returns ``(umin, umax, vmin, vmax)``,
    the ranges of ``(p - point) @ u_ax`` and ``(p - point) @ v_ax`` over the
    polygon in which the plane cuts the box, or ``None`` if it misses it.

    Added 2026-11-09, Claude Sonnet 5.5 (Anthropic).
    """
    point = np.asarray(point, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    d = float(normal @ point)
    pts = []
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        for vb in (lo[b], hi[b]):
            for vc in (lo[c], hi[c]):
                p0 = np.empty(3)
                p0[a], p0[b], p0[c] = lo[a], vb, vc
                p1 = p0.copy()
                p1[a] = hi[a]
                den = float(normal @ (p1 - p0))
                if abs(den) < 1e-12:
                    continue
                t = (d - float(normal @ p0)) / den
                if -1e-9 <= t <= 1.0 + 1e-9:
                    pts.append(p0 + t * (p1 - p0))
    if not pts:
        return None
    q = np.asarray(pts) - point
    uu, vv = q @ u_ax, q @ v_ax
    return float(uu.min()), float(uu.max()), float(vv.min()), float(vv.max())


# =============================================================================
# Slice intersections and polyline overlays (added 2026-11-11)
# =============================================================================
# All geometry below is in the frame of plot_model_slices: model-local metres,
# x = easting, y = northing, z = DEPTH (positive down).

#: Unit vectors of the x (east), y (north) and z (depth) axes.
_UNIT_XYZ = (np.array([1.0, 0.0, 0.0]),
             np.array([0.0, 1.0, 0.0]),
             np.array([0.0, 0.0, 1.0]))

#: Default line colours of ``plot_model_slices(polylines=...)`` entries that
#: set none (cycled in dict order).
_POLYLINE_COLORS = ("black", "magenta", "darkorange", "limegreen",
                    "deepskyblue", "red", "gold")

#: Names accepted in the ``kinds`` key of a polyline entry -> panel kinds.
_POLYLINE_KINDS = {
    "map": ("map",), "horizontal": ("map",),
    "ns": ("ns",), "sn": ("ns",),
    "ew": ("ew",), "we": ("ew",),
    "plane": ("plane",), "profile": ("plane",),
    "vertical": ("ns", "ew", "plane"),
}

_LINE_ALIASES = {"color": ("color", "c"),
                 "linewidth": ("linewidth", "lw"),
                 "linestyle": ("linestyle", "ls")}


def _line_style(user, **defaults):
    """``Line2D`` kwargs: ``user`` over ``defaults``, aliases respected.

    A default is only set if the user gave neither its long nor its short
    name (``color`` / ``c``, ``linewidth`` / ``lw``, ``linestyle`` / ``ls``),
    so ``dict(lw=2)`` does not collide with the default ``linewidth``.
    """
    kw = dict(user or {})
    for key, val in defaults.items():
        if not any(nm in kw for nm in _LINE_ALIASES.get(key, (key,))):
            kw[key] = val
    return kw


def _slice_number(spec, key, default=None):
    """Float value of ``spec[key]``; a ``ValueError`` if it is not a number."""
    v = spec.get(key, default)
    if (isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)):
        return float(v)
    raise ValueError(
        f"slice spec {spec!r}: {key} = {v!r} is not a number of metres. "
        "Resolve the spec first (fem.resolve_slice_positions, or "
        "fem.slices_km_to_m / fem.plane_spec_km_to_m for km settings) so "
        "that all positions are model-local metres.")


def _slice_limit(spec, key):
    """``(min, max)`` of ``spec[key]`` or ``None`` if absent / ``None``."""
    v = spec.get(key)
    if v is None:
        return None
    return float(min(v)), float(max(v))


def _slice_frame(spec):
    """Plane and finite extent of one resolved slice spec.

    Parameters
    ----------
    spec
        Slice spec as passed to :func:`plot_model_slices` (positions in
        model-local metres): ``kind`` ``"map"`` (``z0``), ``"ns"`` (``x0``),
        ``"ew"`` (``y0``) or ``"plane"`` (``point``, ``strike``, ``dip``; a
        resolved ``"profile"`` is such a plane); ``"sn"`` / ``"we"`` are
        accepted as ``"ns"`` / ``"ew"``.

    Returns
    -------
    point, normal, extent
        A point on the plane ``(3,)``, its unit normal ``(3,)`` and a list
        of ``(a, lo, hi)`` constraints ``lo <= a . p <= hi`` (``a`` a unit
        3-vector) for the finite extent the spec carries itself: ``xlim`` /
        ``ylim`` of a map, ``ylim`` / ``zlim`` of an ns section, ``xlim`` /
        ``zlim`` of an ew section, ``xlim`` (along strike, relative to
        ``point``) and ``zlim`` of a vertical plane, ``xlim`` (along strike)
        and ``ylim`` (down dip, both relative to ``point``) of a dipping
        plane. Limits a spec does not set (or sets to ``None``) give no
        constraint -- exactly the panel extents of plot_model_slices, minus
        the figure-level defaults.
    """
    ex, ey, ez = _UNIT_XYZ
    kind = spec.get("kind", "map")
    if kind in ("sn", "we"):
        kind = "ns" if kind == "sn" else "ew"
    ext = []

    def _add(a, lim, shift=0.0):
        if lim is not None:
            ext.append((a, lim[0] + shift, lim[1] + shift))

    if kind == "map":
        point = np.array([0.0, 0.0, _slice_number(spec, "z0", 0.0)])
        normal = ez
        _add(ex, _slice_limit(spec, "xlim"))
        _add(ey, _slice_limit(spec, "ylim"))
    elif kind == "ns":
        point = np.array([_slice_number(spec, "x0", 0.0), 0.0, 0.0])
        normal = ex
        _add(ey, _slice_limit(spec, "ylim"))
        _add(ez, _slice_limit(spec, "zlim"))
    elif kind == "ew":
        point = np.array([0.0, _slice_number(spec, "y0", 0.0), 0.0])
        normal = ey
        _add(ex, _slice_limit(spec, "xlim"))
        _add(ez, _slice_limit(spec, "zlim"))
    elif kind == "plane":
        raw = spec.get("point", [0.0, 0.0, 0.0])
        try:
            point = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            point = np.zeros(0)
        if point.size == 2:
            point = np.append(point, 0.0)
        if point.size != 3:
            raise ValueError(
                f"slice spec {spec!r}: plane point {raw!r} must be [x, y(, z)] "
                "in model-local metres. Resolve the spec first "
                "(fem.resolve_slice_positions / fem.plane_spec_km_to_m).")
        strike = _slice_number(spec, "strike", 0.0)
        dip = _slice_number(spec, "dip", 90.0)
        if not 0.0 <= dip <= 180.0:
            raise ValueError(
                f"slice spec {spec!r}: plane dip must be in [0, 180] "
                f"degrees, got {dip!r}.")
        vertical = abs(dip - 90.0) < 1e-6
        if vertical:
            s = math.radians(strike)
            normal = np.array([math.cos(s), -math.sin(s), 0.0])
            u_st, v_dn = np.array([math.sin(s), math.cos(s), 0.0]), ez
        else:
            normal, u_st, v_dn = _strike_dip_frame(strike, dip)
        _add(u_st, _slice_limit(spec, "xlim"), shift=float(u_st @ point))
        if vertical:
            _add(ez, _slice_limit(spec, "zlim"))
        else:
            _add(v_dn, _slice_limit(spec, "ylim"), shift=float(v_dn @ point))
    elif kind == "profile":
        raise ValueError(
            f"slice spec {spec!r}: kind 'profile' must be resolved to a "
            "plane first (fem.resolve_slice_positions).")
    else:
        raise ValueError(f"unknown slice kind {kind!r}")
    return point, np.asarray(normal, dtype=float), ext


def _slice_label(spec):
    """Short description of a resolved slice spec (its title, else automatic)."""
    if spec.get("title"):
        return str(spec["title"])
    kind = spec.get("kind", "map")
    if kind in ("sn", "we"):
        kind = "ns" if kind == "sn" else "ew"
    try:
        if kind == "map":
            return f"map z={_slice_number(spec, 'z0', 0.0) / 1000:g} km"
        if kind == "ns":
            return f"N-S x={_slice_number(spec, 'x0', 0.0) / 1000:g} km"
        if kind == "ew":
            return f"E-W y={_slice_number(spec, 'y0', 0.0) / 1000:g} km"
        if kind == "plane":
            return (f"plane str={_slice_number(spec, 'strike', 0.0):g} "
                    f"dip={_slice_number(spec, 'dip', 90.0):g}")
    except ValueError:
        pass
    return str(kind)


def slice_intersection_polyline(
    slice_a: dict,
    slice_b: dict,
    *,
    xlim=None,
    ylim=None,
    zlim=None,
    mesh_file: Union[str, Path, None] = None,
    n: int = 2,
):
    """Intersection polyline of two slices.

    Works for any pair of the slice kinds of :func:`plot_model_slices`:
    horizontal maps (``"map"``), the axis-parallel sections (``"ns"`` /
    ``"ew"``) and vertical or dipping planes (``"plane"``, also a resolved
    ``"profile"``). Two slices are planes, so they meet in a straight line;
    that line is clipped to (1) the ROI box ``xlim`` x ``ylim`` x ``zlim``
    (the mesh bounding box where a limit is ``None`` and ``mesh_file`` is
    given) and (2) the finite extent each slice carries itself (``xlim`` /
    ``ylim`` / ``zlim`` keys of the spec, in the frame of that slice; see
    :func:`_slice_frame`). The result is the part of the line that lies on
    both panels.

    Parameters
    ----------
    slice_a, slice_b
        Slice specs with positions in model-local **metres**, as passed to
        :func:`plot_model_slices` (output of ``fem.resolve_slice_positions``;
        for km settings ``fem.slices_km_to_m`` / ``fem.plane_spec_km_to_m``).
        ``z0``, ``point[2]`` and ``zlim`` are depths, positive down.
    xlim, ylim, zlim
        ROI box ``[min, max]`` in model-local metres (``zlim`` = depth).
        ``None`` = unlimited, or the mesh extent if ``mesh_file`` is given.
    mesh_file
        ``mesh.dat``; only used to fill limits that are ``None``.
    n
        Number of vertices of the returned polyline (>= 2, evenly spaced);
        2 = the end points.

    Returns
    -------
    points : ndarray, shape (n, 3), or ``None``
        Vertices ``[x, y, z]`` in model-local metres (z = depth, positive
        down), ordered along the line; the direction is the one in which the
        largest component of the cross product of the two normals is
        positive. Feed it to the ``polylines`` argument of
        :func:`plot_model_slices` as ``dict(points=(points, "model"))``.
        ``None`` if the slices are parallel or the same plane, if the line
        misses the clip region, or if it touches it in a single point.

    Raises
    ------
    ValueError
        A spec is not in model-local metres (CRS-tagged ``x0`` / ``point``,
        unresolved ``"profile"``), an unknown ``kind``, ``dip`` outside
        [0, 180], ``n`` < 2, or the line is unbounded (no limit of any kind
        stops it in one direction).

    Notes
    -----
    The line lies exactly in both planes (checked to ~1e-9 m on random
    planes); the clip region is closed, so a line lying on a face of the box
    (e.g. a map exactly at ``zlim[0]``) is kept.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    if int(n) < 2:
        raise ValueError(f"n must be >= 2, got {n!r}.")
    pa, na, ea = _slice_frame(slice_a)
    pb, nb, eb = _slice_frame(slice_b)

    d = np.cross(na, nb)
    dn = float(np.linalg.norm(d))
    if dn < 1.0e-9:
        return None                       # parallel, or the same plane
    d = d / dn
    if d[int(np.argmax(np.abs(d)))] < 0.0:
        d = -d
    # point of the line: p0 = alpha*na + beta*nb with na.p0 = ha, nb.p0 = hb
    c = float(na @ nb)
    ha, hb = float(na @ pa), float(nb @ pb)
    p0 = ((ha - hb * c) * na + (hb - ha * c) * nb) / (1.0 - c * c)

    lims = [xlim, ylim, zlim]
    if mesh_file is not None and any(l is None for l in lims):
        nodes = _load_mesh(mesh_file).nodes
        lims = [l if l is not None
                else (float(nodes[:, k].min()), float(nodes[:, k].max()))
                for k, l in enumerate(lims)]
    cons = list(ea) + list(eb)
    for k, lim in enumerate(lims):
        if lim is not None:
            cons.append((_UNIT_XYZ[k], float(min(lim)), float(max(lim))))

    # Clip the parametrised line p0 + t*d to every slab lo <= a.p <= hi.
    tol = 1.0e-6                          # metres
    t_lo, t_hi = -math.inf, math.inf
    for a, lo, hi in cons:
        s0, s1 = float(a @ p0), float(a @ d)
        if abs(s1) < 1.0e-12:             # line parallel to the slab
            if s0 < lo - tol or s0 > hi + tol:
                return None
            continue
        t1, t2 = (lo - s0) / s1, (hi - s0) / s1
        if t1 > t2:
            t1, t2 = t2, t1
        t_lo, t_hi = max(t_lo, t1), min(t_hi, t2)
    if not (math.isfinite(t_lo) and math.isfinite(t_hi)):
        raise ValueError(
            "The intersection line is unbounded: give xlim / ylim / zlim, "
            "mesh_file, or slices that carry their own limits.")
    if t_hi - t_lo <= tol:                # no overlap, or a single point
        return None
    t = np.linspace(t_lo, t_hi, int(n))
    return p0[None, :] + t[:, None] * d[None, :]


def slice_intersection_polylines(
    slices: Sequence[dict],
    *,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    style: Optional[dict] = None,
    **kwargs,
) -> dict:
    """``polylines`` entries for the intersections of slices.

    Convenience wrapper of :func:`slice_intersection_polyline` for
    :func:`plot_model_slices`: returns a dict that can be passed (or merged
    into the user's dict) as its ``polylines`` argument, e.g. to mark where
    the sections of a figure cross each other.

    Parameters
    ----------
    slices
        Resolved slice specs in model-local metres (the ``slices`` of
        :func:`plot_model_slices`).
    pairs
        List of ``(i, j)`` 0-based indices into ``slices``; ``None`` = every
        pair ``i < j``. Pairs that do not intersect (parallel, outside the
        clip region) are skipped.
    style
        ``Line2D`` keywords of the lines; default ``color="k"``,
        ``linestyle="--"``, ``linewidth=1.0`` (aliases ``c`` / ``ls`` /
        ``lw`` accepted).
    **kwargs
        ``xlim``, ``ylim``, ``zlim``, ``mesh_file``, ``n`` of
        :func:`slice_intersection_polyline`.

    Returns
    -------
    dict
        ``{"slice<i>_slice<j>": entry}``. Each entry has the CRS-tagged
        ``points`` ``(array, "model")``, a ``label`` ("<slice i> x <slice
        j>", from the slice titles), ``style``, ``max_dist=0`` (on a vertical
        section the line shows only where it lies in the section, i.e. on
        slice ``i`` and ``j`` themselves) and ``z_range`` = depth range of the
        line (on a map the line shows only where the map cuts it).

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    specs = list(slices)
    if pairs is None:
        pairs = [(i, j) for i in range(len(specs))
                 for j in range(i + 1, len(specs))]
    out = {}
    for i, j in pairs:
        if not (0 <= i < len(specs) and 0 <= j < len(specs)) or i == j:
            raise ValueError(
                f"pairs entry {(i, j)!r}: two different indices in "
                f"0..{len(specs) - 1} are needed.")
        pts = slice_intersection_polyline(specs[i], specs[j], **kwargs)
        if pts is None:
            continue
        out[f"slice{i}_slice{j}"] = dict(
            points=(pts, "model"),
            label=f"{_slice_label(specs[i])} x {_slice_label(specs[j])}",
            style=_line_style(style, color="k", linestyle="--", linewidth=1.0),
            max_dist=0.0,
            z_range=[float(pts[:, 2].min()), float(pts[:, 2].max())],
        )
    return out


def _is_hidden_slice(spec) -> bool:
    """``True`` for a slice spec with ``panel=False`` (overlay source only).

    Such a spec is not drawn as a panel of its own; its ``overlay`` lines
    (:func:`slice_overlay_polylines`) are still drawn on the displayed panels.

    Added 2026-11-12, Claude Sonnet 5.5 (Anthropic).
    """
    return isinstance(spec, dict) and spec.get("panel", True) is False


#: Opacity far outside the defining points of a fault plane when the spec has
#: no ``alpha_outside`` (see :func:`_fault_limit_range`).
_FAULT_ALPHA_OUTSIDE = 0.25
#: Width [km] over which the opacity falls from 1 (at the defining points) to
#: ``alpha_outside`` when the spec has no ``fade_km``.
_FAULT_FADE_KM = 2.0
#: Number of steps of that linear fade (lines: pieces of different opacity,
#: fault panel: layers of the veil, per side).
_FAULT_FADE_STEPS = 16


def _fault_limit_range(spec):
    """Along-strike stretch of a fault plane that lies between its points.

    A ``kind="profile"`` entry of ``femtic.resolve_slice_positions`` (a fault
    from two surface points, optionally with a ``dip``) is resolved to a plane
    spec that carries the two points as ``p1_model`` / ``p2_model`` and the
    anchor ``point`` (the midpoint of p1-p2). The part of the plane between
    the two points -- along strike, whatever the depth -- is the stretch that
    the data define; the rest is an extrapolation. This returns that stretch
    and how the opacity falls off outside it:

    ``limit_km`` (spec key, km, default ``0.0`` for a fault spec): the
        stretch is widened at both ends by ``limit_km`` (``> 0``) or narrowed
        by ``-limit_km`` (``< 0``); ``0`` = exactly p1 ... p2. ``None`` =
        no distinction (the plane is drawn alike everywhere, as before). A
        fault spec is one with ``dip != 90`` or with ``overlay``; a plain
        vertical fence section (``dip = 90``, no ``overlay``) is left as it
        was unless it carries ``limit_km`` itself.
    ``alpha_outside`` (spec key, ``0 ... 1``, default 0.25): opacity of the
        plane far outside the stretch -- of the overlay lines on the other
        panels (relative to their own ``alpha``), and of the model on the
        fault panel itself (faded towards white). ``0`` = fully transparent
        there, ``1`` = no difference.
    ``fade_km`` (spec key, km, default 2.0): width of the linear fade from
        full opacity at the ends of the stretch to ``alpha_outside``, like
        ``alpha_mode="fade"``; ``0`` (or ``None``) = abrupt step at the ends.

    Returns
    -------
    ``(lo, hi, alpha_outside, fade)`` or ``None``
        ``lo`` / ``hi`` = along-strike distance [m] from ``point`` (``hi <=
        lo`` is an empty stretch: everything is outside), ``fade`` = width of
        the fade [m]; ``None`` = no limit (not a two-point spec, or
        ``limit_km=None``).

    Raises
    ------
    ValueError
        ``limit_km`` is not a number / ``None``, ``alpha_outside`` is not in
        [0, 1], or ``fade_km`` is not a number >= 0 / ``None``.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic); ``fade`` the same day.
    """
    if (not isinstance(spec, dict) or "p1_model" not in spec
            or "p2_model" not in spec or "point" not in spec):
        return None
    fault_like = (abs(float(spec.get("dip", 90.0)) - 90.0) > 1.0e-6
                  or bool(spec.get("overlay")))
    lim = spec.get("limit_km", 0.0 if fault_like else None)
    if lim is None:
        return None
    if (isinstance(lim, bool) or not isinstance(lim, (int, float, np.integer,
                                                      np.floating))
            or not math.isfinite(float(lim))):
        raise ValueError(
            f"slice spec: limit_km = {lim!r} must be a number of km "
            "(widens the defining stretch p1-p2 at both ends, negative = "
            "narrows it) or None (no limit).")
    a_out = spec.get("alpha_outside", _FAULT_ALPHA_OUTSIDE)
    if (isinstance(a_out, bool)
            or not isinstance(a_out, (int, float, np.integer, np.floating))
            or not 0.0 <= float(a_out) <= 1.0):
        raise ValueError(
            f"slice spec: alpha_outside = {a_out!r} must be a number in "
            "[0, 1] (opacity far outside the defining points).")
    fd = spec.get("fade_km", _FAULT_FADE_KM)
    if fd is None:
        fd = 0.0
    if (isinstance(fd, bool)
            or not isinstance(fd, (int, float, np.integer, np.floating))
            or not math.isfinite(float(fd)) or float(fd) < 0.0):
        raise ValueError(
            f"slice spec: fade_km = {fd!r} must be a number of km >= 0 "
            "(width of the fade from full opacity at the defining points "
            "to alpha_outside; 0 = abrupt) or None.")
    p0, u = _strike_frame(spec)
    t = [float((np.asarray(spec[k], dtype=float)[:2] - p0[:2]) @ u[:2])
         for k in ("p1_model", "p2_model")]
    m = float(lim) * 1000.0
    lo, hi = min(t) - m, max(t) + m
    if hi <= lo:                                  # narrowed away
        lo = hi = 0.5 * (lo + hi)
    return lo, hi, float(a_out), float(fd) * 1000.0


def _strike_frame(spec):
    """Anchor ``(3,)`` (z = 0) and horizontal strike unit vector ``(3,)``.

    The along-strike distance of a point ``P`` is ``(P - p0) @ u``; ``point``
    and ``strike`` of a resolved plane spec.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    sr = math.radians(float(spec.get("strike", 0.0)))
    u = np.array([math.sin(sr), math.cos(sr), 0.0])
    p0 = np.zeros(3)
    p0[:2] = np.asarray(spec["point"], dtype=float)[:2]
    return p0, u


def _fault_cuts(rng):
    """Along-strike distances at which a fault line must be cut.

    The ends of the defining stretch and, for a fade, the
    ``_FAULT_FADE_STEPS`` steps of the fade on both sides (the opacity is
    constant between two cuts). ``[]`` for an empty stretch.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    lo, hi, _a, fade = rng
    if hi <= lo:
        return []
    cuts = [lo, hi]
    if fade > 0.0:
        w = fade / _FAULT_FADE_STEPS
        cuts += [lo - k * w for k in range(1, _FAULT_FADE_STEPS + 1)]
        cuts += [hi + k * w for k in range(1, _FAULT_FADE_STEPS + 1)]
    return cuts


def _refine_polyline_at_strike(pts, spec, cuts):
    """Insert vertices into a 3-D polyline where it crosses ``cuts``.

    ``pts`` ``(n, 3)`` model-local metres, ``cuts`` along-strike distances
    [m] from the spec's ``point`` (see :func:`_strike_frame`). The distance is
    linear along a segment, so the new vertices are exact; the shape of the
    polyline does not change. Returns an ``(m, 3)`` array, ``m >= n``.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    P = np.asarray(pts, dtype=float)
    cuts = np.asarray(list(cuts), dtype=float)
    if cuts.size == 0:
        return P
    p0, u = _strike_frame(spec)
    t = (P - p0) @ u
    verts = [P[0]]
    for i in range(P.shape[0] - 1):
        a, b, ta, tb = P[i], P[i + 1], float(t[i]), float(t[i + 1])
        if tb != ta:
            fr = (cuts - ta) / (tb - ta)
            for f in np.sort(fr[(fr > 0.0) & (fr < 1.0)]):
                verts.append(a + f * (b - a))
        verts.append(b)
    return np.asarray(verts)


def _fault_alpha_fn(spec, rng):
    """Opacity factor of a fault line as a function of the position.

    Returns ``fn(P)``: ``P`` ``(m, 3)`` model-local metres -> ``(m,)``
    factors in ``[alpha_outside, 1]``: 1 between the defining points, then
    falling linearly over ``fade`` to ``alpha_outside`` (a step at the ends if
    ``fade = 0``; ``alpha_outside`` everywhere for an empty stretch). It is
    applied to the segment midpoints of a line that was cut at
    :func:`_fault_cuts`, so the opacity is constant on each segment. ``rng``
    = :func:`_fault_limit_range` of ``spec``.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    lo, hi, a_out, fade = rng
    p0, u = _strike_frame(spec)

    def fn(P):
        P = np.asarray(P, dtype=float)
        t = (P - p0) @ u
        if hi <= lo:
            return np.full(t.shape, a_out)
        d = np.maximum(np.maximum(lo - t, t - hi), 0.0)
        if fade > 0.0:
            return 1.0 - (1.0 - a_out) * np.minimum(d / fade, 1.0)
        return np.where(d > 1.0e-6, a_out, 1.0)

    return fn


def _fault_veil(ax, rng, scale):
    """Fade a fault panel outside the defining points of the fault.

    ``rng`` = ``(lo, hi, alpha_outside, fade)`` of :func:`_fault_limit_range`
    (``None`` = nothing to do), ``scale`` = display units per metre of the
    along-strike axis. White rectangles lie over the panel's whole height
    outside ``lo ... hi``; they are added with ``add_artist`` (data and axis
    limits stay as they are), above the model and below the lines (zorder 6 <
    7). The opacity of the model falls linearly from 1 at the ends of the
    stretch to ``alpha_outside`` over ``fade`` (the same staircase of
    ``_FAULT_FADE_STEPS`` steps as the overlay lines): every step is one more
    rectangle that reaches from the start of the step to the border, with an
    opacity chosen such that the stacked layers give the wanted total; there
    is no seam between steps. ``fade = 0``: one rectangle of opacity ``1 -
    alpha_outside`` per side. Returns ``True`` if something was drawn.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    if rng is None:
        return False
    lo, hi, a_out, fade = rng
    if a_out >= 1.0:
        return False
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory
    big = 1.0e9
    tr = blended_transform_factory(ax.transData, ax.transAxes)

    def add(x0, x1, alpha):
        ax.add_artist(Rectangle((x0, 0.0), x1 - x0, 1.0, transform=tr,
                                facecolor="white", edgecolor="none",
                                alpha=alpha, zorder=6))

    if hi <= lo:
        add(-big, big, 1.0 - a_out)
    elif fade <= 0.0:
        add(-big, lo * scale, 1.0 - a_out)
        add(hi * scale, big, 1.0 - a_out)
    else:
        nst = _FAULT_FADE_STEPS
        w = fade / nst
        # total veil opacity V_k of step k (middle of the step), the last
        # one = beyond the fade; layer k adds what is missing to V_k
        v = [0.0] + [(1.0 - a_out) * (k - 0.5) / nst
                     for k in range(1, nst + 1)] + [1.0 - a_out]
        for k in range(1, nst + 2):
            a_k = 1.0 - (1.0 - v[k]) / (1.0 - v[k - 1])
            if a_k <= 1.0e-9:
                continue
            d0 = (k - 1) * w
            add(-big, (lo - d0) * scale, a_k)
            add((hi + d0) * scale, big, a_k)
    return True


def _fade_line_class():
    """The ``Line2D`` subclass with an opacity per segment (built on demand).

    Matplotlib is imported here, not at module level (as everywhere in this
    module). The class is also published as ``_FadeLine2D`` of this module.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    cls = globals().get("_FadeLine2D")
    if cls is not None:
        return cls
    import matplotlib as mpl
    from matplotlib.lines import Line2D

    class _FadeLine2D(Line2D):
        """``Line2D`` whose opacity differs from segment to segment.

        ``seg_alpha`` (keyword) = one factor in ``[0, 1]`` per segment
        (``len(x) - 1`` values; a segment with a NaN end point is not drawn
        anyway); the opacity of a segment is ``alpha`` of the line times its
        factor, 0 = not drawn. Matplotlib has no such line; this one draws,
        at draw time, **stacked layers**: one per factor value, from the
        lowest up, each layer being the segments whose factor is at least
        that value (runs of consecutive segments, drawn as lines of their
        own with the transform, clip and style of this one), with the
        opacity that adds up to the wanted one. Edges of different layers
        never meet, so there is no seam where the opacity changes (side by
        side translucent lines would leave a light pixel there). Every
        layer takes the dash pattern at the phase it has there (arc length
        in display space from the start of the piece), so a dotted or dashed
        line fades without a hitch; a break (NaN row) restarts the pattern
        as in a plain ``Line2D``. All layers have butt caps (nothing sticks
        out, in particular not a faint stub where a layer starts); so a
        solid line is half a line width shorter at each end than a plain
        one. No markers. In a legend it appears as the plain line.
        """

        _MAX_LEVELS = 64

        def __init__(self, xdata, ydata, *, seg_alpha, **kwargs):
            super().__init__(xdata, ydata, **kwargs)
            self._seg_alpha = np.asarray(seg_alpha, dtype=float)

        def _dash_phase_base(self):
            """(offset, on-off sequence) in line-width-free units."""
            pat = getattr(self, "_unscaled_dash_pattern", None)
            if pat is None:
                try:
                    from matplotlib.lines import _get_dash_pattern
                    pat = _get_dash_pattern(self.get_linestyle())
                except Exception:           # unknown version: no phase
                    pat = (0.0, None)
            return float(pat[0] or 0.0), pat[1]

        def draw(self, renderer):
            if not self.get_visible():
                return
            xy = self.get_xydata()
            seg = self._seg_alpha
            if xy.shape[0] < 2 or seg.shape[0] != xy.shape[0] - 1:
                return super().draw(renderer)
            nseg = xy.shape[0] - 1
            ok = np.isfinite(xy).all(axis=1)
            good = ok[:-1] & ok[1:] & np.isfinite(seg)
            fac = np.where(good, np.clip(seg, 0.0, 1.0), np.nan)
            fac = np.round(fac * 255.0) / 255.0          # the renderer's 8 bit
            lev = np.unique(fac[np.isfinite(fac) & (fac > 0.0)])
            if lev.size > self._MAX_LEVELS:              # arbitrary factors
                fac = np.round(fac * 32.0) / 32.0
                lev = np.unique(fac[np.isfinite(fac) & (fac > 0.0)])
            if lev.size == 0:
                self.stale = False
                return
            # arc length [points] at every vertex since the start of its
            # piece (restarts after a break), for the dash phase
            disp = self.get_transform().transform(np.where(ok[:, None], xy, 0.0))
            ppp = float(renderer.points_to_pixels(1.0)) or 1.0
            ln = np.hypot(*(disp[1:] - disp[:-1]).T) / ppp
            s_at = np.zeros(xy.shape[0])
            for i in range(nseg):
                s_at[i + 1] = s_at[i] + ln[i] if (ok[i] and ok[i + 1]) else 0.0
            off, seq = self._dash_phase_base()
            period = float(np.sum(seq)) if seq is not None else 0.0
            lw = float(self.get_linewidth())
            scale = lw if (mpl.rcParams["lines.scale_dashes"] and lw > 0.0) \
                else 1.0
            base = self.get_alpha()
            base = 1.0 if base is None else float(base)
            prev = 0.0
            for k, fv in enumerate(lev):
                # total opacity base * fv from what lies underneath
                # (base * prev) and this layer
                a_k = 1.0 - (1.0 - base * fv) / (1.0 - base * prev)
                prev = float(fv)
                if a_k <= 0.0:
                    continue
                m = good & (fac >= fv - 1.0e-9)
                i = 0
                while i < nseg:
                    if not m[i]:
                        i += 1
                        continue
                    j = i
                    while j + 1 < nseg and m[j + 1]:
                        j += 1
                    tmp = Line2D(xy[i:j + 2, 0], xy[i:j + 2, 1])
                    tmp.update_from(self)
                    tmp.set_marker("None")
                    tmp.set_alpha(min(a_k, 1.0))
                    if period > 0.0:
                        tmp.set_linestyle(((off + s_at[i] / scale) % period,
                                           tuple(float(v) for v in seq)))
                    tmp.set_solid_capstyle("butt")
                    tmp.set_dash_capstyle("butt")
                    tmp.draw(renderer)
                    i = j + 1
            self.stale = False

    _FadeLine2D.__module__ = __name__
    globals()["_FadeLine2D"] = _FadeLine2D
    return _FadeLine2D


def _add_overlay_line(ax, xy, seg, kw):
    """Add one overlay line to ``ax`` (``add_artist``); returns the artist.

    ``seg`` = opacity factor per segment of ``xy`` or ``None``; a line whose
    factors are all 1 is a plain ``Line2D``, any other one a
    :func:`_fade_line_class` line.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    from matplotlib.lines import Line2D
    if seg is not None:
        fin = seg[np.isfinite(seg)]
        if fin.size and float(fin.min()) < 1.0:
            line = _fade_line_class()(xy[:, 0], xy[:, 1], seg_alpha=seg, **kw)
            ax.add_artist(line)
            return line
    line = Line2D(xy[:, 0], xy[:, 1], **kw)
    ax.add_artist(line)
    return line


def slice_overlay_polylines(
    slices: Sequence[dict],
    *,
    xlim=None,
    ylim=None,
    zlim=None,
    mesh_file: Union[str, Path, None] = None,
    n: int = 2,
) -> dict:
    """``polylines`` entries that draw flagged slices on all the other panels.

    A slice spec flags itself with the key ``overlay`` -- ``True`` or a dict
    of ``Line2D`` keywords (default ``color="k"``, ``linestyle="-"``,
    ``linewidth=1.5``; aliases ``c`` / ``ls`` / ``lw`` accepted; an optional
    ``label`` is the legend text, default the slice title, ``None`` = no
    legend entry). For every other panel ``j`` the line in which the flagged
    slice meets it (:func:`slice_intersection_polyline`) becomes one entry,
    drawn on panel ``j`` only: on a map the trace of the plane at that depth,
    on a ns / ew / plane section the line in which the plane cuts the
    section.

    **Defining points.** For a fault from two surface points (a resolved
    ``kind="profile"`` with ``dip != 90``, or with ``overlay``) the spec keys
    ``limit_km`` (default 0.0), ``alpha_outside`` (default 0.25) and
    ``fade_km`` (default 2.0) make every line weaker outside the stretch
    between p1 and p2 (widened by ``limit_km`` km at both ends, narrowed if
    negative): full opacity (the style given) inside, then falling linearly
    over ``fade_km`` km to ``alpha_outside`` times the style's ``alpha``
    (``0`` = fully transparent, like ``alpha_mode="fade"``; ``fade_km=0`` =
    abrupt step), so the extrapolated fault is visible but weaker.
    ``limit_km=None`` switches this off (one plain line, as before). The line
    is cut at the ends of the stretch and at the steps of the fade, and its
    entry carries ``alpha_fn`` (see ``polylines`` of
    :func:`plot_model_slices`), the opacity factor per segment. See
    :func:`_fault_limit_range`.

    The typical use is a **fault plane**: a dipping ``"plane"`` (or
    ``kind="profile"`` with ``dip`` in :func:`femtic.resolve_slice_positions`,
    a fault from two surface points) with ``overlay=True`` shows its trace on
    every map and its dipping line on every section.

    A spec with ``panel=False`` is **not a panel**: it only supplies its
    ``overlay`` lines, which then appear on every displayed slice. Without it
    (the default ``panel=True``) the flagged slice is also a panel of its own
    -- the model on the fault plane -- and carries no line itself. The
    panel numbers ``j`` (and the ``panels=[j]`` of the entries) count the
    displayed slices only.

    Parameters
    ----------
    slices
        Resolved slice specs in model-local metres (the ``slices`` of
        :func:`plot_model_slices`).
    xlim, ylim, zlim, mesh_file, n
        As for :func:`slice_intersection_polyline`: ROI box in metres
        (``zlim`` = depth); a limit that is ``None`` is unlimited, or the
        mesh extent if ``mesh_file`` is given. The finite extents the specs
        carry themselves (``xlim`` / ``ylim`` of a plane, relative to its
        ``point``) clip the lines too, e.g. ``ylim=[0, ...]`` keeps a fault
        below its trace.

    Returns
    -------
    dict
        ``{"overlay<i>_slice<j>": entry}`` (``i`` = index of the flagged
        spec in ``slices``, ``j`` = number of the displayed panel); each entry
        has the CRS-tagged ``points`` ``(array, "model")``, ``label``,
        ``style``, ``max_dist=0`` and ``panels=[j]`` (and ``alpha_fn`` for a
        fault limited to its defining points). Panels the flagged slice does
        not meet (parallel, outside the clip region), or of which nothing is
        visible (``alpha_outside=0`` and the line outside the stretch), get
        no entry.
        Merge it into the ``polylines`` of :func:`plot_model_slices` (which
        does so by itself for slices carrying ``overlay``, as does
        :func:`plot_ensemble_slices`).

    Raises
    ------
    ValueError
        ``overlay`` is neither a bool nor a dict, or the errors of
        :func:`slice_intersection_polyline` (unresolved specs, unbounded
        line).

    Added 2026-11-12, Claude Sonnet 5.5 (Anthropic).
    """
    specs = list(slices)
    # displayed panels: spec indices without panel=False, in order
    shown = [k for k, sp in enumerate(specs) if not _is_hidden_slice(sp)]
    out = {}
    for i, sp in enumerate(specs):
        ov = sp.get("overlay") if isinstance(sp, dict) else None
        if ov is None or ov is False:
            continue
        if ov is True:
            ov = {}
        if not isinstance(ov, dict):
            raise ValueError(
                f"slice[{i}]: overlay must be True or a dict of Line2D "
                f"keywords, got {ov!r}.")
        style = dict(ov)
        label = style.pop("label", _slice_label(sp))
        style = _line_style(style, color="k", linestyle="-", linewidth=1.5)
        rng = _fault_limit_range(sp)       # None = no limit (as before)
        for jpos, j in enumerate(shown):
            if j == i:
                continue
            pts = slice_intersection_polyline(
                sp, specs[j], xlim=xlim, ylim=ylim, zlim=zlim,
                mesh_file=mesh_file, n=n)
            if pts is None:
                continue
            ent = dict(points=(pts, "model"), label=label,
                       style=dict(style), max_dist=0.0, panels=[jpos])
            if rng is not None:
                # opacity 1 between the defining points, falling to
                # alpha_outside outside: cut the line where the opacity
                # changes, give the entry the factor as a function
                pts = _refine_polyline_at_strike(pts, sp, _fault_cuts(rng))
                fn = _fault_alpha_fn(sp, rng)
                if not np.any(fn(0.5 * (pts[:-1] + pts[1:])) > 0.0):
                    continue                   # nothing of it shows
                ent["points"] = (pts, "model")
                ent["alpha_fn"] = fn
            out[f"overlay{i}_slice{jpos}"] = ent
    return out


def _overlay_piece_xy(pl, kind, *, z0=None, section=None):
    """Display coordinates of one prepared overlay line on one panel.

    ``pl`` = entry of :func:`_prepare_polylines`; ``kind`` = panel kind
    (``"map"`` or a vertical kind). Map: ``(x, y)`` of the whole line, or
    ``None`` if its ``z_range`` does not contain the map depth ``z0``.
    Vertical panel: ``section = (point, normal, u_ax, v_ax, to_disp)``, the
    parts of the line within ``max_dist`` of the plane are projected in with
    ``to_disp(u, v)``. Returns an ``(m, 2)`` array with NaN rows between
    pieces, or ``None`` if nothing of the line shows. The same rules as the
    panel drawing of :func:`plot_model_slices`, without its scale and offset.

    Added 2026-11-12, Claude Sonnet 5.5 (Anthropic).
    """
    res = _overlay_piece_xy_alpha(pl, kind, z0=z0, section=section)
    return None if res is None else res[0]


def _segment_factors(pl, Q):
    """Opacity factors of the segments of a 3-D piece ``Q`` of an overlay line.

    ``None`` if the entry has no ``alpha_fn``; else ``alpha_fn`` of the
    segment midpoints (``len(Q) - 1`` values).

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    fn = pl.get("alpha_fn")
    if fn is None:
        return None
    Q = np.asarray(Q, dtype=float)
    return np.asarray(fn(0.5 * (Q[:-1] + Q[1:])), dtype=float)


def _join_pieces(pieces, facs):
    """Stack 2-D pieces with NaN rows between them; same for the factors.

    ``pieces`` = list of ``(k, 2)`` arrays, ``facs`` = list of the factor
    arrays (``k - 1`` values) or ``None``. Returns ``(xy, seg)``: ``seg`` has
    ``len(xy) - 1`` values (NaN for the two segments at every break), or is
    ``None`` without factors.

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    gap = np.full((1, 2), np.nan)
    xy = np.vstack([q for pc in pieces for q in (pc, gap)][:-1])
    if facs is None:
        return xy, None
    nan2 = np.full(2, np.nan)
    seg = np.concatenate([q for f in facs for q in (f, nan2)][:-1])
    return xy, seg


def _overlay_piece_xy_alpha(pl, kind, *, z0=None, section=None):
    """As :func:`_overlay_piece_xy`, with the opacity factor per segment.

    Returns ``(xy, seg)`` or ``None``; ``seg`` is ``None`` for an entry
    without ``alpha_fn`` (see :func:`slice_overlay_polylines`), else an array
    with one factor per segment of ``xy`` (NaN where ``xy`` has a break).

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    P = pl["pts"]
    if kind == "map":
        zr = pl["z_range"]
        if zr is not None and not (zr[0] - 1e-3 <= z0 <= zr[1] + 1e-3):
            return None
        pieces = [np.column_stack([P[:, 0], P[:, 1]])]
        facs = None if pl.get("alpha_fn") is None else [
            _segment_factors(pl, P)]
    else:
        point, normal, u_ax, v_ax, to_disp = section
        pieces, facs = [], ([] if pl.get("alpha_fn") is not None else None)
        for Q in _clip_polyline_to_slab(P, point, normal, pl["max_dist"]):
            X, Y = to_disp(Q @ u_ax, Q @ v_ax)
            pieces.append(np.column_stack([X, Y]))
            if facs is not None:
                facs.append(_segment_factors(pl, Q))
    if not pieces:
        return None
    return _join_pieces(pieces, facs)


def _clip_polyline_to_slab(points, point, normal, dmax):
    """Parts of a 3-D polyline within ``dmax`` of a plane.

    ``points`` ``(m, 3)``; plane through ``point`` with unit ``normal``.
    Returns a list of ``(k, 3)`` arrays (k >= 2): the pieces of the polyline
    with ``|(p - point) . normal| <= dmax`` (plus 1 mm, so that a line lying
    in the plane survives round-off), cut exactly at the slab faces. The
    signed distance is linear along a segment, so each segment is clipped
    in closed form. ``dmax=None`` = the whole polyline. Pieces shorter than
    1 cm (transversal crossings of the plane for ``dmax`` ~ 0) are dropped.
    """
    P = np.asarray(points, dtype=float)
    if dmax is None:
        return [P]
    D = float(dmax) + 1.0e-3
    dist = (P - point) @ normal
    pieces, cur = [], None
    for i in range(P.shape[0] - 1):
        a, b = P[i], P[i + 1]
        da, db = float(dist[i]), float(dist[i + 1])
        if abs(db - da) < 1.0e-12:        # segment parallel to the plane
            iv = (0.0, 1.0) if abs(da) <= D else None
        else:
            s1, s2 = (-D - da) / (db - da), (D - da) / (db - da)
            t0, t1 = max(0.0, min(s1, s2)), min(1.0, max(s1, s2))
            iv = (t0, t1) if t0 <= t1 else None
        if iv is None:
            if cur is not None:
                pieces.append(cur)
                cur = None
            continue
        t0, t1 = iv
        if cur is None or t0 > 0.0:       # a new piece starts in this segment
            if cur is not None:
                pieces.append(cur)
            cur = [a + t0 * (b - a)]
        cur.append(a + t1 * (b - a))
        if t1 < 1.0:                      # ... and ends in it
            pieces.append(cur)
            cur = None
    if cur is not None:
        pieces.append(cur)
    # A piece shorter than 1 cm is invisible at any plot scale; it only arises
    # where the polyline crosses the plane transversally while dmax is ~0
    # (e.g. an intersection line piercing another section): drop it.
    total = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    min_len = 1.0e-2 if total >= 1.0e-2 else 0.0
    out = []
    for c in pieces:
        c = np.asarray(c)
        if len(c) >= 2 and float(
                np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) >= min_len:
            out.append(c)
    return out


def _prepare_polylines(
    polylines,
    *,
    projection_dist,
    latlon_to_model_fn,
    utm_zone,
    utm_northern,
    utm_origin_e,
    utm_origin_n,
):
    """Validate the ``polylines`` dict of :func:`plot_model_slices`.

    Returns a list of dicts (``name``, ``pts`` (m, 3) model-local metres,
    ``label``, ``style``, ``color``, ``kinds`` (frozenset of panel kinds or
    ``None``), ``max_dist`` [m] or ``None``, ``z_range``, ``panels``
    (frozenset of 0-based panel indices or ``None``), ``alpha_fn`` (function
    or ``None``)). See the
    ``polylines`` parameter of :func:`plot_model_slices` for the format.
    """
    if not polylines:
        return []
    if not isinstance(polylines, dict):
        raise TypeError(
            "polylines must be a dict {name: entry}, got "
            f"{type(polylines).__name__}.")
    out = []
    for idx, (name, ent) in enumerate(polylines.items()):
        if not isinstance(ent, dict):          # shorthand: just the points
            ent = {"points": ent}
        if "points" not in ent:
            raise ValueError(f"polylines[{name!r}]: key 'points' is missing.")
        raw, crs = ent["points"], "model"
        if (isinstance(raw, (list, tuple)) and len(raw) == 2
                and isinstance(raw[1], str)):
            raw, crs = raw
        crs = str(crs).strip().lower()
        try:
            arr = np.array(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"polylines[{name!r}]: points are not numeric: {exc}") from exc
        if arr.ndim != 2 or arr.shape[1] not in (2, 3) or arr.shape[0] < 2:
            raise ValueError(
                f"polylines[{name!r}]: points must be an (n, 2) or (n, 3) "
                f"array with n >= 2, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"polylines[{name!r}]: points must be finite.")
        if arr.shape[1] == 2:                  # no depth given: z = 0
            arr = np.column_stack([arr, np.zeros(arr.shape[0])])
        if crs == "utm":
            arr[:, 0] -= float(utm_origin_e)
            arr[:, 1] -= float(utm_origin_n)
        elif crs in ("latlon", "lonlat"):
            if latlon_to_model_fn is None:
                raise ValueError(
                    f"polylines[{name!r}] is tagged {crs!r} but "
                    "latlon_to_model_fn was not given.")
            ilat, ilon = (0, 1) if crs == "latlon" else (1, 0)
            lat, lon = arr[:, ilat].copy(), arr[:, ilon].copy()
            if utm_zone is not None:
                import util as _utl
                try:  # median: a long line may leave the accepted window
                    _utl.check_lon_in_zone(
                        np.median(lat), np.median(lon), utm_zone)
                except ValueError as exc:
                    raise ValueError(f"polylines[{name!r}]: {exc}") from None
            arr[:, :2] = np.asarray(
                [latlon_to_model_fn(la, lo, utm_zone, utm_northern,
                                    utm_origin_e, utm_origin_n)
                 for la, lo in zip(lat, lon)], dtype=float)
        elif crs != "model":
            raise ValueError(
                f"polylines[{name!r}]: unknown CRS tag {crs!r}; choose "
                "'model', 'utm', 'latlon' or 'lonlat'.")

        kinds = ent.get("kinds")
        if kinds is not None:
            ks = set()
            for k in ((kinds,) if isinstance(kinds, str) else kinds):
                key = str(k).strip().lower()
                if key not in _POLYLINE_KINDS:
                    raise ValueError(
                        f"polylines[{name!r}]: unknown kind {k!r}; choose "
                        f"from {sorted(_POLYLINE_KINDS)}.")
                ks.update(_POLYLINE_KINDS[key])
            kinds = frozenset(ks)
        md = ent.get("max_dist")
        md = projection_dist if md is None else float(md)
        if md is not None and md < 0.0:
            raise ValueError(f"polylines[{name!r}]: max_dist must be >= 0.")
        zr = ent.get("z_range")
        if zr is not None:
            zr = (float(min(zr)), float(max(zr)))
        pn = ent.get("panels")
        if pn is not None:
            try:
                pn = frozenset(
                    int(v) for v in
                    ((pn,) if isinstance(pn, (int, np.integer)) else pn))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"polylines[{name!r}]: panels must be a panel index or "
                    f"a sequence of panel indices: {exc}") from exc
            if any(v < 0 for v in pn):
                raise ValueError(
                    f"polylines[{name!r}]: panel indices must be >= 0.")
        style = ent.get("style")
        if style is not None and not isinstance(style, dict):
            raise ValueError(f"polylines[{name!r}]: style must be a dict.")
        style = dict(style or {})
        label = style.pop("label", ent.get("label", name))
        afn = ent.get("alpha_fn")
        if afn is not None and not callable(afn):
            raise ValueError(
                f"polylines[{name!r}]: alpha_fn must be a function "
                "(m, 3) model-local metres -> (m,) opacity factors, or None.")
        out.append(dict(
            name=name, pts=arr, label=label, style=style,
            color=_POLYLINE_COLORS[idx % len(_POLYLINE_COLORS)],
            kinds=kinds, max_dist=md, z_range=zr, panels=pn, alpha_fn=afn))
    return out


# =============================================================================
# Point markers (plot_model_slices(map_markers=...)): epicentres, wells, the
# model centre, ... on the maps and on the vertical sections (2026-11-15c)
# =============================================================================
#: Keys of a ``map_markers`` entry that steer the marker itself; all other
#: keys are Line2D keywords (``marker``, ``color``, ``ms``, ``mew``,
#: ``zorder``, ``markerfacecolor``, ...) and go to the line unchanged.
_MARKER_META_KEYS = frozenset((
    "latlon", "lonlat", "name", "is_model_centre", "kinds", "depth",
    "depth_err", "max_dist", "err_color", "err_lw", "err_cap"))

#: Names accepted in the ``kinds`` key of a marker -> panel kinds.
_MARKER_KINDS = dict(_POLYLINE_KINDS, all=("map", "ns", "ew", "plane"))


def _prepare_point_markers(entries, *, latlon_to_model_fn, utm_zone,
                           utm_northern, utm_origin_e, utm_origin_n,
                           projection_dist):
    """Validate the ``map_markers`` entries; one normalised dict per marker.

    Returns a list of dicts with ``name``, ``is_centre``, ``xy`` (model-local
    metres, ``None`` if the entry cannot be placed), ``depth`` and
    ``depth_err`` (m, positive down), ``kinds`` (frozenset of panel kinds),
    ``max_dist`` (m or ``None``: distance from a section up to which the
    marker is shown), ``style`` (Line2D keywords) and ``err`` (``color``,
    ``lw``, ``cap`` of the depth bar), in the order of the entries.
    """
    out = []
    for i, ent in enumerate(entries or []):
        tag = f"map_markers[{i}]"
        if not isinstance(ent, dict):
            raise TypeError(f"{tag}: expected a dict, got "
                            f"{type(ent).__name__}.")
        centre = bool(ent.get("is_model_centre", False))
        if centre:
            xy = (0.0, 0.0)
        else:
            keys = [k for k in ("latlon", "lonlat") if ent.get(k) is not None]
            if len(keys) != 1:
                raise ValueError(
                    f"{tag}: needs exactly one of 'latlon': [lat, lon] and "
                    "'lonlat': [lon, lat] (or 'is_model_centre': True).")
            import util as _utl
            try:
                lat, lon = _utl.geo_to_latlon(
                    ent[keys[0]], keys[0],
                    None if latlon_to_model_fn is None else utm_zone)
            except ValueError as exc:
                raise ValueError(f"{tag}: {exc}") from None
            if latlon_to_model_fn is None:
                xy = None
            else:
                x_m, y_m = latlon_to_model_fn(
                    lat, lon, utm_zone, utm_northern,
                    utm_origin_e, utm_origin_n)
                xy = (float(x_m), float(y_m))

        has_depth = ent.get("depth") is not None
        depth = float(ent["depth"]) if has_depth else 0.0
        derr = ent.get("depth_err")
        derr = 0.0 if derr is None else float(derr)
        if not (np.isfinite(depth) and np.isfinite(derr) and derr >= 0.0):
            raise ValueError(f"{tag}: depth must be finite and depth_err "
                             ">= 0 (both metres, depth positive down).")
        kinds = ent.get("kinds")
        if kinds is None:
            # a marker that has a depth belongs on the sections as well; one
            # without keeps the behaviour of all earlier versions (maps only)
            kinds = "all" if has_depth else "map"
        ks = set()
        for k in ((kinds,) if isinstance(kinds, str) else kinds):
            key = str(k).strip().lower()
            if key not in _MARKER_KINDS:
                raise ValueError(
                    f"{tag}: unknown kind {k!r}; choose from "
                    f"{sorted(_MARKER_KINDS)}.")
            ks.update(_MARKER_KINDS[key])
        md = ent.get("max_dist")
        md = projection_dist if md is None else float(md)
        if md is not None and not md >= 0.0:
            raise ValueError(f"{tag}: max_dist must be >= 0.")

        if centre:
            style = dict(marker="*", markerfacecolor="yellow",
                         markeredgecolor="black", ms=14, mew=1.2, zorder=15)
            if ent.get("name") is not None:
                style["label"] = ent["name"]
        else:
            style = dict(marker=ent.get("marker", "+"),
                         color=ent.get("color", "black"),
                         ms=ent.get("ms", 8),
                         zorder=ent.get("zorder", 11),
                         label=ent.get("name", None))
        style.update({k: v for k, v in ent.items()
                      if k not in _MARKER_META_KEYS})
        ecol = ent.get("err_color")
        if ecol is None:
            ecol = style.get("markeredgecolor", style.get("mec",
                             style.get("color", "black")))
        out.append(dict(
            name=ent.get("name"), is_centre=centre, xy=xy, depth=depth,
            depth_err=derr, kinds=frozenset(ks), max_dist=md, style=style,
            err=dict(color=ecol, lw=float(ent.get("err_lw", 1.5)),
                     cap=float(ent.get("err_cap", 6.0)))))
    return out


# =============================================================================
# Shared helpers: figure titles ("auto" / none / text / per-figure dict) and
# colour bars at any side of a plot
# =============================================================================
_CBAR_SIDES = ("right", "left", "top", "bottom")


def check_cbar_location(location, *, name: str = "cbar_location"):
    """Normalise a colour-bar location setting.

    ``None``, ``""``, ``"panel"`` or ``"default"`` -> ``None`` (the plot's own
    placement, i.e. what the script did before the setting existed); ``"right"``,
    ``"left"``, ``"top"`` or ``"bottom"`` (any case, surrounding blanks
    ignored) -> that string. Anything else raises ``ValueError``.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    if location is None or location is False:
        return None
    loc = str(location).strip().lower()
    if loc in ("", "panel", "default", "none"):
        return None
    if loc not in _CBAR_SIDES:
        raise ValueError(
            f"{name} must be None, 'panel', 'right', 'left', 'top' or "
            f"'bottom', got {location!r}.")
    return loc


def resolve_title(spec, key=None, auto="", *, name: str = "TITLE", **fields):
    """Figure title from a title setting: ``"auto"``, none, text or a dict.

    ``spec`` is the setting of the script (the same forms everywhere):

    ``"auto"`` (or ``True``)
        the script's automatic title, passed as ``auto``;
    ``None``, ``False`` or ``""``
        no title (returns ``""``);
    a string
        used as given, with its ``{placeholders}`` filled in from ``key``
        (``{key}``) and the keyword ``fields`` of the call (``{label}``,
        ``{iter}``, ``{nrms}``, ... as offered by the script; format
        specifiers such as ``{nrms:.3f}`` work). Text whose braces cannot
        be filled in (unknown name, stray brace) is used as it stands and a
        note is printed;
    a dict
        one entry per figure, ``{key: value, "default": value}`` with the
        values of this list; ``key`` selects the entry, ``"default"`` (else
        ``"auto"``) covers the keys not listed (a key is also found by its
        text form, so ``0`` matches ``"0"``).

    Returns ``auto`` for the automatic title (so a caller may pass ``None``
    meaning "the plot function's own default"), ``""`` for no title, else
    the text.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic); the logic is the former
    ``_title_for()`` of femtic_ens_plot_slices.py.
    """
    if isinstance(spec, dict):
        # key as given, else its text form (0 -> "0"), else "default"
        if key in spec:
            spec = spec[key]
        elif key is not None and str(key) in spec:
            spec = spec[str(key)]
        else:
            spec = spec.get("default", "auto")
    if spec is None or spec is False:
        return ""
    if spec is True:
        return auto
    text = str(spec)
    if text.strip() == "":
        return ""
    if text.strip().lower() == "auto":
        return auto
    try:
        return text.format(key=key, **fields)
    except (KeyError, IndexError, ValueError, AttributeError) as exc:
        print(f"  {name}: cannot fill in {text!r} ({exc!r}) - used as it "
              "stands.")
        return text


def add_colorbar(fig, mappable, ax, *, location=None, shrink=None,
                 thickness=None, pad=None, label=None, label_fontsize=None,
                 tick_fontsize=None, **kwargs):
    """``fig.colorbar`` with a choice of side, length and thickness.

    Parameters
    ----------
    fig, mappable, ax
        As in ``fig.colorbar(mappable, ax=ax)``; ``ax`` may be a list of
        axes (one bar for all of them, space is taken from all of them).
    location
        ``None`` / ``"panel"`` -> exactly ``fig.colorbar(mappable, ax=ax,
        **kwargs)`` (what the plots did before this setting existed: a
        vertical bar at the right). ``"right"``, ``"left"``, ``"top"``,
        ``"bottom"`` -> the bar at that side of ``ax`` (horizontal for top
        and bottom; ticks and label on the outer side).
    shrink
        Length of the bar as a fraction of the side of ``ax`` it runs
        along (``None`` -> matplotlib's default 1.0, or what ``kwargs``
        says).
    thickness
        Thickness of the bar [inch] (``None`` -> matplotlib's default,
        1/20 of its length). Only used when ``location`` is given.
    pad
        Gap to the axes as a fraction of the axes (matplotlib's ``pad``);
        ``None`` -> matplotlib's default for that side.
    label, label_fontsize, tick_fontsize
        Optional bar label and font sizes (sizes in points); ``None``
        leaves the label / sizes to the caller.
    **kwargs
        Passed on to ``fig.colorbar`` (``extend``, ``format``, ...).

    Returns the ``Colorbar``. Raises ``ValueError`` for an invalid
    ``location`` or ``shrink`` outside (0, 1], ``thickness`` <= 0.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    loc = check_cbar_location(location)
    kw = dict(kwargs)
    if shrink is not None:
        if not (0.0 < float(shrink) <= 1.0):
            raise ValueError(f"shrink must be in (0, 1], got {shrink!r}.")
        kw["shrink"] = float(shrink)
    if pad is not None:
        kw["pad"] = float(pad)
    if loc is not None:
        kw["location"] = loc
        if thickness is not None:
            t_in = float(thickness)
            if not t_in > 0.0:
                raise ValueError(
                    f"thickness must be > 0 (inch), got {thickness!r}.")
            axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) \
                else [ax]
            axes = [a for a in np.ravel(axes)]
            fw, fh = fig.get_size_inches()
            x0 = min(a.get_position().x0 for a in axes)
            x1 = max(a.get_position().x1 for a in axes)
            y0 = min(a.get_position().y0 for a in axes)
            y1 = max(a.get_position().y1 for a in axes)
            w_in, h_in = (x1 - x0) * fw, (y1 - y0) * fh
            along, across = ((h_in, w_in) if loc in ("right", "left")
                             else (w_in, h_in))
            length = kw.get("shrink", 1.0) * along
            kw["aspect"] = max(length / t_in, 1.0)
            # the bar must fit into the strip taken from the axes
            kw["fraction"] = min(max(0.15, 1.05 * t_in / max(across, 1e-6)),
                                 0.5)
    cb = fig.colorbar(mappable, ax=ax, **kw)
    if label is not None:
        cb.set_label(label, **({} if label_fontsize is None
                               else {"fontsize": label_fontsize}))
    if tick_fontsize is not None:
        cb.ax.tick_params(labelsize=tick_fontsize)
    return cb


# =============================================================================
# Horizontal alignment of stacked slice panels (added 2026-11-30)
# =============================================================================
_PANEL_ALIGN = ("center", "left", "right", "point")


def check_panel_align(align, *, name: str = "panel_align"):
    """Normalise a panel-alignment setting.

    ``None`` or ``""`` -> ``None`` (layout left as it is); ``"center"`` or
    ``"centre"`` -> ``"center"``; ``"left"``, ``"right"`` or ``"point"``
    (any case, surrounding blanks ignored) -> that string. Anything else
    raises ``ValueError``.

    Added 2026-11-30, Claude Sonnet 5.5 (Anthropic).
    """
    if align is None:
        return None
    key = str(align).strip().lower()
    if not key:
        return None
    if key == "centre":
        return "center"
    if key not in _PANEL_ALIGN:
        raise ValueError(
            f"{name} must be 'center', 'left', 'right' or 'point', "
            f"got {align!r}.")
    return key


def _resolve_align_point(raw, *, latlon_to_model_fn, utm_zone, utm_northern,
                         utm_origin_e, utm_origin_n):
    """``align_point`` -> model-local ``[x, y, 0]`` in metres.

    ``[x, y(, z)]`` or ``(pt, "model")`` model-local m, ``(pt, "utm")``
    ``[E, N(, z)]`` UTM m, ``(pt, "latlon")`` ``[lat, lon(, z)]``,
    ``(pt, "lonlat")`` ``[lon, lat(, z)]`` (degrees). A depth is accepted and
    ignored: the alignment is horizontal.

    Added 2026-11-30, Claude Sonnet 5.5 (Anthropic).
    """
    pt, crs = raw, "model"
    if (isinstance(raw, (list, tuple)) and len(raw) == 2
            and isinstance(raw[1], str)):
        pt, crs = raw
    crs = str(crs).strip().lower()
    try:
        arr = np.asarray(pt, dtype=float)
    except (TypeError, ValueError):
        arr = np.empty(0)
    if arr.ndim != 1 or arr.size not in (2, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"align_point {raw!r}: expected [x, y] or [x, y, z] (finite "
            "numbers), optionally tagged (pt, 'model' | 'utm' | 'latlon' | "
            "'lonlat').")
    if crs == "model":
        x, y = arr[0], arr[1]
    elif crs == "utm":
        x, y = arr[0] - float(utm_origin_e), arr[1] - float(utm_origin_n)
    elif crs in ("latlon", "lonlat"):
        if latlon_to_model_fn is None:
            raise ValueError(
                f"align_point is tagged {crs!r} but latlon_to_model_fn was "
                "not given.")
        import util as _utl
        try:
            lat, lon = _utl.geo_to_latlon(arr[:2], crs, utm_zone)
        except ValueError as exc:
            raise ValueError(f"align_point: {exc}") from None
        x, y = latlon_to_model_fn(lat, lon, utm_zone, utm_northern,
                                  utm_origin_e, utm_origin_n)
    else:
        raise ValueError(
            f"align_point: unknown CRS tag {crs!r}; choose 'model', 'utm', "
            "'latlon' or 'lonlat'.")
    return np.array([float(x), float(y), 0.0])


def _align_panels(fig, panels, mode, rect, trailing=()):
    """Align the panels of each grid column: centre, left, right or point.

    To be called after ``fig.tight_layout``. Panels keep their size (hence
    their km scale) and their height; only their horizontal position
    changes. A panel's own colour bar follows it, at the same distance from
    the frame for all panels of a column. The figure is made wider if the
    moved panels (with their titles, tick labels and colour bars) would not
    fit; the outer margins keep their width in inches.

    Parameters
    ----------
    fig : matplotlib Figure
    panels : list of dict
        One per visible slice panel: ``ax``, ``col`` (grid column),
        ``cbar`` (the panel's colour-bar axes or ``None``; it moves with the
        panel), ``title``, and for ``mode="point"`` ``x`` = horizontal data
        coordinate of the alignment point in that panel.
    mode : ``"center"``, ``"left"``, ``"right"`` or ``"point"``
        ``"center"`` puts all frames of a column on the vertical centre line
        of its widest panel.
    rect : [x0, y0, x1, y1]
        Layout rectangle given to ``tight_layout`` (figure fractions).
    trailing : sequence of Axes
        Axes to the right of the panel grid (borehole columns); they are
        only shifted if the panels need their space.

    Returns
    -------
    list
        ``rect`` in fractions of the (possibly wider) figure.

    Raises
    ------
    ValueError
        ``mode="point"`` and the point lies more than one panel width
        outside a panel that is stacked with others (a panel alone in its
        column is left where it is).

    Added 2026-11-30, Claude Sonnet 5.5 (Anthropic).
    """
    cols = [p["col"] for p in panels]
    if len(cols) == len(set(cols)):         # no two panels stacked: nothing
        return list(rect)                   # to align, layout stays as it is

    renderer = fig.canvas.get_renderer()
    fw, _fh = fig.get_size_inches()
    dpi = float(fig.dpi)

    def measure(ax):
        """Active box and x extent incl. decorations, both in inches."""
        loc = ax.get_axes_locator()
        ax.apply_aspect(loc(ax, renderer) if loc is not None else None)
        box = ax.get_position(original=False).frozen()
        x0, w = box.x0 * fw, box.width * fw
        tb = ax.get_tightbbox(renderer)
        lo = x0 if tb is None else min(x0, tb.x0 / dpi)
        hi = x0 + w if tb is None else max(x0 + w, tb.x1 / dpi)
        return dict(ax=ax, box=box, x0=x0, w=w, lo=lo, hi=hi)

    columns: dict = {}
    for p in panels:
        c = measure(p["cbar"]) if p.get("cbar") is not None else None
        columns.setdefault(p["col"], []).append(
            dict(p, main=measure(p["ax"]), bar=c))

    every = [q for col in columns.values() for q in col]
    extra = [measure(ax) for ax in trailing]
    boxes = ([q["main"] for q in every] + extra
             + [q["bar"] for q in every if q["bar"] is not None])
    old_lo = min(b["lo"] for b in boxes)
    old_hi = max(b["hi"] for b in boxes)

    # room each panel needs left and right of its frame
    for members in columns.values():
        gaps = [q["bar"]["x0"] - q["main"]["x0"] - q["main"]["w"]
                for q in members if q["bar"] is not None]
        for q in members:
            m, c = q["main"], q["bar"]
            q["pad_l"] = m["x0"] - m["lo"]
            q["pad_r"] = m["hi"] - m["x0"] - m["w"]
            if c is not None:
                q["bar_gap"] = max(min(gaps), 0.0)
                q["pad_r"] = max(q["pad_r"],
                                 q["bar_gap"] + c["hi"] - c["x0"])

    # -- new left edge of every panel (inches, before any widening) -----------
    for members in columns.values():
        if mode == "left":
            x_ref = min(q["main"]["x0"] for q in members)
            for q in members:
                q["new_x0"] = x_ref
        elif mode == "right":
            x_ref = max(q["main"]["x0"] + q["main"]["w"] for q in members)
            for q in members:
                q["new_x0"] = x_ref - q["main"]["w"]
        elif mode == "center":
            wide = max(members, key=lambda q: q["main"]["w"])["main"]
            x_ref = wide["x0"] + 0.5 * wide["w"]
            for q in members:
                q["new_x0"] = x_ref - 0.5 * q["main"]["w"]
        else:                                   # "point"
            if len(members) == 1:               # nothing to align with
                members[0]["new_x0"] = members[0]["main"]["x0"]
                continue
            for q in members:
                xl, xr = q["ax"].get_xlim()     # reversed on inverted axes
                frac = (q["x"] - xl) / (xr - xl)
                if not -1.0 <= frac <= 2.0:
                    raise ValueError(
                        f"align_point lies far outside panel "
                        f"{q['title']!r}: its horizontal position there is "
                        f"{q['x']:g}, the panel shows {xl:g} ... {xr:g}. "
                        "Check the point and its CRS tag.")
                if not 0.0 <= frac <= 1.0:
                    print(f"  plot: align_point is outside the horizontal "
                          f"range of panel {q['title']!r} (aligned anyway).")
                q["off"] = frac * q["main"]["w"]
            # centre the whole stack in the column
            centre = float(np.mean([q["main"]["x0"] + 0.5 * q["main"]["w"]
                                    for q in members]))
            lo = min(-q["off"] for q in members)
            hi = max(q["main"]["w"] - q["off"] for q in members)
            x_ref = centre - 0.5 * (lo + hi)
            for q in members:
                q["new_x0"] = x_ref - q["off"]

    # -- make room: push columns right where they would cross the left margin
    # or run into their left neighbour ---------------------------------------
    gap = 0.05
    shift, edge = 0.0, old_lo
    for key in sorted(columns):
        members = columns[key]
        lo = min(q["new_x0"] - q["pad_l"] for q in members)
        hi = max(q["new_x0"] + q["main"]["w"] + q["pad_r"] for q in members)
        shift = max(shift, edge - lo)
        for q in members:
            q["new_x0"] += shift
        edge = hi + shift + gap
    right = edge - gap
    if extra:
        t_shift = max(0.0, right + gap - min(e["lo"] for e in extra))
        for e in extra:
            e["new_x0"] = e["x0"] + t_shift
        right = max(right, max(e["hi"] + t_shift for e in extra))
    new_fw = max(fw, right + (fw - old_hi))

    still = lambda a, b: abs(a - b) < 1e-3          # inches
    if (still(new_fw, fw)
            and all(still(q["new_x0"], q["main"]["x0"]) for q in every)
            and all(still(q["new_x0"] + q["main"]["w"] + q["bar_gap"],
                          q["bar"]["x0"])
                    for q in every if q["bar"] is not None)
            and all(still(e["new_x0"], e["x0"]) for e in extra)):
        return list(rect)                   # nothing moves: layout untouched

    # -- apply ----------------------------------------------------------------
    def place(m, x0_in):
        box = m["box"]
        m["ax"].set_position([x0_in / new_fw, box.y0, m["w"] / new_fw,
                              box.height])
        m["ax"].set_in_layout(True)

    if new_fw > fw:
        fig.set_size_inches(new_fw, _fh)
    for q in every:
        place(q["main"], q["new_x0"])
        if q["bar"] is not None:
            place(q["bar"], q["new_x0"] + q["main"]["w"] + q["bar_gap"])
    for e in extra:
        place(e, e["new_x0"])
    return [rect[0] * fw / new_fw, rect[1],
            1.0 - (1.0 - rect[2]) * fw / new_fw, rect[3]]


def plot_model_slices(
    model_file: Union[str, Path],
    mesh_file: Union[str, Path],
    slices: list,
    *,
    cmap: str = "turbo_r",
    clim=None,
    xlim=None,
    ylim=None,
    zlim=None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: float = 0.25,
    air_color: Optional[str] = "white",
    air_bgcolor: Optional[str] = None,
    site_xys: Optional[list] = None,
    obs_coords_only: bool = False,
    projection_dist: Optional[float] = None,
    sites_in_maps: bool = True,
    sites_in_slices: bool = False,
    site_marker: Optional[dict] = None,
    site_marker_slices: Optional[dict] = None,
    map_markers: Optional[list] = None,
    show_model_centre: bool = True,
    polylines: Optional[dict] = None,
    display_coords: str = "model",
    utm_origin_e: float = 0.0,
    utm_origin_n: float = 0.0,
    utm_zone: int = 1,
    utm_northern: bool = True,
    utm_to_latlon_fn=None,
    latlon_to_model_fn=None,
    plot_file=None,
    dpi: int = 200,
    equal_aspect: bool = True,
    depth_km: bool = False,
    horiz_km: bool = False,
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    panel_height: float = 5.0,
    panel_width: Optional[float] = None,
    figsize=None,
    alpha_file=None,
    alpha_mode: str = "fade",
    alpha_blank_thresh: float = 0.0,
    cbar_label: Optional[str] = None,
    air_log10_thresh: float = 8.0,
    mesh_outline: bool = True,
    mesh_outline_color: str = "0.35",
    borehole_sites: Optional[list] = None,
    borehole_style: Optional[dict] = None,
    borehole_clim=None,
    borehole_shared: bool = True,
    borehole_resolve_xy=None,
    tick_fontsize: int = 7,
    label_fontsize: int = 8,
    tick_decimals: Optional[int] = None,
    nrms_annotation: Optional[dict] = None,
    figure_title: Union[str, bool, None] = None,
    figure_title_fontsize: Optional[float] = None,
    panel_titles: bool = True,
    cbar_location: Optional[str] = None,
    cbar_shrink: float = 0.7,
    cbar_thickness: Optional[float] = None,
    vert_exag: Optional[float] = None,
    reference_file=None,
    reference_levels=None,
    reference_style: Optional[dict] = None,
    reference_label: Optional[str] = "reference model",
    reference_ocean_value: Optional[float] = None,
    reference_air_log10_thresh: Optional[float] = None,
    panel_align: Optional[str] = None,
    align_point=None,
    show: bool = False,
    out: bool = True,
):
    """Produce a multi-panel figure of axis-parallel FEMTIC model slices.

    Uses exact tetrahedron-plane intersection -- no selection slab, no dw.
    Every tetrahedron straddling the plane contributes an exact triangle or
    quadrilateral polygon.

    Parameters
    ----------
    model_file, mesh_file
        Resistivity block and mesh.dat paths.
    slices
        List of slice-spec dicts with model-local positions (pre-processed
        by ``fem.resolve_slice_positions``).  Each dict must contain
        ``"kind"`` (``"map"``, ``"ns"``, ``"ew"``, ``"plane"``) and the
        corresponding position keys (``z0``, ``x0``, ``y0``,
        ``point`` / ``strike`` / ``dip``).
        ``"plane"``: ``point`` = [x, y, z] model-local m (z = depth,
        positive down), ``strike`` = azimuth in degrees clockwise from
        north, ``dip`` = degrees below the horizontal towards
        ``strike + 90`` (0..180, default 90). Axes of the panel: along-
        strike distance and down-dip distance from ``point`` (dip = 90:
        along-strike distance in model km and depth). Optional per-spec
        ``xlim`` = along-strike range, ``ylim`` = down-dip range (dip != 90
        only), both in m relative to ``point``; without them the plane is
        cut with the box xlim x ylim x zlim.

        Any spec may carry ``overlay`` (``True`` or ``Line2D`` keywords,
        optionally with ``label``): the line in which that slice meets each
        of the other panels is drawn on those panels -- the trace of a fault
        plane on maps, its dipping line on sections (see
        :func:`slice_overlay_polylines`). Default: none. With
        ``panel=False`` the spec is no panel of its own, it only supplies
        its ``overlay`` lines (a fault trace in all the slices, without a
        fault panel); default ``panel=True``.

        A fault from two surface points (``kind="profile"`` resolved by
        ``femtic.resolve_slice_positions``, with ``dip != 90`` or with
        ``overlay``) is shown at full opacity between its two defining points
        and fainter outside them: ``limit_km`` (km, default 0.0; ``> 0``
        widens the stretch at both ends, ``< 0`` narrows it; ``None`` = off),
        ``alpha_outside`` (default 0.25; opacity far outside, 0 = fully
        transparent there) and ``fade_km`` (default 2.0; the opacity falls
        linearly from 1 at the ends of the stretch to ``alpha_outside`` over
        this width, like ``alpha_mode="fade"``; 0 = abrupt). This applies to
        the overlay lines on the other panels (``alpha_outside`` relative to
        their own ``alpha``) and, with ``panel=True``, to the fault panel
        itself (faded towards white).
    cmap
        Matplotlib colormap name.
    clim
        ``[log10_min, log10_max]``; ``None`` = auto from data.
    xlim, ylim, zlim
        Global axis limits (model-local m); per-panel ``"xlim"`` etc.
        override these.
    ocean_color
        Flat colour for ocean polygon overlay; ``None`` -> use colormap.
    ocean_value
        Ohm*m sentinel for ocean cells (must match inversion setup).
    air_color
        Flat colour for air (above-ground) polygon overlay.  Every element
        whose resistivity exceeds 1e8 Ohm*m is treated as air and rendered
        in this colour (default ``"white"``).  ``None`` -> air polygons are
        not drawn (old behaviour -- leaves blank gaps).
    air_bgcolor
        Axes facecolor for the air region; ``None`` = figure default.
    site_xys
        List of ``(label, x_m, y_m, elev_m)`` tuples in model-local
        metres.  ``None`` / empty -> no markers.
    obs_coords_only
        ``True`` when *site_xys* come from ``observe.dat`` (model-local
        only); suppresses ``"utm"`` / ``"latlon"`` display for markers.
    projection_dist
        Maximum distance [m] from a curtain/plane for a site to appear on
        that panel (also the default ``max_dist`` of the ``map_markers``
        entries and the ``polylines``).  ``None`` = all sites on all
        panels.
    sites_in_maps, sites_in_slices
        Enable site markers on map and curtain/plane panels respectively.
    site_marker
        Matplotlib ``plot`` kwargs for map-panel site markers.
        Default: ``dict(marker="v", color="black", ms=4, zorder=10)``.
    site_marker_slices
        Matplotlib ``plot`` kwargs for curtain/plane site markers.
        Default: ``dict(marker="o", color="black", ms=4, zorder=10)``.
    map_markers
        List of point-marker dicts (an epicentre, a well, the model centre,
        ...) drawn on the map panels and, with a depth, on the vertical
        sections. Keys of an entry:

        ``latlon``
            ``[lat, lon]`` in degrees (placed with ``latlon_to_model_fn``;
            without it the entry is skipped with a message).
        ``marker``, ``color``, ``ms``, ``zorder``, ``name``
            Marker symbol (default ``"+"``), colour (``"black"``), size
            (8), drawing order (11) and legend label (``None`` = none).
            Any other key (``markerfacecolor``, ``markeredgecolor``,
            ``mew``, ...) is a Matplotlib ``Line2D`` keyword.
        ``depth``
            Depth in m, positive down (model z; default 0 when only
            ``kinds`` asks for sections). Sections show the marker at this
            depth; maps ignore it and show the marker on every map panel.
        ``depth_err``
            Half-length of a depth bar (m): the bar spans depth -
            depth_err ... depth + depth_err (``2 +- 1 km`` = ``depth=2000,
            depth_err=1000``). Sections only; in a dipping plane the bar is
            the depth direction projected into the plane. Style:
            ``err_color`` (default: the marker's edge colour, else its
            colour), ``err_lw`` (1.5), ``err_cap`` (cap width in points, 6;
            0 = no caps).
        ``kinds``
            Panels that show it: ``"map"``, ``"ns"``, ``"ew"``,
            ``"plane"``, ``"vertical"`` (= ns, ew and plane), ``"all"``, or
            a list of them. Default: ``"all"`` if the entry has a ``depth``,
            else ``"map"`` (all earlier entries keep drawing on maps only).
        ``max_dist``
            A section shows the marker if its distance from the section
            plane is at most this (m, default ``projection_dist``;
            ``None`` there = on every section). The distance is measured
            to the marker's own position (x, y, depth).

        A dict with ``"is_model_centre": True`` instead of ``"latlon"`` /
        ``"lonlat"`` is
        the model-centre marker (model-local x = 0, y = 0): it does not
        plot as a regular marker but sets the style, the panels (``kinds``,
        default ``"map"``), the depth and the legend ``name`` (if any) of
        the model-centre marker (see ``show_model_centre``); the last such
        entry wins. Sections show the centre only if this entry asks for
        them (``kinds`` or ``depth``).
        Section markers are artists of the panel: they never change the axis
        limits, a marker whose position is outside the view is clipped, one
        inside it is drawn whole (also on the frame).
    show_model_centre
        When the axes are *not* in intrinsic model-local coordinates
        (``display_coords in ("utm", "latlon")``), mark the model origin
        (model-local ``x=0, y=0``) on every ``"map"`` panel so the mesh
        centre remains identifiable once the axes are relabelled in UTM
        or lat/lon.  Default style: yellow 5-point star (``"*"``) with a
        black edge, ``ms=14``, ``mew=1.2``, plotted at ``zorder=15`` (above
        every other map-panel artist, including site markers) so it reads
        clearly against any colormap or other black markers.  Override the
        style via a ``map_markers`` entry with ``"is_model_centre": True``
        (see above), e.g. ``dict(is_model_centre=True, marker="+",
        color="black", ms=16, mew=2.2, kinds="all", depth=0.0)`` for a
        black cross on the maps and the sections.  Set ``False`` to force
        the marker off everywhere (maps and sections).  On maps it has no
        effect when ``display_coords == "model"`` (the origin is trivially
        the plotted (0, 0) point already); the sections show it (if the
        ``is_model_centre`` entry asks for them) in every display mode.
    polylines
        Optional dict ``{name: entry}`` of 3-D polylines (fault traces,
        boundaries, survey lines, the output of
        :func:`slice_intersection_polylines`, ...) drawn on the horizontal
        and vertical panels; ``None`` / ``{}`` = none (figure unchanged). An
        entry is a dict with the keys

        - ``points`` (required): ``(n, 2)`` or ``(n, 3)`` array-like,
          n >= 2, rows ``[x, y(, z)]``; z = depth in m, positive down, and
          0 where missing. Plain = model-local m; or CRS-tagged like the
          ``point`` of a plane slice: ``(pts, "model")``, ``(pts, "utm")``
          (E, N in UTM m), ``(pts, "latlon")`` (``[lat, lon(, z)]``) or
          ``(pts, "lonlat")`` (``[lon, lat(, z)]``), degrees. The UTM and
          geographic tags use
          ``utm_origin_*`` / ``utm_zone`` / ``latlon_to_model_fn``. A bare
          array / tagged tuple instead of an entry dict is shorthand for
          ``dict(points=...)``.
        - ``style`` (optional): ``Line2D`` keywords (``color``, ``lw``, ``ls``,
          ``marker``, ``alpha``, ``zorder``, ...). Default: 1.5 pt solid,
          zorder 7 (above the reference lines, below the site markers),
          colour cycled over the entries.
        - ``label`` (optional): legend text, shown lower right with the
          other labelled artists; default the dict key, ``None`` = no
          legend entry.
        - ``kinds`` (optional): where to draw it; a name or sequence out of
          ``"map"`` / ``"horizontal"``, ``"ns"``, ``"ew"``, ``"plane"``,
          ``"vertical"`` (= ns, ew and plane); default all panels.
        - ``max_dist`` (optional, m): vertical panels only. The part of the
          polyline within ``max_dist`` of the section plane is projected
          orthogonally into it and drawn as a line (cut exactly at the slab
          faces; several pieces if it leaves and re-enters). Default =
          ``projection_dist`` (so sites and polylines share one tolerance),
          and the whole polyline if that is ``None`` too. ``0`` = only
          where the polyline lies in the section (1 mm tolerance).
        - ``z_range`` (optional, ``[zmin, zmax]`` m depth): map panels
          only. By default a polyline is drawn in plan view on every map;
          with ``z_range`` only on maps whose depth ``z0`` lies in the range.
        - ``panels`` (optional): a panel index or a sequence of 0-based
          indices into ``slices`` (the displayed ones, i.e. without
          ``panel=False`` specs); the polyline is drawn on those panels
          only (default: on all, as before).
        - ``alpha_fn`` (optional): a function ``(m, 3)`` model-local metres
          -> ``(m,)`` opacity factors in ``[0, 1]``, called with the midpoint
          of every segment of the drawn line; the opacity of the segment is
          the ``alpha`` of its style times the factor (0 = not drawn). The
          dash pattern stays continuous along the line. Faults limited to
          their defining points (``limit_km``) use it
          (:func:`slice_overlay_polylines`); the line must have vertices
          where the factor changes (the function is evaluated per segment).

        The polylines never change the axis limits. Units are metres; the
        km scripts convert with ``fem.polylines_km_to_m``.
    display_coords
        ``"model"`` (model-local m), ``"utm"`` (absolute UTM km), or
        ``"latlon"`` (decimal degrees).
    utm_origin_e, utm_origin_n
        UTM easting / northing of the mesh centre [m].
    utm_zone, utm_northern
        UTM zone number and hemisphere flag for coordinate formatting.
    utm_to_latlon_fn
        Callable ``(E_m, N_m, zone, northern) -> (lat, lon)`` used for
        lat/lon tick formatting.  ``None`` -> no lat/lon formatter.
    latlon_to_model_fn
        Callable ``(lat, lon, zone, northern, origin_e, origin_n)
        -> (x_m, y_m)`` used to place the lat/lon of ``map_markers``.
        ``None`` -> those entries are skipped with a message (the model
        centre does not need it).
    plot_file
        Save path; ``None`` = interactive ``show()`` (equivalent to
        ``show=True`` with no save). When ``plot_file`` is given *and*
        ``show=True``, the figure is both saved and displayed.
    dpi
        Saved-figure DPI.
    equal_aspect
        Call ``ax.set_aspect("equal")`` on map/ns/ew panels when both axes
        carry the same physical scale.  Only acts for ``display_coords`` in
        ``("model", "utm")`` with horizontal and depth axes in the same unit
        (``horiz_km == depth_km``); use ``vert_exag`` for every other case.
    vert_exag
        ``None`` (default): axes as set by ``equal_aspect`` (unchanged).
        A number ``> 0`` fixes the aspect of every section panel (ns / ew /
        vertical ``"plane"``) so that the vertical scale is ``vert_exag``
        times the horizontal one: ``1`` = true equal axes, ``2`` = vertical
        exaggeration 2x, ``0.5`` = compressed.  The factor is computed from
        the actual axis units, so it holds for ``display_coords="latlon"``
        (whose horizontal axis is UTM metres under the lat/lon tick labels)
        and for km depth against m horizontal axes, and it overrides
        ``equal_aspect`` on section panels.  Map panels are kept 1:1
        whenever ``equal_aspect`` is True.  The automatic column widths use
        the same factor (``panel_width=None``, ``figsize=None``); limits
        left at ``None`` fall back to the mesh extents there.
    reference_file
        Optional reference model: a ``resistivity_block_iterX.dat`` on the
        **same mesh** as ``model_file`` (the region structure may differ).
        It is drawn as iso-resistivity lines on top of every slice panel
        (zorder 6, below site markers), e.g. a deterministic inversion over
        an ensemble statistic.  The lines are the exact boundaries between
        slice polygons lying on different sides of a level, so nothing is
        interpolated across air, ocean or the model boundary.  Air (region
        0, or log10 above ``reference_air_log10_thresh``) and ocean (region
        1 at ``reference_ocean_value``) cells of the reference are ignored.
        ``None`` = no reference.
    reference_levels
        Contour levels in log10(Ohm*m), e.g. ``[1, 2, 3]``.  ``None`` = the
        integer decades strictly inside the colour range (``clim``, or the
        value range of the reference when ``clim`` is None).
    reference_style
        ``LineCollection`` keyword overrides for the lines, e.g.
        ``dict(colors="k", linewidths=0.8, linestyles="--")``.  Default
        black, 0.8 pt, solid.
    reference_label
        Legend text of the reference lines; they then show up in the panel
        legend (lower right) together with labelled site markers.  ``None``
        = no legend entry.
    reference_ocean_value
        Ohm*m of the ocean in the reference model.  ``None`` = ``ocean_value``.
        Differs from it when the plotted block carries sentinels (statistic
        panels of femtic_ens_post.py) but the reference is a real model.
    reference_air_log10_thresh
        log10 threshold above which reference cells count as air.
        ``None`` = ``air_log10_thresh``.
    depth_km
        Show depth axis in km on curtain and plane panels.
    horiz_km
        Show horizontal axes in km when ``display_coords="model"``.
    nrows, ncols
        Subplot grid shape; ``None`` = 1 x n_panels.  Surplus cells hidden.
    panel_height
        Row height in inches.
    panel_width
        Fixed column width in inches; ``None`` = auto from aspect ratio.
    figsize
        Explicit ``[width, height]`` in inches; overrides auto sizing.
    alpha_file
        Optional path to a second ``resistivity_block_iterX.dat`` file with
        the **same mesh and region structure** as ``model_file``.  Its
        resistivity values are interpreted as **log10 weights** (the raw
        region_rho values are treated directly as log10 numbers; values
        < 0 suppress a polygon, values >= 0 keep it fully visible).
        Typical use: pass a misfit or sensitivity block whose values have
        been stored in log10 form so that cells with poor data coverage or
        high misfit are faded or removed.  ``None`` -> no alpha modulation.
    alpha_mode
        How ``alpha_file`` values drive polygon visibility:

        - ``"fade"``  -- polygon alpha = ``clip(log10_val / alpha_blank_thresh, 0, 1)``
          when ``alpha_blank_thresh < 0``; polygons with ``log10_val >= 0`` are
          fully opaque, polygons with ``log10_val < alpha_blank_thresh`` are
          fully transparent.  Intermediate values produce proportional fading.
        - ``"blank"`` -- hard threshold: polygons with ``log10_val < alpha_blank_thresh``
          are omitted entirely; all others are fully opaque.
        - ``"direct"`` -- the raw alpha-file value IS the polygon alpha,
          clipped to [0, 1] (NaN -> 0); polygons with alpha <= 0 are
          omitted. ``alpha_blank_thresh`` is ignored. Intended for alpha
          blocks computed by the caller (e.g. femtic_ens_post.py).

        Default ``"fade"``.
    alpha_blank_thresh
        Log10 threshold (<= 0) below which polygons are blanked / fully faded.
        Default ``0.0`` (any negative log10 value triggers suppression).
    cbar_label
        Colourbar label; ``None`` -> ``"log10(rho / Ohm*m)"``.
    air_log10_thresh
        Polygons with log10(value) above this are treated as air (flat
        ``air_color``). Default 8.0 suits resistivity models (air = 1e9);
        callers plotting other quantities through a resistivity block
        should raise it (and write air with a matching sentinel) so that
        large values are not mistaken for air.
    mesh_outline
        If ``True`` (default), draw a thin convex-hull outline around the
        intersection polygons on **map** panels and a top-edge polyline on
        **ns** / **ew** curtain panels.  This makes the data footprint visible
        and distinguishes "above topography / outside mesh" from coloured data.
        Requires SciPy (``ConvexHull``); silently skipped when absent.
    mesh_outline_color
        Matplotlib colour string for the outline (default ``"0.35"``).
    borehole_sites
        Optional list of borehole spec dicts (same format as accepted by
        ``plot_borehole_logs``).  When non-empty, borehole panels are
        appended as extra columns to the **right** of the slice grid inside
        the same figure.

        ``borehole_shared=True``  → one extra column, all traces overlaid.
        ``borehole_shared=False`` → one extra column per borehole.

        The borehole column(s) share the depth y-axis scale with the
        leftmost curtain / plane panel present (if any); when only map
        panels are present the y-axis is an independent depth axis.
        ``None`` / empty list → no borehole columns.
    borehole_style
        Baseline Matplotlib ``Line2D`` kwargs for all borehole traces.
        Default: ``lw=1.2, marker="none"``.
    borehole_clim
        ``[rho_min, rho_max]`` in Ohm*m for the borehole x-axis (log scale).
        ``None`` = auto.
    borehole_shared
        ``True``  → all borehole traces on one extra column.
        ``False`` → one extra column per borehole.
    borehole_resolve_xy
        Optional ``(spec) -> (x_m, y_m)`` CRS converter.
        ``None`` = x/y already model-local floats.
    tick_fontsize
        Font size for axis tick labels (main panels and colourbar).
        Default 7.
    label_fontsize
        Font size for axis labels, panel titles, colourbar label, and
        suptitle.  Default 8.
    tick_decimals
        Number of decimal digits shown on axis tick labels -- depth,
        map/curtain easting-northing (model or UTM units), and lat/lon
        (when ``display_coords="latlon"``) all use the same value.
        ``None`` (default) keeps the previous per-axis-type formatting
        unchanged: ``:g`` auto-precision for depth, plain Matplotlib
        auto-ticks for easting/northing, ``.3f`` for lat/lon.
    nrms_annotation
        Optional dict with keys ``nrms`` (float), ``alpha`` (float), and
        ``panel`` (int or None).  When set, a text box reading
        ``nRMS = <value>  (α = <alpha>)`` is placed in the lower-left
        corner of the panel at index ``panel`` (default: 0).
    figure_title
        Overall figure title (suptitle).  ``None`` → the basename of
        *model_file*; a string is used as given; ``""`` or ``False`` -> no
        title (no suptitle is drawn at all; the layout is unchanged).
    figure_title_fontsize
        Font size of the figure title.  ``None`` → ``label_fontsize + 6``
        (was ``label_fontsize + 2`` before 2026-09-25).
    panel_titles
        ``True`` (default) -> every panel carries its title (the ``"title"``
        key of its slice spec, else an automatic one such as
        ``"Map  z = 1.0 km"``).  ``False`` -> no panel titles at all (also
        not those given in the specs).  A single panel can be left
        untitled with ``title=""`` in its spec.
    cbar_location
        Where the colour bar(s) go.  ``None`` or ``"panel"`` (default) -> one
        colour bar next to every panel, as before.  ``"right"``,
        ``"left"``, ``"top"`` or ``"bottom"`` -> ONE joint colour bar for all
        panels (they share one colour scale), placed at that side of the
        whole panel grid (borehole columns included).  Space is taken from
        the panels' own area; for ``"top"`` / ``"bottom"`` / ``"left"`` the
        gap to the panels is sized so that the panel titles / tick labels /
        axis labels do not collide with the bar.  The label is
        ``cbar_label``.
    cbar_shrink
        Joint colour bar only: its length as a fraction of the side of the
        panel grid it runs along (default 0.7).
    cbar_thickness
        Joint colour bar only: its thickness [inch].  ``None`` ->
        ``1.5 * label_fontsize / 72`` (at least 0.15).
    panel_align
        Horizontal alignment of the panels stacked in one grid column (see
        ``ncols``). ``None`` (default): layout as before -- every panel in the
        middle of its cell, but with one colour bar per panel flush against
        its bar. ``"center"``: the frame centres in one line (differs from
        ``None`` only with one colour bar per panel). ``"left"`` /
        ``"right"``: the panel frames start / end at the same place.
        ``"point"``: ``align_point``
        comes to the same horizontal figure position in every panel (on a
        section: where the point projects onto the section's horizontal axis;
        on a map: its easting). Panels keep their size and km scale; a
        panel's own colour bar moves with it; the figure gets wider if
        needed. Panels side by side in a row are not moved against each
        other.
    align_point
        Used with ``panel_align="point"`` only: ``[x, y]`` model-local m, or
        tagged ``(pt, "model")``, ``(pt, "utm")`` (E, N in UTM m),
        ``(pt, "latlon")`` (``[lat, lon]``), ``(pt, "lonlat")``
        (``[lon, lat]``); a third value (depth) is ignored. A point outside a
        panel's range is aligned all the same (message), more than one panel
        width outside raises ``ValueError``.
    show
        If True, also display the figure interactively via
        ``plt.show()`` -- in addition to saving, when ``plot_file`` is
        also given. Useful in interactive environments (e.g. Spyder,
        Jupyter) where saving to disk shouldn't preclude also seeing the
        figure inline. Default False (save-only, matching prior
        behaviour) when ``plot_file`` is given.
    out
        Print progress messages.
    """
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib.ticker as mticker
        from matplotlib.collections import PolyCollection, LineCollection
        from matplotlib.lines import Line2D
    except ImportError:
        print("  plot_model_slices: Matplotlib not available -- skipping.")
        return

    # Colour bar placement: None / "panel" = one per panel (unchanged),
    # otherwise one joint bar at that side of the panel grid.
    _cb_loc = None
    if cbar_location is not None:
        _cb_loc = str(cbar_location).strip().lower()
        if _cb_loc in ("panel", "each", "panels"):
            _cb_loc = None
        elif _cb_loc not in ("right", "left", "top", "bottom"):
            raise ValueError(
                f"plot_model_slices: cbar_location must be None, 'panel', "
                f"'right', 'left', 'top' or 'bottom', got {cbar_location!r}.")
    if not (0.0 < float(cbar_shrink) <= 1.0):
        raise ValueError(
            f"plot_model_slices: cbar_shrink must be in (0, 1], "
            f"got {cbar_shrink!r}.")
    _align = check_panel_align(panel_align,
                               name="plot_model_slices: panel_align")
    if _align == "point" and align_point is None:
        raise ValueError(
            "plot_model_slices: panel_align='point' needs align_point.")

    # Curtain/plane panels plot depth internally as -depth (z positive-
    # down; see polys_d in the "ns"/"ew" branches below), so that shallow
    # sits at the top and deep at the bottom under matplotlib's default,
    # non-inverted y-axis. That internal convention is display-only
    # plumbing, not something the reader should have to interpret --
    # ticks would otherwise read as negative numbers for a quantity
    # (depth) that is positive-down by definition. This formatter shows
    # the tick's positive-down value instead.
    if tick_decimals is None:
        _depth_tick_fmt = mticker.FuncFormatter(
            lambda v, _pos: "0" if v == 0 else f"{-v:g}")
    else:
        _td = tick_decimals
        _depth_tick_fmt = mticker.FuncFormatter(
            lambda v, _pos, _d=_td: f"{(0.0 if v == 0 else -v):.{_d}f}")

    _sm  = site_marker        or dict(marker="v", color="black", ms=4, zorder=10)
    _sms = site_marker_slices or dict(marker="o", color="black", ms=4, zorder=10)

    # -- inner geometry helpers ------------------------------------------------

    def _axis_slice_params(axis, val):
        normals = [np.array([1., 0., 0.]),
                   np.array([0., 1., 0.]),
                   np.array([0., 0., 1.])]
        pt = np.zeros(3)
        pt[axis] = val
        n = normals[axis]
        ref = np.array([0., 0., 1.]) if axis != 2 else np.array([1., 0., 0.])
        u = np.cross(n, ref); u /= np.linalg.norm(u)
        v = np.cross(n, u);   v /= np.linalg.norm(v)
        if axis == 0:
            # cross(n, ref) with n=[1,0,0], ref=[0,0,1] gives u=[0,-1,0]
            # (negative northing) for axis 0 ("ns"), unlike axis 1 ("ew")
            # which gives u=[1,0,0] (positive easting) from the same
            # construction -- an artefact of sharing one reference vector
            # across axes, never compensated downstream. Result: increasing
            # real northing plotted *left* instead of right, while the
            # S(left)/N(right) compass labels below assumed the untouched
            # convention, so N-S curtain panels came out mirrored (verified
            # against the map panels of the same model: a body at positive
            # y/north plotted on the "S" side). Flip u only here -- not v,
            # which the already-fixed depth handling below relies on being
            # [0,0,-1] -- so "ns" uses +northing left-to-right, matching
            # "ew"'s +easting convention. Fixed 2026-08-10.
            u = -u
        return n, pt, u, v, False

    def _tet_plane_intersection(verts, normal, d):
        dots = verts @ normal - d
        pos  = dots >= 0
        if pos.all() or (~pos).all():
            return []
        pts = []
        for i in range(4):
            for j in range(i + 1, 4):
                if pos[i] != pos[j]:
                    t = dots[i] / (dots[i] - dots[j])
                    pts.append(verts[i] + t * (verts[j] - verts[i]))
        c   = np.mean(pts, axis=0)
        u2d = np.cross(normal,
                       np.array([0., 0., 1.]) if abs(normal[2]) < 0.9
                       else np.array([1., 0., 0.]))
        if np.linalg.norm(u2d) < 1e-12:
            return pts
        u2d /= np.linalg.norm(u2d)
        v2d  = np.cross(normal, u2d)
        angles = [np.arctan2((p - c) @ v2d, (p - c) @ u2d) for p in pts]
        return [pts[k] for k in np.argsort(angles)]

    def _slice_geometry(nodes, conn, rho_arr, normal, point, u_ax, v_ax):
        d = float(normal @ point)
        verts_all = nodes[conn]
        polys, vals, eidx = [], [], []
        for k, verts in enumerate(verts_all):
            pts3d = _tet_plane_intersection(verts, normal, d)
            if not pts3d:
                continue
            polys.append([(float(p @ u_ax), float(p @ v_ax)) for p in pts3d])
            with np.errstate(divide="ignore", invalid="ignore"):
                vals.append(math.log10(rho_arr[k]) if rho_arr[k] > 0
                            else float("nan"))
            eidx.append(k)
        return polys, np.asarray(vals, dtype=float), np.asarray(eidx, dtype=int)

    def _compute_poly_alphas(eidx, alpha_vals, mode, thresh):
        """Return per-polygon alpha array (float, 0-1) or None."""
        if alpha_vals is None or len(eidx) == 0:
            return None
        w = alpha_vals[eidx]          # raw values at intersecting elements
        if mode == "direct":
            a = np.clip(w, 0.0, 1.0)
            a[~np.isfinite(w)] = 0.0
            return a
        if mode == "blank":
            return (w >= thresh).astype(float)
        if mode == "fade":
            if thresh >= 0.0:
                # thresh=0 -> anything <0 fully transparent, >=0 fully opaque
                return (w >= 0.0).astype(float)
            # thresh < 0: w >= 0 opaque, w <= thresh transparent, linear
            # in between (previously clip(w/thresh) -- inverted).
            return np.clip(1.0 - w / thresh, 0.0, 1.0)
        raise ValueError(
            f"alpha_mode must be 'fade', 'blank' or 'direct', got {mode!r}")

    def _outline_convex_hull(ax, polys_display, color, zorder=5):
        """Draw a thin convex-hull outline around all polygon vertices.

        Used on map panels to delimit the data footprint so that blank
        corners (above topography or outside mesh) are visually distinct
        from coloured data.  Silently skipped when SciPy is absent or
        fewer than 3 unique points exist.
        """
        if not polys_display:
            return
        try:
            from scipy.spatial import ConvexHull  # type: ignore
        except ImportError:
            return
        pts = np.array([pt for poly in polys_display for pt in poly])
        if len(pts) < 3:
            return
        try:
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
            hull_closed = np.vstack([hull_pts, hull_pts[0]])
            ax.plot(hull_closed[:, 0], hull_closed[:, 1],
                    color=color, lw=0.6, zorder=zorder,
                    linestyle="-", solid_capstyle="round")
        except Exception:
            return

    def _outline_curtain_top(ax, polys_display, color, zorder=5):
        """Draw a line along the shallowest (minimum-y) polygon vertices per
        x-bin on curtain panels to show the topographic surface cut.

        *polys_display* are 2-D polygons in (horiz, depth) display coords
        where depth increases downward (positive y).  The top edge is the
        minimum-y vertex in each polygon.  A sorted scatter of those minima
        approximates the topographic surface on the curtain.
        """
        if not polys_display:
            return
        # Collect (x, min_depth) per polygon
        top_pts = []
        for poly in polys_display:
            arr = np.array(poly)
            # depth axis is y (index 1); min depth = shallowest (smallest y)
            idx = int(np.argmin(arr[:, 1]))
            top_pts.append(arr[idx])
        if not top_pts:
            return
        top_pts = np.array(top_pts)
        order = np.argsort(top_pts[:, 0])
        tp = top_pts[order]
        ax.plot(tp[:, 0], tp[:, 1],
                color=color, lw=0.6, zorder=zorder,
                linestyle="-", solid_capstyle="round")

    def _plot_slice_panel(ax, polys, vals, *, cmap_obj, norm,
                          ocean_color, ocean_value, air_color, invert_v,
                          poly_alphas=None):
        if not polys:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            ov_log = math.log10(ocean_value) if ocean_value > 0 else float("nan")
        # Air: rho ~ 1e9 (flag=1, fixed at AIR_RHO); detect by threshold.
        # vals are log10(rho); air_log10_thresh (default 8) separates any
        # real rock resistivity from air.
        is_air   = vals > air_log10_thresh
        is_ocean = ~is_air & np.isfinite(vals) & np.isclose(vals, ov_log, atol=0.05)
        is_data  = ~is_air & ~is_ocean & np.isfinite(vals)

        # Apply alpha blanking: treat alpha=0 polygons as air (skip them)
        if poly_alphas is not None:
            _blanked = poly_alphas <= 0.0
            is_data  = is_data  & ~_blanked
            is_ocean = is_ocean & ~_blanked

        mappable = None
        if is_data.any():
            data_idx = np.where(is_data)[0]
            if poly_alphas is not None:
                # Render each unique alpha level as a separate PolyCollection
                _alphas = poly_alphas[data_idx]
                _unique = np.unique(np.round(_alphas, 3))
                for _a in _unique:
                    _mask = np.isclose(_alphas, _a, atol=5e-4)
                    pc = PolyCollection(
                        [polys[i] for i in data_idx[_mask]],
                        array=vals[data_idx[_mask]], cmap=cmap_obj, norm=norm,
                        linewidths=0, zorder=2, rasterized=True, alpha=float(_a))
                    ax.add_collection(pc)
                    if mappable is None:
                        mappable = pc
            else:
                pc = PolyCollection(
                    [polys[i] for i in data_idx],
                    array=vals[is_data], cmap=cmap_obj, norm=norm,
                    linewidths=0, zorder=2, rasterized=True)
                ax.add_collection(pc)
                mappable = pc
        if is_ocean.any() and ocean_color is not None:
            oc_idx = np.where(is_ocean)[0]
            _oc_alpha = float(np.mean(poly_alphas[oc_idx])) \
                        if poly_alphas is not None else 1.0
            oc = PolyCollection(
                [polys[i] for i in oc_idx],
                facecolor=ocean_color, linewidths=0, zorder=3,
                rasterized=True, alpha=_oc_alpha)
            ax.add_collection(oc)
        if is_air.any() and air_color is not None:
            air_idx = np.where(is_air)[0]
            ac = PolyCollection(
                [polys[i] for i in air_idx],
                facecolor=air_color, linewidths=0, zorder=4,
                rasterized=True)
            ax.add_collection(ac)
        ax.autoscale_view()
        if invert_v:
            ax.invert_yaxis()
        return mappable

    # -- display offset / scale ------------------------------------------------
    _disp = ("model" if (obs_coords_only and display_coords in ("utm", "latlon"))
             else display_coords)
    if obs_coords_only and display_coords in ("utm", "latlon") and out:
        print("  Note: site positions from observe.dat; "
              f"display_coords={display_coords!r} ignored for site markers.")
    dE = utm_origin_e if _disp in ("utm", "latlon") else 0.0
    dN = utm_origin_n if _disp in ("utm", "latlon") else 0.0
    if _disp == "utm":
        sc, sfx = 1e-3, " [UTM km]"
    elif _disp == "model" and horiz_km:
        sc, sfx = 1e-3, " [km]"
    elif _disp == "latlon":
        sc, sfx = 1.0, " [ deg]"
    else:
        sc, sfx = 1.0, " [m]"

    # -- point markers and the model-centre marker ----------------------------
    # Entries of map_markers: regular markers (lat/lon, optional depth) and
    # at most one "is_model_centre" entry, which overrides the style / panel
    # kinds / depth of the model-centre marker rather than plotting as a
    # regular marker (the last such entry wins). Validated once here; drawn
    # per panel below (maps: plot(), sections: _overlay_markers()).
    _pm_all = _prepare_point_markers(
        map_markers, latlon_to_model_fn=latlon_to_model_fn,
        utm_zone=utm_zone, utm_northern=utm_northern,
        utm_origin_e=utm_origin_e, utm_origin_n=utm_origin_n,
        projection_dist=projection_dist)
    _regular_map_markers = [m for m in _pm_all if not m["is_centre"]]
    _centre_pm = None
    for _m0 in _pm_all:
        if _m0["is_centre"]:
            _centre_pm = _m0
    _n_unplaced = sum(1 for m in _regular_map_markers if m["xy"] is None)
    if _n_unplaced:
        print(f"  plot: {_n_unplaced} map_markers entr"
              f"{'y' if _n_unplaced == 1 else 'ies'} skipped: no "
              "latlon_to_model_fn to place the lat/lon.")
    _regular_map_markers = [m for m in _regular_map_markers
                            if m["xy"] is not None]

    _draw_model_centre = bool(show_model_centre) and _disp in ("utm", "latlon")
    if _draw_model_centre:
        # A thin black "+" at the default ms/zorder used before 2026-09-26
        # was easy to lose against the axes frame, ticks, and the (also
        # black, by default) site markers -- effectively invisible in
        # practice even though it was being plotted correctly. Switched to
        # a large yellow star with a black edge at a zorder above every
        # other map-panel artist (site markers included) so it is always
        # unambiguous regardless of colormap or marker clutter underneath.
        _mc_marker = (dict(_centre_pm["style"]) if _centre_pm is not None
                      else dict(marker="*", markerfacecolor="yellow",
                                markeredgecolor="black", ms=14, mew=1.2,
                                zorder=15))
    # Panel kinds that show the model centre: maps only unless the
    # is_model_centre entry says otherwise ("kinds" / "depth"); the sections
    # need it to be present explicitly (and show_model_centre on), the
    # display_coords condition above is about the map labels only.
    _centre_kinds = (_centre_pm["kinds"] if _centre_pm is not None
                     else frozenset(("map",)))
    # Markers a vertical section can show (centre last = on top).
    _pm_sections = [m for m in _regular_map_markers
                    if m["kinds"] & {"ns", "ew", "plane"}]
    if (_centre_pm is not None and bool(show_model_centre)
            and _centre_pm["kinds"] & {"ns", "ew", "plane"}):
        _pm_sections.append(_centre_pm)

    # -- polylines (2026-11-11): validated and brought to model-local metres
    # once; drawn per panel by _overlay_polylines() below.
    _polys_in = _prepare_polylines(
        polylines, projection_dist=projection_dist,
        latlon_to_model_fn=latlon_to_model_fn, utm_zone=utm_zone,
        utm_northern=utm_northern, utm_origin_e=utm_origin_e,
        utm_origin_n=utm_origin_n)
    if out and _polys_in:
        print(f"  plot: {len(_polys_in)} polyline(s): "
              + ", ".join(str(p["name"]) for p in _polys_in))

    # Horizontal axis labels: "East"/"North" (with the display-mode unit
    # suffix) for every display_coords mode. In "latlon" display the
    # plotted/ticked values are geographic longitude/latitude in degrees
    # rather than model easting/northing in metres/km, so the old
    # "x (easting)"/"y (northing)" wording was misleading there; using
    # the same plain "East"/"North" wording for "model"/"utm" too keeps
    # all three display modes consistent.
    _elabel, _nlabel = f"East{sfx}", f"North{sfx}"

    # lat/lon tick formatters (or, for model/UTM display, plain decimal
    # formatters) -- both honour tick_decimals when given.
    _fmt_x = _fmt_y = None
    if _disp == "latlon" and utm_to_latlon_fn is not None:
        import matplotlib.ticker as mticker
        _lld = 3 if tick_decimals is None else tick_decimals
        def _lon_fmt(val, _pos, _d=_lld):
            _, lon = utm_to_latlon_fn(val, utm_origin_n, utm_zone, utm_northern)
            return f"{lon:.{_d}f}"
        def _lat_fmt(val, _pos, _d=_lld):
            lat, _ = utm_to_latlon_fn(utm_origin_e, val, utm_zone, utm_northern)
            return f"{lat:.{_d}f}"
        _fmt_x = mticker.FuncFormatter(_lon_fmt)
        _fmt_y = mticker.FuncFormatter(_lat_fmt)
    elif tick_decimals is not None:
        _hd = tick_decimals
        _fmt_x = mticker.FuncFormatter(lambda v, _pos, _d=_hd: f"{v:.{_d}f}")
        _fmt_y = mticker.FuncFormatter(lambda v, _pos, _d=_hd: f"{v:.{_d}f}")

    _horiz_km_eff = (sc == 1e-3)
    _do_equal = (equal_aspect
                 and _disp in ("model", "utm")
                 and _horiz_km_eff == depth_km)

    # -- vertical exaggeration (section panels) ---------------------------------
    # vert_exag=None keeps the legacy equal_aspect behaviour above. A number
    # fixes the aspect of every section panel from the real axis units: one
    # data unit of the horizontal axis is 1/h_sc metres, one of the depth
    # axis 1/_dz metres, so (y length)/(x length) per data unit, i.e. the
    # matplotlib aspect, is (h_sc / _dz) * vert_exag.  Valid for any
    # display_coords ("latlon" plots UTM metres under its lat/lon labels).
    _ve: Optional[float] = None
    if vert_exag is not None:
        _ve = float(vert_exag)
        if not (math.isfinite(_ve) and _ve > 0.0):
            raise ValueError(
                f"plot_model_slices: vert_exag must be a number > 0, "
                f"got {vert_exag!r}.")

    def _apply_aspect(ax, panel, h_sc):
        """panel = "map" or "section"; h_sc = horizontal data unit per metre."""
        if _ve is None:
            if _do_equal:
                ax.set_aspect("equal", adjustable="box")
            return
        if panel == "map":
            if equal_aspect:          # both map axes share one unit
                ax.set_aspect("equal", adjustable="box")
            return
        _dz = 1e-3 if depth_km else 1.0
        ax.set_aspect((h_sc / _dz) * _ve, adjustable="box")

    _align_pt = None
    if _align == "point":
        _align_pt = _resolve_align_point(
            align_point, latlon_to_model_fn=latlon_to_model_fn,
            utm_zone=utm_zone, utm_northern=utm_northern,
            utm_origin_e=utm_origin_e, utm_origin_n=utm_origin_n)

    # -- load model ------------------------------------------------------------
    if out:
        print(f"  plot: reading model {os.path.basename(str(model_file))}")
    mesh    = _load_mesh(mesh_file)
    block   = read_resistivity_block(model_file)
    rho_elem = map_regions_to_element_rho(block.region_of_elem, block.region_rho)
    # rho_plot: NaN for air, ocean sentinel replaced -- used for colormap norm only.
    # _slice_geometry receives rho_elem (raw values) so every element is
    # intersected; air elements (rho ~ 1e9) are then rendered white in
    # _plot_slice_panel, not skipped.
    rho_plot = prepare_rho_for_plotting(
        rho_elem, air_is_nan=True, ocean_value=float(ocean_value),
        region_of_elem=block.region_of_elem)
    nodes = mesh.nodes
    conn  = mesh.conn

    # -- overlay polylines (2026-11-12): slices carrying an ``overlay`` key
    # (e.g. a fault plane) are drawn as lines on all the other panels. Only
    # figures with such a slice are touched; the clip box is the figure-level
    # xlim / ylim / zlim, mesh extent where None.
    if any(isinstance(_s, dict) and (_s.get("overlay") or _is_hidden_slice(_s))
           for _s in slices):
        if any(isinstance(_s, dict) and _s.get("overlay") for _s in slices):
            _ov_box = [
                (float(min(_l)), float(max(_l))) if _l is not None
                else (float(nodes[:, _k].min()), float(nodes[:, _k].max()))
                for _k, _l in enumerate((xlim, ylim, zlim))]
            _ov_in = _prepare_polylines(
                slice_overlay_polylines(slices, xlim=_ov_box[0],
                                        ylim=_ov_box[1], zlim=_ov_box[2]),
                projection_dist=projection_dist,
                latlon_to_model_fn=latlon_to_model_fn, utm_zone=utm_zone,
                utm_northern=utm_northern, utm_origin_e=utm_origin_e,
                utm_origin_n=utm_origin_n)
            _polys_in = list(_polys_in) + _ov_in
            if out and _ov_in:
                print(f"  plot: {len(_ov_in)} overlay line(s) of slice(s) with "
                      "'overlay'")
            for _s in slices:
                _fr = _fault_limit_range(_s) if isinstance(_s, dict) else None
                if out and _fr is not None:
                    print(f"  plot: fault '{_s.get('title', '')}': defining "
                          f"stretch {_fr[0] / 1000.0:.2f} ... "
                          f"{_fr[1] / 1000.0:.2f} km along strike from its "
                          f"midpoint; opacity falls to {_fr[2]:g} over "
                          f"{_fr[3] / 1000.0:g} km outside")
        # panel=False: overlay source only, no panel of its own
        slices = [_s for _s in slices if not _is_hidden_slice(_s)]
        if not slices:
            raise ValueError(
                "plot_model_slices: every slice has panel=False -- at least "
                "one slice must be displayed.")

    _non_air_mask     = block.region_of_elem != 0
    _non_air_node_idx = np.unique(conn[_non_air_mask])
    _non_air_nodes    = nodes[_non_air_node_idx]
    z_surf = float(_non_air_nodes[:, 2].min())
    if out:
        _hp_idx = int(np.argmin(_non_air_nodes[:, 2]))
        _hp_x, _hp_y, _hp_z = _non_air_nodes[_hp_idx]
        print(f"  plot: mesh highest point (non-air): "
              f"elev = {-_hp_z:.1f} m  "
              f"model-local x={_hp_x:.1f} m  y={_hp_y:.1f} m")
        if utm_to_latlon_fn is not None:
            try:
                _hp_lat, _hp_lon = utm_to_latlon_fn(
                    utm_origin_e + _hp_x, utm_origin_n + _hp_y,
                    utm_zone, utm_northern)
                print(f"  plot: mesh highest point (non-air): "
                      f"lat={_hp_lat:.6f} deg  lon={_hp_lon:.6f} deg")
            except Exception:
                pass
        # Print mesh-centre coordinates in all available systems
        print(f"  plot: mesh centre  UTM E={utm_origin_e:.1f} m  "
              f"N={utm_origin_n:.1f} m  zone {utm_zone}"
              f"{'N' if utm_northern else 'S'}")
        if utm_to_latlon_fn is not None:
            try:
                _clat, _clon = utm_to_latlon_fn(
                    utm_origin_e, utm_origin_n, utm_zone, utm_northern)
                print(f"  plot: mesh centre  lat={_clat:.6f} deg  lon={_clon:.6f} deg")
            except Exception:
                pass
        print(f"  plot: {len(slices)} panel(s), exact plane-intersection method")

    # -- optional alpha / blanking file ----------------------------------------
    _alpha_vals: Optional[np.ndarray] = None   # per-element log10 weights
    if alpha_file is not None:
        if out:
            print(f"  plot: reading alpha file {os.path.basename(str(alpha_file))}")
        _ablk = read_resistivity_block(alpha_file)
        # region_rho values are treated directly as log10 weights
        _alpha_vals = map_regions_to_element_rho(
            _ablk.region_of_elem, _ablk.region_rho)
        if _alpha_vals.shape[0] != conn.shape[0]:
            raise ValueError(
                f"alpha_file element count ({_alpha_vals.shape[0]}) "
                f"!= mesh element count ({conn.shape[0]})"
            )

    # -- colormap / normalisation ----------------------------------------------
    cmap_obj = matplotlib.colormaps[cmap].copy()
    cmap_obj.set_bad(alpha=0.0)
    if clim is not None:
        norm = mcolors.Normalize(vmin=float(clim[0]), vmax=float(clim[1]))
    else:
        # Auto range from the raw element values, excluding air (region 0
        # or log10 > air_log10_thresh), ocean (region 1 at ocean_value)
        # and non-positive values -- rho_plot would force ocean_value onto
        # region 1 even when it is a free land region or a sentinel.
        with np.errstate(divide="ignore", invalid="ignore"):
            _lraw = np.log10(np.asarray(rho_elem, dtype=float))
            _ov_l = math.log10(ocean_value) if ocean_value > 0 else np.nan
        _reg  = np.asarray(block.region_of_elem).astype(int)
        _keep = ((_reg != 0) & np.isfinite(_lraw) & (_lraw <= air_log10_thresh)
                 & ~((_reg == 1) & np.isclose(_lraw, _ov_l, atol=0.05)))
        _lall = _lraw[_keep]
        if _lall.size == 0:
            _lall = np.array([0.0, 1.0])
        norm  = mcolors.Normalize(vmin=float(_lall.min()),
                                  vmax=float(_lall.max()))

    # -- optional reference model: iso-lines on every slice panel ----------------
    # One class per element = number of contour levels at or below its
    # log10(rho); air / ocean / non-positive cells get -1 and are ignored.
    # Slice polygons keep the element index (eidx) they come from, so the
    # per-polygon class is just _ref_cls[eidx] -- no second geometry pass.
    _ref_cls: Optional[np.ndarray] = None
    _ref_lc_kw: dict = {}
    _ref_label: Optional[str] = None
    if reference_file is not None:
        if out:
            print(f"  plot: reading reference model "
                  f"{os.path.basename(str(reference_file))}")
        _rblk = read_resistivity_block(reference_file)
        _rrho = map_regions_to_element_rho(_rblk.region_of_elem,
                                           _rblk.region_rho)
        if _rrho.shape[0] != conn.shape[0]:
            raise ValueError(
                f"reference_file element count ({_rrho.shape[0]}) != mesh "
                f"element count ({conn.shape[0]}) -- the reference model "
                f"must live on the same mesh.")
        _r_air = (air_log10_thresh if reference_air_log10_thresh is None
                  else float(reference_air_log10_thresh))
        _r_oc = (float(ocean_value) if reference_ocean_value is None
                 else float(reference_ocean_value))
        with np.errstate(divide="ignore", invalid="ignore"):
            _rlog = np.log10(np.asarray(_rrho, dtype=float))
            _roc_l = math.log10(_r_oc) if _r_oc > 0 else float("nan")
        _rreg = np.asarray(_rblk.region_of_elem).astype(int)
        _rbad = (~np.isfinite(_rlog) | (_rreg == 0) | (_rlog > _r_air)
                 | ((_rreg == 1) & np.isclose(_rlog, _roc_l, atol=0.05)))
        if reference_levels is None:
            _lo, _hi = float(norm.vmin), float(norm.vmax)
            _rlev = np.arange(math.ceil(_lo + 1e-9), math.floor(_hi - 1e-9) + 1.0)
            if _rlev.size == 0:
                _rlev = np.array([0.5 * (_lo + _hi)])
        else:
            _rlev = np.sort(np.atleast_1d(
                np.asarray(reference_levels, dtype=float)))
        _ref_cls = np.digitize(np.where(_rbad, 0.0, _rlog), _rlev)
        _ref_cls[_rbad] = -1
        _kw = dict(reference_style or {})
        _ref_label = _kw.pop("label", reference_label)
        _kw.setdefault("zorder", 6)
        if not any(k in _kw for k in ("colors", "color", "c", "edgecolor",
                                      "edgecolors")):
            _kw["colors"] = "k"
        if not any(k in _kw for k in ("linewidths", "linewidth", "lw")):
            _kw["linewidths"] = 0.8
        _ref_lc_kw = _kw
        if out:
            print("  plot: reference lines at log10(rho) = "
                  + ", ".join(f"{v:g}" for v in _rlev)
                  + f"  ({int(np.sum(~_rbad))} of {_rbad.size} cells used)")

    def _overlay_reference(ax, polys_disp, eidx):
        """Draw the reference iso-lines on one panel; True if any was drawn."""
        if _ref_cls is None or len(eidx) == 0:
            return False
        segs = _class_boundary_segments(polys_disp, _ref_cls[eidx])
        if segs.shape[0] == 0:
            return False
        lc = LineCollection(segs, **_ref_lc_kw)
        if _ref_label is not None:
            lc.set_label(_ref_label)
        ax.add_collection(lc)
        return True

    _cur_panel = [-1]        # index of the panel being drawn (polyline `panels`)
    _mk_pts = []             # (artist, x, y) of the section markers of this panel

    def _overlay_markers(ax, kind, section):
        """Draw the point markers on one vertical section.

        ``section = (point, normal, u_ax, v_ax, to_disp)`` as for
        :func:`_overlay_polylines`. A marker (model x, y, depth) shows when
        ``kind`` is in its ``kinds`` and its distance from the plane is at
        most its ``max_dist``; a ``depth_err`` adds a bar from depth -
        depth_err to depth + depth_err (vertical in the vertical sections,
        the depth direction projected into a dipping plane). Artists are
        added with ``add_artist``: neither the view nor the data limits
        change, a marker outside the panel is simply not seen (the markers
        inside it are un-clipped afterwards, see the panel loop). True if one
        with a label shows (legend).
        """
        from matplotlib.lines import Line2D
        point, normal, u_ax, v_ax, to_disp = section
        labelled = False
        for m in _pm_sections:
            if kind not in m["kinds"]:
                continue
            p = np.array([m["xy"][0], m["xy"][1], m["depth"]], dtype=float)
            if (m["max_dist"] is not None
                    and abs(float((p - point) @ normal)) > m["max_dist"]):
                continue
            z = float(m["style"].get("zorder", 11))
            X, Y = to_disp(float(p @ u_ax), float(p @ v_ax))
            e = m["depth_err"]
            if e > 0.0:
                ends = []
                for dz in (-e, e):
                    q = p + np.array([0.0, 0.0, dz])
                    ends.append(to_disp(float(q @ u_ax), float(q @ v_ax)))
                ec = m["err"]
                bx = [ends[0][0], ends[1][0]]
                by = [ends[0][1], ends[1][1]]
                ax.add_artist(Line2D(
                    bx, by, color=ec["color"], lw=ec["lw"],
                    solid_capstyle="butt", zorder=z - 0.1))
                if ec["cap"] > 0.0:
                    ax.add_artist(Line2D(
                        bx, by, linestyle="none", marker="_",
                        color=ec["color"], ms=ec["cap"], mew=ec["lw"],
                        zorder=z - 0.1))
            _art = Line2D([X], [Y], linestyle="none", **m["style"])
            ax.add_artist(_art)
            _mk_pts.append((_art, X, Y))
            lab = m["style"].get("label")
            labelled = labelled or bool(lab) and not str(lab).startswith("_")
        return labelled

    def _overlay_polylines(ax, kind, *, z0=None, section=None):
        """Draw the ``polylines`` on one panel; True if a labelled one shows.

        ``kind == "map"``: plan view of the whole polyline (only on maps
        inside the entry's ``z_range`` if it has one). Vertical panels:
        ``section = (point, normal, u_ax, v_ax, to_disp)`` -- the plane, its
        two in-plane axes as used for the mesh polygons, and the function
        mapping their coordinates to display coordinates; the part of each
        polyline within ``max_dist`` of the plane is projected into it.
        Artists are added with ``add_artist``, so the axis limits (and the
        data limits later autoscaling would use) stay as they are.
        """
        labelled = False
        for pl in _polys_in:
            if pl["kinds"] is not None and kind not in pl["kinds"]:
                continue
            if pl["panels"] is not None and _cur_panel[0] not in pl["panels"]:
                continue
            P = pl["pts"]
            _has_fn = pl.get("alpha_fn") is not None
            if kind == "map":
                zr = pl["z_range"]
                if zr is not None and not (zr[0] - 1e-3 <= z0 <= zr[1] + 1e-3):
                    continue
                pieces = [np.column_stack([(P[:, 0] + dE) * sc,
                                           (P[:, 1] + dN) * sc])]
                facs = [_segment_factors(pl, P)] if _has_fn else None
            else:
                point, normal, u_ax, v_ax, to_disp = section
                pieces = []
                facs = [] if _has_fn else None
                for Q in _clip_polyline_to_slab(P, point, normal,
                                                pl["max_dist"]):
                    X, Y = to_disp(Q @ u_ax, Q @ v_ax)
                    pieces.append(np.column_stack([X, Y]))
                    if _has_fn:
                        facs.append(_segment_factors(pl, Q))
            if not pieces:
                continue
            # NaN rows break the line between pieces; `seg` = opacity factor
            # per segment (alpha_fn of a fault limited to its points)
            xy, seg = _join_pieces(pieces, facs)
            kw = _line_style(pl["style"], color=pl["color"], linewidth=1.5,
                             linestyle="-", zorder=7)
            if pl["label"] is not None:
                kw["label"] = str(pl["label"])
                labelled = True
            _add_overlay_line(ax, xy, seg, kw)
        return labelled

    # -- sample boreholes (before figure, so depth range is known) ---------------
    _bh_logs: list = []
    _bh_sites = borehole_sites or []
    if _bh_sites:
        if out:
            print(f"  plot: sampling {len(_bh_sites)} borehole(s) ...")
        _bh_base = dict(lw=1.2, marker="none")
        if borehole_style:
            _bh_base.update(borehole_style)
        _bh_logs = _sample_borehole_logs(
            nodes, conn, rho_plot, _bh_sites,
            resolve_xy_fn=borehole_resolve_xy,
            utm_zone=utm_zone,
            utm_northern=utm_northern,
            utm_origin_e=utm_origin_e,
            utm_origin_n=utm_origin_n,
            out=out)
        # Apply baseline style (per-spec keys already in trace_style from helper)
        for _bl in _bh_logs:
            _ts = dict(_bh_base)
            _ts.update(_bl["trace_style"])
            _bl["trace_style"] = _ts

    # -- dipping-plane panel ranges (2026-11-09) -------------------------------
    def _dip_plane_ranges(spec):
        """(along-strike range, down-dip range) in m relative to `point`.

        Per-spec xlim / ylim if given, else the plane cut with the ROI box
        (figure-level xlim x ylim x zlim, mesh extent where None); an entry
        is None when neither is available (plane misses the box).
        """
        _sxl, _syl = spec.get("xlim"), spec.get("ylim")
        if _sxl is None or _syl is None:
            _nrm, _uu, _vd = _strike_dip_frame(float(spec.get("strike", 0.0)),
                                               float(spec.get("dip", 90.0)))
            _p = np.asarray(spec.get("point", [0., 0., 0.]), dtype=float)
            _lo = [float(xlim[0]) if xlim else float(nodes[:, 0].min()),
                   float(ylim[0]) if ylim else float(nodes[:, 1].min()),
                   float(zlim[0]) if zlim else float(nodes[:, 2].min())]
            _hi = [float(xlim[1]) if xlim else float(nodes[:, 0].max()),
                   float(ylim[1]) if ylim else float(nodes[:, 1].max()),
                   float(zlim[1]) if zlim else float(nodes[:, 2].max())]
            _e = _plane_roi_extent(_p, _nrm, _uu, _vd, _lo, _hi)
            if _e is not None:
                _sxl = [_e[0], _e[1]] if _sxl is None else _sxl
                _syl = [_e[2], _e[3]] if _syl is None else _syl
        return _sxl, _syl

    # -- figure layout ---------------------------------------------------------
    # Borehole panels occupy extra columns to the right of the slice grid.
    # When borehole_shared=True  → 1 extra column (all traces overlaid).
    # When borehole_shared=False → 1 extra column per borehole.
    n_panels  = len(slices)
    _dz_sc    = 1e-3 if depth_km else 1.0
    _nrows    = int(nrows) if nrows is not None else 1
    _ncols    = int(ncols) if ncols is not None else n_panels
    if _nrows * _ncols < n_panels:
        raise ValueError(
            f"plot_model_slices: grid {_nrows}x{_ncols} = {_nrows * _ncols} "
            f"cells < {n_panels} slices -- increase nrows/ncols.")

    _n_bh_cols = (1 if (borehole_shared or len(_bh_logs) == 1)
                  else len(_bh_logs)) if _bh_logs else 0
    _total_cols = _ncols + _n_bh_cols

    if figsize is not None:
        _fig_w, _fig_h = float(figsize[0]), float(figsize[1])
    else:
        _panel_h = float(panel_height)
        if panel_width is not None:
            _col_widths = [float(panel_width)] * _ncols
        elif _ve is not None:
            # Column widths for a fixed aspect: spans in metres (same unit
            # on both sides, so independent of display_coords / km flags),
            # section heights multiplied by the vertical exaggeration; a
            # limit left at None falls back to the mesh extent.
            _ext_x = float(np.ptp(nodes[:, 0]))
            _ext_y = float(np.ptp(nodes[:, 1]))
            _ext_z = float(np.ptp(nodes[:, 2]))
            _pw = []
            for spec in slices:
                kind = spec.get("kind", "map")
                if kind in ("sn", "we"):
                    kind = "ns" if kind == "sn" else "ew"
                _xl = spec.get("xlim", xlim)
                _yl = spec.get("ylim", ylim)
                _zl = spec.get("zlim", zlim)
                _sx = (_xl[1] - _xl[0]) if _xl else _ext_x
                _sy = (_yl[1] - _yl[0]) if _yl else _ext_y
                _sz = ((_zl[1] - _zl[0]) if _zl else _ext_z) * _ve
                if kind == "map":
                    hspan, vspan = _sx, _sy
                elif kind == "ns":
                    hspan, vspan = _sy, _sz
                elif kind == "ew":
                    hspan, vspan = _sx, _sz
                elif (kind == "plane"
                      and abs(float(spec.get("dip", 90.0)) - 90.0) < 1e-6):
                    # along-strike range (spec xlim, m) or the mesh diagonal
                    hspan = ((_xl[1] - _xl[0]) if _xl
                             else math.hypot(_ext_x, _ext_y))
                    vspan = _sz
                elif kind == "plane":
                    # dipping plane: true in-plane spans, same unit on both
                    # axes (no vertical exaggeration)
                    _a, _b = _dip_plane_ranges(spec)
                    if _a is not None and _b is not None:
                        hspan, vspan = abs(_a[1] - _a[0]), abs(_b[1] - _b[0])
                    else:
                        hspan = vspan = 1.0
                else:
                    hspan = vspan = 1.0
                _pw.append(_panel_h * (hspan / vspan if vspan > 0 else 1.0))
            _pw += [_panel_h] * (_nrows * _ncols - len(_pw))
            _col_widths = [max(_pw[c::_ncols]) for c in range(_ncols)]
        elif _do_equal:
            _pw = []
            for spec in slices:
                kind = spec.get("kind", "map")
                if kind in ("sn", "we"):
                    kind = "ns" if kind == "sn" else "ew"
                _xl = spec.get("xlim", xlim)
                _yl = spec.get("ylim", ylim)
                _zl = spec.get("zlim", zlim)
                if kind == "map":
                    hspan = (_xl[1]-_xl[0])*sc if _xl else _panel_h*200
                    vspan = (_yl[1]-_yl[0])*sc if _yl else _panel_h*200
                elif kind == "ns":
                    hspan = (_yl[1]-_yl[0])*sc    if _yl else _panel_h*200
                    vspan = (_zl[1]-_zl[0])*_dz_sc if _zl else _panel_h*200
                elif kind == "ew":
                    hspan = (_xl[1]-_xl[0])*sc    if _xl else _panel_h*200
                    vspan = (_zl[1]-_zl[0])*_dz_sc if _zl else _panel_h*200
                elif kind == "plane" and abs(float(spec.get("dip", 90.0)) - 90.0) < 1e-6:
                    # vertical section (2026-10-07): wide panel; exact
                    # span only known when xlim and zlim are both given.
                    if _xl and _zl:
                        hspan = (_xl[1]-_xl[0])*1e-3
                        vspan = (_zl[1]-_zl[0])*_dz_sc
                    else:
                        hspan, vspan = 1.8, 1.0
                elif kind == "plane":
                    _a, _b = _dip_plane_ranges(spec)   # dipping plane
                    if _a is not None and _b is not None:
                        hspan, vspan = abs(_a[1] - _a[0]), abs(_b[1] - _b[0])
                    else:
                        hspan = vspan = 1.0
                else:
                    hspan = vspan = 1.0
                ratio = hspan / vspan if vspan > 0 else 1.0
                _pw.append(_panel_h * ratio)
            _pw += [_panel_h] * (_nrows * _ncols - len(_pw))
            _col_widths = [max(_pw[c::_ncols]) for c in range(_ncols)]
        else:
            _col_widths = [_panel_h] * _ncols
        # Borehole columns: narrower than a square slice panel
        _bh_col_w = _panel_h * 0.7
        _fig_w = sum(_col_widths) + _n_bh_cols * _bh_col_w
        _fig_h = _panel_h * _nrows

    # Build figure with gridspec so borehole columns can be narrower
    import matplotlib.gridspec as gridspec
    if _n_bh_cols > 0 and figsize is None:
        _slice_widths = _col_widths + [_bh_col_w] * _n_bh_cols
        fig = plt.figure(figsize=(_fig_w, _fig_h))
        gs  = gridspec.GridSpec(_nrows, _total_cols,
                                width_ratios=_slice_widths,
                                figure=fig)
        _slice_axes = [fig.add_subplot(gs[r, c])
                       for r in range(_nrows) for c in range(_ncols)]
        _bh_axes    = [fig.add_subplot(gs[0, _ncols + bc])
                       for bc in range(_n_bh_cols)]
        # Span all rows for borehole columns
        if _nrows > 1:
            for bc in range(_n_bh_cols):
                _bh_axes[bc].remove()
                _bh_axes[bc] = fig.add_subplot(gs[:, _ncols + bc])
    else:
        fig = plt.figure(figsize=(_fig_w, _fig_h))
        gs  = gridspec.GridSpec(_nrows, _total_cols, figure=fig)
        _slice_axes = [fig.add_subplot(gs[r, c])
                       for r in range(_nrows) for c in range(_ncols)]
        _bh_axes    = [fig.add_subplot(gs[:, _ncols + bc])
                       for bc in range(_n_bh_cols)]

    # Hide surplus slice cells
    for ax in _slice_axes[n_panels:]:
        ax.set_visible(False)
    axes = _slice_axes[:n_panels]
    if air_bgcolor is not None:
        for ax in axes:
            ax.set_facecolor(air_bgcolor)

    _site_xys = site_xys or []
    _joint_mappable = None       # set by the first panel that drew data
    _al_panels = []              # panels to align (see panel_align)

    # -- render each panel -----------------------------------------------------
    for _pi, (ax, spec) in enumerate(zip(axes, slices)):
        _cur_panel[0] = _pi
        kind  = spec.get("kind", "map")
        title = spec.get("title", None)
        _xlim = spec.get("xlim", xlim)
        _ylim = spec.get("ylim", ylim)
        _zlim = spec.get("zlim", zlim)
        mappable = None
        _ref_drawn = False
        _poly_drawn = False
        _mk_drawn = False
        _mk_pts.clear()

        # Normalise reversed-direction aliases before dispatch.
        if kind in ("sn", "we"):
            kind = "ns" if kind == "sn" else "ew"
            spec = dict(spec, kind=kind,
                        invert_x=not spec.get("invert_x", False))

        if kind == "map":
            z0 = float(spec.get("z0", 0.0))
            if out:
                print(f"    map slice z={z0:.0f} m ...")
            normal = np.array([0., 0., 1.])
            point  = np.array([0., 0., z0])
            u_ax   = np.array([1., 0., 0.])
            v_ax   = np.array([0., 1., 0.])
            polys, vals, eidx = _slice_geometry(nodes, conn, rho_elem,
                                          normal, point, u_ax, v_ax)
            polys_d = [[((px + dE)*sc, (py + dN)*sc) for px, py in poly]
                       for poly in polys]
            _pa = _compute_poly_alphas(eidx, _alpha_vals, alpha_mode,
                                       alpha_blank_thresh)
            mappable = _plot_slice_panel(ax, polys_d, vals,
                                         cmap_obj=cmap_obj, norm=norm,
                                         ocean_color=ocean_color,
                                         air_color=air_color, ocean_value=ocean_value, invert_v=False,
                                         poly_alphas=_pa)
            if mesh_outline and polys_d:
                _outline_convex_hull(ax, polys_d, mesh_outline_color)
            ax.set_xlabel(_elabel, fontsize=label_fontsize)
            ax.set_ylabel(_nlabel, fontsize=label_fontsize)
            if _xlim is not None:
                ax.set_xlim([(v + dE)*sc for v in _xlim])
            if _ylim is not None:
                ax.set_ylim([(v + dN)*sc for v in _ylim])
            if _fmt_x is not None:
                ax.xaxis.set_major_formatter(_fmt_x)
            if _fmt_y is not None:
                ax.yaxis.set_major_formatter(_fmt_y)
            _apply_aspect(ax, "map", sc)
            _ref_drawn = _overlay_reference(ax, polys_d, eidx)
            _poly_drawn = _overlay_polylines(ax, "map", z0=z0)
            if title is None:
                title = f"Map  z = {z0/1000:.1f} km"
            for sn, sx_m, sy_m, _elev in (_site_xys if sites_in_maps else []):
                mk = dict(_sm); mk.setdefault("label", f"Site {sn}")
                ax.plot((sx_m + dE)*sc, (sy_m + dN)*sc, linestyle="none", **mk)
            for _mm in _regular_map_markers:
                if "map" not in _mm["kinds"]:
                    continue
                ax.plot((_mm["xy"][0] + dE)*sc, (_mm["xy"][1] + dN)*sc,
                        linestyle="none", **_mm["style"])
            if _draw_model_centre and "map" in _centre_kinds:
                # Model origin (model-local 0, 0); never gets a legend
                # label unless the is_model_centre entry has a "name".
                ax.plot((0.0 + dE)*sc, (0.0 + dN)*sc,
                        linestyle="none", **_mc_marker)

        elif kind == "ns":
            x0 = float(spec.get("x0", 0.0))
            _invert_x = bool(spec.get("invert_x", False))
            if out:
                print(f"    NS slice x={x0:.0f} m ...")
            normal, point, u_ax, v_ax, inv = _axis_slice_params(0, x0)
            polys, vals, eidx = _slice_geometry(nodes, conn, rho_elem,
                                          normal, point, u_ax, v_ax)
            # _slice_geometry already projects each 3-D intersection point
            # onto v_ax=[0,0,-1] (see _axis_slice_params), i.e. pz here is
            # already -z_mesh (z positive-down). Negating it AGAIN (as this
            # line used to) gives +z_mesh: underground structure (z_mesh
            # large positive) lands far outside any sane zlim window, and
            # only the small above-sea-level sliver (z_mesh slightly
            # negative -> small negative here) remains visible -- inverted,
            # since higher elevation was plotting further from datum in the
            # wrong direction. Fixed 2026-07-25: use pz directly.
            polys_d = [[((py + dN)*sc, pz*_dz_sc) for py, pz in poly]
                       for poly in polys]
            _pa = _compute_poly_alphas(eidx, _alpha_vals, alpha_mode,
                                       alpha_blank_thresh)
            mappable = _plot_slice_panel(ax, polys_d, vals,
                                         cmap_obj=cmap_obj, norm=norm,
                                         ocean_color=ocean_color,
                                         air_color=air_color, ocean_value=ocean_value, invert_v=inv,
                                         poly_alphas=_pa)
            ax.set_xlabel(_nlabel, fontsize=label_fontsize)
            ax.set_ylabel("depth (km)" if depth_km else "depth (m)", fontsize=label_fontsize)
            ax.yaxis.set_major_formatter(_depth_tick_fmt)
            if _ylim is not None:
                ax.set_xlim([(v + dN)*sc for v in _ylim])
            if _zlim is not None:
                # Polygon y-coords are plotted as -depth (see polys_d above,
                # positive-down depth -> negative plot-y). zlim is given in
                # positive-down depth, so it must be negated here too, or
                # the axis range (positive) never overlaps the data range
                # (negative) and the panel comes out blank / upside down.
                ax.set_ylim([-_zlim[1]*_dz_sc, -_zlim[0]*_dz_sc])
            if _invert_x:
                ax.invert_xaxis()
            if _fmt_y is not None:
                ax.xaxis.set_major_formatter(_fmt_y)
            _apply_aspect(ax, "section", sc)
            _ref_drawn = _overlay_reference(ax, polys_d, eidx)
            _sec = (point, normal, u_ax, v_ax,
                    lambda pu, pv: ((pu + dN)*sc, pv*_dz_sc))
            _poly_drawn = _overlay_polylines(ax, "ns", section=_sec)
            _mk_drawn = _overlay_markers(ax, "ns", _sec)
            if title is None:
                title = f"N-S  easting = {(x0 + utm_origin_e)/1000:.1f} km"
            _lbl_l, _lbl_r = ("N", "S") if _invert_x else ("S", "N")
            ax.text(0.02, 0.98, _lbl_l, transform=ax.transAxes,
                    ha="left", va="top", fontsize=label_fontsize, fontweight="bold",
                    clip_on=False, zorder=10)
            ax.text(0.98, 0.98, _lbl_r, transform=ax.transAxes,
                    ha="right", va="top", fontsize=label_fontsize, fontweight="bold",
                    clip_on=False, zorder=10)
            if sites_in_slices:
                for sn, sx_m, sy_m, _elev in _site_xys:
                    if projection_dist is not None and abs(sx_m - x0) > projection_dist:
                        continue
                    mk = dict(_sms); mk.setdefault("label", f"Site {sn}")
                    # Polygon v-coord is -depth = -z_mesh; z_mesh = -elev (z
                    # positive-down, elev positive-up per site.dat), so a
                    # site's plotted v-coord is -z_mesh = -(-elev) = +elev,
                    # matching the sign the mesh polygons already use. Was
                    # -_elev (wrong sign: put topography sites underground
                    # and vice versa) -- fixed 2026-07-25.
                    ax.plot((sy_m + dN)*sc, _elev*_dz_sc, linestyle="none", **mk)

        elif kind == "ew":
            y0 = float(spec.get("y0", 0.0))
            _invert_x = bool(spec.get("invert_x", False))
            if out:
                print(f"    EW slice y={y0:.0f} m ...")
            normal, point, u_ax, v_ax, inv = _axis_slice_params(1, y0)
            polys, vals, eidx = _slice_geometry(nodes, conn, rho_elem,
                                          normal, point, u_ax, v_ax)
            # Same fix as the "ns" branch above: pz here is already
            # -z_mesh (from _slice_geometry's v_ax=[0,0,-1] projection),
            # so use it directly instead of negating it again.
            polys_d = [[((px + dE)*sc, pz*_dz_sc) for px, pz in poly]
                       for poly in polys]
            _pa = _compute_poly_alphas(eidx, _alpha_vals, alpha_mode,
                                       alpha_blank_thresh)
            mappable = _plot_slice_panel(ax, polys_d, vals,
                                         cmap_obj=cmap_obj, norm=norm,
                                         ocean_color=ocean_color,
                                         air_color=air_color, ocean_value=ocean_value, invert_v=inv,
                                         poly_alphas=_pa)
            ax.set_xlabel(_elabel, fontsize=label_fontsize)
            ax.set_ylabel("depth (km)" if depth_km else "depth (m)", fontsize=label_fontsize)
            ax.yaxis.set_major_formatter(_depth_tick_fmt)
            if _xlim is not None:
                ax.set_xlim([(v + dE)*sc for v in _xlim])
            if _zlim is not None:
                # See matching comment in the "ns" branch above: polygon
                # y-coords are -depth, so zlim (positive-down) must be
                # negated to overlap the plotted data range.
                ax.set_ylim([-_zlim[1]*_dz_sc, -_zlim[0]*_dz_sc])
            if _invert_x:
                ax.invert_xaxis()
            if _fmt_x is not None:
                ax.xaxis.set_major_formatter(_fmt_x)
            _apply_aspect(ax, "section", sc)
            _ref_drawn = _overlay_reference(ax, polys_d, eidx)
            _sec = (point, normal, u_ax, v_ax,
                    lambda pu, pv: ((pu + dE)*sc, pv*_dz_sc))
            _poly_drawn = _overlay_polylines(ax, "ew", section=_sec)
            _mk_drawn = _overlay_markers(ax, "ew", _sec)
            if title is None:
                title = f"E-W  northing = {(y0 + utm_origin_n)/1000:.1f} km"
            _lbl_l, _lbl_r = ("E", "W") if _invert_x else ("W", "E")
            ax.text(0.02, 0.98, _lbl_l, transform=ax.transAxes,
                    ha="left", va="top", fontsize=label_fontsize, fontweight="bold",
                    clip_on=False, zorder=10)
            ax.text(0.98, 0.98, _lbl_r, transform=ax.transAxes,
                    ha="right", va="top", fontsize=label_fontsize, fontweight="bold",
                    clip_on=False, zorder=10)
            if sites_in_slices:
                for sn, sx_m, sy_m, _elev in _site_xys:
                    if projection_dist is not None and abs(sy_m - y0) > projection_dist:
                        continue
                    mk = dict(_sms); mk.setdefault("label", f"Site {sn}")
                    # See matching comment in the "ns" branch above.
                    ax.plot((sx_m + dE)*sc, _elev*_dz_sc, linestyle="none", **mk)

        elif kind == "plane":
            _pt     = np.asarray(spec.get("point", [0., 0., 0.]), dtype=float)
            _strike = float(spec.get("strike", 0.0))
            _dip    = float(spec.get("dip", 90.0))
            _invert_x = bool(spec.get("invert_x", False))
            if out:
                print(f"    plane slice strike={_strike:.0f} deg dip={_dip:.0f} deg ...")
            if not (0.0 <= _dip <= 180.0):
                raise ValueError(
                    f"plot_model_slices: plane dip must be in [0, 180] "
                    f"degrees, got {_dip!r}.")
            normal = _strike_dip_frame(_strike, _dip)[0]
            if abs(_dip - 90.0) < 1e-6:
                # --- vertical section (added 2026-10-07) -----------------
                # _plane_basis() builds u = n x [0,1,0], which for a
                # vertical plane (horizontal normal) is the VERTICAL
                # direction -- elevation ended up on the horizontal axis
                # and along-strike distance on the vertical one. Vertical
                # sections instead use the same convention as "ns"/"ew":
                # horizontal axis = along-strike distance, vertical axis =
                # -depth (shallow at top), depth tick labels positive-down.
                # For vertical planes "strike" is a GEOGRAPHIC azimuth,
                # clockwise from north (viz frame: x = easting, y =
                # northing), so strike=45 reads SW (left) -> NE (right)
                # unless invert_x=True. (Dipping planes use the same
                # azimuth convention since 2026-11-09, see
                # _strike_dip_frame().) Along-strike distance is relative
                # to `point`'s own projection (0 at the point).
                _s_rad = math.radians(_strike)
                normal = np.array([math.cos(_s_rad), -math.sin(_s_rad), 0.0])
                u_ax = np.array([math.sin(_s_rad), math.cos(_s_rad), 0.0])
                v_ax = np.array([0.0, 0.0, -1.0])
                polys, vals, eidx = _slice_geometry(nodes, conn, rho_elem,
                                                    normal, _pt, u_ax, v_ax)
                _u0 = float(_pt @ u_ax)
                _hsc = 1e-3   # always model km, whatever display_coords is
                polys_d = [[((pu - _u0)*_hsc, pv*_dz_sc) for pu, pv in poly]
                           for poly in polys]
                _pa = _compute_poly_alphas(eidx, _alpha_vals, alpha_mode,
                                           alpha_blank_thresh)
                mappable = _plot_slice_panel(
                    ax, polys_d, vals, cmap_obj=cmap_obj, norm=norm,
                    ocean_color=ocean_color, air_color=air_color,
                    ocean_value=ocean_value, invert_v=False, poly_alphas=_pa)
                ax.set_xlabel(f"along strike, azimuth {_strike:.0f} deg "
                              "[model km]", fontsize=label_fontsize)
                ax.set_ylabel("depth (km)" if depth_km else "depth (m)",
                              fontsize=label_fontsize)
                ax.yaxis.set_major_formatter(_depth_tick_fmt)
                if _xlim is not None:
                    # along-strike range [m] relative to `point`
                    ax.set_xlim([v*_hsc for v in _xlim])
                if _zlim is not None:
                    ax.set_ylim([-_zlim[1]*_dz_sc, -_zlim[0]*_dz_sc])
                if _invert_x:
                    ax.invert_xaxis()
                _apply_aspect(ax, "section", _hsc)
                _ref_drawn = _overlay_reference(ax, polys_d, eidx)
                _fault_veil(ax, _fault_limit_range(spec), _hsc)
                _sec = (_pt, normal, u_ax, v_ax,
                        lambda pu, pv: ((pu - _u0)*_hsc, pv*_dz_sc))
                _poly_drawn = _overlay_polylines(ax, "plane", section=_sec)
                _mk_drawn = _overlay_markers(ax, "plane", _sec)
                if title is None:
                    title = f"Section  azimuth N{_strike:.0f}E"
                _c_l = _s_rad + math.pi if not _invert_x else _s_rad
                _c_r = _s_rad if not _invert_x else _s_rad + math.pi
                def _compass(a):
                    _n = math.cos(a); _e = math.sin(a)
                    return (("N" if _n > 0.38 else "S" if _n < -0.38 else "")
                            + ("E" if _e > 0.38 else "W" if _e < -0.38 else ""))
                ax.text(0.02, 0.98, _compass(_c_l), transform=ax.transAxes,
                        ha="left", va="top", fontsize=label_fontsize,
                        fontweight="bold", clip_on=False, zorder=10)
                ax.text(0.98, 0.98, _compass(_c_r), transform=ax.transAxes,
                        ha="right", va="top", fontsize=label_fontsize,
                        fontweight="bold", clip_on=False, zorder=10)
                if sites_in_slices:
                    for sn, sx_m, sy_m, _elev in _site_xys:
                        _sxyz = np.array([sx_m, sy_m, -_elev]) - _pt
                        if (projection_dist is not None
                                and abs(float(_sxyz @ normal)) > projection_dist):
                            continue
                        mk = dict(_sms); mk.setdefault("label", f"Site {sn}")
                        ax.plot(float(_sxyz @ u_ax)*_hsc, _elev*_dz_sc,
                                linestyle="none", **mk)
            else:
                # --- dipping plane (rewritten 2026-11-09) ----------------
                # Axes = true in-plane distances from `point`: horizontal
                # = along strike, vertical = down dip (plotted as minus
                # the distance so shallow is on top, tick labels positive
                # via _depth_tick_fmt). Same unit on both axes (km if
                # depth_km else m) and equal aspect, so angles are true.
                normal, u_ax, _v_dn = _strike_dip_frame(_strike, _dip)
                v_ax = -_v_dn
                polys, vals, eidx = _slice_geometry(nodes, conn, rho_elem,
                                                    normal, _pt, u_ax, v_ax)
                _u0 = float(_pt @ u_ax)
                _v0 = float(_pt @ v_ax)
                _psc = _dz_sc
                polys_d = [[((pu - _u0)*_psc, (pv - _v0)*_psc)
                            for pu, pv in poly] for poly in polys]
                _pa = _compute_poly_alphas(eidx, _alpha_vals, alpha_mode,
                                           alpha_blank_thresh)
                mappable = _plot_slice_panel(
                    ax, polys_d, vals, cmap_obj=cmap_obj, norm=norm,
                    ocean_color=ocean_color, air_color=air_color,
                    ocean_value=ocean_value, invert_v=False, poly_alphas=_pa)
                _ref_drawn = _overlay_reference(ax, polys_d, eidx)
                _fault_veil(ax, _fault_limit_range(spec), _psc)
                _sec = (_pt, normal, u_ax, v_ax,
                        lambda pu, pv: ((pu - _u0)*_psc, (pv - _v0)*_psc))
                _poly_drawn = _overlay_polylines(ax, "plane", section=_sec)
                _mk_drawn = _overlay_markers(ax, "plane", _sec)
                # Ranges [m] relative to `point`: per-spec xlim (along
                # strike) / ylim (down dip), else the plane cut with the
                # ROI box (figure-level xlim x ylim x zlim; mesh extent
                # where one is None).
                _sxl, _syl = _dip_plane_ranges(spec)
                if _sxl is not None:
                    ax.set_xlim([min(_sxl)*_psc, max(_sxl)*_psc])
                if _syl is not None:
                    ax.set_ylim([-max(_syl)*_psc, -min(_syl)*_psc])
                if _invert_x:
                    ax.invert_xaxis()
                if _do_equal or _ve is not None:
                    # same condition as the layout above (which sizes the
                    # column from the true spans); otherwise the panel
                    # fills its cell like the other sections do
                    ax.set_aspect("equal", adjustable="box")
                _ul = "km" if depth_km else "m"
                ax.set_xlabel(f"along strike, azimuth {_strike:.0f} deg "
                              f"[{_ul}]", fontsize=label_fontsize)
                ax.set_ylabel(f"down dip, dip {_dip:.0f} deg [{_ul}]",
                              fontsize=label_fontsize)
                ax.yaxis.set_major_formatter(_depth_tick_fmt)
                if title is None:
                    title = f"Plane  str={_strike:.0f} deg  dip={_dip:.0f} deg"
                _s_rad = math.radians(_strike)
                _c_l = _s_rad + math.pi if not _invert_x else _s_rad
                _c_r = _s_rad if not _invert_x else _s_rad + math.pi
                def _compass(a):
                    _n = math.cos(a); _e = math.sin(a)
                    return (("N" if _n > 0.38 else "S" if _n < -0.38 else "")
                            + ("E" if _e > 0.38 else "W" if _e < -0.38 else ""))
                ax.text(0.02, 0.98, _compass(_c_l), transform=ax.transAxes,
                        ha="left", va="top", fontsize=label_fontsize,
                        fontweight="bold", clip_on=False, zorder=10)
                ax.text(0.98, 0.98, _compass(_c_r), transform=ax.transAxes,
                        ha="right", va="top", fontsize=label_fontsize,
                        fontweight="bold", clip_on=False, zorder=10)
                if sites_in_slices:
                    for sn, sx_m, sy_m, _elev in _site_xys:
                        _sxyz = np.array([sx_m, sy_m, -_elev]) - _pt
                        if (projection_dist is not None
                                and abs(float(_sxyz @ normal)) > projection_dist):
                            continue
                        mk = dict(_sms); mk.setdefault("label", f"Site {sn}")
                        ax.plot(float(_sxyz @ u_ax)*_psc,
                                float(_sxyz @ v_ax)*_psc,
                                linestyle="none", **mk)

        else:
            ax.set_visible(False)
            print(f"  plot: unknown slice kind {kind!r} -- skipped.")
            continue

        _al = dict(ax=ax, col=_pi % _ncols, cbar=None, x=None, title="")
        if _align_pt is not None:
            # horizontal data coordinate of the alignment point in this panel
            if kind == "map":
                _al["x"] = (_align_pt[0] + dE)*sc
            else:
                _u_h, _v_h, _to_h = _sec[2], _sec[3], _sec[4]
                _al["x"] = float(_to_h(float(_align_pt @ _u_h),
                                       float(_align_pt @ _v_h))[0])
        _al_panels.append(_al)

        if mappable is not None:
            _joint_mappable = mappable
            if _cb_loc is None:
                # Plain ScalarMappable so the colourbar is never drawn with a
                # faded polygon collection's alpha (alpha_file fade/direct).
                # NB: not "_sm" -- that name is the site-marker dict (above).
                _cb_mappable = matplotlib.cm.ScalarMappable(
                    norm=mappable.norm, cmap=mappable.cmap)
                cb = fig.colorbar(_cb_mappable, ax=ax,
                                  fraction=0.046, pad=0.04)
                _al["cbar"] = cb.ax
                cb.set_label(cbar_label if cbar_label is not None
                             else "log10(rho / Ohm*m)", fontsize=label_fontsize)
                cb.ax.tick_params(labelsize=tick_fontsize)

        # Section markers whose centre lies in the (now final) view are not
        # clipped, so e.g. a cross at depth 0 on the top frame stays whole;
        # those outside keep the clipping of the axes.
        if _mk_pts:
            _vx0, _vx1 = sorted(ax.get_xlim())
            _vy0, _vy1 = sorted(ax.get_ylim())
            for _art, _mx, _my in _mk_pts:
                _art.set_clip_on(not (_vx0 <= _mx <= _vx1
                                      and _vy0 <= _my <= _vy1))

        _al["title"] = title
        if panel_titles:
            ax.set_title(title, fontsize=label_fontsize + 1)
        ax.tick_params(labelsize=tick_fontsize)
        _show_legend = (
            (_site_xys and (
                (sites_in_maps  and kind == "map") or
                (sites_in_slices and kind in ("ns", "ew", "plane"))
            )) or
            (map_markers and kind == "map" and
             any(m.get("name") for m in map_markers)) or
            bool(_ref_drawn and _ref_label) or
            bool(_poly_drawn) or bool(_mk_drawn)
        )
        # Only if something actually carries a label (site_marker with
        # label=None, as in the calling scripts' defaults, produces none).
        if _show_legend and ax.get_legend_handles_labels()[0]:
            _leg = ax.legend(fontsize=tick_fontsize, loc="lower right")
            # above the white veil of a limited fault panel (zorder 6), which
            # would otherwise wash out the legend text
            _leg.set_zorder(max(_leg.get_zorder(), 6.5))

    # -- nRMS annotation -------------------------------------------------------
    if nrms_annotation is not None:
        _ann_panel = nrms_annotation.get("panel") or 0
        _ann_panel = min(_ann_panel, len(axes) - 1)
        _ann_ax    = axes[_ann_panel]
        _ann_nrms  = nrms_annotation["nrms"]
        _ann_alpha = nrms_annotation.get("alpha")
        _ann_txt   = (f"nRMS = {_ann_nrms:.4f}\n\u03b1 = {_ann_alpha:.4g}"
                      if _ann_alpha is not None
                      else f"nRMS = {_ann_nrms:.4f}")
        _ann_ax.text(
            0.02, 0.03, _ann_txt,
            transform=_ann_ax.transAxes,
            ha="left", va="bottom",
            fontsize=label_fontsize,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.6", alpha=0.85),
            clip_on=False, zorder=10,
        )

    # -- render borehole columns -----------------------------------------------
    if _bh_logs and _bh_axes:
        # Find the first curtain/plane axes for y-axis sharing (depth scale).
        _curtain_ax = None
        for _ax_s, _sp in zip(axes, slices):
            if _sp.get("kind", "map") in ("ns", "ew", "plane"):
                _curtain_ax = _ax_s
                break

        if borehole_shared:
            # All boreholes on one axes
            _bh_ax = _bh_axes[0]
            for _bl in _bh_logs:
                _depth_plot = _bl["depths"] / 1000.0 if depth_km else _bl["depths"]
                _rho_v = np.where(np.isfinite(_bl["rho"]) & (_bl["rho"] > 0),
                                  _bl["rho"], np.nan)
                _lbl = f"{_bl['name']}\n{_bl['pos_str']}"
                _bh_ax.plot(_rho_v, _depth_plot, label=_lbl, **_bl["trace_style"])
            _bh_ax.set_xscale("log")
            _bh_ax.set_xlabel("resistivity\n(Ohm·m)", fontsize=label_fontsize)
            _bh_ax.set_ylabel(
                "depth (km)" if depth_km else "depth (m)", fontsize=label_fontsize)
            _bh_ax.invert_yaxis()
            if borehole_clim is not None:
                _bh_ax.set_xlim(borehole_clim)
            _bh_ax.tick_params(labelsize=tick_fontsize)
            _bh_ax.legend(fontsize=tick_fontsize, loc="lower right")
            _bh_ax.set_title("Boreholes", fontsize=label_fontsize + 1)
            _bh_ax.grid(True, which="both", axis="x", lw=0.3, alpha=0.5)
            _bh_ax.grid(True, which="major", axis="y", lw=0.3, alpha=0.5)
            if _curtain_ax is not None:
                _curtain_ax.get_shared_y_axes().join(_curtain_ax, _bh_ax)
        else:
            # One column per borehole
            for _bi, (_bh_ax, _bl) in enumerate(zip(_bh_axes, _bh_logs)):
                _depth_plot = _bl["depths"] / 1000.0 if depth_km else _bl["depths"]
                _rho_v = np.where(np.isfinite(_bl["rho"]) & (_bl["rho"] > 0),
                                  _bl["rho"], np.nan)
                _bh_ax.plot(_rho_v, _depth_plot, **_bl["trace_style"])
                _bh_ax.set_xscale("log")
                _bh_ax.set_xlabel("resistivity\n(Ohm·m)", fontsize=label_fontsize)
                if _bi == 0:
                    _bh_ax.set_ylabel(
                        "depth (km)" if depth_km else "depth (m)", fontsize=label_fontsize)
                _bh_ax.invert_yaxis()
                if borehole_clim is not None:
                    _bh_ax.set_xlim(borehole_clim)
                _bh_ax.tick_params(labelsize=tick_fontsize)
                _bh_ax.set_title(f"{_bl['name']}\n{_bl['pos_str']}", fontsize=label_fontsize)
                _bh_ax.grid(True, which="both", axis="x", lw=0.3, alpha=0.5)
                _bh_ax.grid(True, which="major", axis="y", lw=0.3, alpha=0.5)
                if _curtain_ax is not None and _bi == 0:
                    _curtain_ax.get_shared_y_axes().join(_curtain_ax, _bh_ax)
                elif _bi > 0:
                    _bh_axes[0].get_shared_y_axes().join(_bh_axes[0], _bh_ax)

    # Figure title: None (or True) -> the file name; a string as given;
    # "" / False -> no title (nothing is drawn; the layout below is the same
    # as with a title, and savefig(bbox_inches="tight") crops the blank band).
    if figure_title is None or figure_title is True:
        _sup = os.path.basename(str(model_file))
    elif figure_title is False:
        _sup = ""
    else:
        _sup = str(figure_title)
    if _sup:
        fig.suptitle(_sup,
                     fontsize=(figure_title_fontsize if figure_title_fontsize
                               is not None else label_fontsize + 6))

    # rect leaves the top ~6% of the figure for the suptitle so it doesn't
    # collide with the top row of panel titles. Without rect, tight_layout()
    # fits the axes grid to the full figure height and ignores the suptitle.
    _rect = [0.0, 0.0, 1.0, 0.94]
    _joint = _cb_loc is not None and _joint_mappable is not None
    if _joint:
        # Joint colour bar (cbar_location): a strip of the figure at the
        # bar's side is taken out of the layout rectangle, so tight_layout()
        # arranges the panels (and their titles / tick labels / axis labels)
        # in what remains and the panel spacing is not squeezed; the bar is
        # then put into the strip. Sizes in inch: the bar, a gap to the
        # panels, and room beyond the bar for its tick labels and label.
        _fw, _fh = fig.get_size_inches()
        _tk, _lb = float(tick_fontsize), float(label_fontsize)
        _cb_thick = (float(cbar_thickness) if cbar_thickness is not None
                     else max(0.15, 1.5 * _lb / 72.0))
        _cb_gap = max(0.08, 0.4 * _cb_thick)
        if _cb_loc in ("right", "left"):
            _cb_room = (11.0 + 3.0 * _tk + 1.3 * _lb) / 72.0
            _strip = min((_cb_gap + _cb_thick + _cb_room) / _fw, 0.4)
        else:
            _cb_room = (17.0 + 1.25 * _tk + 1.3 * _lb) / 72.0
            _strip = min((_cb_gap + _cb_thick + _cb_room) / _fh, 0.4)
        if _cb_loc == "right":
            _rect[2] -= _strip
        elif _cb_loc == "left":
            _rect[0] += _strip
        elif _cb_loc == "top":
            _rect[3] -= _strip
        else:
            _rect[1] += _strip
    fig.tight_layout(rect=tuple(_rect))

    if _align is not None:
        _rect = _align_panels(fig, _al_panels, _align, _rect,
                              trailing=_bh_axes)
        if _joint:
            _fw, _fh = fig.get_size_inches()      # may have become wider

    if _joint:
        # The bar spans the grid of all visible panels (borehole columns
        # included); its length is cbar_shrink of the grid side, centred.
        from matplotlib.transforms import Bbox

        _parents = [a for a in axes if a.get_visible()] + list(_bh_axes)
        _gb = Bbox.union([a.get_position(original=True) for a in _parents])
        _tw, _th = _cb_thick / _fw, _cb_thick / _fh    # figure fractions
        _gw, _gh = _cb_gap / _fw, _cb_gap / _fh
        _s = float(cbar_shrink)
        # Edge of the panels' content (axes plus titles / tick labels / axis
        # labels) on the bar's side, so that the bar sits next to it; the
        # panels do not always fill their cells (equal aspect). Falls back
        # to the edge of the layout rectangle if it cannot be measured.
        _edge = {"right": _rect[2], "left": _rect[0],
                 "top": _rect[3], "bottom": _rect[1]}[_cb_loc]
        try:
            _tb = Bbox.union([a.get_tightbbox(fig.canvas.get_renderer())
                              for a in _parents])
            _tbf = fig.transFigure.inverted().transform_bbox(_tb)
            _meas = {"right": _tbf.x1, "left": _tbf.x0,
                     "top": _tbf.y1, "bottom": _tbf.y0}[_cb_loc]
            if np.isfinite(_meas):
                _edge = (min(_edge, _meas) if _cb_loc in ("right", "top")
                         else max(_edge, _meas))
        except Exception:
            pass
        if _cb_loc in ("right", "left"):
            _y0 = _gb.y0 + 0.5 * (1.0 - _s) * _gb.height
            _x0 = _edge + _gw if _cb_loc == "right" else _edge - _gw - _tw
            _cax_pos = [_x0, _y0, _tw, _s * _gb.height]
            _orient, _tickloc = "vertical", _cb_loc
        else:
            _x0 = _gb.x0 + 0.5 * (1.0 - _s) * _gb.width
            _y0 = _edge + _gh if _cb_loc == "top" else _edge - _gh - _th
            _cax_pos = [_x0, _y0, _s * _gb.width, _th]
            _orient, _tickloc = "horizontal", _cb_loc
        _cax = fig.add_axes(_cax_pos, label="<joint colorbar>")
        _cb_mappable = matplotlib.cm.ScalarMappable(
            norm=_joint_mappable.norm, cmap=_joint_mappable.cmap)
        cb = fig.colorbar(_cb_mappable, cax=_cax, orientation=_orient,
                          ticklocation=_tickloc)
        cb.set_label(cbar_label if cbar_label is not None
                     else "log10(rho / Ohm*m)", fontsize=label_fontsize)
        cb.ax.tick_params(labelsize=tick_fontsize)

    if plot_file is not None:
        fig.savefig(plot_file, dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  plot: saved -> {plot_file}")
        if show:
            plt.show()
    else:
        plt.show()

    plt.close(fig)
    return fig


# =============================================================================
# 1-D borehole resistivity log
# =============================================================================

def plot_borehole_logs(
    model_file: Union[str, Path],
    mesh_file: Union[str, Path],
    borehole_sites: list,
    *,
    resolve_xy_fn=None,
    utm_zone: int = 1,
    utm_northern: bool = True,
    utm_origin_e: float = 0.0,
    utm_origin_n: float = 0.0,
    ocean_value: float = 0.25,
    clim=None,
    borehole_style: Optional[dict] = None,
    shared: bool = True,
    markers: Optional[list] = None,
    legend_fontsize: int = 9,
    tick_fontsize: Optional[int] = None,
    label_fontsize: Optional[int] = None,
    figure_title: Union[str, bool, None] = None,
    reference_file=None,
    reference_style: Optional[dict] = None,
    reference_label: Optional[str] = "reference model",
    npz_file=None,
    plot_file=None,
    dpi: int = 200,
    out: bool = True,
    panel_titles: bool = True,
    figure_title_fontsize: Optional[float] = None,
):
    """Produce a 1-D rho vs depth figure for a list of boreholes (log x-axis).

    Resistivity is sampled at regular depth intervals using
    ``fem.extract_borehole_log`` (point-in-element, exact barycentric test).
    Air / out-of-mesh levels appear as gaps (NaN).

    The x-axis is logarithmic and shows rho in Ohm*m.  The y-axis shows depth
    in km increasing downward from z_top.

    Sampled data are always exported to an NPZ file before any plotting.  The
    NPZ contains one ``depth_<name>`` and one ``rho_<name>`` array per
    borehole, plus a scalar string array ``header`` with a JSON metadata
    block (model file, mesh file, creation timestamp, per-borehole geometry).

    Parameters
    ----------
    model_file, mesh_file
        Resistivity block and mesh.dat paths.
    borehole_sites
        List of borehole spec dicts.  Each dict must contain:

        ``"name"`` (str), ``"x"`` and ``"y"`` (model-local m or as returned
        by *resolve_xy_fn*), ``"z_top"``, ``"z_bot"``, ``"dz"`` (all in
        model-local metres, z positive-down).

        **Optional spec keys:**

        ``"z_top"`` may be the string ``"surface"`` (case-insensitive).  In
        that case z_top is auto-detected as the minimum mesh node z at the
        borehole (x, y) location using a KD-tree nearest-column search.

        ``"lat"`` and ``"lon"`` (floats, decimal degrees) — when present, the
        legend / panel title shows geographic coordinates instead of model-local
        x/y metres.

        Any Matplotlib ``Line2D`` keyword (``"color"``, ``"ls"``,
        ``"linestyle"``, ``"lw"``, ``"linewidth"``, ``"marker"``, ``"alpha"``,
        ``"zorder"``, …) placed directly in the spec dict overrides the global
        *borehole_style* for that trace only.

        The legend / panel title is always annotated with position and surface
        elevation so that the figure is self-documenting.
    resolve_xy_fn
        Optional callable ``(spec) -> (x_m, y_m)`` that fully overrides the
        built-in CRS conversion.  When ``None`` the helper converts CRS-tagged
        ``"x"``/``"y"`` values directly using *utm_zone* / *utm_origin_e* /
        *utm_origin_n*.
    utm_zone, utm_northern
        UTM zone number and hemisphere flag.  Required when any spec uses
        ``(value, "utm")`` or ``(value, "latlon")`` CRS tags and
        *resolve_xy_fn* is ``None``.
    utm_origin_e, utm_origin_n
        UTM easting / northing of the mesh centre [m].  Required for the
        same CRS tag cases.
    ocean_value
        Ohm*m sentinel for ocean cells.
    clim
        ``[rho_min, rho_max]`` in Ohm*m for the x-axis; ``None`` = auto.
        Example: ``[1.0, 1e4]``.
    borehole_style
        Matplotlib line kwargs applied as the baseline style for every trace.
        Per-spec keys in ``borehole_sites`` override these for individual
        traces.  Default baseline: ``lw=1.2, marker="none"``.
    shared
        ``True`` -> all boreholes on one axes; ``False`` -> one panel each.
    markers
        Optional list of free-annotation dicts placed on the depth axis after
        all traces are drawn.  Each dict may contain:

        ``"depth"``  (float, **required**) — depth in **metres** (z-down) at
        which the annotation is placed.  Converted to km internally.

        ``"rho"``  (float, optional) — x-position of the arrow tip in Ohm·m.
        When omitted the annotation is placed at the left edge of the x-axis.

        ``"text"``  (str, optional, default ``""``) — annotation string.

        ``"borehole"``  (str or list of str, optional) — borehole ``"name"``
        value(s) this marker applies to.  When omitted (or ``None``) the
        marker is placed on **all** panels (or on the shared axes when
        ``shared=True``).

        ``"rho_text"``  (float, optional) — x-position of the annotation text
        in Ohm·m (same log-scale units as the x-axis).  When omitted the text
        is placed at ``rho * 3`` (roughly half a decade to the right on a log
        axis), or at ``xlim[0] * 3`` when ``"rho"`` is also absent.

        ``"depth_text"``  (float, optional) — y-position of the annotation
        text in **metres** (z-down), converted to km internally.  When omitted
        the text is placed 300 m above the tip
        (i.e. ``depth - 300``).

        Both positions are in the natural display units of the axes — Ohm·m
        for x and metres (stored as km) for y — so you can read the values
        directly off the plot axes when choosing them.

        Any remaining keys are forwarded verbatim to ``ax.annotate`` as
        keyword arguments (e.g. ``arrowprops``, ``color``, ``fontsize``,
        ``ha``, ``va``, ``fontweight``, …).  When ``arrowprops`` is absent a
        default thin black arrow is drawn.

        Example::

            markers = [
                dict(depth=1500., rho=10., text="conductor",
                     rho_text=30., depth_text=1200.,
                     borehole="borehole1",
                     color="red", fontsize=8, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="red", lw=1.2)),
                dict(depth=3000., rho_text=500., depth_text=2600.,
                     text="resistive basement", color="navy"),
            ]

    legend_fontsize
        Font size for the borehole legend (shared mode) and panel titles
        (per-panel mode).  Default ``9``.
    tick_fontsize
        Font size for axis tick labels.  ``None`` → ``legend_fontsize - 2``
        (clamped to at least 6).
    label_fontsize
        Font size for axis labels and standalone titles.  ``None`` →
        ``legend_fontsize``.
    figure_title
        Overall figure title (suptitle).  ``None`` or ``True`` -> the
        basename of *model_file*; ``False`` or ``""`` -> no title; a string
        is used as given.
    reference_file
        Optional reference model (a block file on the same mesh as
        *model_file*).  It is sampled at every borehole exactly like the main
        model (same depths, same air / ocean handling) and drawn as a dashed
        line in the colour of the borehole's own trace, one pair per
        borehole.  Exported to the NPZ as ``reference_rho_<name>``.
        ``None`` = no reference.
    reference_style
        ``Line2D`` keyword overrides for the reference traces (e.g.
        ``dict(color="k", lw=2.0, ls="--")``); a ``color`` given here
        replaces the pairing with the borehole colour.  Default: dashed,
        1.4 x the main line width, drawn on top.
    reference_label
        Legend text of the reference traces (``None`` = no entry).  In
        shared mode one extra legend entry is added for the dashed
        reference style; in per-panel mode each panel gets a small legend
        "model" / reference.
    npz_file
        Path for the NPZ data export.

        * explicit path  → saved there.
        * ``None``       → derived from *plot_file* by replacing its extension
          with ``.npz``; if *plot_file* is also ``None`` the file is written
          as ``"borehole_logs.npz"`` in the current working directory.

        Set to ``False`` to suppress NPZ export entirely.
    plot_file
        Save path for the figure; ``None`` = interactive ``show()``.
    dpi
        Figure DPI.
    out
        Print progress messages.
    panel_titles
        ``True`` (default) -> the panel titles as before ("Borehole
        resistivity logs" in the shared panel; borehole name and position
        above every panel otherwise); ``False`` -> none.
    figure_title_fontsize
        Font size of the figure title; ``None`` -> ``legend_fontsize + 1``
        (as before).

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure (left open, as before; close it with ``plt.close(fig)``
        in a loop). ``None`` if nothing was drawn.
    """
    import json
    import datetime

    # Keys in a spec dict that are Matplotlib Line2D kwargs (not borehole meta).
    if not borehole_sites:
        if out:
            print("  plot_borehole_logs: borehole_sites is empty -- skipping.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  plot_borehole_logs: Matplotlib not available -- skipping.")
        return

    _tick_fs  = tick_fontsize  if tick_fontsize  is not None else max(legend_fontsize - 2, 6)
    _label_fs = label_fontsize if label_fontsize is not None else legend_fontsize

    if out:
        print(f"  boreholes: reading model {os.path.basename(str(model_file))}")
    mesh     = _load_mesh(mesh_file)
    block    = read_resistivity_block(model_file)
    rho_elem = map_regions_to_element_rho(block.region_of_elem, block.region_rho)
    rho_plot = prepare_rho_for_plotting(
        rho_elem, air_is_nan=True, ocean_value=float(ocean_value),
        region_of_elem=block.region_of_elem)
    nodes = mesh.nodes
    conn  = mesh.conn

    # Baseline style — per-spec keys from _sample_borehole_logs override below.
    base_style = dict(lw=1.2, marker="none")
    if borehole_style:
        base_style.update(borehole_style)

    logs = _sample_borehole_logs(
        nodes, conn, rho_plot, borehole_sites,
        resolve_xy_fn=resolve_xy_fn,
        utm_zone=utm_zone,
        utm_northern=utm_northern,
        utm_origin_e=utm_origin_e,
        utm_origin_n=utm_origin_n,
        out=out)

    # Apply baseline style (trace_style from helper holds only per-spec overrides)
    for log in logs:
        _ts = dict(base_style)
        _ts.update(log["trace_style"])
        log["trace_style"] = _ts

    # Optional reference model: same boreholes, same sampling, second model.
    ref_logs = None
    if reference_file is not None:
        if out:
            print(f"  boreholes: reading reference model "
                  f"{os.path.basename(str(reference_file))}")
        _rblk = read_resistivity_block(reference_file)
        _rrho_elem = map_regions_to_element_rho(_rblk.region_of_elem,
                                                _rblk.region_rho)
        if _rrho_elem.shape[0] != conn.shape[0]:
            raise ValueError(
                f"reference_file element count ({_rrho_elem.shape[0]}) != "
                f"mesh element count ({conn.shape[0]}) -- the reference "
                f"model must live on the same mesh.")
        _rrho_plot = prepare_rho_for_plotting(
            _rrho_elem, air_is_nan=True, ocean_value=float(ocean_value),
            region_of_elem=_rblk.region_of_elem)
        ref_logs = _sample_borehole_logs(
            nodes, conn, _rrho_plot, borehole_sites,
            resolve_xy_fn=resolve_xy_fn,
            utm_zone=utm_zone,
            utm_northern=utm_northern,
            utm_origin_e=utm_origin_e,
            utm_origin_n=utm_origin_n,
            out=False)

    # -------------------------------------------------------------------------
    # NPZ export
    # -------------------------------------------------------------------------
    if npz_file is not False:
        # Resolve output path
        if npz_file is None:
            if plot_file is not None:
                _stem = os.path.splitext(str(plot_file))[0]
                _npz_path = _stem + ".npz"
            else:
                _npz_path = "borehole_logs.npz"
        else:
            _npz_path = str(npz_file)

        # Build JSON header
        _bh_meta = []
        for log in logs:
            _entry = dict(
                name   = log["name"],
                x_m    = log["x_m"],
                y_m    = log["y_m"],
                z_top  = log["z_top"],
                z_bot  = log["z_bot"],
                dz     = log["dz"],
                n_levels = int(log["depths"].size),
                depth_key = f"depth_{log['name']}",
                rho_key   = f"rho_{log['name']}",
            )
            if ref_logs is not None:
                _entry["reference_rho_key"] = f"reference_rho_{log['name']}"
            if log["lat"] is not None:
                _entry["lat"] = float(log["lat"])
            if log["lon"] is not None:
                _entry["lon"] = float(log["lon"])
            _bh_meta.append(_entry)

        _header_dict = dict(
            created      = datetime.datetime.now().isoformat(timespec="seconds"),
            model_file   = str(model_file),
            reference_file = None if reference_file is None else str(reference_file),
            mesh_file    = str(mesh_file),
            ocean_value  = ocean_value,
            depth_unit   = "m (z positive-down from datum)",
            rho_unit     = "Ohm*m (NaN = air / outside mesh)",
            boreholes    = _bh_meta,
        )
        _header_json = json.dumps(_header_dict, indent=2)

        # Pack arrays: depth_<name>, rho_<name> for each borehole + header
        _arrays: dict = {"header": np.array(_header_json)}
        for _il, log in enumerate(logs):
            _safe = log["name"].replace(" ", "_")
            _arrays[f"depth_{_safe}"] = log["depths"]
            _arrays[f"rho_{_safe}"]   = log["rho"]
            if ref_logs is not None:
                _arrays[f"reference_rho_{_safe}"] = ref_logs[_il]["rho"]

        np.savez(_npz_path, **_arrays)
        if out:
            print(f"  boreholes: NPZ saved -> {_npz_path}")

    # -------------------------------------------------------------------------
    # Figure
    # -------------------------------------------------------------------------
    n = len(logs)
    if shared:
        fig, ax_single = plt.subplots(figsize=(6, 8))
        ax_arr = [ax_single] * n
    else:
        fig, axs = plt.subplots(1, n, figsize=(4 * n, 8), sharey=True)
        ax_arr = list(axs) if n > 1 else [axs]

    def _ln_kw(d):
        """Line2D kwargs with the long aliases folded into the short ones."""
        d = dict(d)
        for _long, _short in (("linewidth", "lw"), ("linestyle", "ls"),
                              ("c", "color"), ("markersize", "ms")):
            if _long in d:
                _v = d.pop(_long)
                d.setdefault(_short, _v)
        return d

    # Map borehole name -> axes for marker targeting
    name_to_ax: dict = {}
    for i, (log, ax) in enumerate(zip(logs, ax_arr)):
        depth_km = log["depths"] / 1000.0
        rho_vals = log["rho"]
        # Replace non-positive / NaN so log-scale gaps render cleanly.
        rho_plot_vals = np.where(
            np.isfinite(rho_vals) & (rho_vals > 0), rho_vals, np.nan)

        legend_label = f"{log['name']}\n{log['pos_str']}"
        (_ln,) = ax.plot(rho_plot_vals, depth_km, label=legend_label,
                         **log["trace_style"])
        if ref_logs is not None:
            # dashed twin of the borehole's own trace, on top of it
            _rv = ref_logs[i]["rho"]
            _rv = np.where(np.isfinite(_rv) & (_rv > 0), _rv, np.nan)
            _rst = _ln_kw(log["trace_style"])
            _rst.pop("label", None)
            _rst.update(marker="none", ls="--", color=_ln.get_color(),
                        lw=1.4 * float(_rst.get("lw", 1.2)),
                        zorder=float(_rst.get("zorder", 2)) + 1.0)
            _rst.update(_ln_kw(reference_style or {}))
            (_rln,) = ax.plot(_rv, ref_logs[i]["depths"] / 1000.0, **_rst)
            if not shared and reference_label is not None:
                ax.legend([_ln, _rln], ["model", reference_label],
                          fontsize=max(_tick_fs - 1, 6), loc="lower right")
        ax.set_xscale("log")
        ax.set_xlabel("resistivity (Ohm·m)", fontsize=_label_fs)
        ax.set_ylabel("depth (km)", fontsize=_label_fs)
        # invert once only: in shared mode every borehole draws on the same
        # axes, and with sharey=True the panels share one y axis, so an
        # unconditional invert_yaxis() per borehole toggled back and forth
        # (depth increased upward for an even number of boreholes).
        if not ax.yaxis_inverted():
            ax.invert_yaxis()
        if clim is not None:
            ax.set_xlim(clim)
        if not shared:
            if panel_titles:
                ax.set_title(f"{log['name']}\n{log['pos_str']}",
                             fontsize=legend_fontsize)
            ax.tick_params(labelsize=_tick_fs)
        name_to_ax[log["name"]] = ax

    if shared:
        _hdl, _lab = ax_arr[0].get_legend_handles_labels()
        if ref_logs is not None and reference_label is not None:
            from matplotlib.lines import Line2D
            _pst = dict(color="0.25", lw=1.4, ls="--")
            _pst.update(_ln_kw(reference_style or {}))
            _hdl.append(Line2D([], [], label=reference_label, **_pst))
            _lab.append(reference_label)
        ax_arr[0].legend(_hdl, _lab, fontsize=legend_fontsize,
                         loc="lower right")
        if panel_titles:
            ax_arr[0].set_title("Borehole resistivity logs",
                                fontsize=legend_fontsize + 1)
    for ax in set(ax_arr):
        ax.tick_params(labelsize=_tick_fs)
        ax.grid(True, which="both", axis="x", lw=0.4, alpha=0.5)
        ax.grid(True, which="major", axis="y", lw=0.4, alpha=0.5)

    # -------------------------------------------------------------------------
    # Free markers (arrows + text)
    # -------------------------------------------------------------------------
    _DEFAULT_ARROWPROPS = dict(arrowstyle="->", color="black", lw=0.9)

    if markers:
        for mk in markers:
            mk = dict(mk)  # shallow copy — don't mutate caller's dict

            # --- required: arrow tip depth in metres -> km
            depth_m     = float(mk.pop("depth"))
            depth_km_mk = depth_m / 1000.0

            # --- optional: arrow tip rho [Ohm*m]; None -> left x-limit edge
            rho_tip = mk.pop("rho", None)

            # --- optional: text position — both in display units
            #     rho_text  : Ohm*m (x-axis)
            #     depth_text: metres z-down (converted to km)
            rho_text_spec   = mk.pop("rho_text",   None)
            depth_text_spec = mk.pop("depth_text", None)

            # --- optional: text label
            text = mk.pop("text", "")

            # --- optional: borehole targeting
            bh_target = mk.pop("borehole", None)
            if bh_target is None:
                target_axes = list(set(ax_arr))
            elif isinstance(bh_target, str):
                target_axes = ([name_to_ax[bh_target]]
                               if bh_target in name_to_ax else [])
            else:
                target_axes = [name_to_ax[b] for b in bh_target
                               if b in name_to_ax]

            # --- arrowprops: pop from mk or use default
            arrowprops = mk.pop("arrowprops", dict(_DEFAULT_ARROWPROPS))

            # Remaining keys forwarded to ax.annotate (color, fontsize, …)
            annotate_kw = mk

            for ax in target_axes:
                # Arrow tip x
                xlim_cur = ax.get_xlim()
                x_tip = float(rho_tip) if rho_tip is not None else xlim_cur[0]

                # Text position x: explicit Ohm*m, else ~half decade right
                x_text = (float(rho_text_spec) if rho_text_spec is not None
                          else x_tip * 3.0)

                # Text position y: explicit metres->km, else 300 m above tip
                y_text = (float(depth_text_spec) / 1000.0
                          if depth_text_spec is not None
                          else depth_km_mk - 0.3)

                ax.annotate(
                    text,
                    xy=(x_tip, depth_km_mk),
                    xytext=(x_text, y_text),
                    arrowprops=arrowprops,
                    **annotate_kw,
                )

    if figure_title is None or figure_title is True:
        _sup = os.path.basename(str(model_file))
    elif figure_title is False:
        _sup = ""
    else:
        _sup = str(figure_title)
    if _sup:
        fig.suptitle(_sup, fontsize=(figure_title_fontsize
                                     if figure_title_fontsize is not None
                                     else legend_fontsize + 1))
    fig.tight_layout()
    if plot_file is not None:
        fig.savefig(plot_file, dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  boreholes: figure saved -> {plot_file}")
    else:
        plt.show()
    return fig


# =============================================================================
# Ensemble slice plot  (exact tet-plane intersection, same as femtic_mod_plot)
# =============================================================================

def _cbar_tracks(spans):
    """Track index (0, 1, ...) of every colour bar of a joint-bar strip.

    ``spans`` is one ``(lo, hi)`` interval per bar along the side of the
    plot grid the bars run along (row indices); bars whose intervals overlap
    cannot share a track (they would lie on top of each other), so the later
    one is put on the next track further out.
    """
    tracks: list = []
    for k, (lo, hi) in enumerate(spans):
        t = 0
        while any(tracks[j] == t and not (hi < spans[j][0] or lo > spans[j][1])
                  for j in range(k)):
            t += 1
        tracks.append(t)
    return tracks


def _joint_cbar_geometry(fig, loc, *, tick_fontsize, label_fontsize,
                         thickness=None, n_track=1, rect=(0.0, 0.0, 1.0, 1.0)):
    """Layout rectangle left by a strip for joint colour bars, and bar sizes.

    The strip (``n_track`` bars side by side for ``loc`` right / left; one
    row of bars for top / bottom) is taken out of ``rect`` (figure fractions
    ``[x0, y0, x1, y1]`` as for ``tight_layout(rect=...)``) so that the
    panels are arranged in what remains.  Returns ``(rect, thick, gap,
    room)``, the sizes in inch: bar thickness, gap between the panels and
    the first bar, room beyond a bar for its tick labels and label.

    Same sizes as the joint bar of ``plot_model_slices``.
    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    fw, fh = fig.get_size_inches()
    tk, lb = float(tick_fontsize), float(label_fontsize)
    if thickness is None:
        thick = max(0.15, 1.5 * lb / 72.0)
    else:
        thick = float(thickness)
        if not thick > 0.0:
            raise ValueError(
                f"cbar_thickness must be > 0 (inch), got {thickness!r}.")
    gap = max(0.08, 0.4 * thick)
    r = [float(v) for v in rect]
    if loc in ("right", "left"):
        room = (11.0 + 3.0 * tk + 1.3 * lb) / 72.0
        strip = min((gap + max(n_track, 1) * (thick + room)) / fw, 0.45)
    else:
        room = (17.0 + 1.25 * tk + 1.3 * lb) / 72.0
        strip = min((gap + thick + room) / fh, 0.4)
    if loc == "right":
        r[2] -= strip
    elif loc == "left":
        r[0] += strip
    elif loc == "top":
        r[3] -= strip
    else:
        r[1] += strip
    return r, thick, gap, room


def _place_joint_colorbars(fig, groups, loc, rect, *, shrink, thick, gap,
                           room, tick_fontsize, label_fontsize):
    """Put one colour bar per group of panels at one side of the panel grid.

    ``groups`` is a list of dicts ``norm``, ``cmap``, ``label``, ``axes``
    (the panels this scale belongs to) and ``span`` ((first, last) row
    index; used to decide which bars may share a track); an optional
    ``extend`` ("neither" / "min" / "max" / "both") gives the bar arrows.  For ``loc`` right /
    left every bar runs along the rows of its own panels (``shrink`` of
    their height, centred); bars of overlapping rows go on further tracks.
    For top / bottom the bars share the one strip, side by side along the
    full width (the first group gets 1.6 times the length of the others).
    Call after ``fig.tight_layout(rect=rect)``.  Returns the colour bars.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    import matplotlib
    from matplotlib.transforms import Bbox

    groups = [g for g in groups if any(a.get_visible() for a in g["axes"])]
    if not groups:
        return []
    fw, fh = fig.get_size_inches()
    parents = [a for g in groups for a in g["axes"] if a.get_visible()]
    # Edge of the panels' content (axes plus titles / tick labels / axis
    # labels) on the bars' side; falls back to the layout rectangle edge.
    edge = {"right": rect[2], "left": rect[0],
            "top": rect[3], "bottom": rect[1]}[loc]
    try:
        tb = Bbox.union([a.get_tightbbox(fig.canvas.get_renderer())
                         for a in parents])
        tbf = fig.transFigure.inverted().transform_bbox(tb)
        meas = {"right": tbf.x1, "left": tbf.x0,
                "top": tbf.y1, "bottom": tbf.y0}[loc]
        if np.isfinite(meas):
            edge = (min(edge, meas) if loc in ("right", "top")
                    else max(edge, meas))
    except Exception:
        pass
    tw, th = thick / fw, thick / fh
    gw, gh = gap / fw, gap / fh
    s = float(shrink)
    boxes = [Bbox.union([a.get_position() for a in g["axes"]
                         if a.get_visible()]) for g in groups]
    out = []
    if loc in ("right", "left"):
        tracks = _cbar_tracks([g["span"] for g in groups])
        step = tw + room / fw
        for g, bb, t in zip(groups, boxes, tracks):
            y0 = bb.y0 + 0.5 * (1.0 - s) * bb.height
            x0 = (edge + gw + t * step if loc == "right"
                  else edge - gw - tw - t * step)
            pos = [x0, y0, tw, s * bb.height]
            out.append((g, pos, "vertical", loc))
    else:
        gb = Bbox.union(boxes)
        wts = [1.6] + [1.0] * (len(groups) - 1)
        sep = 0.04 * gb.width if len(groups) > 1 else 0.0
        avail = gb.width - sep * (len(groups) - 1)
        xs = gb.x0
        y0 = edge + gh if loc == "top" else edge - gh - th
        for g, w in zip(groups, wts):
            seg = avail * w / sum(wts)
            pos = [xs + 0.5 * (1.0 - s) * seg, y0, s * seg, th]
            out.append((g, pos, "horizontal", loc))
            xs += seg + sep
    bars = []
    for g, pos, orient, tickloc in out:
        cax = fig.add_axes(pos, label="<joint colorbar>")
        sm = matplotlib.cm.ScalarMappable(norm=g["norm"], cmap=g["cmap"])
        cb = fig.colorbar(sm, cax=cax, orientation=orient,
                          ticklocation=tickloc,
                          **({"extend": g["extend"]} if g.get("extend")
                             else {}))
        cb.set_label(g["label"], fontsize=label_fontsize)
        cb.ax.tick_params(labelsize=tick_fontsize)
        bars.append(cb)
    return bars


def plot_ensemble_slices(
    member_files: list,
    mesh_file: Union[str, Path],
    slices: list,
    *,
    labels: Optional[list] = None,
    stat_rows: Sequence[str] = ("mean", "std"),
    cmap: str = "turbo_r",
    clim: Optional[Tuple[float, float]] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    zlim: Optional[Tuple[float, float]] = None,
    ocean_color: Optional[str] = "lightgrey",
    ocean_value: float = 0.25,
    air_bgcolor: Optional[str] = None,
    plot_file: Optional[Union[str, Path]] = None,
    per_member_file: bool = False,
    dpi: int = 200,
    tick_fontsize: int = 6,
    label_fontsize: int = 7,
    tick_decimals: Optional[int] = None,
    figure_title: Union[str, bool, None] = None,
    figure_title_fontsize: Optional[float] = None,
    panel_titles: bool = True,
    cbar_location: Optional[str] = None,
    cbar_shrink: float = 0.7,
    cbar_thickness: Optional[float] = None,
    transpose: bool = False,
    show: bool = False,
    out: bool = True,
) -> None:
    """Produce a joint ensemble figure using exact tetrahedron-plane intersection.

    Layout: one row per ensemble member, followed by optional statistical
    summary rows (mean, std, median of log10(rho) across all members).
    Columns correspond to the entries of *slices* -- the same slice-spec list
    used by ``femtic_mod_plot.plot_model_slices``. With ``transpose=True``
    the roles are swapped: one column per model, one row per slice (the
    models side by side).

    The mesh is parsed **once** and slice polygon geometry is precomputed
    **once** per slice position; only the per-element resistivity vector is
    swapped for each member, making the function efficient for large meshes.

    Parameters
    ----------
    member_files
        List of paths to ``resistivity_block_iterX.dat`` files, one per member.
    mesh_file
        Path to the shared ``mesh.dat``.
    slices
        List of slice-spec dicts with all positions already in model-local metres
        (pre-process with ``femtic_mod_plot.resolve_slices`` when using CRS-tagged
        positions).  Each dict must contain at least ``"kind"`` and the
        corresponding position key (``z0`` / ``x0`` / ``y0`` / ``point``).
        Optional per-panel ``xlim`` / ``ylim`` / ``zlim`` / ``title`` keys are
        honoured.
        Any spec may carry ``overlay`` (``True`` or ``Line2D`` keywords): the
        line in which that slice meets each of the other columns is drawn in
        every row of those columns (member rows and statistics rows) -- the
        trace of a fault plane on maps, its dipping line on sections; see
        :func:`slice_overlay_polylines` (no legend in this figure). With
        ``panel=False`` the spec gets no column of its own and only supplies
        its ``overlay`` lines. Default: none, figures as before.
    labels
        Row label strings, one per member.  ``None`` -> "Member 0", "Member 1", ...
    stat_rows
        Stat-summary rows appended after all member rows.  Any subset of
        ``"mean"``, ``"std"``, ``"median"`` in any order.  Pass ``()`` for no
        stat rows.
    cmap
        Matplotlib colormap name for member and mean/median rows.
    clim
        ``[vmin, vmax]`` in log10(Ohm*m).  ``None`` -> auto from ensemble range.
    xlim, ylim, zlim
        Global axis limits in model-local metres; per-panel keys override.
    ocean_color
        Flat colour for ocean/lake cells.  ``None`` -> use colormap.
    ocean_value
        Resistivity sentinel (Ohm*m) identifying ocean cells (default 0.25 Ohm*m).
    air_bgcolor
        Axes facecolor shown through transparent air cells.  ``None`` = figure default.
    plot_file
        Joint figure output path.  ``None`` -> interactive ``plt.show()``.
    per_member_file
        If ``True`` and *plot_file* is set, also save one single-row figure per
        member.  File names are derived from *plot_file* by inserting
        ``_memberN`` before the extension.
    dpi
        Saved-figure DPI.
    tick_fontsize
        Font size for axis tick labels and colourbar ticks.  Default ``6``.
    label_fontsize
        Font size for axis labels, panel titles, row labels, colourbar labels,
        and suptitle.  Default ``7``.
    tick_decimals
        Number of decimal digits shown on axis tick labels -- depth and
        easting/northing (metres) both use the same value.  ``None``
        (default) keeps the previous formatting unchanged: ``:g``
        auto-precision for depth, plain Matplotlib auto-ticks for
        easting/northing.
    figure_title
        Overall title (suptitle) of the joint figure and of the per-member
        figures.  ``None`` or ``"auto"`` (default) -> ``"Ensemble  (N
        members)"`` and ``"Ensemble member i  --  <file name>"``, as before;
        ``False`` / ``""`` -> no title; a string is used as given with
        ``{n_members}``, ``{index}`` (member figures), ``{file}`` (member
        figures), ``{label}`` (member figures) filled in; a dict
        ``{"joint": spec, 0: spec, 1: spec, ..., "default": spec}`` gives
        one entry per figure (member figures by member index).
        See ``resolve_title``.
    figure_title_fontsize
        Font size of the figure title.  ``None`` -> ``label_fontsize + 4``
        (joint figure) / ``label_fontsize + 3`` (member figures), as before.
    panel_titles
        ``True`` (default) -> the top row of panels carries the slice titles.
        ``False`` -> no panel titles (also not those of the slice specs).
    cbar_location
        ``None`` or ``"panel"`` (default) -> one colour bar next to every
        panel, as before.  ``"right"``, ``"left"``, ``"top"`` or
        ``"bottom"`` -> joint colour bars at that side of the panel grid: one
        for the log10(rho) scale of the member rows (and mean / median rows),
        one for the ``"std"`` row if present.  At the right / left every bar
        runs along the rows it belongs to; at top / bottom the bars share the
        strip side by side.
    cbar_shrink
        Joint bars only: length as a fraction of the side they run along
        (default 0.7).
    cbar_thickness
        Joint bars only: thickness [inch]; ``None`` -> ``1.5 *
        label_fontsize / 72`` (at least 0.15).
    transpose
        ``False`` (default): one row per model, one column per slice.
        ``True``: the models side by side -- one column per entry of
        *member_files* (label = column title), one row per slice (slice title
        = y label of the first column; ``panel_titles=False`` leaves it
        out). Meant for a few models, e.g. a reference model, a perturbed
        prior and a perturbed initial model. Not combinable with *stat_rows*
        (``ValueError``; pass ``stat_rows=()``). The per-member figures
        (*per_member_file*) keep their single-row layout.
    show
        If True, also display the joint figure interactively via
        ``plt.show()`` -- in addition to saving, when ``plot_file`` is
        also given. Default False (save-only, matching prior behaviour).
    out
        Print progress messages.

    Notes
    -----
    The ``"std"`` row is rendered on a separate sequential colormap (``cividis``)
    anchored at zero -- because standard deviation is always non-negative and
    has a different physical meaning from resistivity.  Mean and median rows
    share the main colormap / clim.
    """
    import math
    import os

    try:
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib.cm as mcm
        import matplotlib.ticker as mticker
        from matplotlib.collections import PolyCollection
        from matplotlib.lines import Line2D
    except ImportError:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for plot_ensemble_slices."
        )

    _cb_loc = check_cbar_location(cbar_location)
    if not (0.0 < float(cbar_shrink) <= 1.0):
        raise ValueError(
            f"plot_ensemble_slices: cbar_shrink must be in (0, 1], "
            f"got {cbar_shrink!r}.")

    member_files = list(member_files)
    if not member_files:
        if out:
            print("  plot_ensemble_slices: member_files is empty -- skipping.")
        return

    n_members = len(member_files)
    n_slices  = len(slices)
    stat_rows = list(stat_rows or [])
    n_rows    = n_members + len(stat_rows)
    transpose = bool(transpose)
    if transpose and stat_rows:
        raise ValueError(
            "plot_ensemble_slices: transpose=True cannot be combined with "
            f"stat_rows={stat_rows!r}; pass stat_rows=().")

    if labels is None:
        labels = [f"Member {i}" for i in range(n_members)]
    else:
        labels = list(labels)
        if len(labels) < n_members:
            labels += [f"Member {i}" for i in range(len(labels), n_members)]

    # -- geometry helpers -----------------------------------------------------

    def _tet_plane_intersection(verts, normal, d):
        dots = verts @ normal - d
        pos  = dots >= 0
        if pos.all() or (~pos).all():
            return []
        pts = []
        for i in range(4):
            for j in range(i + 1, 4):
                if pos[i] != pos[j]:
                    t = dots[i] / (dots[i] - dots[j])
                    pts.append(verts[i] + t * (verts[j] - verts[i]))
        c   = np.mean(pts, axis=0)
        u2d = np.cross(normal,
                       np.array([0., 0., 1.]) if abs(normal[2]) < 0.9
                       else np.array([1., 0., 0.]))
        if np.linalg.norm(u2d) < 1e-12:
            return pts
        u2d /= np.linalg.norm(u2d)
        v2d  = np.cross(normal, u2d)
        angles = [np.arctan2((p - c) @ v2d, (p - c) @ u2d) for p in pts]
        return [pts[k] for k in np.argsort(angles)]

    def _axis_slice_params(axis, val):
        normals = [np.array([1., 0., 0.]),
                   np.array([0., 1., 0.]),
                   np.array([0., 0., 1.])]
        # For axis 0 ("ns") and axis 1 ("ew") the resulting v_ax works out to
        # [0, 0, -1] in both cases (see _slice_geometry_indices, which plots
        # v = p @ v_ax with no further sign handling), so the plotted depth
        # coordinate is already -depth: 0 at the surface, increasingly
        # negative going down. With matplotlib's default (non-inverted)
        # y-axis that already puts shallow at the top and deep at the
        # bottom -- the correct orientation -- with no inversion needed.
        # inv=True here was flipping that a second time, putting deep at
        # the top: fixed 2026-07-25 (was [True, True, False]).
        inv = [False, False, False]
        pt  = np.zeros(3); pt[axis] = val
        n   = normals[axis]
        ref = np.array([0., 0., 1.]) if axis != 2 else np.array([1., 0., 0.])
        u   = np.cross(n, ref); u /= np.linalg.norm(u)
        v   = np.cross(n, u);   v /= np.linalg.norm(v)
        if axis == 0:
            # Same u-sign artefact as plot_model_slices' copy of this
            # helper: cross(n, ref) gives u=[0,-1,0] (negative northing)
            # for axis 0 ("ns") but u=[1,0,0] (positive easting) for axis
            # 1 ("ew"), from the same construction. Never compensated
            # downstream (xlim=ylim spec was applied assuming +northing),
            # so "ns" panels came out mirrored left-right. Flip u only --
            # not v, which the depth handling above relies on being
            # [0,0,-1] -- so "ns" uses +northing left-to-right like "ew"
            # uses +easting. Fixed 2026-08-10.
            u = -u
        return n, pt, u, v, inv[axis]

    def _slice_geometry_indices(nodes, conn, normal, point, u_ax, v_ax):
        d         = float(normal @ point)
        verts_all = nodes[conn]
        polys, elem_idx = [], []
        for k, verts in enumerate(verts_all):
            pts3d = _tet_plane_intersection(verts, normal, d)
            if not pts3d:
                continue
            polys.append([(float(p @ u_ax), float(p @ v_ax)) for p in pts3d])
            elem_idx.append(k)
        return polys, np.asarray(elem_idx, dtype=int)

    def _plot_panel(fig_ref, ax, polys, vals, *, cmap_obj, norm,
                    oc_color, oc_value, invert_v, row_label, col,
                    cb_label, show_ylabel):
        if not polys:
            return
        with np.errstate(divide="ignore", invalid="ignore"):
            ov_log = math.log10(oc_value) if oc_value > 0 else float("nan")
        is_ocean = np.isclose(vals, ov_log, atol=0.05)
        is_air   = ~np.isfinite(vals)
        is_data  = ~is_ocean & ~is_air
        mappable = None
        if is_data.any():
            pc = PolyCollection(
                [polys[k] for k in np.where(is_data)[0]],
                array=vals[is_data], cmap=cmap_obj, norm=norm,
                linewidths=0, zorder=2, rasterized=True)
            ax.add_collection(pc)
            mappable = pc
        if is_ocean.any() and oc_color is not None:
            oc = PolyCollection(
                [polys[k] for k in np.where(is_ocean)[0]],
                facecolor=oc_color, linewidths=0, zorder=3, rasterized=True)
            ax.add_collection(oc)
        ax.autoscale_view()
        if invert_v:
            ax.invert_yaxis()
        if show_ylabel:
            ax.set_ylabel(row_label, fontsize=label_fontsize, labelpad=4)
        if mappable is not None and _cb_loc is None:
            cb = fig_ref.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label(cb_label, fontsize=label_fontsize)
            cb.ax.tick_params(labelsize=tick_fontsize)

    # -- load mesh -------------------------------------------------------------
    if out:
        print(f"  ensemble: reading mesh {Path(mesh_file).name}")
    mesh  = _load_mesh(mesh_file)
    nodes = mesh.nodes
    conn  = mesh.conn

    # -- overlay lines of slices with `overlay` (2026-11-12) -------------------
    # Fault planes etc.: the line in which a flagged slice meets each column
    # is drawn in every row of that column. A slice with panel=False gets no
    # column of its own. Clip box = figure-level xlim / ylim / zlim, mesh
    # extent where None. Nothing happens without `overlay` / `panel` keys.
    _ov_lines: list = []
    if any(isinstance(_s, dict) and (_s.get("overlay") or _is_hidden_slice(_s))
           for _s in slices):
        if any(isinstance(_s, dict) and _s.get("overlay") for _s in slices):
            _ov_box = [
                (float(min(_l)), float(max(_l))) if _l is not None
                else (float(nodes[:, _k].min()), float(nodes[:, _k].max()))
                for _k, _l in enumerate((xlim, ylim, zlim))]
            _ov_lines = _prepare_polylines(
                slice_overlay_polylines(slices, xlim=_ov_box[0],
                                        ylim=_ov_box[1], zlim=_ov_box[2]),
                projection_dist=None, latlon_to_model_fn=None,
                utm_zone=None, utm_northern=True,
                utm_origin_e=0.0, utm_origin_n=0.0)
            if out and _ov_lines:
                print(f"  ensemble: {len(_ov_lines)} overlay line(s) of "
                      "slice(s) with 'overlay'")
        slices = [_s for _s in slices if not _is_hidden_slice(_s)]
        if not slices:
            raise ValueError(
                "plot_ensemble_slices: every slice has panel=False -- at "
                "least one slice must be displayed.")
        n_slices = len(slices)

    # -- precompute slice geometry once ----------------------------------------
    if out:
        print(f"  ensemble: precomputing geometry for {n_slices} slice(s) ...")
    slice_geom = []
    for spec in slices:
        kind       = spec.get("kind", "map")
        _xlim      = spec.get("xlim", xlim)
        _ylim      = spec.get("ylim", ylim)
        _zlim      = spec.get("zlim", zlim)
        title_tmpl = spec.get("title", None)

        # Normalise reversed-direction aliases before dispatch.
        if kind in ("sn", "we"):
            kind = "ns" if kind == "sn" else "ew"
            spec = dict(spec, kind=kind,
                        invert_x=not spec.get("invert_x", False))

        if kind == "map":
            z0     = float(spec.get("z0", 0.0))
            normal = np.array([0., 0., 1.])
            point  = np.array([0., 0., z0])
            u_ax   = np.array([1., 0., 0.])
            v_ax   = np.array([0., 1., 0.])
            polys, eidx = _slice_geometry_indices(nodes, conn, normal, point, u_ax, v_ax)
            title_tmpl  = title_tmpl or f"Map  z = {z0/1000:.1f} km"
            slice_geom.append(dict(polys=polys, eidx=eidx, invert_v=False,
                                   invert_x=bool(spec.get("invert_x", False)),
                                   xlabel="East [m]", ylabel="North [m]",
                                   xlim=_xlim, ylim=_ylim, zlim=None, title=title_tmpl,
                                   ov_kind="map", ov_z0=z0, ov_section=None))

        elif kind == "ns":
            x0 = float(spec.get("x0", 0.0))
            normal, point, u_ax, v_ax, inv = _axis_slice_params(0, x0)
            polys, eidx = _slice_geometry_indices(nodes, conn, normal, point, u_ax, v_ax)
            title_tmpl  = title_tmpl or f"N-S  x = {x0/1000:.1f} km"
            slice_geom.append(dict(polys=polys, eidx=eidx, invert_v=inv,
                                   invert_x=bool(spec.get("invert_x", False)),
                                   xlabel="North [m]", ylabel="depth [m]",
                                   xlim=_ylim, ylim=None, zlim=_zlim, title=title_tmpl,
                                   ov_kind="ns", ov_z0=None,
                                   ov_section=(point, normal, u_ax, v_ax,
                                               lambda pu, pv: (pu, pv))))

        elif kind == "ew":
            y0 = float(spec.get("y0", 0.0))
            normal, point, u_ax, v_ax, inv = _axis_slice_params(1, y0)
            polys, eidx = _slice_geometry_indices(nodes, conn, normal, point, u_ax, v_ax)
            title_tmpl  = title_tmpl or f"E-W  y = {y0/1000:.1f} km"
            slice_geom.append(dict(polys=polys, eidx=eidx, invert_v=inv,
                                   invert_x=bool(spec.get("invert_x", False)),
                                   xlabel="East [m]", ylabel="depth [m]",
                                   xlim=_xlim, ylim=None, zlim=_zlim, title=title_tmpl,
                                   ov_kind="ew", ov_z0=None,
                                   ov_section=(point, normal, u_ax, v_ax,
                                               lambda pu, pv: (pu, pv))))

        elif kind == "plane":
            _pt     = np.asarray(spec.get("point",  [0., 0., 0.]), dtype=float)
            _strike = float(spec.get("strike", 0.0))
            _dip    = float(spec.get("dip",    90.0))
            if not (0.0 <= _dip <= 180.0):
                raise ValueError(
                    f"plot_ensemble_slices: plane dip must be in [0, 180] "
                    f"degrees, got {_dip!r}.")
            # strike = geographic azimuth, dip towards strike + 90; axes =
            # along-strike / down-dip distance [m] from `_pt` (2026-11-09).
            normal, u_ax, v_ax = _strike_dip_frame(_strike, _dip)
            polys, eidx = _slice_geometry_indices(nodes, conn, normal, _pt, u_ax, v_ax)
            _u0, _v0 = float(_pt @ u_ax), float(_pt @ v_ax)
            polys = [[(pu - _u0, pv - _v0) for pu, pv in poly] for poly in polys]
            # In-plane ranges [m] from `point`: per-spec xlim (along strike)
            # / ylim (down dip), else the plane cut with the box xlim x ylim
            # x zlim (mesh extent where None). The figure-level limits are
            # easting / northing / depth, so they must not be applied to the
            # plane axes directly (that used to override the axis inversion
            # and put depth upwards).
            _pxl, _pyl = spec.get("xlim"), spec.get("ylim")
            if _pxl is None or _pyl is None:
                _bl = [float(xlim[0]) if xlim else float(nodes[:, 0].min()),
                       float(ylim[0]) if ylim else float(nodes[:, 1].min()),
                       float(zlim[0]) if zlim else float(nodes[:, 2].min())]
                _bh = [float(xlim[1]) if xlim else float(nodes[:, 0].max()),
                       float(ylim[1]) if ylim else float(nodes[:, 1].max()),
                       float(zlim[1]) if zlim else float(nodes[:, 2].max())]
                _pe = _plane_roi_extent(_pt, normal, u_ax, v_ax, _bl, _bh)
                if _pe is not None:
                    _pxl = [_pe[0], _pe[1]] if _pxl is None else _pxl
                    _pyl = [_pe[2], _pe[3]] if _pyl is None else _pyl
            _pxl = None if _pxl is None else [min(_pxl), max(_pxl)]
            _pyl = None if _pyl is None else [max(_pyl), min(_pyl)]  # inverted axis
            title_tmpl  = title_tmpl or f"Plane  str={_strike:.0f} deg  dip={_dip:.0f} deg"
            slice_geom.append(dict(polys=polys, eidx=eidx, invert_v=True,
                                   invert_x=bool(spec.get("invert_x", False)),
                                   xlabel="along-strike [m]", ylabel="down-dip [m]",
                                   xlim=_pxl, ylim=_pyl, zlim=None, title=title_tmpl,
                                   veil=_fault_limit_range(spec),
                                   ov_kind="plane", ov_z0=None,
                                   ov_section=(_pt, normal, u_ax, v_ax,
                                               lambda pu, pv, _a=_u0, _b=_v0:
                                                   (pu - _a, pv - _b))))
        else:
            if out:
                print(f"  ensemble: unknown slice kind {kind!r} -- skipped.")
            slice_geom.append(None)

    # -- load all member resistivities -----------------------------------------
    if out:
        print(f"  ensemble: loading {n_members} member(s) ...")
    n_elem    = conn.shape[0]
    log_stack = np.full((n_members, n_elem), np.nan, dtype=float)
    rho_plots: list = []

    for i, mf in enumerate(member_files):
        if out:
            print(f"    [{i + 1}/{n_members}] {Path(mf).name}")
        block    = read_resistivity_block(mf)
        rho_elem = map_regions_to_element_rho(block.region_of_elem, block.region_rho)
        rho_plot = prepare_rho_for_plotting(
            rho_elem, air_is_nan=True,
            ocean_value=float(ocean_value),
            region_of_elem=block.region_of_elem,
        )
        rho_plots.append(rho_plot)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_stack[i] = np.where(rho_plot > 0, np.log10(rho_plot), np.nan)

    # -- stat arrays (log10 space) ---------------------------------------------
    stat_arrays: dict = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if "mean"   in stat_rows:
            stat_arrays["mean"]   = np.nanmean(log_stack,   axis=0)
        if "std"    in stat_rows:
            stat_arrays["std"]    = np.nanstd(log_stack,    axis=0, ddof=1)
        if "median" in stat_rows:
            stat_arrays["median"] = np.nanmedian(log_stack, axis=0)

    # -- colormap / normalisation ----------------------------------------------
    def _get_cmap(name):
        # plt.get_cmap exists in every Matplotlib version; matplotlib.cm no
        # longer has .colormaps / .get_cmap in recent releases (3.11), which
        # made plot_ensemble_slices fail there (2026-11-11).
        obj = plt.get_cmap(name).copy()
        obj.set_bad(alpha=0.0)
        return obj

    cmap_obj = _get_cmap(cmap)

    if clim is not None:
        norm = mcolors.Normalize(vmin=float(clim[0]), vmax=float(clim[1]))
    else:
        _all = log_stack[np.isfinite(log_stack)]
        norm = mcolors.Normalize(vmin=float(np.nanmin(_all)),
                                 vmax=float(np.nanmax(_all)))

    std_norm = None
    std_cmap = _get_cmap("cividis") if "std" in stat_arrays else cmap_obj
    if "std" in stat_arrays:
        _sv = stat_arrays["std"]
        _sv = _sv[np.isfinite(_sv)]
        if _sv.size > 0:
            std_norm = mcolors.Normalize(vmin=0.0, vmax=float(np.nanmax(_sv)))

    # -- helper: render one full row -------------------------------------------
    def _render_row(fig_ref, axes_row, log_elem, row_label, *, use_std=False):
        _norm     = std_norm if use_std else norm
        _cmap_obj = std_cmap if use_std else cmap_obj
        _cb_label = "std  log10(rho)" if use_std else "log10(rho / Ohm*m)"

        for col, sg in enumerate(slice_geom):
            ax = axes_row[col]
            if air_bgcolor is not None:
                ax.set_facecolor(air_bgcolor)
            if sg is None:
                ax.set_visible(False)
                continue

            panel_vals = log_elem[sg["eidx"]]
            _plot_panel(
                fig_ref, ax, sg["polys"], panel_vals,
                cmap_obj=_cmap_obj, norm=_norm,
                oc_color=ocean_color, oc_value=ocean_value,
                invert_v=sg["invert_v"],
                row_label=row_label, col=col,
                cb_label=_cb_label, show_ylabel=(col == 0),
            )
            ax.set_xlabel(sg["xlabel"], fontsize=label_fontsize)
            ax.tick_params(labelsize=tick_fontsize)
            if sg["ylabel"].startswith("depth"):
                # ns/ew panels plot depth internally as -depth (z
                # positive-down; see _slice_geometry_indices /
                # _axis_slice_params above) so shallow sits at the top
                # under matplotlib's default axis direction. That's
                # display-only plumbing -- show the tick's positive-down
                # value instead of the internal negative one.
                if tick_decimals is None:
                    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
                        lambda v, _pos: "0" if v == 0 else f"{-v:g}"))
                else:
                    _td = tick_decimals
                    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
                        lambda v, _pos, _d=_td:
                            f"{(0.0 if v == 0 else -v):.{_d}f}"))
            elif tick_decimals is not None:
                _td = tick_decimals
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(
                    lambda v, _pos, _d=_td: f"{v:.{_d}f}"))
            if tick_decimals is not None:
                _td = tick_decimals
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                    lambda v, _pos, _d=_td: f"{v:.{_d}f}"))

            _xl = sg["xlim"]; _yl = sg["ylim"]; _zl = sg["zlim"]
            if _xl is not None: ax.set_xlim(_xl)
            if _yl is not None: ax.set_ylim(_yl)
            if _zl is not None:
                # Curtain-panel v-coord is -depth (see _slice_geometry_indices /
                # _axis_slice_params: v_ax = [0,0,-1] for ns/ew), but _zl is
                # given in positive-down depth like everywhere else in this
                # codebase (e.g. MOD_ZLIM = [0, 20000]). Negate to match the
                # data range -- same bug/fix as plot_model_slices's ns/ew
                # branches; without this, a positive zlim never overlaps the
                # (negative) plotted data and the panel comes out blank.
                ax.set_ylim([-_zl[1], -_zl[0]])
            if sg.get("invert_x", False):
                ax.invert_xaxis()
            # overlay lines (fault traces ...) of this column; add_artist
            # leaves the data limits and the axis limits as they are.
            _fault_veil(ax, sg.get("veil"), 1.0)  # metres here
            for pl in _ov_lines:
                if pl["panels"] is not None and col not in pl["panels"]:
                    continue
                res = _overlay_piece_xy_alpha(pl, sg["ov_kind"], z0=sg["ov_z0"],
                                              section=sg["ov_section"])
                if res is None:
                    continue
                kw = _line_style(pl["style"], color=pl["color"],
                                 linewidth=1.5, linestyle="-", zorder=7)
                _add_overlay_line(ax, res[0], res[1], kw)

    # -- figure titles / joint colour bars ---------------------------------------
    def _suptitle(key, auto, **fields):
        """Resolved suptitle text ("" = none); ``None`` means "auto"."""
        spec = "auto" if figure_title is None else figure_title
        return resolve_title(spec, key, auto,
                             name="plot_ensemble_slices figure_title",
                             n_members=n_members, **fields)

    def _finish_layout(fig_ref, axes_2d, row_kinds):
        """tight_layout, plus joint colour bars when cbar_location is set.

        ``row_kinds`` names every row of ``axes_2d``: "std" for the std row,
        anything else for rows on the log10(rho) scale.
        """
        if _cb_loc is None:
            fig_ref.tight_layout()
            return
        main_rows = [r for r, k in enumerate(row_kinds) if k != "std"]
        std_rows = [r for r, k in enumerate(row_kinds)
                    if k == "std" and std_norm is not None]
        groups = []
        if main_rows:
            groups.append(dict(
                norm=norm, cmap=cmap_obj, label="log10(rho / Ohm*m)",
                axes=[a for r in main_rows for a in axes_2d[r]],
                span=(min(main_rows), max(main_rows))))
        if std_rows:
            groups.append(dict(
                norm=std_norm, cmap=std_cmap, label="std  log10(rho)",
                axes=[a for r in std_rows for a in axes_2d[r]],
                span=(min(std_rows), max(std_rows))))
        n_track = (max(_cbar_tracks([g["span"] for g in groups]) or [0]) + 1
                   if _cb_loc in ("right", "left") else 1)
        rect, thick, gap, room = _joint_cbar_geometry(
            fig_ref, _cb_loc, tick_fontsize=tick_fontsize,
            label_fontsize=label_fontsize, thickness=cbar_thickness,
            n_track=n_track)
        fig_ref.tight_layout(rect=tuple(rect))
        _place_joint_colorbars(
            fig_ref, groups, _cb_loc, rect, shrink=cbar_shrink, thick=thick,
            gap=gap, room=room, tick_fontsize=tick_fontsize,
            label_fontsize=label_fontsize)

    # -- build joint figure ----------------------------------------------------
    if out:
        print(f"  ensemble: building joint figure "
              + (f"({n_slices} rows x {n_rows} cols, transposed) ..."
                 if transpose else f"({n_rows} rows x {n_slices} cols) ..."))
    if transpose:
        # models side by side: axes[slice, model]
        fig, axes = plt.subplots(
            n_slices, n_rows,
            figsize=(4.5 * n_rows, 3.5 * n_slices),
            squeeze=False,
        )
    else:
        fig, axes = plt.subplots(
            n_rows, n_slices,
            figsize=(4.5 * n_slices, 3.5 * n_rows),
            squeeze=False,
        )
    if panel_titles and not transpose:
        for col, sg in enumerate(slice_geom):
            if sg is not None:
                axes[0, col].set_title(sg["title"], fontsize=label_fontsize + 2)

    for row, (mf, lbl, rho_plot) in enumerate(zip(member_files, labels, rho_plots)):
        with np.errstate(divide="ignore", invalid="ignore"):
            log_elem = np.where(rho_plot > 0, np.log10(rho_plot), np.nan)
        if transpose:
            _render_row(fig, axes[:, row], log_elem, "")
            axes[0, row].set_title(lbl, fontsize=label_fontsize + 2)
        else:
            _render_row(fig, axes[row], log_elem, lbl)
    if transpose and panel_titles:
        for s_idx, sg in enumerate(slice_geom):
            if sg is not None:
                axes[s_idx, 0].set_ylabel(sg["title"], fontsize=label_fontsize,
                                          labelpad=4)

    for s_row, stat_name in enumerate(stat_rows):
        row = n_members + s_row
        arr = stat_arrays.get(stat_name)
        if arr is None:
            for col in range(n_slices):
                axes[row, col].set_visible(False)
            continue
        _render_row(fig, axes[row], arr,
                    stat_name.capitalize(), use_std=(stat_name == "std"))

    _sup = _suptitle("joint", f"Ensemble  ({n_members} members)")
    if _sup:
        fig.suptitle(_sup, fontsize=(figure_title_fontsize
                                     if figure_title_fontsize is not None
                                     else label_fontsize + 4))
    _finish_layout(fig, axes.T if transpose else axes,
                   ["member"] * n_members + list(stat_rows))

    if plot_file is not None:
        fig.savefig(str(plot_file), dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  ensemble: joint figure saved -> {plot_file}")
        if show:
            plt.show()
    else:
        plt.show()

    # -- per-member figures ----------------------------------------------------
    if per_member_file and plot_file is not None:
        _stem, _ext = os.path.splitext(str(plot_file))
        for i, (mf, lbl, rho_plot) in enumerate(zip(member_files, labels, rho_plots)):
            fig_m, axes_m = plt.subplots(
                1, n_slices,
                figsize=(4.5 * n_slices, 3.5),
                squeeze=False,
            )
            if panel_titles:
                for col, sg in enumerate(slice_geom):
                    if sg is not None:
                        axes_m[0, col].set_title(sg["title"],
                                                 fontsize=label_fontsize + 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_elem = np.where(rho_plot > 0, np.log10(rho_plot), np.nan)
            _render_row(fig_m, axes_m[0], log_elem, lbl)
            _supm = _suptitle(
                i, f"Ensemble member {i}  --  {Path(mf).name}",
                index=i, file=Path(mf).name, label=lbl)
            if _supm:
                fig_m.suptitle(_supm, fontsize=(figure_title_fontsize
                                                if figure_title_fontsize
                                                is not None
                                                else label_fontsize + 3))
            _finish_layout(fig_m, axes_m, ["member"])
            per_path = f"{_stem}_member{i}{_ext}"
            fig_m.savefig(per_path, dpi=dpi, bbox_inches="tight")
            if show:
                plt.show()
            plt.close(fig_m)
            if out:
                print(f"  ensemble: member {i} saved -> {per_path}")

    plt.close(fig)
    if out:
        print("  ensemble: done.")


def _conv_status_style_map(status_style: Optional[dict] = None) -> dict:
    """Internal helper: default status -> {color, hatch, legend} map for the
    nRMS convergence plots (plot_convergence_bar, plot_convergence_histogram),
    merged with any caller-supplied overrides/extensions.
    """
    _default_style = {
        "accepted":      dict(color="#3B7CB0", hatch=None, legend="accepted"),
        "rejected_nrms": dict(color="#C0392B", hatch="//", legend="rejected (nRMS > threshold)"),
        "missing_cnv":   dict(color="#888888", hatch="xx", legend="missing femtic.cnv"),
        "missing_model": dict(color="#888888", hatch="xx", legend="missing model file"),
        "missing":       dict(color="#888888", hatch="xx", legend="missing / unusable"),
    }
    if status_style:
        for _k, _v in status_style.items():
            _default_style.setdefault(_k, {})
            _default_style[_k] = {**_default_style.get(_k, {}), **_v}
    return _default_style


def plot_convergence_bar(
    labels: Sequence[str],
    nrms: Sequence[Optional[float]],
    *,
    status: Optional[Sequence[str]] = None,
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
    sort_by: Literal["nrms", "index"] = "nrms",
    horizontal: bool = True,
    log_x: bool = False,
    status_style: Optional[dict] = None,
    value_labels: bool = True,
    bar_height: float = 0.7,
    stub_frac: float = 0.02,
    tick_fontsize: int = 7,
    label_fontsize: int = 8,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 200,
    title: Optional[str] = None,
    plot_file: Optional[Union[str, Path]] = None,
    show: bool = False,
    out: bool = True,
) -> None:
    """Bar chart of per-member normalised RMS (nRMS) misfit for QC.

    One bar per ensemble member, coloured by convergence status. Intended
    for ``femtic.cnv`` -derived nRMS values collected while scanning an
    ensemble directory tree (see femtic_ens_post.py), so it accepts
    members with a missing/unusable nRMS (``nrms[i] is None`` or NaN --
    e.g. no ``femtic.cnv`` found, or no matching model file) alongside
    normally converged and over-threshold members, rather than requiring
    the caller to filter first.

    Parameters
    ----------
    labels
        One label per member (e.g. ensemble sub-directory name).
    nrms
        One nRMS value per member, same length as ``labels``. Use
        ``None`` (or ``float('nan')``) for members with no usable value.
    status
        Optional explicit status string per member, e.g. "accepted",
        "rejected_nrms", "missing_cnv", "missing_model". When omitted,
        status is inferred from ``nrms`` and ``threshold``: NaN ->
        "missing"; else "rejected_nrms" if ``threshold`` is set and
        ``nrms > threshold``, otherwise "accepted". Any status string not
        recognised by ``status_style`` falls back to a neutral grey.
    threshold
        Draw a dashed reference line at this nRMS value (e.g. the
        ``NRMS_MAX`` acceptance cutoff) and use it for status inference
        when ``status`` is not supplied. ``None`` omits the line.
    threshold_label
        Text placed next to the threshold line. Defaults to
        ``f"threshold = {threshold:g}"`` when ``threshold`` is set.
    sort_by
        "nrms" -- ascending nRMS (missing values sort last, as worst).
        "index" -- original ``labels``/``nrms`` order (scan order).
    horizontal
        True (default) -- horizontal bars, one row per member; reads
        better for many members / long directory-name labels. False --
        vertical bars.
    log_x
        Use a log-scaled value axis. Useful when a few members have a
        much larger nRMS than the rest and would otherwise compress the
        bulk of the bars into an unreadable sliver.
    status_style
        Optional override / extension of the default status ->
        ``dict(color=..., hatch=..., legend=...)`` mapping. Merged over
        the built-in defaults (accepted=steelblue, rejected_nrms=
        crimson/hatched, missing_cnv & missing_model=grey/hatched,
        missing=grey/hatched); keys not present in the default map are
        added, so custom status strings work without redefining
        everything.
    value_labels
        Annotate each bar with its nRMS value (or "n/a" for missing
        members) at the bar end.
    bar_height
        Bar thickness (data units along the category axis), 0-1.
    stub_frac
        Fraction of the value-axis range used as a zero-information
        placeholder bar length for missing members (which have no nRMS
        to size a real bar by), so they still read as a bar rather than
        vanishing at zero width.
    tick_fontsize, label_fontsize
        Axis tick / axis-label & title font sizes.
    figsize
        (width, height) in inches. Defaults to a size that scales with
        the number of members for horizontal layout (``(7, max(3,
        0.28 * n))``), or a fixed (10, 5) for vertical layout.
    dpi
        Raster DPI passed to ``savefig`` (vector formats ignore it).
    title
        Figure title. Defaults to an auto-generated summary, e.g.
        "Convergence: 42 accepted / 5 rejected (nRMS > 1.50) / 2 missing".
    plot_file
        Output path (with extension); ``None`` skips saving.
    show
        Call ``plt.show()`` after saving/building.
    out
        Print a one-line confirmation when ``plot_file`` is saved.

    Returns
    -------
    None
    """
    plt = _require_mpl()
    import matplotlib.ticker as mticker  # local import, matches module convention

    n = len(labels)
    if len(nrms) != n:
        raise ValueError(f"labels ({n}) and nrms ({len(nrms)}) must be the same length.")

    _labels = [str(lbl) for lbl in labels]
    _nrms = np.array(
        [np.nan if v is None else float(v) for v in nrms], dtype=float
    )

    # -- status inference --------------------------------------------------
    if status is None:
        _status = []
        for v in _nrms:
            if not np.isfinite(v):
                _status.append("missing")
            elif threshold is not None and v > threshold:
                _status.append("rejected_nrms")
            else:
                _status.append("accepted")
    else:
        if len(status) != n:
            raise ValueError(f"labels ({n}) and status ({len(status)}) must be the same length.")
        _status = list(status)

    # -- style map -----------------------------------------------------------
    _default_style = _conv_status_style_map(status_style)
    _fallback_style = dict(color="#555555", hatch=None, legend=None)

    def _style_of(s: str) -> dict:
        return _default_style.get(s, _fallback_style)

    # -- sort order ------------------------------------------------------------
    if sort_by == "nrms":
        _key = np.where(np.isfinite(_nrms), _nrms, np.inf)
        order = np.argsort(_key, kind="stable")
    elif sort_by == "index":
        order = np.arange(n)
    else:
        raise ValueError(f"sort_by must be 'nrms' or 'index', got {sort_by!r}.")

    _labels_o = [_labels[i] for i in order]
    _nrms_o = _nrms[order]
    _status_o = [_status[i] for i in order]

    # -- value-axis range / stub length for missing members -------------------
    _finite = _nrms_o[np.isfinite(_nrms_o)]
    _vmax = float(np.nanmax(_finite)) if _finite.size else 1.0
    _vmax = max(_vmax, threshold if threshold is not None else 0.0, 1e-12)
    _stub = stub_frac * _vmax
    _plot_vals = np.where(np.isfinite(_nrms_o), _nrms_o, _stub)

    # -- figure ------------------------------------------------------------
    if figsize is None:
        figsize = (7.0, max(3.0, 0.28 * n)) if horizontal else (10.0, 5.0)
    fig, ax = plt.subplots(figsize=figsize)

    pos = np.arange(n)
    colors = [_style_of(s)["color"] for s in _status_o]
    hatches = [_style_of(s)["hatch"] for s in _status_o]

    if horizontal:
        bars = ax.barh(pos, _plot_vals, height=bar_height, color=colors)
        for _b, _h in zip(bars, hatches):
            if _h:
                _b.set_hatch(_h)
                _b.set_edgecolor("black")
                _b.set_linewidth(0.4)
        ax.set_yticks(pos)
        ax.set_yticklabels(_labels_o, fontsize=tick_fontsize)
        ax.set_xlabel("nRMS", fontsize=label_fontsize)
        ax.invert_yaxis()  # best/first sort entry at top
        if log_x:
            ax.set_xscale("log")
        if threshold is not None:
            ax.axvline(threshold, color="black", linestyle="--", linewidth=1.0)
            ax.text(
                threshold, n - 0.5,
                threshold_label or f"threshold = {threshold:g}",
                fontsize=tick_fontsize, ha="left", va="bottom", rotation=90,
            )
        if value_labels:
            for _p, _v, _nv in zip(pos, _plot_vals, _nrms_o):
                _txt = "n/a" if not np.isfinite(_nv) else f"{_nv:.3f}"
                ax.text(_v, _p, f"  {_txt}", fontsize=tick_fontsize,
                        va="center", ha="left")
        ax.tick_params(axis="x", labelsize=tick_fontsize)
    else:
        bars = ax.bar(pos, _plot_vals, width=bar_height, color=colors)
        for _b, _h in zip(bars, hatches):
            if _h:
                _b.set_hatch(_h)
                _b.set_edgecolor("black")
                _b.set_linewidth(0.4)
        ax.set_xticks(pos)
        ax.set_xticklabels(_labels_o, fontsize=tick_fontsize, rotation=90)
        ax.set_ylabel("nRMS", fontsize=label_fontsize)
        if log_x:
            ax.set_yscale("log")
        if threshold is not None:
            ax.axhline(threshold, color="black", linestyle="--", linewidth=1.0)
            ax.text(
                n - 0.5, threshold,
                threshold_label or f"threshold = {threshold:g}",
                fontsize=tick_fontsize, ha="right", va="bottom",
            )
        if value_labels:
            for _p, _v, _nv in zip(pos, _plot_vals, _nrms_o):
                _txt = "n/a" if not np.isfinite(_nv) else f"{_nv:.3f}"
                ax.text(_p, _v, _txt, fontsize=tick_fontsize,
                        ha="center", va="bottom", rotation=90)
        ax.tick_params(axis="y", labelsize=tick_fontsize)

    # -- legend (one entry per status actually present) ------------------------
    _seen = []
    _handles = []
    for s in _status_o:
        if s in _seen:
            continue
        _seen.append(s)
        _st = _style_of(s)
        if _st.get("legend") is None:
            continue
        _patch = plt.Rectangle((0, 0), 1, 1, facecolor=_st["color"], hatch=_st["hatch"],
                                edgecolor="black" if _st["hatch"] else _st["color"],
                                linewidth=0.4 if _st["hatch"] else 0.0)
        _handles.append(_patch)
        _handles[-1].set_label(_st["legend"])
    if _handles:
        ax.legend(handles=_handles, fontsize=tick_fontsize, loc="best", framealpha=0.9)

    # -- title ---------------------------------------------------------------
    if title is None:
        _n_acc = sum(1 for s in _status_o if s == "accepted")
        _n_rej = sum(1 for s in _status_o if s == "rejected_nrms")
        _n_mis = sum(1 for s in _status_o if s not in ("accepted", "rejected_nrms"))
        _thr_txt = f" (nRMS > {threshold:g})" if threshold is not None else ""
        title = (f"Convergence: {_n_acc} accepted / {_n_rej} rejected{_thr_txt} "
                 f"/ {_n_mis} missing")
    ax.set_title(title, fontsize=label_fontsize + 1)

    fig.tight_layout()

    if plot_file is not None:
        fig.savefig(str(plot_file), dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  convergence: figure saved -> {plot_file}")
        if show:
            plt.show()
    elif show:
        plt.show()

    plt.close(fig)



def plot_convergence_histogram(
    nrms: Sequence[Optional[float]],
    *,
    status: Optional[Sequence[str]] = None,
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
    bins: Union[int, Literal["auto"]] = "auto",
    n_bins_auto: int = 15,
    status_style: Optional[dict] = None,
    binned_statuses: Sequence[str] = ("accepted",),
    show_rejected_bar: bool = True,
    show_missing_bar: bool = True,
    log_y: bool = False,
    value_labels: bool = True,
    tick_fontsize: int = 7,
    label_fontsize: int = 8,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 200,
    title: Optional[str] = None,
    plot_file: Optional[Union[str, Path]] = None,
    show: bool = False,
    out: bool = True,
) -> None:
    """Histogram of per-member nRMS misfit, binned over accepted members only.

    Companion to ``plot_convergence_bar`` (one bar *per member*): this
    function bins the nRMS values of ``binned_statuses`` members (default
    just ``"accepted"``) into ``bins`` equal-width intervals, so it stays
    readable for large ensembles where a per-member bar chart becomes a
    wall of rows. Members outside ``binned_statuses`` don't get numeric
    bins at all -- each such status is instead tallied into its own single
    aggregate bar appended after the last numeric bin: one "rejected" bar
    for ``"rejected_nrms"`` members (all lumped together, regardless of
    how far over threshold each one is), and one "missing" bar for members
    with no usable nRMS (``None``/NaN -- missing ``femtic.cnv``, missing
    model file), itself stacked by missing sub-status if more than one is
    present.

    Parameters
    ----------
    nrms
        One nRMS value per member. Use ``None`` (or NaN) for members with
        no usable value.
    status
        Optional explicit status string per member (same length as
        ``nrms``), e.g. "accepted", "rejected_nrms", "missing_cnv",
        "missing_model". When omitted, inferred from ``nrms`` and
        ``threshold`` the same way as ``plot_convergence_bar``: NaN ->
        "missing"; else "rejected_nrms" if ``threshold`` is set and
        ``nrms > threshold``, otherwise "accepted".
    threshold
        Draw a dashed reference line at this nRMS value (e.g. the
        ``NRMS_MAX`` acceptance cutoff) and use it for status inference
        when ``status`` is not supplied. ``None`` omits the line.
    threshold_label
        Text placed next to the threshold line. Defaults to
        ``f"threshold = {threshold:g}"`` when ``threshold`` is set.
    bins
        "auto" (default) -- ``n_bins_auto`` equal-width bins spanning the
        nRMS range of ``binned_statuses`` members only. int -- that many
        equal-width bins spanning the same range.
    n_bins_auto
        Number of bins used when ``bins="auto"``.
    status_style
        Optional override / extension of the default status -> ``dict(
        color=..., hatch=..., legend=...)`` mapping (same defaults as
        ``plot_convergence_bar``: accepted=steelblue, rejected_nrms=
        crimson/hatched, missing_cnv & missing_model & missing=
        grey/hatched).
    binned_statuses
        Which status(es) get real nRMS-axis bins; the bin range is taken
        from these members' nRMS values only. Default ``("accepted",)``
        -- only accepted members are binned, so widely-scattered rejected
        values can't stretch the axis and compress the accepted bulk into
        a sliver. Members with any other status get one aggregate bar
        each instead (see ``show_rejected_bar`` / ``show_missing_bar``).
    show_rejected_bar
        Append one bar (separated by a gap from the numeric bins)
        tallying all members with status "rejected_nrms" (only relevant
        when "rejected_nrms" is not itself in ``binned_statuses``).
    show_missing_bar
        Append one bar (separated by a gap) tallying all members with no
        usable nRMS, split by their own status (missing_cnv /
        missing_model / missing) if more than one such status is present.
    log_y
        Log-scale the count axis. Useful when one bin dominates and
        smaller bins would otherwise be unreadable.
    value_labels
        Print the total count on top of each bar.
    tick_fontsize, label_fontsize
        Axis tick / axis-label & title font sizes.
    figsize
        (width, height) in inches. Defaults to ``(8, 4.5)``.
    dpi
        Raster DPI passed to ``savefig`` (vector formats ignore it).
    title
        Figure title. Defaults to an auto-generated summary, matching
        ``plot_convergence_bar``'s default title.
    plot_file
        Output path (with extension); ``None`` skips saving.
    show
        Call ``plt.show()`` after saving/building.
    out
        Print a one-line confirmation when ``plot_file`` is saved.

    Returns
    -------
    None
    """
    plt = _require_mpl()

    _nrms = np.array(
        [np.nan if v is None else float(v) for v in nrms], dtype=float
    )
    n = _nrms.size

    # -- status inference (matches plot_convergence_bar) -----------------------
    if status is None:
        _status = []
        for v in _nrms:
            if not np.isfinite(v):
                _status.append("missing")
            elif threshold is not None and v > threshold:
                _status.append("rejected_nrms")
            else:
                _status.append("accepted")
    else:
        if len(status) != n:
            raise ValueError(f"nrms ({n}) and status ({len(status)}) must be the same length.")
        _status = list(status)
    _status = np.asarray(_status, dtype=object)

    _style = _conv_status_style_map(status_style)
    _fallback_style = dict(color="#555555", hatch=None, legend=None)

    def _style_of(s: str) -> dict:
        return _style.get(s, _fallback_style)

    _finite_mask = np.isfinite(_nrms)
    _missing_mask = ~_finite_mask
    _binned_mask = _finite_mask & np.isin(_status, list(binned_statuses))
    _rejected_mask = _finite_mask & ~_binned_mask & (_status == "rejected_nrms")

    _binned_vals = _nrms[_binned_mask]
    _binned_status = _status[_binned_mask]

    if _binned_vals.size == 0:
        raise ValueError(
            "plot_convergence_histogram: no members with status in "
            f"{tuple(binned_statuses)!r} to bin."
        )

    # -- bin edges: range of the binned members only ---------------------------
    _vmin = float(np.min(_binned_vals))
    _vmax = float(np.max(_binned_vals))
    if _vmax <= _vmin:
        _vmax = _vmin + 1.0  # degenerate range (single distinct value): give it width
    _n_bins = n_bins_auto if bins == "auto" else int(bins)
    _n_bins = max(_n_bins, 1)
    edges = np.linspace(_vmin, _vmax, _n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]

    # -- per-status counts per bin, stacking order ------------------------------
    _present = list(dict.fromkeys(_binned_status.tolist()))  # unique, first-seen order
    _order = [s for s in binned_statuses if s in _present]
    _order += [s for s in _present if s not in _order]

    counts_by_status = {}
    for s in _order:
        _vals_s = _binned_vals[_binned_status == s]
        counts_by_status[s], _ = np.histogram(_vals_s, bins=edges)

    # -- figure --------------------------------------------------------------
    if figsize is None:
        figsize = (8.0, 4.5)
    fig, ax = plt.subplots(figsize=figsize)

    bottom = np.zeros(_n_bins)
    for s in _order:
        _st = _style_of(s)
        _c = counts_by_status[s]
        _bars = ax.bar(centers, _c, width=width * 0.95, bottom=bottom,
                        color=_st["color"], label=_st.get("legend") or s)
        if _st.get("hatch"):
            for _b in _bars:
                _b.set_hatch(_st["hatch"])
                _b.set_edgecolor("black")
                _b.set_linewidth(0.4)
        bottom = bottom + _c

    if value_labels:
        for _x, _h in zip(centers, bottom):
            if _h > 0:
                ax.text(_x, _h, f"{int(_h)}", fontsize=tick_fontsize,
                        ha="center", va="bottom")

    # -- aggregate bars: rejected (one bar) and missing (one bar, stacked) -----
    _existing_labels = {_style_of(s).get("legend") for s in _order}
    _extra_ticks: list = []
    _extra_labels: list = []
    _gap = width * 1.5
    _cursor = edges[-1]   # right edge of the last numeric bin so far

    def _add_aggregate_bar(mask: np.ndarray, xpos: float, subgroup: bool) -> None:
        """Render one aggregate bar at xpos for the members selected by mask,
        stacked by their own status if subgroup=True (used for "missing"),
        or as a single flat count if subgroup=False (used for "rejected").
        """
        _sel_status = _status[mask]
        if subgroup:
            _sub_present = list(dict.fromkeys(_sel_status.tolist()))
        else:
            _sub_present = ["rejected_nrms"] if np.any(mask) else []
        _b = 0.0
        for s in _sub_present:
            _st = _style_of(s)
            _cnt = int(np.sum(_sel_status == s)) if subgroup else int(np.sum(mask))
            _lbl = _st.get("legend")
            _use_label = _lbl if _lbl not in _existing_labels else None
            _bar = ax.bar(xpos, _cnt, width=width * 0.95, bottom=_b,
                           color=_st["color"], label=_use_label)
            if _use_label is not None:
                _existing_labels.add(_use_label)
            if _st.get("hatch"):
                _bar[0].set_hatch(_st["hatch"])
                _bar[0].set_edgecolor("black")
                _bar[0].set_linewidth(0.4)
            if value_labels and _cnt > 0:
                ax.text(xpos, _b + _cnt, f"{_cnt}", fontsize=tick_fontsize,
                        ha="center", va="bottom")
            _b += _cnt
            if not subgroup:
                break  # single flat bar: one status only

    n_rejected = int(_rejected_mask.sum())
    if show_rejected_bar and n_rejected > 0:
        ax.axvline(_cursor + _gap / 2.0, color="0.7", linestyle=":", linewidth=1.0)
        _cursor = _cursor + _gap + width
        _xpos = _cursor - width / 2.0
        _add_aggregate_bar(_rejected_mask, _xpos, subgroup=False)
        _extra_ticks.append(_xpos)
        _extra_labels.append("rejected")

    n_missing = int(_missing_mask.sum())
    if show_missing_bar and n_missing > 0:
        ax.axvline(_cursor + _gap / 2.0, color="0.7", linestyle=":", linewidth=1.0)
        _cursor = _cursor + _gap + width
        _xpos = _cursor - width / 2.0
        _add_aggregate_bar(_missing_mask, _xpos, subgroup=True)
        _extra_ticks.append(_xpos)
        _extra_labels.append("missing")

    _tick_pos = list(np.linspace(edges[0], edges[-1], min(_n_bins + 1, 8)))
    ax.set_xticks(_tick_pos + _extra_ticks)
    ax.set_xticklabels([f"{v:.2f}" for v in _tick_pos] + _extra_labels,
                        fontsize=tick_fontsize, rotation=0)

    if threshold is not None:
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1.0)
        _ymax = ax.get_ylim()[1]
        ax.text(threshold, _ymax, threshold_label or f"threshold = {threshold:g}",
                fontsize=tick_fontsize, ha="left", va="top", rotation=90)

    if log_y:
        ax.set_yscale("log")

    ax.set_xlabel("nRMS", fontsize=label_fontsize)
    ax.set_ylabel("count", fontsize=label_fontsize)
    ax.tick_params(axis="y", labelsize=tick_fontsize)

    # -- legend (de-duplicated) -------------------------------------------------
    _handles, _labels = ax.get_legend_handles_labels()
    _seen = set()
    _h2, _l2 = [], []
    for _h, _l in zip(_handles, _labels):
        if _l in _seen or not _l:
            continue
        _seen.add(_l)
        _h2.append(_h)
        _l2.append(_l)
    if _h2:
        ax.legend(_h2, _l2, fontsize=tick_fontsize, loc="best", framealpha=0.9)

    # -- title -----------------------------------------------------------------
    if title is None:
        _n_acc = int(np.sum(_status == "accepted"))
        _n_rej = int(np.sum(_status == "rejected_nrms"))
        _n_mis = n - _n_acc - _n_rej
        _thr_txt = f" (nRMS > {threshold:g})" if threshold is not None else ""
        title = (f"Convergence: {_n_acc} accepted / {_n_rej} rejected{_thr_txt} "
                 f"/ {_n_mis} missing")
    ax.set_title(title, fontsize=label_fontsize + 1)

    fig.tight_layout()

    if plot_file is not None:
        fig.savefig(str(plot_file), dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  convergence histogram: figure saved -> {plot_file}")
        if show:
            plt.show()
    elif show:
        plt.show()

    plt.close(fig)


# =============================================================================
# Ensemble diagnostics: nRMS histogram and borehole figures
# =============================================================================
#
# Drawn from the results of femtic_ens_post.py by the nRMS method of
# femtic_data_misfit.py and by femtic_ens_plot_bh.py; the numerical side
# (borehole sampling, colour-
# scale files) is femtic.py, Section 6c.  Nothing here reads module-level
# user settings.
#
# AI-generated code (Claude Sonnet 5.5, Anthropic) -- review before
# production use.
# =============================================================================


def plot_nrms_histogram(
    rows,
    plot_base: str,
    *,
    nrms_max: Optional[float] = None,
    bins="auto",
    title: Optional[str] = None,
    tick_fontsize: int = 7,
    label_fontsize: int = 8,
    title_fontsize: Optional[int] = None,
    dpi: int = 300,
    formats: Sequence[str] = ("pdf",),
    show: bool = False,
    out: bool = True,
) -> None:
    """Histogram of the per-member best nRMS; accepted / rejected stacked.

    Parameters
    ----------
    rows : list of (member, iteration, nrms, status)
        As written by femtic_ens_post.py (NRMS_CSV / ``<P>_nrms_table``).
        Every status starting with "accepted" (including
        "accepted_fallback") counts as accepted, everything else as rejected.
    plot_base : str
        Output path without extension; one file per ``formats`` entry.
    nrms_max : float | None
        Acceptance threshold (NRMS_MAX), marked by a dashed line.
    bins : int | str
        Anything numpy.histogram_bin_edges accepts.
    title : str | None
        Figure title (e.g. the ensemble prefix); None, False or "" = no
        title.
    tick_fontsize, label_fontsize : int
        Font sizes (the legend uses ``tick_fontsize - 3``).
    title_fontsize : int | None
        None = Matplotlib's default title size.
    dpi, formats, show, out
        Raster resolution, file extensions, interactive display, verbosity.
    """
    import matplotlib.pyplot as plt

    acc = np.array(
        [r[2] for r in rows if r[3].startswith("accepted")], dtype=float
    )
    rej = np.array(
        [r[2] for r in rows if not r[3].startswith("accepted")], dtype=float
    )
    allv = np.concatenate((acc, rej))
    if allv.size == 0:
        print("  nRMS histogram: no members - skipped.")
        return
    edges = np.histogram_bin_edges(allv, bins=bins)
    fig, ax = plt.subplots(figsize=(10 / 2.54 * 1.6, 8 / 2.54 * 1.6))
    ax.hist(
        [acc, rej],
        bins=edges,
        stacked=True,
        color=["tab:blue", "tab:red"],
        edgecolor="k",
        label=[f"accepted (n={acc.size})", f"rejected (n={rej.size})"],
    )
    if nrms_max is not None:
        ax.axvline(
            nrms_max, color="k", ls="--", lw=1.2, label=f"NRMS_MAX = {nrms_max}"
        )
    if acc.size:
        ax.axvline(
            acc.min(), color="tab:orange", ls="-", lw=1.5,
            label=f"best = {acc.min():.3f}",
        )
        ax.axvline(
            np.median(acc), color="crimson", ls=":", lw=1.5,
            label=f"median (accepted) = {np.median(acc):.3f}",
        )
    ax.set_xlabel("best nRMS per member", fontsize=label_fontsize)
    ax.set_ylabel("number of members", fontsize=label_fontsize)
    ax.tick_params(labelsize=tick_fontsize)
    ax.legend(fontsize=tick_fontsize - 3)
    if title:
        if title_fontsize is None:
            fig.suptitle(title)
        else:
            fig.suptitle(title, fontsize=title_fontsize)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for fmt in formats:
        fname = f"{plot_base}.{fmt}"
        fig.savefig(fname, dpi=dpi, bbox_inches="tight")
        if out:
            print(f"  saved -> {fname}")
    if show:
        plt.show()
    plt.close(fig)


def depth_edges(depth, log=False):
    """Cell edges (n + 1) for the depth levels (cell centres), z-down.

    ``log=True`` (a logarithmic depth axis, all depths > 0): the edges lie
    half-way between the levels in log10(depth)."""
    d = np.asarray(depth, dtype=float)
    if log:
        return 10.0 ** depth_edges(np.log10(d))
    if d.size == 1:
        return np.array([d[0] - 0.5, d[0] + 0.5])
    mid = 0.5 * (d[1:] + d[:-1])
    first = d[0] - 0.5 * (d[1] - d[0])
    last = d[-1] + 0.5 * (d[-1] - d[-2])
    return np.concatenate(([first], mid, [last]))


def rel_depth_view(pr):
    """Profile view for a logarithmic depth axis: depth below the top of the
    profile.

    ``pr`` : profile dict (femtic.sample_boreholes()) or borehole_view().
    The depth levels become ``depth - depth_top`` (m; ``depth_top`` = the
    first level of the profile if the profile does not carry it); levels at
    or above the top (depth 0 cannot be shown on a log axis) are dropped
    from the depth, the lines, the member curves and the histogram. Returns
    a new dict; ``pr`` is not changed.
    """
    top = pr.get("depth_top")
    d = np.asarray(pr["depth"], dtype=float)
    rel = d - (d[0] if top is None else float(top))
    keep = rel > 0.0
    q = dict(pr)
    q["depth"] = rel[keep]
    q["lines"] = {k: np.asarray(v)[keep] for k, v in pr["lines"].items()}
    if pr.get("ens") is not None:
        q["ens"] = np.asarray(pr["ens"])[:, keep]
    if pr.get("heat") is not None:
        q["heat"] = np.asarray(pr["heat"])[keep, :]
    return q


def heat_display(frac, cs, edges=None, n=None):
    """Heat map values as shown (``cs["norm"]``: "fraction", "row_max",
    "pdf" or "count") from the fractions.

    "count" = the number of members per bin: the fraction times ``n``, the
    number of members of the histogram (profile key ``n_ens``; required),
    rounded to whole members.

    "pdf" = the fraction divided by the bin width in log10(rho) (``edges``,
    the log10(Ohm.m) bin edges of the profile, are required): the probability
    density per unit log10(rho), which does not depend on the bin width and
    integrates to 1 over a depth level whose members are all inside the
    range."""
    if cs["norm"] == "pdf":
        if edges is None:
            raise ValueError("heat_display: norm 'pdf' needs the bin edges.")
        return frac / np.diff(np.asarray(edges, dtype=float))[None, :]
    if cs["norm"] == "count":
        if n is None:
            raise ValueError(
                "heat_display: norm 'count' needs the number of members "
                "(profile key 'n_ens', set by femtic.sample_boreholes()).")
        return np.rint(frac * float(n))
    if cs["norm"] == "row_max":
        import warnings

        with warnings.catch_warnings(), np.errstate(
            invalid="ignore", divide="ignore"
        ):
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN levels
            return frac / np.nanmax(frac, axis=1, keepdims=True)
    return frac


def heat_style(spec, cs, line_style):
    """(cmap name, pcolormesh kwargs) of the heat map (``cs["cmap"]`` <
    ``line_style["heatmap"]`` (MOD_BH_STYLE) < the entry's own style)."""
    st = {}
    for layer in (line_style, spec.get("style", {})):
        st.update(layer.get("heatmap", {}))
    cmap = st.pop("cmap", cs["cmap"])
    return cmap, st


def heat_log_ticks(norm):
    """1-2-5 colour-bar ticks for a log scale of less than 3 decades (the
    default shows only the powers of ten), else None."""
    if np.log10(norm.vmax / norm.vmin) >= 3.0:
        return None
    cand = np.array([m * 10.0**e for e in range(-8, 2) for m in (1.0, 2.0, 5.0)])
    tk = cand[(cand >= norm.vmin * (1 - 1e-9)) & (cand <= norm.vmax * (1 + 1e-9))]
    return tk if tk.size >= 2 else None


def heat_norm(heats, cs):
    """Colour scale of the heat map of one figure (or of all, if shared).

    ``heats`` : the displayed arrays (heat_display) of its panels.
    ``cs`` : colour-scale dict (femtic.heat_scale_defaults()).
    Returns (norm, extend): a Matplotlib Normalize (``cs["scale"]`` between
    ``cs["vmin"]`` and ``cs["vmax"]`` / their automatic values) and the
    colour-bar ``extend`` ("neither" / "min" / "max" / "both").
    """
    from matplotlib import colors

    log = cs["scale"] == "log"
    fin = np.concatenate([h[np.isfinite(h)] for h in heats])
    pos = fin[fin > 0]
    d_max = float(pos.max()) if pos.size else 1.0
    d_min = float(pos.min()) if pos.size else 1.0
    if cs["norm"] == "row_max":
        vmax = 1.0
    elif cs["vmax"] is not None:
        vmax = float(cs["vmax"])
    elif log or not pos.size:
        vmax = d_max
    else:
        vmax = float(np.percentile(pos, 99.0))
    if cs["vmin"] is not None:
        vmin = float(cs["vmin"])
    else:
        vmin = d_min if log else 0.0
    if not vmax > vmin:  # e.g. one value only, or an unlucky explicit pair
        vmax = vmin * 10.0 if log else vmin + 1.0
    # data beyond the scale -> arrows on the colour bar (zeros are blank on a
    # log scale, so they do not count there)
    lo = d_min if log else (float(fin.min()) if fin.size else 0.0)
    ext_min = lo < vmin * (1.0 - 1.0e-9)
    ext_max = d_max > vmax * (1.0 + 1.0e-9)
    extend = {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}[
        (int(ext_min), int(ext_max))
    ]
    if log:
        norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    elif cs["scale"] == "sqrt":
        norm = colors.PowerNorm(0.5, vmin=vmin, vmax=vmax)
    else:
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
    return norm, extend


#: Draw keys that show the ensemble density (the per-depth histogram of the
#: members): the colour image "heatmap" and the contour lines "isolines".
#: Repeated from femtic.BOREHOLE_DENSITY_KEYS because this module has to stay
#: importable without femtic.
DENSITY_KEYS = ("heatmap", "isolines")


def has_density(view):
    """True if the profile view ``view`` (a profile dict or borehole_view())
    draws a density item ("heatmap" and / or "isolines") and holds the
    histogram."""
    return (any(k in DENSITY_KEYS for k in view["order"])
            and view.get("heat") is not None)


def isoline_levels(norm, levels=None, *, n_default=5, name="isolines"):
    """Density levels (displayed units, increasing) of the isolines.

    ``norm`` : the colour scale of the figure (heat_norm()).
    ``levels`` : None = ``n_default`` levels; an int N = N levels; a list =
    exactly these levels (> 0). The N automatic levels divide the colour
    scale into N + 1 equal parts (a linear, square-root or logarithmic scale
    as chosen), rounded to two significant figures.
    Raises ValueError for unusable values; ``name`` appears in the message.
    """
    if levels is None:
        n = int(n_default)
    elif np.ndim(levels) == 0:
        n = int(levels)
    else:
        n = None
    if n is not None:
        if n < 1:
            raise ValueError(
                f"{name}: iso_levels must be a number of levels >= 1 or a "
                f"list of levels, got {levels!r}.")
        inner = np.linspace(0.0, 1.0, n + 2)[1:-1]
        vals = np.asarray(norm.inverse(inner), dtype=float)
        vals = np.array([float(f"{v:.2g}") for v in vals])
    else:
        vals = np.asarray(levels, dtype=float)
        if vals.ndim != 1 or not np.all(np.isfinite(vals)) or np.any(vals <= 0):
            raise ValueError(
                f"{name}: iso_levels must be positive numbers, got "
                f"{levels!r}.")
    return np.unique(vals)


def smooth_density(z, sigma):
    """Gaussian smoothing of a density array (the isolines' ``iso_smooth``).

    ``z`` : (n_lvl, n_bins) displayed density, NaN = air / outside the mesh.
    ``sigma`` : width in cells -- a number (both directions) or
    (depth, resistivity). 0 = no smoothing (``z`` is returned as it is).
    NaN cells are left out of the weights (normalised convolution), so the
    density does not fade towards the air or the edges of the bins. Needs
    scipy (only when sigma > 0).
    """
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (2,))
    if np.any(sig < 0) or not np.all(np.isfinite(sig)):
        raise ValueError(f"iso_smooth must be >= 0 (number or "
                         f"(depth, rho) pair), got {sigma!r}.")
    if not np.any(sig > 0):
        return z
    from scipy.ndimage import gaussian_filter

    valid = np.isfinite(z)
    num = gaussian_filter(np.where(valid, z, 0.0), sig, mode="constant")
    den = gaussian_filter(valid.astype(float), sig, mode="constant")
    out = np.full(z.shape, np.nan)
    ok = valid & (den > 1.0e-12)
    out[ok] = num[ok] / den[ok]
    return out


#: Short Line2D names -> the names Axes.contour() knows (MOD_BH_STYLE["isolines"]).
_ISO_ALIASES = {"lw": "linewidths", "linewidth": "linewidths",
                "ls": "linestyles", "linestyle": "linestyles",
                "color": "colors", "c": "colors"}


def isoline_style(spec, line_style, *, with_heat, cmap):
    """Keywords of Axes.contour() for the isolines of one panel.

    ``line_style["isolines"]`` (MOD_BH_STYLE) < the entry's own
    ``style["isolines"]``; "color" / "lw" / "ls" are accepted for "colors" /
    "linewidths" / "linestyles". Colours: ``colors`` in the style = one
    colour for all levels. Else ``cmap`` (the style's, else ``cmap`` =
    BoreholeFigureOptions.iso_cmap) colours the lines by level on the colour
    scale of the figure; where the panel also draws a heat map (its colour
    bar) and the style names no colour, the lines are black instead, and so
    they are for ``cmap`` None.
    """
    st = {}
    for layer in (line_style, spec.get("style", {})):
        for k, v in dict(layer.get("isolines", {})).items():
            st[_ISO_ALIASES.get(k, k)] = v
    if "colors" in st:
        st.pop("cmap", None)
    else:
        cm = st.pop("cmap", None)
        if cm is None and not with_heat:
            cm = cmap
        if cm is None:
            st["colors"] = "k"
        else:
            st["cmap"] = cm
    st.setdefault("linewidths", 0.9)
    st.setdefault("zorder", 1)
    return st


def draw_isolines(ax, pr, spec, depth, cs, norm, opts, *, with_heat):
    """Isolines of the density of one profile on ``ax`` (draw key "isolines").

    ``pr`` : profile view with ``heat`` (n_lvl, n_bins) and ``heat_edges``
    (log10 rho); ``depth`` : the levels in the axis unit; ``cs`` / ``norm`` :
    colour scale; ``opts`` : BoreholeFigureOptions; ``with_heat`` : the panel
    also draws the heat map.
    Returns (contour set, levels drawn, colormap that colours the levels or
    None for one colour) or None when nothing was drawn (a note says why).
    """
    nm = pr["name"]
    z = heat_display(pr["heat"], cs, pr["heat_edges"], pr.get("n_ens"))
    if z.shape[0] < 2 or z.shape[1] < 2:
        print(f"  borehole '{nm}': isolines need at least 2 depth levels and "
              f"2 bins - not drawn.")
        return None
    z = np.ma.masked_invalid(
        smooth_density(z, spec.get("iso_smooth", opts.iso_smooth)))
    if not z.count():
        return None
    lev = isoline_levels(norm, spec.get("iso_levels", opts.iso_levels),
                         name=f"borehole '{nm}'")
    zmin, zmax = float(z.min()), float(z.max())
    lev = lev[(lev > zmin) & (lev < zmax)]
    if lev.size == 0:
        print(f"  borehole '{nm}': no isoline level inside the density range "
              f"({zmin:.3g} .. {zmax:.3g}) - isolines not drawn (set "
              f"iso_levels).")
        return None
    kw = isoline_style(spec, opts.line_style, with_heat=with_heat,
                       cmap=opts.iso_cmap)
    cmap = None
    if "cmap" in kw:
        # colour every level on the colour scale of the figure ourselves:
        # contour() masks z <= 0 when it is given a log norm, which would
        # leave gaps in the lines next to empty bins
        import matplotlib.pyplot as plt

        cm = kw.pop("cmap")
        cmap = plt.get_cmap(cm) if isinstance(cm, str) else cm
        kw["colors"] = [cmap(float(norm(v))) for v in lev]
    edges = np.asarray(pr["heat_edges"], dtype=float)
    xc = 10.0 ** (0.5 * (edges[:-1] + edges[1:]))
    cset = ax.contour(xc, depth, z, levels=lev, **kw)
    if opts.iso_labels:
        ax.clabel(cset, fmt=opts.iso_label_fmt,
                  fontsize=max(opts.tick_fontsize - 2, 5), inline=True)
    return cset, lev, cmap


#: Default styles of the disc statistics around a borehole (radius set);
#: MOD_BH_STYLE["rad_avg"] / ["rad_med"] or an entry's "style" override them.
RADIUS_LINE_STYLE = {
    "rad_avg": dict(color="tab:green", linewidth=1.8, linestyle="-"),
    "rad_med": dict(color="tab:green", linewidth=1.8, linestyle="-."),
}


def borehole_line_style(key, spec, base_style, n_pct_index=None, n_pct=None):
    """Line2D kwargs for draw key ``key`` (``base_style`` = MOD_BH_STYLE < the
    entry's own "style")."""
    key = key.split("_")[0] if key.startswith("sigma") else key
    is_pct = key.startswith("p") and key not in ("percentiles",)
    st = {}
    layers = [base_style, spec.get("style", {})]
    for layer in layers:
        if is_pct:
            st.update(layer.get("percentiles", {}))
        st.update(layer.get(key, {}))
    if key in RADIUS_LINE_STYLE:
        st = _line_style(st, **RADIUS_LINE_STYLE[key])
    cmap = st.pop("cmap", None)
    if is_pct and cmap is not None and "color" not in st:
        import matplotlib

        frac = 0.0 if not n_pct or n_pct < 2 else n_pct_index / (n_pct - 1)
        st["color"] = matplotlib.colormaps[cmap](0.05 + 0.80 * frac)
    return st


@dataclass
class BoreholeFigureOptions:
    """Layout and style of the borehole figures (plot_boreholes).

    The fields are the MOD_BH_* / MOD_* settings of femtic_ens_plot_bh.py and
    femtic_mod_plot_bh.py (``shared``, ``markers``, ``key_labels``,
    ``ref_follows_color`` and ``catalog`` are used by the latter; their
    defaults leave the ensemble figures unchanged).
    """

    #: Line / heat-map styles per draw key (MOD_BH_STYLE).
    line_style: dict = field(default_factory=dict)
    #: Opacity of the "ensemble" lines (MOD_BH_ALPHA); an entry's "alpha" wins.
    alpha: float = 0.15
    #: Global resistivity range [min, max] in Ohm.m or None = auto
    #: (femtic.borehole_global_xlim()); an entry's "xlim" wins.
    xlim: Optional[Sequence[float]] = None
    #: Panels per row (per source); None = up to 4.
    ncols: Optional[int] = None
    #: Panel width, height in cm.
    panel_size: Sequence[float] = (16.0, 20.0)
    #: One common depth range for all panels (True) or one per panel.
    share_depth: bool = True
    #: Legend location, None = no legend.
    legend_loc: Optional[str] = "best"
    #: Colour bar next to the heat maps.
    heat_cbar: bool = True
    #: Side of the heat-map colour bar: None / "panel" = at the right of the
    #: panels as before; "right", "left", "top", "bottom" = at that side of
    #: the panel grid (horizontal bar for top and bottom).
    heat_cbar_location: Optional[str] = None
    #: Length of the colour bar as a fraction of the panel grid side.
    heat_cbar_shrink: float = 0.6
    #: Thickness of the colour bar [inch]; None = automatic (as before).
    heat_cbar_thickness: Optional[float] = None
    #: Titles of the panels (borehole name and position): True = as before,
    #: False = none.
    panel_titles: bool = True
    #: Depth axis in km (True) or m.
    depth_km: bool = True
    tick_fontsize: int = 7
    label_fontsize: int = 8
    title_fontsize: int = 14
    dpi: int = 300
    formats: Sequence[str] = ("pdf",)
    show: bool = False
    #: Legend text of the reference-model line; None = no legend entry.
    ref_label: Optional[str] = None
    #: First part of the figure title (e.g. "<ensemble dir>  <prefix>").
    #: None or False = no figure title at all (the source tag of
    #: ``tag_sources`` is then not added either).
    suptitle: Union[str, bool, None] = ""
    #: Add the model source to panel titles and the figure title (when the
    #: run shows both the converged and the perturbed models).
    tag_sources: bool = False
    #: Names of the two model sources in titles.
    source_labels: dict = field(
        default_factory=lambda: {
            "converged": "converged",
            "perturbed": "perturbed reference",
        }
    )
    out: bool = True
    #: True = all boreholes of a figure on one axes (one axes per source),
    #: told apart by the legend; heat maps are not drawn then.
    shared: bool = False
    #: Annotations (MOD_BH_MARKERS): list of dicts, see
    #: annotate_borehole_markers(); depths in km.
    markers: Optional[list] = None
    #: Legend names replacing those of the draw keys "avg", "med", "best",
    #: e.g. {"best": "model"}.
    key_labels: dict = field(default_factory=dict)
    #: True = a reference line without a "color" in its style takes the colour
    #: of the first other line of the same borehole.
    ref_follows_color: bool = False
    #: Open matplotlib PdfPages; every figure is also added to it as a page.
    catalog: Any = None
    #: Depth range (min, max) in m used for the panels with a common depth
    #: axis; None = from the profiles of the figure.
    depth_range: Optional[Sequence[float]] = None
    #: Isolines of the density (draw key "isolines"; added 2026-12-02):
    #: number of levels (int) or the levels themselves, in the units of the
    #: heat map (fraction of the members per bin; with norm "row_max" the
    #: fraction of the per-depth maximum, with "count" members per bin).
    #: None = 5 levels equally spaced on
    #: the colour scale. An entry's "iso_levels" wins (MOD_BH_ISO_LEVELS).
    iso_levels: Union[int, Sequence[float], None] = None
    #: Colormap that colours the isolines by level on the colour scale of the
    #: figure (the colour bar then belongs to them if there is no heat map);
    #: None = black lines. Panels with a heat map draw black lines unless the
    #: style of "isolines" names a colour or cmap (MOD_BH_ISO_CMAP).
    iso_cmap: Optional[str] = "viridis"
    #: Gaussian smoothing of the density before it is contoured, in cells:
    #: a number or (depth, resistivity); 0 = none. An entry's "iso_smooth"
    #: wins (MOD_BH_ISO_SMOOTH).
    iso_smooth: Union[float, Sequence[float]] = 0.0
    #: Write the level on the isolines.
    iso_labels: bool = False
    #: Format of those labels.
    iso_label_fmt: str = "%.2g"
    #: Empty bins (density 0) in the colour of the lowest value of the colour
    #: scale instead of blank; only matters for a log colour scale (a linear
    #: one colours them anyway). Air / outside the mesh stays blank
    #: (MOD_BH_HEAT_FLOOR; added 2026-12-02).
    heat_floor: bool = False
    #: White background (MOD_BH_HEAT_WHITE_BG; added 2026-12-02c): on ANY
    #: colour scale (log, linear, sqrt) empty bins (density 0) and bins below
    #: the lower end of the colour scale (MOD_BH_HEAT_VMIN) are left blank,
    #: so that the panel background (white) shows instead of the lowest
    #: colour of the colormap. Takes precedence over heat_floor. Default
    #: False = as before (a linear / sqrt scale colours empty bins, and
    #: bins below the scale get the lowest colour on every scale).
    heat_white_bg: bool = False
    #: Colour bar of a log colour scale labelled with log10 of the values
    #: (ticks -2.5, -2, ... instead of 0.01, 0.1, ...; label "log(pdf)" with
    #: norm "pdf") (MOD_BH_HEAT_CBAR_LOG10).
    heat_cbar_log10: bool = False
    #: Resistivity axis in log10 units: tick labels 0, 1, 2 ... instead of
    #: 10^0, 10^1 ... and the label "log10 resistivity (Ohm.m)"; the data and
    #: the markers stay in Ohm.m (MOD_BH_X_LOG10).
    x_log10: bool = False
    #: "linear" (default) = the depth axis shows the depth in the model
    #: datum; "log" = depth BELOW THE TOP of each profile on a logarithmic
    #: axis (the level at the top itself is not shown; marker depths are
    #: then depths below the top). Pair it with log-spaced profiles
    #: (borehole entry keys "per_decade", "z_first") (MOD_BH_DEPTH_SCALE).
    depth_scale: str = "linear"


def annotate_borehole_markers(panels, markers, *, depth_km=True):
    """Arrows and text on the depth panels of the borehole figures.

    Parameters
    ----------
    panels : sequence of (axes, borehole name)
        The panels of one figure; with one shared axes the same axes appears
        once per borehole.
    markers : list of dict
        Keys: ``depth`` (km, z positive down; required: the arrow tip),
        ``rho`` (Ohm.m, arrow tip; default: left edge of the axis),
        ``rho_text`` (Ohm.m; default ``rho * 3``), ``depth_text`` (km;
        default 0.3 km above the tip), ``text``, ``borehole`` (name or list
        of names; default: every panel), ``arrowprops`` (default thin black
        arrow). Any other key goes to ``Axes.annotate``.
    depth_km : bool
        Unit of the depth axis of the panels (km, else m).

    Call it after the axis limits are set.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic); the annotations of
    plot_borehole_logs() with km depths.
    """
    unit = 1.0 if depth_km else 1000.0
    for entry in markers or []:
        mk = dict(entry)  # do not change the caller's dict
        if "depth" not in mk:
            raise ValueError(f"borehole marker without 'depth': {entry!r}")
        depth = float(mk.pop("depth"))
        rho_tip = mk.pop("rho", None)
        rho_text = mk.pop("rho_text", None)
        depth_text = mk.pop("depth_text", None)
        text = mk.pop("text", "")
        target = mk.pop("borehole", None)
        if isinstance(target, str):
            target = [target]
        arrowprops = mk.pop("arrowprops", None)
        if arrowprops is None:
            arrowprops = dict(arrowstyle="->", color="black", lw=0.9)
        done = []
        for ax, name in panels:
            if (target is not None and name not in target) or ax in done:
                continue
            done.append(ax)
            x_tip = float(rho_tip) if rho_tip is not None else ax.get_xlim()[0]
            x_text = float(rho_text) if rho_text is not None else x_tip * 3.0
            y_text = float(depth_text) if depth_text is not None else depth - 0.3
            ax.annotate(
                text,
                xy=(x_tip, depth * unit),
                xytext=(x_text, y_text * unit),
                arrowprops=dict(arrowprops),
                **mk,
            )


def plot_boreholes(groups, plot_base, cs, norm, extend, opts):
    """One figure with a resistivity-depth panel per borehole profile.

    ``groups`` : [(source, profiles)] -- one group is the ordinary figure, two
    (converged, perturbed) put the two panels of each borehole side by side.
    ``profiles`` are dicts built in femtic.sample_boreholes(): name, pos_str, spec, depth (m,
    z-down), order, lines {key: rho(n_lvl)}, ens (n_mem, n_lvl) or None, heat
    (n_lvl, n_bins) fractions and heat_edges (log10 rho) or None. ``cs`` =
    colour-scale settings, ``norm`` / ``extend`` the colour scale of the
    figure (heat_norm) or None without a density (heat map / isolines);
    ``opts`` : a BoreholeFigureOptions.
    The density of the members is drawn as a colour image ("heatmap"), as
    isolines ("isolines": levels ``opts.iso_levels``, see draw_isolines()),
    or both; the member curves ("ensemble") are a third way and combine with
    either.
    The figure is built once and saved once per ``opts.formats`` entry.
    With ``opts.shared`` all profiles of a source are drawn on one axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_src = len(groups)
    tagged = n_src > 1 or opts.tag_sources
    n = len(groups[0][1])
    shared = bool(opts.shared)
    ncols_b = min(int(opts.ncols), n) if opts.ncols else min(n, 4)
    if shared:
        ncols_b = 1
    nrows = 1 if shared else int(math.ceil(n / ncols_b))
    key_labels = {"avg": "mean", "med": "median", "best": "best member"}
    key_labels.update(opts.key_labels or {})
    ncols = ncols_b * n_src
    w, h = opts.panel_size
    fig, axs = plt.subplots(
        nrows,
        ncols,
        figsize=(w * ncols / 2.54, h * nrows / 2.54),
        squeeze=False,
    )
    scale = 1000.0 if opts.depth_km else 1.0
    tick_fs, label_fs = opts.tick_fontsize, opts.label_fontsize
    if opts.depth_scale not in ("linear", "log"):
        raise ValueError(
            f"plot_boreholes: depth_scale must be 'linear' or 'log', got "
            f"{opts.depth_scale!r}.")
    log_depth = opts.depth_scale == "log"

    glob_xlim = opts.xlim
    heat_mesh = None
    iso_cmap = None  # colormap of the first isolines coloured by level
    iso_used = []  # levels of every panel with isolines (colour-bar ticks)
    panels = []  # (axes, profile) of every drawn panel

    for gi, (src, profiles) in enumerate(groups):
        shared_handles, shared_xlims, shared_ref = [], [], None
        for k, pr in enumerate(profiles):
            ax = (axs[0, gi] if shared
                  else axs[k // ncols_b, (k % ncols_b) * n_src + gi])
            if log_depth:  # depth below the top of the profile, > 0
                pr = rel_depth_view(pr)
            panels.append((ax, pr))
            spec, depth = pr["spec"], pr["depth"] / scale
            pct_keys = [q for q in pr["lines"] if q.startswith("p")]
            handles = []
            first_color = None  # of the first line that is not the reference
            # shared axes: a line is told apart by the borehole in its label
            n_own = len([q for q in pr["order"]
                         if q in pr["lines"] and q != "ref"])
            # heat map first (bottom layer, zorder 0), whatever its place in
            # "what"
            has_heat = (not shared and "heatmap" in pr["order"]
                        and pr.get("heat") is not None)
            # isolines of the same density, drawn in the order of "what"
            has_iso = (not shared and "isolines" in pr["order"]
                       and pr.get("heat") is not None)
            if has_heat:
                hcmap, hkw = heat_style(spec, cs, opts.line_style)
                hkw.setdefault("shading", "flat")
                hval = heat_display(pr["heat"], cs, pr["heat_edges"],
                                   pr.get("n_ens"))
                if opts.heat_white_bg:
                    # empty bins and bins below the colour scale stay blank
                    # (the white axes background), whatever the scale; NaN
                    # (air / outside the mesh) too
                    hval = np.ma.masked_where(
                        ~((hval > 0.0) & (hval >= float(norm.vmin))), hval)
                elif opts.heat_floor and cs["scale"] == "log":
                    # empty bins take the lowest colour (half the lower
                    # limit is below the scale: the colormap's "under"
                    # colour); air / outside the mesh (NaN) stays blank
                    fin = np.isfinite(hval)
                    hval = np.where(fin & (hval > 0.0), hval,
                                    np.where(fin, 0.5 * norm.vmin, np.nan))
                    hval = np.ma.masked_invalid(hval)
                else:
                    # NaN (air) is always blank; on a log scale so are the
                    # empty bins
                    hval = np.ma.masked_where(
                        ~(hval > 0) if cs["scale"] == "log"
                        else ~np.isfinite(hval),
                        hval,
                    )
                mesh = ax.pcolormesh(
                    10.0 ** pr["heat_edges"],
                    depth_edges(depth, log=log_depth),
                    hval,
                    cmap=hcmap,
                    norm=norm,
                    zorder=0,
                    **hkw,
                )
                if heat_mesh is None:
                    heat_mesh = mesh
            # draw in the order given by "what"
            for key in pr["order"]:
                if key == "heatmap":
                    continue
                if key == "isolines":
                    if not has_iso:
                        continue
                    drawn = draw_isolines(ax, pr, spec, depth, cs, norm, opts,
                                          with_heat=has_heat)
                    if drawn is None:
                        continue
                    cset, lev, _cm = drawn
                    iso_used.append(lev)
                    if _cm is not None:
                        if iso_cmap is None:
                            iso_cmap = _cm
                    else:
                        # one colour: the legend names it (levels coloured by
                        # value are explained by the colour bar)
                        _col = cset.get_edgecolor()
                        handles.append(
                            Line2D(
                                [],
                                [],
                                color=_col[0] if len(_col) else "k",
                                lw=float(np.atleast_1d(cset.get_linewidth())[0]),
                                label="density isolines",
                            )
                        )
                    continue
                if key == "ensemble":
                    ens = pr["ens"]
                    st = borehole_line_style("ensemble", spec, opts.line_style)
                    alpha = float(spec.get("alpha", opts.alpha))
                    ax.plot(ens.T, depth, alpha=alpha, zorder=1, **st)
                    proxy = dict(st)
                    handles.append(
                        Line2D(
                            [],
                            [],
                            label=(f"{pr['name']}: " if shared else "")
                            + f"ensemble (n={ens.shape[0]})",
                            **{**proxy, "alpha": max(alpha, 0.6)},
                        )
                    )
                    continue
                if key not in pr["lines"]:
                    continue
                if key.startswith("sigma"):
                    st = borehole_line_style(key, spec, opts.line_style)
                    n_sig = key[5]
                    label = (
                        f"{n_sig}-sigma quantiles"
                        if key.endswith("_lo")
                        else "_nolegend_"
                    )
                    z = 2
                elif key in pct_keys:
                    st = borehole_line_style(
                        key, spec, opts.line_style, pct_keys.index(key), len(pct_keys)
                    )
                    label = "P" + key[1:].replace("_", ".")
                    z = 2
                elif key == "ref":
                    st = borehole_line_style(key, spec, opts.line_style)
                    label = opts.ref_label if opts.ref_label else "_nolegend_"
                    z = 4  # on top of the ensemble statistics
                elif key in RADIUS_LINE_STYLE:
                    st = borehole_line_style(key, spec, opts.line_style)
                    stat = "mean" if key == "rad_avg" else "median"
                    label = key_labels.get(
                        key, f"{stat} within {pr['radius_km']:g} km")
                    z = 3.5
                    if shared and first_color is not None:
                        # one axes for all boreholes: colour = borehole
                        st.pop("c", None)
                        st["color"] = first_color
                        # a solid mean would look like the profile itself
                        ls = "ls" if "ls" in st else "linestyle"
                        if key == "rad_avg" and st.get(ls) in ("-", "solid"):
                            st[ls] = ":"
                else:
                    st = borehole_line_style(key, spec, opts.line_style)
                    label = key_labels[key]
                    z = 3
                if (key == "ref" and opts.ref_follows_color
                        and first_color is not None
                        and "color" not in st and "c" not in st):
                    st["color"] = first_color
                if shared and label != "_nolegend_":
                    if key == "ref":
                        # one legend entry for all reference lines (below)
                        shared_ref = dict(st)
                        label = "_nolegend_"
                    elif n_own > 1:
                        label = f"{pr['name']}: {label}"
                    else:
                        label = f"{pr['name']}\n{pr['pos_str']}"
                (ln,) = ax.plot(
                    pr["lines"][key], depth, label=label, zorder=z, **st
                )
                if (key != "ref" and key not in RADIUS_LINE_STYLE
                        and first_color is None):
                    first_color = ln.get_color()
                if label != "_nolegend_":
                    handles.append(ln)

            ax.set_xscale("log")
            if opts.x_log10:
                from matplotlib import ticker

                # decades labelled by their exponent (the axis stays log)
                ax.xaxis.set_major_formatter(ticker.FuncFormatter(
                    lambda v, _p: f"{np.log10(v) + 0.0:g}"))
                ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            if log_depth:
                ax.set_yscale("log")
            xl = spec.get("xlim", glob_xlim)
            if xl is None and (has_heat or has_iso):
                # auto range: the bins' own range
                xl = [10.0 ** pr["heat_edges"][0], 10.0 ** pr["heat_edges"][-1]]
            if shared:
                shared_handles += handles
                shared_xlims.append(xl)
            elif xl is not None:
                ax.set_xlim(xl)
            head = (
                f"{pr['name']} - {opts.source_labels[src]}" if tagged else pr["name"]
            )
            if shared:
                head = "Borehole resistivity logs" + (
                    f" - {opts.source_labels[src]}" if tagged else "")
            if opts.panel_titles:
                ax.set_title(head if shared else f"{head}\n{pr['pos_str']}",
                             fontsize=tick_fs - 2)
            ax.set_xlabel(
                "log10 resistivity (Ohm.m)" if opts.x_log10
                else "resistivity (Ohm.m)",
                fontsize=label_fs)
            if k % ncols_b == 0 and gi == 0:
                _unit = "km" if opts.depth_km else "m"
                ax.set_ylabel(
                    f"depth below top ({_unit})" if log_depth
                    else f"depth ({_unit})",
                    fontsize=label_fs,
                )
            ax.tick_params(labelsize=tick_fs)
            ax.grid(True, which="both", axis="x", lw=0.3, alpha=0.5)
            ax.grid(True, which="major", axis="y", lw=0.3, alpha=0.5)
            if handles and not shared and opts.legend_loc is not None:
                ax.legend(
                    handles=handles,
                    fontsize=max(tick_fs - 4, 6),
                    loc=opts.legend_loc,
                    framealpha=0.85,
                )
        if shared:
            ax = axs[0, gi]
            # one range for all traces: the widest of the entries' ranges
            if shared_xlims and all(x is not None for x in shared_xlims):
                ax.set_xlim(min(min(x) for x in shared_xlims),
                            max(max(x) for x in shared_xlims))
            if shared_ref is not None:
                st = dict(shared_ref)
                if opts.ref_follows_color:
                    st["color"] = "0.25"  # the lines carry the borehole colours
                shared_handles.append(
                    Line2D([], [], label=opts.ref_label, **st))
            if shared_handles and opts.legend_loc is not None:
                ax.legend(
                    handles=shared_handles,
                    fontsize=max(tick_fs - 4, 6),
                    loc=opts.legend_loc,
                    framealpha=0.85,
                )

    # unused cells of the last row
    if not shared:
        for k in range(n, nrows * ncols_b):
            for gi in range(n_src):
                axs[k // ncols_b, (k % ncols_b) * n_src + gi].set_visible(False)

    # depth range: common (union) or per panel; y axis points down
    ranges = [
        (np.nanmin(pr["depth"]) / scale, np.nanmax(pr["depth"]) / scale)
        for _, pr in panels
    ]
    for (ax, _), (lo, hi) in zip(panels, ranges):
        if opts.share_depth or shared:
            if opts.depth_range is None:
                lo = min(r[0] for r in ranges)
                hi = max(r[1] for r in ranges)
            else:
                lo = min(opts.depth_range) / scale
                hi = max(opts.depth_range) / scale
        if log_depth and not lo > 0.0:
            lo = min(r[0] for r in ranges if r[0] > 0.0)  # log axis: > 0
        ax.set_ylim(hi, lo)
    if opts.markers:
        annotate_borehole_markers(
            [(ax, pr["name"]) for ax, pr in panels], opts.markers,
            depth_km=opts.depth_km)

    if opts.suptitle is not None and opts.suptitle is not False:
        sup = str(opts.suptitle)
        if opts.tag_sources:
            sup += ("  (" + " | ".join(opts.source_labels[s] for s, _ in groups)
                    + ")")
        fig.suptitle(sup, fontsize=opts.title_fontsize)
    # One shared colour bar. At the default place (right, no thickness given)
    # it is added after tight_layout and takes its space from the panels, as
    # in earlier versions. At a chosen side (or with a thickness) a strip for
    # the bar is taken out of the layout rectangle FIRST, so that
    # tight_layout() arranges the panels with their titles and axis labels in
    # what remains and the rows are not squeezed afterwards; the bar is then
    # put into the strip (as in plot_model_slices).
    _rect = [0.0, 0.0, 1.0, 0.94]
    # the bar belongs to the heat map; without one, to isolines that are
    # coloured by level (a ScalarMappable of the same scale and colormap)
    _mappable = heat_mesh
    if _mappable is None and iso_cmap is not None and norm is not None:
        from matplotlib.cm import ScalarMappable

        _mappable = ScalarMappable(norm=norm, cmap=iso_cmap)
        _mappable.set_array([])
    _bar = _mappable is not None and opts.heat_cbar
    _hloc = None
    _joint = False
    if _bar:
        _hloc = check_cbar_location(opts.heat_cbar_location,
                                    name="heat_cbar_location")
        if not (0.0 < float(opts.heat_cbar_shrink) <= 1.0):
            raise ValueError(
                f"plot_boreholes: heat_cbar_shrink must be in (0, 1], got "
                f"{opts.heat_cbar_shrink!r}.")
        _joint = not (_hloc is None and opts.heat_cbar_thickness is None)
        if _joint:
            _rect, _cb_thick, _cb_gap, _cb_room = _joint_cbar_geometry(
                fig, _hloc or "right", tick_fontsize=tick_fs,
                label_fontsize=label_fs, thickness=opts.heat_cbar_thickness,
                rect=_rect)
    fig.tight_layout(rect=tuple(_rect))
    if _bar:
        _l10 = bool(opts.heat_cbar_log10)
        if _l10 and cs["scale"] != "log":
            if opts.out:
                print("  heat_cbar_log10 needs the log colour scale "
                      f"(scale is {cs['scale']!r}) - ticks as usual.")
            _l10 = False
        _cb_label = {
            "fraction": ("fraction of ensemble members per bin",
                         "log10(fraction of members per bin)"),
            "row_max": ("fraction of the per-depth maximum",
                        "log10(fraction of the per-depth maximum)"),
            "pdf": ("pdf (per unit log10 rho)", "log(pdf)"),
            "count": ("members per bin", "log10(members per bin)"),
        }[cs["norm"]][int(_l10)]
        if _joint:
            (cb,) = _place_joint_colorbars(
                fig,
                [dict(norm=norm, cmap=_mappable.cmap, label=_cb_label,
                      axes=[a for a, _ in panels], span=(0, 0),
                      extend=extend)],
                _hloc or "right", _rect, shrink=float(opts.heat_cbar_shrink),
                thick=_cb_thick, gap=_cb_gap, room=_cb_room,
                tick_fontsize=tick_fs, label_fontsize=label_fs)
        else:
            # the placement of earlier versions (shrink 0.6 unless set)
            cb = fig.colorbar(
                _mappable,
                ax=[a for a, _ in panels],
                location="right",
                fraction=0.03,
                pad=0.02,
                shrink=float(opts.heat_cbar_shrink),
                extend=extend,
            )
        _hvert = _hloc in (None, "right", "left")
        cb.set_label(_cb_label, fontsize=label_fs)
        cb.ax.tick_params(labelsize=tick_fs)
        if (heat_mesh is None and iso_used
                and all(np.array_equal(iso_used[0], v) for v in iso_used)):
            # isolines only, the same levels everywhere: ticks at the levels
            from matplotlib import ticker

            cb.set_ticks(iso_used[0])
            if _l10:
                cb.set_ticklabels(
                    [f"{np.log10(v) + 0.0:.2g}" for v in iso_used[0]])
            else:
                (cb.ax.yaxis if _hvert else cb.ax.xaxis).set_major_formatter(
                    ticker.FormatStrFormatter("%g"))
            cb.ax.minorticks_off()
        elif _l10:
            # log10 of the values: a tick every 0.5 (1 / 2 for a wide scale)
            span = float(np.log10(norm.vmax / norm.vmin))
            step = 0.5 if span <= 4.0 else (1.0 if span <= 8.0 else 2.0)
            t = np.arange(np.ceil(np.log10(norm.vmin) / step - 1e-9),
                          np.floor(np.log10(norm.vmax) / step + 1e-9) + 1.0
                          ) * step
            if t.size >= 2:
                cb.set_ticks(10.0 ** t)
                cb.set_ticklabels([f"{x + 0.0:g}" for x in np.round(t, 6)])
                cb.ax.minorticks_off()
        elif cs["scale"] == "log" and heat_log_ticks(norm) is not None:
            from matplotlib import ticker

            cb.set_ticks(heat_log_ticks(norm))
            (cb.ax.yaxis if _hvert else cb.ax.xaxis).set_major_formatter(
                ticker.FormatStrFormatter("%g"))
            cb.ax.minorticks_off()
        elif cs["norm"] == "count":
            # whole members on a linear / sqrt scale
            from matplotlib import ticker

            cb.locator = ticker.MaxNLocator(nbins=6, integer=True)
            cb.update_ticks()
    for fmt in opts.formats:
        fname = f"{plot_base}.{fmt}"
        fig.savefig(fname, dpi=opts.dpi, bbox_inches="tight")
        if opts.out:
            print(f"  saved -> {fname}")
    if opts.catalog is not None:
        append_catalog_page(opts.catalog, fig, os.path.basename(str(plot_base)))
    if opts.show:
        plt.show()
    plt.close(fig)


def _fem():
    """Lazy import of femtic (femtic_viz must stay importable without it)."""
    import femtic as _f  # type: ignore

    return _f


def plan_borehole_figures(
    profiles,
    cs,
    io,
    *,
    per_fig=None,
    layout="combined",
    share_scale=False,
    scale_file=None,
    default_source="converged",
    ensemble=None,
    n_members=None,
):
    """Sources, figures and colour scales of the borehole figures.

    ``profiles`` : femtic.sample_boreholes()["profiles"]; ``cs`` / ``io`` from
    femtic.heat_scale_init. The profiles are split into figures of ``per_fig``
    panels (MOD_BH_PER_FIG; None = one figure). Every figure has ONE colour
    scale for all its heat maps, the converged and the perturbed ones
    included; with ``share_scale`` (MOD_BH_HEAT_SHARE_SCALE) or a scale file
    that is read, all figures share it. Writes the scale file ``scale_file``
    if io == "write" (needs a single scale for the run).
    ``layout`` : "combined" | "separate" (MOD_BH_HEAT_FIGURE), used when the
    profiles carry perturbed models; ``default_source`` : the source of the
    ordinary figure (the model source of the ensemble); ``ensemble`` /
    ``n_members`` : informational, written into the scale file.
    Returns a dict for draw_borehole_figures: sources, layout, chunks, norms
    [(norm, extend)] per chunk, common, header (the "colour_scale" entry of the
    .npz header, None without a heat map).
    """
    multi = any(p.get("pert") is not None for p in profiles)
    sources = ["converged", "perturbed"] if multi else [default_source]
    per = int(per_fig) if per_fig else len(profiles)
    chunks = [profiles[i : i + per] for i in range(0, len(profiles), per)]
    layout = layout if multi else "combined"
    common = bool(share_scale or io == "read")

    panels = []  # per chunk: the density panels (profile views) of all sources
    for ch in chunks:
        pv = []
        for p in ch:
            for s in sources:
                v = borehole_view(p, s)
                if has_density(v):  # "heatmap" and / or "isolines"
                    pv.append(v)
        panels.append(pv)
    disp = [[heat_display(v["heat"], cs, v["heat_edges"], v.get("n_ens"))
             for v in pv]
            for pv in panels]
    if common:
        flat = [h for hs in disp for h in hs]
        nx = heat_norm(flat, cs) if flat else (None, "neither")
        norms = [nx] * len(chunks)
    else:
        norms = [
            heat_norm(hs, cs) if hs else (None, "neither") for hs in disp
        ]
    have = [nx for nx in norms if nx[0] is not None]
    if have and (multi or common or io is not None or len(chunks) > 1):
        if common:
            print(
                f"  heat-map colour scale (all figures): {cs['scale']}, "
                f"{have[0][0].vmin:.4g} .. {have[0][0].vmax:.4g}, "
                f"extend={have[0][1]}"
            )
        else:
            for ic, nx in enumerate(norms):
                if nx[0] is not None:
                    print(
                        f"  heat-map colour scale (figure {ic + 1}): "
                        f"{cs['scale']}, {nx[0].vmin:.4g} .. "
                        f"{nx[0].vmax:.4g}, extend={nx[1]}"
                    )

    if io == "write":
        if not have:
            print("  heat-map scale file: no heat map - not written.")
        elif not (common or len(chunks) == 1):
            print(
                "  NOTE: the heat-map scales are not shared and the profiles "
                f"fill {len(chunks)} figures - there is no single colour "
                "scale to write to the scale file; not written."
            )
        else:
            e0 = None
            same = True
            for pv in panels:
                for v in pv:
                    e = np.asarray(v["heat_edges"], dtype=float)
                    if e0 is None:
                        e0 = e
                    elif e.shape != e0.shape or not np.allclose(e, e0):
                        same = False
            _fem().heat_scale_write(
                scale_file,
                cs,
                have[0][0],
                e0 if same else None,
                sources,
                ensemble=ensemble,
                n_members=n_members,
            )
            if not same:
                print(
                    "  (the heat maps use different bins -- 'edges' left out "
                    "of the file)"
                )

    header = None
    if have:
        cmap = cs["cmap"]
        header = dict(
            scale=cs["scale"],
            norm=cs["norm"],
            cmap=str(getattr(cmap, "name", cmap)),
            shared=common,
            vmin=float(have[0][0].vmin)
            if common
            else [None if nx[0] is None else float(nx[0].vmin) for nx in norms],
            vmax=float(have[0][0].vmax)
            if common
            else [None if nx[0] is None else float(nx[0].vmax) for nx in norms],
            per_figure=not common,
        )
    return dict(
        sources=sources,
        layout=layout,
        chunks=chunks,
        norms=norms,
        common=common,
        header=header,
    )


def borehole_view(p, src):
    """Profile dict ``p`` as seen for model source ``src``: the profile itself
    for "converged", else with the perturbed lines / members / heat map."""
    if src == "converged" or p.get("pert") is None:
        return p
    q = dict(p)
    q.update(p["pert"])
    return q


def draw_borehole_figures(plan, cs, plot_base, opts, perturbed_suffix="_perturbed",
                          *, name_suffix=False):
    """Draw the borehole figures of ``plan`` (plan_borehole_figures).

    One figure per chunk; with two sources either converged and perturbed side
    by side in it ("combined") or one figure each ("separate": the perturbed
    one is written to plot_base + ``perturbed_suffix``).  ``opts`` : a
    BoreholeFigureOptions.

    ``name_suffix`` : for single-borehole figures (a plan made with
    ``per_fig=1``): the files are plot_base + "_NN_<borehole name>", and with
    ``opts.share_depth`` all figures get the depth range of all boreholes
    (unless ``opts.depth_range`` is set). A chunk with several profiles is
    named by its first one."""
    sources, chunks = plan["sources"], plan["chunks"]
    multi = len(sources) > 1
    if name_suffix and opts.share_depth and opts.depth_range is None:
        depths = [p["depth"] for ch in chunks for p in ch]
        if depths:
            opts = replace(opts, depth_range=(
                float(min(np.nanmin(d) for d in depths)),
                float(max(np.nanmax(d) for d in depths))))
    for ic, ch in enumerate(chunks):
        norm, ext = plan["norms"][ic]

        def _stem(base, ic=ic, ch=ch):
            if name_suffix:
                name = "".join(
                    c if (c.isascii() and c.isalnum()) or c in "._-" else "_"
                    for c in str(ch[0]["name"]))
                return f"{base}_{ic + 1:02d}_{name}"
            return base if len(chunks) == 1 else f"{base}_{ic + 1:02d}"

        if multi and plan["layout"] == "combined":
            groups = [(s, [borehole_view(p, s) for p in ch]) for s in sources]
            plot_boreholes(groups, _stem(plot_base), cs, norm, ext, opts)
        elif multi:
            for s in sources:
                base = plot_base if s == "converged" else plot_base + perturbed_suffix
                plot_boreholes(
                    [(s, [borehole_view(p, s) for p in ch])],
                    _stem(base), cs, norm, ext, opts,
                )
        else:
            plot_boreholes([(sources[0], ch)], _stem(plot_base), cs, norm, ext, opts)



# =============================================================================
# Batches of single-model figures (femtic_mod_plot_slice.py / _bh.py)
# =============================================================================
#
# The figure functions are plot_model_slices() and, for the boreholes,
# draw_borehole_figures() (plot_borehole_logs() before 2026-11-26); the
# models come from femtic.resolve_model_files(). The two helpers below only
# make a long batch robust: matplotlib's pdf backend can raise an IndexError
# for an "Indexed" colour space (data-dependent, matplotlib issue #25806), and
# one such figure must not end a run of hundreds.
#
# AI-generated code (Claude Sonnet 5.5, Anthropic) -- review before
# production use.
# =============================================================================


def plot_model_slices_robust(plot_file, *, out=True, **kwargs):
    """plot_model_slices(plot_file=..., **kwargs), surviving the pdf bug.

    A first IndexError on a pdf is retried with ``pdf.compression`` off; if
    that fails too, a png is rendered and converted with Pillow. Other
    formats and other errors are raised as usual. Returns the (closed)
    figure of plot_model_slices(), so it can be added to a catalog with
    append_catalog_page().
    """
    import matplotlib as mpl

    plot_file = str(plot_file)
    try:
        return plot_model_slices(plot_file=plot_file, out=out, **kwargs)
    except IndexError as err:
        if not plot_file.lower().endswith(".pdf"):
            raise
        print(f"    ! pdf save hit matplotlib indexed-colour bug ({err}) - "
              f"retrying {plot_file} with pdf.compression disabled")
    try:
        with mpl.rc_context({"pdf.compression": 0}):
            return plot_model_slices(plot_file=plot_file, out=out, **kwargs)
    except IndexError as err:
        print(f"    ! retry also failed ({err}) - falling back to png -> pdf "
              f"for {plot_file}")
    from PIL import Image

    png = os.path.splitext(plot_file)[0] + "__pdf_fallback.png"
    fig = plot_model_slices(plot_file=png, out=False, **kwargs)
    Image.open(png).convert("RGB").save(
        plot_file, "PDF", resolution=float(kwargs.get("dpi", 200)))
    os.remove(png)
    if out:
        print(f"  plot: saved -> {plot_file}")
    return fig


def single_panel_jobs(slices, *, polylines=None, nrms_annotation=None):
    """Split one multi-panel slice figure into one job per displayed slice.

    Each job holds the keywords that replace those of the multi-panel call of
    plot_model_slices() / plot_model_slices_robust(), so that the loop is::

        for job in single_panel_jobs(kw["slices"],
                                     polylines=kw.get("polylines"),
                                     nrms_annotation=kw.get("nrms_annotation")):
            plot_model_slices_robust(f"{stem}{job['suffix']}.pdf",
                                     **{**kw, **job["kwargs"]})

    Colour limits stay the same on all figures when the other keywords are
    unchanged (automatic limits are taken from the whole model).

    Parameters
    ----------
    slices
        Slice specs as for plot_model_slices(). A spec with ``panel=False``
        gets no figure of its own. Specs with ``overlay`` (e.g. a fault) are
        carried along as hidden slices, so their lines appear on the other
        figures as they do in the multi-panel figure.
    polylines
        ``polylines`` of the multi-panel call, or None. An entry restricted
        by ``panels`` (numbers of the displayed panels) is kept only in the
        figures of those panels.
    nrms_annotation
        ``nrms_annotation`` of the multi-panel call, or None. Its ``panel``
        None annotates every figure; a number annotates only the figure of
        that panel (clipped to the panels present).

    Returns
    -------
    list of dict
        ``suffix`` (``"_01_map"``, ``"_02_ew"``, ...: panel number from 1 and
        slice kind), ``label`` (the suffix without the leading underscore)
        and ``kwargs`` (``slices``, ``polylines``, ``nrms_annotation``,
        ``nrows``, ``ncols``).

    Raises
    ------
    ValueError
        No slice is displayed (every spec has ``panel=False``).

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic).
    """
    specs = list(slices)
    shown = [k for k, sp in enumerate(specs) if not _is_hidden_slice(sp)]
    if not shown:
        raise ValueError(
            "single_panel_jobs: every slice has panel=False -- at least one "
            "slice must be displayed.")

    ann_panel = None
    if nrms_annotation is not None:
        ann_panel = nrms_annotation.get("panel")
        if ann_panel is not None:
            ann_panel = int(ann_panel)
            if ann_panel < 0:
                ann_panel += len(shown)
            ann_panel = min(max(ann_panel, 0), len(shown) - 1)

    jobs = []
    for panel, k in enumerate(shown):
        sub = []
        for i, sp in enumerate(specs):
            if i == k:
                sub.append(sp)
            elif isinstance(sp, dict) and sp.get("overlay"):
                sub.append(dict(sp, panel=False))

        lines = polylines
        if polylines:
            lines = {}
            for name, entry in polylines.items():
                if isinstance(entry, dict) and entry.get("panels") is not None:
                    pn = entry["panels"]
                    pn = (pn,) if isinstance(pn, (int, np.integer)) else pn
                    if panel not in [int(v) for v in pn]:
                        continue
                    entry = {key: val for key, val in entry.items()
                             if key != "panels"}
                lines[name] = entry

        annotation = None
        if nrms_annotation is not None and ann_panel in (None, panel):
            annotation = dict(nrms_annotation, panel=0)

        kind = str(specs[k].get("kind", "map")).lower()
        kind = {"sn": "ns", "we": "ew"}.get(kind, kind)
        label = f"{panel + 1:02d}_{kind}"
        jobs.append(dict(
            suffix=f"_{label}",
            label=label,
            kwargs=dict(slices=sub, polylines=lines,
                        nrms_annotation=annotation, nrows=None, ncols=None),
        ))
    return jobs


def append_catalog_page(pdf, fig, name=""):
    """Add ``fig`` as one page to an open ``PdfPages``; True if written.

    The same IndexError protection as plot_model_slices_robust(): retried
    with ``pdf.compression`` off, and if that fails the page is skipped with
    a message (the single-figure file written before is not affected).
    """
    import matplotlib as mpl

    try:
        pdf.savefig(fig)
        return True
    except IndexError as err:
        print(f"    ! catalog page {name} hit matplotlib indexed-colour bug "
              f"({err}) - retrying with pdf.compression disabled")
    try:
        with mpl.rc_context({"pdf.compression": 0}):
            pdf.savefig(fig)
        return True
    except IndexError as err:
        print(f"    ! catalog page {name} could not be written ({err}) - "
              "skipped in the catalog")
        return False
