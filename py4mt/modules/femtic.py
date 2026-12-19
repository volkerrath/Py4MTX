#!/usr/bin/env python3
"""femtic.py

FEMTIC-specific I/O utilities: reading and writing FEMTIC data files, model
resistivity blocks, mesh files, and conversion to/from NPZ / VTK / NetCDF.

This module covers:

- **Data I/O** — read and modify ``observe.dat`` (MT, VTF, phase tensor),
  including Gaussian perturbation for RTO ensembles (``modify_data``,
  ``modify_data_fcn``).
- **Distortion I/O** — ``read_distortion_file`` decomposes distortion files
  into C and C′ matrices.
- **Resistivity-block model workflow** — 3-step read → NPZ → modify → write
  pipeline (``read_model``, ``insert_model``, ``read_model_to_npz``,
  ``modify_model_npz``, ``write_model_from_npz``).
- **Mesh I/O** — parse FEMTIC ``mesh.dat`` tetrahedral meshes.
- **NPZ ↔ VTK / VTU** — convert NPZ model files for ParaView / PyVista.
- **NPZ ↔ NetCDF / HDF5** — CF-compliant and HDF5 export/import.
- **results_iterX.h5 readers** — read_results_hdf5() and its sub-readers for
  FEMTIC's combined model+data+distortion HDF5 output (Section 6a).
- **CLI interface** — subcommand-style command-line usage for batch conversion.

Roughness / prior-covariance / matrix tools (``get_roughness``,
``make_prior_cov``, ``matrix_reduce``, ``check_sparse_matrix``, etc.) are
canonical in **ensembles.py** and re-exported from here for backward
compatibility (Section 2).  Ensemble generation (``generate_directories``,
``generate_model_ensemble``, sampling helpers) lives exclusively in
``ensembles.py``.

Command-line interface
----------------------
    python femtic.py femtic-to-npz \\
        --mesh mesh.dat \\
        --rho-block resistivity_block_iter0.dat \\
        --out-npz femtic_model.npz

    python femtic.py npz-to-vtk \\
        --npz femtic_model.npz \\
        --out-vtu model.vtu \\
        --out-legacy model.vtk

    python femtic.py npz-to-femtic \\
        --npz femtic_model.npz \\
        --mesh-out mesh_reconstructed.dat \\
        --rho-block-out resistivity_block_iter0_reconstructed.dat

    python femtic.py edi-to-observe \\
        SITE01.edi SITE02.edi \\
        --xy-csv positions.csv \\
        --out observe.dat

All functionality is also available as regular Python functions.

Author: Volker Rath (DIAS)
Created with the help of ChatGPT (GPT-5 Thinking) on 2026-01-02 (UTC)
Modified: 2026-04-11 by Claude Sonnet 4.6 (Anthropic) — Section 2
    (matrix/roughness tools) now imported from ensembles.py rather than
    duplicated; femtic.py restricted to FEMTIC-specific I/O and conversion.
Modified: 2026-04-13 by Claude Sonnet 4.6 (Anthropic) — z-convention
    documentation and consistency fixes across observe.dat interfaces;
    added edi_list_to_observe_dat() and edi-to-observe CLI subcommand.
Modified: 2026-05-23 by Claude Sonnet 4.6 (Anthropic) — added model-local
    coordinate helpers: utm_to_model(), latlon_to_model(), parse_pos_crs(),
    resolve_pos_x(), resolve_pos_y(), resolve_pos_point(),
    resolve_slice_positions(); delegates geographic conversions to util.py.
Modified: 2026-05-24 by Claude Sonnet 4.6 (Anthropic) — added Section 6b:
    read_site_position(), read_site_dat(), estimate_utm_origin(),
    _point_in_tet(), extract_borehole_log(); moved from femtic_mod_plot.py.
Modified: 2026-05-28 by Claude Sonnet 4.6 (Anthropic) — fixed insert_model:
    template is now read fully into memory before the output file is opened,
    so in-place rewrites (template == model_file, e.g. referencemodel.dat)
    no longer truncate the template before it can be parsed.
Modified: 2026-06-08 by Claude Sonnet 4.6 (Anthropic) — promoted three
    geometry helpers from femtic_mod_edit.py into the mesh/geometry section:
    tet_volumes() (vectorised tetrahedral volume via scalar triple product),
    build_region_geometry() (volume-weighted centroids + volumes per free
    region), and brick_mask() (rotated rectangular prism containment test,
    parallel to ellipsoid_mask() with the same convention/keyword-only
    signature).
Modified: 2026-06-19 by Claude Sonnet 4.6 (Anthropic) — added
    resolve_pos_two_point_profile() helper and kind="profile" branch in
    resolve_slice_positions(): a vertical fence section is defined by two
    geographic/UTM/model-local endpoint positions; strike is derived
    automatically and the spec is converted to kind="plane" with dip=90.
Modified: 2026-06-10 by Claude Sonnet 4.6 (Anthropic) — added two summary
    helpers: summarise_model_file() counts air / ocean / other-fixed /
    parameter elements in a resistivity_block_iterXX.dat, reusing the
    existing _parse_region_line / _infer_ocean_present infrastructure;
    _print_model_summary() formats the table.  summarise_observe_dat()
    reports sites / frequencies / data-vector size per obs-type block from
    an observe.dat (accepts path or pre-parsed dict); _print_observe_summary()
    formats the table.  Both functions are also exposed as standalone CLI
    scripts: femtic_summarize_model_cells.py and
    femtic_summarize_observe_dat.py.
Modified: 2026-07-17 by Claude Sonnet 5 (Anthropic) — migrated from legacy
    scipy.sparse matrix classes to the array-equivalent API: removed unused
    isspmatrix import (issparse covers both matrix and array sparse types),
    and updated the scipy.sparse.spmatrix type hint to scipy.sparse.sparray
    in sample_precision_gaussian_gmrf(). No functional change; module
    already used csr_array/csc_array/coo_array internally.
Modified: 2026-09-08 by Claude Sonnet 5 (Anthropic) — added two functions
    supporting ensemble-level sensitivity diagnostics (mitigating the
    "low ensemble spread means well-resolved OR null-space" ambiguity in
    RTO/GST ensembles): read_h5_sensitivity() reads or derives a
    per-free-parameter cumulative sensitivity vector from a (schema-
    provisional) model_iterX.h5 file, either from a precomputed dataset
    or by summing |Jacobian| columns (optionally error-weighted), cf.
    Christiansen & Auken (2012), Geophysics 77, WB171,
    doi:10.1190/geo2011-0393.1; collect_forward_response() flattens one
    ensemble member's calculated ("cal") forward response across MT/VTF/
    PT result_XXX.txt files into a single vector, for building a
    per-member forward-response ensemble used by the "SimRC" ensemble-
    native sensitivity measure of Bobe, Keller & Van De Vijver (2021),
    Geophysical Prospecting, doi:10.1111/1365-2478.13068. Both consumed
    by femtic_ens_post.py's new COMPUTE_SENS/COMPUTE_SIMRC pipeline; see
    femtic_ens_post_readme.md.
Modified: 2026-09-11 by Claude Sonnet 5 (Anthropic) — added
    convert_resistivity_block_to_anisotropic(), a helper that converts a
    v4 (isotropic-only) resistivity_block_iterX.dat into v5 (anisotropic)
    format for use with anisotropy-capable FEMTIC builds. By default every
    region is re-written as v5 aniso_type 0 (isotropic) with the same
    resistivity, so the file is a pure format upgrade; optionally, selected
    region indices can be marked transverse-isotropic (type 1) or generally
    anisotropic (type 2) with caller-supplied rhoYY/rhoZZ ratios, rotation
    angles, and fix flags. Reuses the existing _parse_region_line_v4 /
    _format_region_line_v5 / _ANISO_* infrastructure (see the 2026-06-22
    changelog entry). Also exposed as CLI subcommand
    "iso-to-aniso-block". This code is AI-generated (Claude, Anthropic) and
    should be reviewed before production use.

    IMPORTANT CAVEAT: the anisotropic region-line layout below was
    reverse-engineered from the two example files and the manual slides
    shipped in FemticAniso.zip (Manual_Of_FEMTIC_Anisotropic.pdf), not from
    FEMTIC's own source code. Please double-check the written file against
    a fresh FEMTIC-anisotropic run (or against the Anisotropic/ example)
    before trusting it in production.
Modified: 2026-09-13 by Claude Sonnet 5 (Anthropic) — added Section 6a:
    read_results_model(), read_results_data(), read_results_distortion(),
    and the umbrella read_results_hdf5(), reading FEMTIC's new
    results_iterX.h5 (the C++ HDF5 output extension now merges the former
    model_iterX.h5 + data_iterX.h5 pair into one file, as sibling /model,
    /data, /distortion groups; /data rows also gained cal_re/cal_im
    calculated-response fields alongside the existing observed re_val/
    im_val/re_err/im_err). All four readers transparently fall back to the
    older, standalone model_iterX.h5/data_iterX.h5 layout (root-level
    content, no /distortion) when pointed at a pre-2026-09-13 file, EXCEPT
    that read_results_data(decode_labels=True) (the default) raises
    KeyError on such a file, since cal_re/cal_im cannot be reconstructed
    after the fact -- pass decode_labels=False for observed-data-only
    access to old files. This closes the "HDF5 archive schema
    compatibility with FEMTIC v5" open item read_h5_sensitivity()'s
    2026-09-08 entry pointed at: that function's schema was provisional
    because no writer existed yet; it now defaults to the settled
    /model/sensitivity/raw (or .../volume_normalised) location in
    results_iterX.h5 for the precomputed path, tried automatically even
    with group=None, and to jacobian.h5's real dataset name /data_errors
    (previously the placeholder "data_error", singular, which never
    matched any real file) for the derived-from-Jacobian fallback path.
    Tested against a minimal in-memory h5py-API mock (h5py itself was not
    installable in the environment this was authored in), covering: the
    new combined-file schema end-to-end; both legacy fallback shapes,
    including the case that actually needed the isinstance(..., h5py.Group)
    guard in _h5_find_group -- a legacy data_iterX.h5 has a top-level
    DATASET literally named "data" (not a group), which would otherwise be
    silently mis-detected as the new schema and fail confusingly several
    lines later; the decode_labels=True KeyError on old files; and
    read_h5_sensitivity()'s new automatic model/sensitivity fallback plus
    the jacobian.h5 path with error weighting. Not yet re-verified against
    a real FEMTIC-written file on disk -- run
    inspect_file()-style spot checks (or just read_results_hdf5() itself,
    since it prints a one-line summary of everything it found) against an
    actual run's output as a final check.
Modified: 2026-10-11 by Claude Sonnet 5.5 (Anthropic) -- read_femtic_mesh()
    is now the package's only mesh reader (femtic_viz.py's own copy was
    removed; it wraps this one). New optional x/y column swap: parameter
    ``swap_xy`` (None = module default ``MESH_SWAP_XY``, False), for meshes
    stored as x = northing, y = easting. Element lines now need only >= 5
    columns (id + 4 node ids), as the removed viz reader allowed.
    AI-generated code -- review before production use.
Modified: 2026-10-22 by Claude Sonnet 5.5 (Anthropic) -- observe.dat I/O
    now accepts the station-line layouts that FEMTIC uses with
    ``OWNER_ELEMENT -1`` / ``ELEC_FIELD -1`` in control.dat, including the
    dummy-VTF layout written by femtic_add_dummy_vtf.py
    (``ID  H-ID  owner  X  Y``, dummy stations with 0 frequencies).
    edi_list_to_observe_dat() (and the edi-to-observe CLI subcommand) now
    writes that FEMTIC station line (``ID H-ID [owner] [E-type] X_km
    Y_km``, IDs 1..N, positions converted m -> km) by default, instead of
    ``name x y z``; new keywords ``header_layout`` ("legacy" restores the old
    line), ``dummy_vtf``, ``site_type``, ``dummy_id_offset``, ``owner_type``,
    ``elec_type``, ``id_map_file``; returns the list of sites written; the
    block header counts the sites actually written (it counted all input
    sites before).
    Station lines of 4, 5 or 6 tokens are parsed by the new
    _parse_site_header_tokens(); read_observe_dat() gained the keyword
    arguments ``site_header_layout``, ``owner_column``, ``elec_column``
    (all default to automatic detection) and stores the parsed fields in
    ``site["header"]``. Header lines are still written back verbatim, so
    modify_data() / write_observe_dat() keep the extra columns.
    _site_header_to_meta() no longer mistakes H-ID / X / Y of a FEMTIC
    station line for x / y / z. write_observe_dat() only checks the sign of
    z for the legacy ``name x y z`` layout. read_site_position() no longer
    returns the owner type as x. Zero-frequency stations are accepted
    everywhere; observe_to_site_viz_list() skips them by default
    (``skip_empty``). Block keywords APP_RES_AND_PHS and HTF are still not
    supported but now give a clear error message.
    AI-generated code -- review before production use.
Modified: 2026-11-08 by Claude Sonnet 5.5 (Anthropic) -- new Section 6c,
    "Ensemble results, reference model and borehole sampling", moved here
    from femtic_ens_post.py when that script was split into a computing
    script (femtic_ens_post.py) and plotting scripts
    (femtic_ens_plot_slices.py / _bh.py, and the nRMS histogram, now method
    "nrms" of femtic_data_misfit.py). None of it reads
    module-level user settings; the former MOD_* globals are arguments.
    Results file: read_ensemble_results(), ensemble_stat_map(),
    resolve_results_template(), read_nrms_table(), write_nrms_table().
    Slice helpers: km_to_m(), lim_km_to_m(), slices_km_to_m(),
    plane_spec_km_to_m(), parse_alpha_source(), alpha_from_condition(),
    write_alpha_block(), resolve_origin_and_sites(), class ReferenceModel,
    roi_free_mask(), constants STATS_AIR_RHO / STATS_OCEAN_RHO /
    STATS_AIR_LOG10_THRESH. Boreholes: class BoreholeMesh,
    expand_site_templates(), sample_boreholes() and the borehole_*()
    helpers, heat_scale_defaults() / _check() / _read() / _write() /
    _init() (JSON colour-scale files, same format as before). Directory
    scan report: build_scan_report() / append_scan_report() (identical copies
    used to live in femtic_ens_post.py and femtic_ens_repair.py). Behaviour is
    unchanged apart from: the scale-file readers raise ValueError /
    FileNotFoundError instead of calling sys.exit().
    AI-generated code -- review before production use.
Modified: 2026-11-08 by Claude Sonnet 5.5 (Anthropic) -- Section 6c gained
    resolve_model_files(): turns "a block file, a list, a glob, or run
    directories + an iteration selector" into a list of models (file,
    label, iteration, nRMS from femtic.cnv). Used by femtic_mod_plot_slice.py
    and femtic_mod_plot_bh.py for batches of single-model figures. Nothing
    else changed. AI-generated code -- review before production use.
Modified: 2026-11-09 by Claude Sonnet 5.5 (Anthropic) -- plane_spec_km_to_m():
    the plane `point` may now be CRS-tagged, ([lon, lat, z], "latlon"),
    ([E, N, z], "utm") or ([x, y, z], "model") (new helper
    plane_point_km_to_m(); new keyword arguments zone / northern /
    origin_E / origin_N); an optional spec `ylim` (down-dip range of a
    dipping plane, km) is converted too, and the default along-strike
    range is still only derived for dip = 90 (the dipping-plane extent is
    computed in femtic_viz.plot_model_slices). Untagged points and all
    other behaviour unchanged. AI-generated code -- review before
    production use.
Modified: 2026-11-11 by Claude Sonnet 5.5 (Anthropic) -- new
    polylines_km_to_m() (next to slices_km_to_m / plane_spec_km_to_m):
    converts the MOD_POLYLINES dict of the km scripts (femtic_ens_plot_
    slices.py) to the metre dict that femtic_viz.plot_model_slices(
    polylines=...) takes. Nothing else changed. AI-generated code --
    review before production use.
Modified: 2026-11-11b by Claude Sonnet 5.5 (Anthropic) -- one way to find
    and read the convergence file: CNV_DEFAULT_NAMES (the candidate names,
    default ["femtic.cnv", "FEMTIC-DABIC.cnv"]), cnv_names(),
    find_cnv_file() (first existing candidate, then the same names
    case-insensitively; None if there is none) and read_cnv_last() (last
    row by column name). resolve_cnv_path(), read_cnv(), get_nrms() and
    resolve_model_files() now take the whole list when no name is given
    (before: "femtic.cnv" only) and a directory without any of the files
    gives a FileNotFoundError that names the candidates. A single name
    still works as before. AI-generated code -- review before production
    use.
Modified: 2026-11-11c by Claude Sonnet 5.5 (Anthropic) -- new
    select_ensemble_source(res, source): applies the setting
    ENS_MODEL_SOURCE ("auto" | "converged" | "perturbed" | "both") of the
    stand-alone borehole scripts to the dict of read_ensemble_results()
    (new constant ENS_MODEL_SOURCES). "auto" returns the dict unchanged.
    AI-generated code -- review before production use.
Modified: 2026-11-12 by Claude Sonnet 5.5 (Anthropic) -- dipping plane
    from two surface points (a fault). resolve_pos_two_point_profile()
    takes a new keyword `dip` (default 90 = vertical fence, output
    unchanged). With 0 < dip < 180 (dip != 90) the two end points define
    a DIPPING plane: strike = azimuth p1 -> p2, point = midpoint at depth
    z_top, dips towards strike + 90 (to the right of p1 -> p2; a dip of
    180 - d dips d degrees to the left), and the spec carries the
    down-dip range `ylim` = [0, (z_bot - z_top) / sin(dip)] instead of
    `zlim`. resolve_slice_positions() passes the `dip` key of a
    kind="profile" spec on (it was ignored before; default 90 = as
    before) and prints the dip direction in verbose mode. Nothing else
    changed. AI-generated code -- review before production use.
Modified: 2026-11-15 by Claude Sonnet 5.5 (Anthropic) -- new
    read_h5_block_volumes(h5_path): volume of every resistivity block,
    computed from the mesh stored in results_iterX.h5 (/model/mesh/
    node_coords, /model/mesh/elem_nodes, /model/element_block_map) with
    tet_volumes(); returned in the entry order of the /model/sensitivity/*
    datasets, so it can be mapped to the free parameters exactly like a
    sensitivity vector (femtic_ens_post.py _sens_to_free()). When both
    sensitivity datasets are present, raw / volume_normalised is compared
    with the mesh volumes as a consistency check (max. relative deviation
    and median ratio are returned and printed; a constant factor would
    point to a unit difference). Used by femtic_ens_post.py to store the
    cell volumes (<P>_cell_volume). No existing function changed.
    Tested only against an in-memory h5py stand-in (h5py is not installed
    where this was written). AI-generated code -- review before
    production use.
Modified: 2026-11-15 (b) by Claude Sonnet 5.5 (Anthropic) -- choice
    between the raw and the volume-normalised sensitivity on the plotting
    side. New: SENS_KIND_SUFFIX / SENS_KIND_SPELLING / SENS_KIND_DEFAULT_BOTH,
    normalise_sens_kind(), strip_sens_suffix(), resolve_sens_stat() (turns
    a sens_* name into the stored key for the wanted kind; a kind the file
    does not hold gives no key and a message). read_ensemble_results()
    additionally returns sens_kinds and sens_suffixes (the
    <P>_sensitivity_kinds / <P>_sensitivity_key_suffixes keys written by
    femtic_ens_post.py since 2026-11-15; None for older files);
    ensemble_stat_map() names the kind in the description of a suffixed
    sens_* key. Nothing else changed; for a results file with one kind or
    without the new keys all return values are as before. Tested on
    synthetic results only. AI-generated code -- review before production
    use.
Modified: 2026-11-15 (c) by Claude Sonnet 5.5 (Anthropic) -- the
    sensitivity statistics of femtic_ens_post.py are now stored as
    sens_mean / _median / _min / _max / _std (log10 of the statistic divided
    by its own max) and sens_cv (linear), no longer in the "_na" / "_an"
    versions. read_ensemble_results() returns sens_ranges (kind -> {stat:
    (min, max)}: the native ranges that femtic_ens_post.py stores as
    <P>_sensitivity_native_range / _range_stats; None for older files).
    resolve_sens_stat() reads a name of the dropped "_an" set as the plain
    statistic of a new file, and a new name of an OLD file from its "_an"
    key, each with a note; "_na" names give None and a note; choosing the
    kind no longer returns a note. New constant SENS_STAT_NAMES. Nothing
    else changed. Tested on synthetic results only. AI-generated code --
    review before production use.
Modified: 2026-11-15 (d), (e) by Claude Sonnet 5.5 (Anthropic) -- documentation
    only: the keys ``limit_km`` / ``alpha_outside`` / ``fade_km`` of a
    ``kind="profile"`` entry (fault limited to the stretch between its
    defining points, with a linear fade of the opacity outside it; handled by
    femtic_viz.py of the same date) pass through resolve_slice_positions()
    like every other key; docstrings say so. No code change.
Modified: 2026-11-15 (f) by Claude Sonnet 5.5 (Anthropic) -- new
    markers_km_to_m() (next to polylines_km_to_m): converts the MOD_MAP_
    MARKERS list of the km scripts (femtic_ens_plot_slices.py) to the metre
    list femtic_viz.plot_model_slices(map_markers=...) takes: the entry keys
    `depth`, `depth_err` and `max_dist` are km there (the entry keys
    `latlon`, `marker`, ... pass through). Nothing else changed. AI-generated
    code -- review before production use.
Modified: 2026-11-15 (g) by Claude Sonnet 5.5 (Anthropic) -- the difference
    to the prior model written by femtic_ens_post.py (<P>_diff_prior,
    <P>_prior, <P>_diff_prior_info): read_ensemble_results() returns it as
    res["diff_prior"], res["prior"], res["diff_prior_info"] (None for older
    files), ensemble_stat_map() offers the plot names "diff_prior" (signed)
    and "abs_diff_prior" (its absolute value), select_ensemble_source() drops
    it when the perturbed models alone are drawn. Nothing else changed.
    AI-generated code -- review before production use.
Modified: 2026-11-20 by Claude Sonnet 5.5 (Anthropic) -- two BUG FIXES in
    edi_list_to_observe_dat() (errors in observe.dat): (1) for site dicts with
    err_kind="var" (the default of data_proc.load_edi) the impedance
    variances were scaled to SI with the unit factor c = mu0*1e3 instead of
    c**2, so the standard deviations were too large by 1/sqrt(c) = 28.2 (the
    "std" case was correct); (2) real-valued Z_err was cast to complex, so the
    errors of Im(Z) were written as 0 (now the same std is used for Re and Im,
    as _edi_Z_to_observe_row documents). Files written by earlier versions
    from real-valued errors have zero Im errors, and var-kind ones errors 28.2
    times too large: rewrite them. Nothing else changed. AI-generated code --
    review before production use.
Modified: 2026-11-20 (b) by Claude Sonnet 5.5 (Anthropic) -- edi_list_to_observe_dat():
    new keywords invalid ("drop" = as before, a frequency with a non-finite
    value or error is left out; "mark" = the bad component stays with a
    negative error, invalid_se = -1.0, which FEMTIC treats as "not used", so
    the valid components of that frequency are kept) and invalid_se; non-finite
    errors now also drop the frequency (nan cannot be read by FEMTIC); the
    returned dicts have n_dropped and n_marked; invalid_sentinel (default 1e30): values of Z / Z_err above it (the 1e32 marker of data_proc.save_edi, kept by load_edi with drop_invalid_periods=False) count as invalid - before they were written as huge valid data; summarise_observe_dat() reports n_data_used (errors > 0). _bootstrap_mt_derived() and
    _mt_rhoa_phase_from_Z() no longer pass a negative or non-finite error as
    scale to numpy (read_observe_dat / observe_to_site_viz_list raised on files
    with negative errors). AI-generated code -- review before production use.
Modified: 2026-11-22 (b) by Claude Sonnet 5.5 (Anthropic) -- new
    npz_inventory(path) (key, shape, dtype of every array of an .npz, read from
    the headers, no data loaded), results_key_doc(name) (what a key of the
    results file of femtic_ens_post.py holds), results_contents_md(path)
    (that list as a Markdown section) and append_results_contents(path,
    summary_path, script_file) (appends it to the parameter summary, like
    append_scan_report). Used by the scripts that write or read a results .npz
    to list its contents in their <script>_summary.md. No existing function
    changed. Tested on synthetic files. AI-generated code -- review before
    production use.
Modified: 2026-11-22 by Claude Sonnet 5.5 (Anthropic) -- the spread of the
    iter0 models and its ratio to the converged spread written by
    femtic_ens_post.py (<P>_qdiff0_<lo>_<hi>, <P>_qratio_<lo>_<hi>,
    <P>_qratio_info): read_ensemble_results() returns them as
    res["qiter0"] (key -> (n_free,), e.g. "qdiff0_15_9_84_1",
    "qratio_15_9_84_1"; {} for older files) and res["qiter0_info"] (str or
    None), ensemble_stat_map() offers them under those names (also as the
    name in MOD_ALPHA_SOURCE), select_ensemble_source() drops them when the
    perturbed models alone are drawn. res["qdiff"] is unchanged (only the
    converged "qdiff_*" keys). Nothing else changed. Tested on synthetic
    results only. AI-generated code -- review before production use.
Modified: 2026-11-26 by Claude Sonnet 5.5 (Anthropic) -- for the several-runs
    form of the femtic_mod_plot_*.py scripts: resolve_model_files() takes
    base_dir (start of relative entries) and results_iterN.h5 files (they
    stand for resistivity_block_iterN.dat of the same directory), takes the
    run label from the absolute directory (a run given as "." was labelled
    "."), lists a block file reached twice only once and no longer repeats a
    label that another run already has. New anchor_path(), find_run_file()
    and model_output_stem(). For femtic_mod_plot_bh.py: new
    sample_model_boreholes() (one model through sample_boreholes()) and
    model_style_keys(). No other function changed. Tested on synthetic
    files only. AI-generated code -- review before production use.
Modified: 2026-11-26 (b) by Claude Sonnet 5.5 (Anthropic) -- Script settings
    in km, the library API stays in metres: new KM_LIMIT, KM_LIMIT_RANGE,
    UTM_KM_LIMITS, class KmUnitError, check_km(), utm_km_to_m(),
    pos_km_to_m(). km_to_m() / lim_km_to_m() refuse values that look like
    metres; slices_km_to_m() now converts UTM positions, point / p1 / p2,
    z_top / z_bot and per-panel xlim / ylim / zlim; plane_point_km_to_m() /
    plane_spec_km_to_m(), polylines_km_to_m() and borehole_resolve_xy() take
    UTM in km; expand_site_templates() returns UTM km; sample_boreholes()
    does not skip a borehole given in metres but raises. Needs the scripts
    of the same date. Tested on synthetic files only. AI-generated; review
    before production use.
Modified: 2026-11-29 by Claude Sonnet 5.5 (Anthropic) -- The geographic CRS
    tags now mean what they say: "latlon" = [lat, lon], new tag "lonlat" =
    [lon, lat]. BREAKING: p1 / p2, plane point, polyline points and
    calibration-site coords tagged "latlon" were read as [lon, lat] before;
    such settings must now be tagged "lonlat" (or be reordered). Single
    values (x0, y0, borehole x / y) accept both tags, meaning unchanged.
    Tagged positions further than 30 deg of longitude from the central
    meridian of the survey's UTM zone raise ValueError (usually lat / lon
    exchanged). Changed: resolve_pos_x(), resolve_pos_y(),
    resolve_pos_point(), estimate_utm_origin(), pos_km_to_m(),
    plane_point_km_to_m(), polylines_km_to_m(), borehole_resolve_xy() and
    docstrings. latlon_to_model(lat, lon, ...) is unchanged. Needs util.py
    and femtic_viz.py of the same date. Tested on synthetic files only.
    AI-generated; review before production use.
Modified: 2026-12-02 by Claude Sonnet 5.5 (Anthropic) -- new borehole draw
    key "isolines" in the MOD_BH "what" list: the density of the ensemble
    (the histogram of the "heatmap") drawn as isolines instead of, or on top
    of, the colour image. It uses the same histogram, so "heat_bins" and the
    bin edges of the heat-map colour scale file apply to it as well, and
    the .npz holds the same heat_<name> / heat_edges_<name> arrays.
    Changed: BOREHOLE_DENSITY_KEYS (new), borehole_expand_what(),
    borehole_second_source(), borehole_npz_entry() (new keyword
    density_keys; the header "keys" list names the density items that were
    drawn), sample_boreholes() (the histogram is computed for either key,
    a failed histogram drops both), heat_scale_init() docstring. Without
    "isolines" in "what" nothing changes. Needs femtic_viz.py of the same
    date. Tested on synthetic data only. AI-generated; review before
    production use.
Modified: 2026-12-02 (b) by Claude Sonnet 5.5 (Anthropic) -- the log(pdf)
    density plot. heat_scale_check() / heat_scale_defaults() accept the
    colour-scale norm "pdf" (fraction per unit log10 rho; a display option,
    the .npz still holds the fractions). sample_boreholes(): optional
    log-spaced levels below z_top with the entry keys "per_decade" (int
    levels per decade) and "z_first" (km, default 0.0001) instead of the
    fixed dz; the profile dicts carry depth_top (m) for the logarithmic
    depth axis of femtic_viz (depth_scale = "log"). Entries without
    "per_decade" sample as before. Needs femtic_viz.py of the same date.
    Tested on synthetic data only. AI-generated; review before production
    use.
Modified: 2026-12-02 (c) by Claude Sonnet 5.5 (Anthropic) -- colour-scale
    norm "count" (members per bin) for the borehole heat map.
    heat_scale_check() / heat_scale_defaults() accept it; the profile dicts
    of sample_boreholes() and the "pert" dict of borehole_second_source()
    carry the new key n_ens (number of members of the histogram; None
    without one), from which femtic_viz.heat_display() makes the counts
    (fraction x n_ens). The .npz still holds the fractions. Other norms and
    the profile arrays are unchanged. Needs femtic_viz.py of the same date.
    Tested on synthetic data only. AI-generated; review before production
    use.
Modified: 2026-12-04 by Claude Sonnet 5.5 (Anthropic) -- the initial models
    and the reference model written by femtic_ens_post.py (ENS_MODEL_SOURCE
    as a list, e.g. ["all"]): read_ensemble_results() returns them as
    res["initial"] (members x free parameters, row for row as res["ens"]),
    res["reference"] (free parameters), res["initial_file"],
    res["reference_file"] and res["stored_models"] (None / [model_source]
    for older files); res["model_source"] may now also be "initial".
    results_key_doc() / RESULTS_KEY_DOC describe the new keys
    (<P>_ens_initial, <P>_initial_file_name, <P>_reference,
    <P>_reference_file_name, <P>_stored_models); the directory scan report
    knows the status "no_initial_file". select_ensemble_source() keeps
    "initial" and "reference" when the perturbed models are drawn alone and
    names the held models in its error message. Nothing else changed.
    Tested on synthetic results only. AI-generated; review before
    production use.
Modified: 2026-12-04 (b) by Claude Sonnet 5.5 (Anthropic) -- blanking /
    fading (MOD_ALPHA_SOURCE) by several conditions: parse_alpha_expression()
    reads comparisons "<name> <op> <value>" combined with and / or (and
    binds tighter, parentheses, "&" "|" accepted); alpha_expression_names(),
    alpha_from_expression() (and = smaller alpha, or = larger, per condition
    via alpha_from_condition; MOD_ALPHA_FADE_WIDTH may be a dict
    {name: width, "default": width}) and format_alpha_expression() are new.
    parse_alpha_source() and alpha_from_condition() are unchanged; a single
    comparison gives the same alpha as before (checked bit for bit).
    Tested on synthetic arrays only. AI-generated; review before production
    use.
Modified: 2026-12-12 by Claude Sonnet 5.5 (Anthropic) -- radius average /
    median around a borehole. New BoreholeMesh.locate_many(),
    borehole_disc_points(), borehole_disc_stats(), BOREHOLE_RADIUS_KEYS
    ("rad_avg", "rad_med"). sample_boreholes() and sample_model_boreholes():
    new keywords radius_km (default None = off), radius_stat, radius_points,
    radius_min_frac; per-entry keys "radius" and "radius_stat". The disc is
    horizontal (same model-datum depth), sampled area-uniformly; air and
    outside-mesh points are left out; for an ensemble the statistic over the
    disc is taken member by member first. Without a radius the results are
    unchanged. Needs femtic_viz.py of the same date. Tested on synthetic data
    only. AI-generated; review before production use.
Modified: 2026-12-15 by Claude Sonnet 5.5 (Anthropic) -- modify_data(): new
    keywords err_floor, err_ceil and err_limit_ref: lower and upper limit of
    the errors written to observe.dat (after the reset from `errors`, before
    the perturbation; same [MT, VTF, PT] layout as `errors`). MT limits are
    fractions of sqrt(|Zxy|*|Zyx|) of the same site and frequency
    (err_limit_ref="offdiag", default) or ohm ("abs"); VTF and PT limits are
    absolute. Errors <= 0 or not finite (data FEMTIC does not use) are never
    changed. New helpers _spec_slot, _err_limit_array, _pair_limits. Without
    the keywords the results are unchanged. Tested on synthetic observe.dat
    files only. AI-generated; review before production use.
"""
from __future__ import annotations

import os
import re
import sys
import time
import json
import datetime
from pathlib import Path
from typing import (
    Callable,
    Optional,
    Sequence,
    Tuple,
    Dict,
    Literal,
    Any,
    TYPE_CHECKING,
)
from numpy.typing import ArrayLike

import math
import numpy as np
import scipy
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg

from numpy.random import Generator, default_rng
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator, cg, eigsh, bicgstab, spilu

# Optional but kept for compatibility with earlier versions
import joblib  # noqa: F401

def read_distortion_file(path=None):
    """

    Returns site IDs and 2×2 matrices for each site.

    Parameters
    ----------
    path : string
        FEMTIV distortion file

    Returns
    -------
    nsites : TYPE
        DESCRIPTION.
    data : TYPE
        DESCRIPTION.

    """
    """
    Return site IDs and 2×2 matrices for each site.
    """
    lines = Path(path).read_text().strip().splitlines()
    # nsites = int(lines[0].strip())
    data = []
    sites = []
    for line in lines[1:]:
        parts = line.split()
        sites.append(int(parts[0]))
        c00, c01, c10, c11 = map(float, parts[1:5])
        M = np.array([[c00, c01], [c10, c11]], dtype=float)
        data.append(M)
    data = np.asarray(data)

    c_dash=[]
    c = []
    for s in np.arange(np.shape(data)[0]):
        c_dash.append(data[s,:])
        c.append(data[s,:] + np.identity(2))

    c = np.asarray(c)
    c_dash = np.asarray(c_dash)
    # print(np.shape(c))
    # print(type(c))
    return c, c_dash

#: Canonical femtic.cnv column names, matched against each header token
#: via a case-insensitive **substring** test rather than an exact string
#: match. FEMTIC's own header spelling/casing is not guaranteed to stay
#: fixed across versions (e.g. "Roughness" could just as well appear as
#: "roughness", "Rough", or similar in some future release) -- matching
#: on a short, lower-case substring of the canonical name is robust to
#: that, in the same way the original name/position-independent design
#: of read_cnv() was robust to the Beta/Distortion columns coming and
#: going. Order matters only in that no pattern below may be a substring
#: of a different pattern's own canonical token; first match wins.
_CNV_CANONICAL_PATTERNS = [
    ("iter",        "Iter"),
    ("retrial",     "Retrial"),
    ("alpha",       "Alpha"),
    ("beta",        "Beta"),
    ("damp",        "Damp"),
    ("rough",       "Roughness"),
    ("distort",     "Distortion"),
    ("misfit",      "Misfit"),
    ("rms",         "RMS"),
    ("obj",         "ObjFunc"),
    ("lmdcg",       "LmdCG"),
    ("crossgra",    "CrossGra"),
    ("mupdatemean", "MupdateMean"),
    ("abic",        "ABIC"),
]


def _cnv_canonical_name(token: str) -> str:
    """Map one femtic.cnv header token to its canonical column name via a
    case-insensitive substring match against ``_CNV_CANONICAL_PATTERNS``
    (e.g. a token containing "rough", any case, -> "Roughness"). Tokens
    that don't match any known pattern are returned verbatim (trailing
    ``#`` stripped) so unrecognised/future columns are still captured
    rather than silently dropped.
    """
    raw = token.rstrip("#")
    low = raw.lower()
    for pattern, canonical in _CNV_CANONICAL_PATTERNS:
        if pattern in low:
            return canonical
    return raw


#: Candidate names of the FEMTIC convergence file, in order of preference.
#: All readers (read_cnv, get_nrms, read_cnv_last, resolve_cnv_path,
#: find_cnv_file, resolve_model_files) use this list when they are not given
#: a name of their own; the scripts' CNV_FILE setting takes the same forms
#: (one name or a list of names).
CNV_DEFAULT_NAMES = ("femtic.cnv", "FEMTIC-DABIC.cnv")
#: First of CNV_DEFAULT_NAMES (kept for older callers).
CNV_DEFAULT_NAME = CNV_DEFAULT_NAMES[0]


def cnv_names(names=None) -> list:
    """Normalise a convergence-file name setting to a list of names.

    ``None`` (or nothing usable) -> ``list(CNV_DEFAULT_NAMES)``; one name
    (str or path) -> ``[name]``; a list/tuple of names -> that list with
    empty entries and repeated names removed, order kept.
    """
    if names is None:
        return list(CNV_DEFAULT_NAMES)
    if isinstance(names, (str, os.PathLike)):
        seq = [names]
    else:
        seq = list(names)
    out = []
    for n in seq:
        n = os.fspath(n)
        if n and n not in out:
            out.append(n)
    return out or list(CNV_DEFAULT_NAMES)


def find_cnv_file(directory, names=None):
    """Return the convergence file of ``directory`` as a ``Path``, or None.

    ``names`` is one name or a list of candidate names (default
    :data:`CNV_DEFAULT_NAMES`). The candidates are tried in the order given;
    the first one that exists wins. If none exists under its exact name, the
    same names are tried again ignoring the case of the letters (so
    ``FEMTIC.CNV`` is found for ``femtic.cnv``); this second pass applies to
    plain file names only. A name with a directory part is taken relative to
    ``directory`` (an absolute name is used as it is).
    """
    directory = Path(directory)
    cands = cnv_names(names)
    for n in cands:
        p = directory / n
        if p.is_file():
            return p
    try:
        listing = {}
        for e in sorted(os.scandir(directory), key=lambda x: x.name):
            if e.is_file():
                listing.setdefault(e.name.lower(), e.name)
    except OSError:
        return None
    for n in cands:
        if os.sep in n or (os.altsep and os.altsep in n):
            continue
        hit = listing.get(n.lower())
        if hit is not None:
            return directory / hit
    return None


def resolve_cnv_path(directory, filename=None):
    """Return the path of the convergence file inside ``directory``.

    ``filename`` is a single file name or a list/tuple of candidate names
    (default :data:`CNV_DEFAULT_NAMES`); see :func:`find_cnv_file` for how
    they are tried. If none exists, the path built from the first candidate
    is returned (so the caller gets a meaningful FileNotFoundError).
    """
    found = find_cnv_file(directory, filename)
    if found is not None:
        return found
    return Path(directory) / cnv_names(filename)[0]


def read_cnv(source, *, columnar: bool = False,
             filename=None) -> dict:
    """Read a FEMTIC convergence file (default ``femtic.cnv``) using its own header
    row to determine column positions.

    FEMTIC's ``.cnv`` column layout is not fixed: the ``Beta``/``Distortion``
    (and, in ABIC/cross-gradient runs, ``LmdCG``/``CrossGra``/
    ``MupdateMean``/``ABIC``) columns only appear depending on run options,
    shifting every column after them -- independent of the FEMTIC version
    number. Parsing by name off the file's own header row (e.g.
    ``Iter#  Retrial#  Alpha  Beta  Damp  Roughness  Distortion  Misfit  RMS
    ObjFunc``) is robust to that, and to any future column additions,
    without needing a version/feature switch at all.

    Header tokens are matched to canonical column names (``"Iter"``,
    ``"Roughness"``, ``"RMS"``, ...) case-insensitively via a short
    substring of each canonical name (see ``_CNV_CANONICAL_PATTERNS``,
    e.g. ``"rough"`` for ``"Roughness"``, ``"rms"`` for ``"RMS"``) rather
    than an exact, case-sensitive match against one hardcoded spelling --
    so a header written with different capitalisation, or a column named
    e.g. "Rough" instead of "Roughness", still resolves to the same
    canonical key every caller relies on (``row["RMS"]``,
    ``row["Roughness"]``, ...). Header-row *detection* itself uses the
    same substring test against "iter" and "rms" (both required, either
    case), rather than requiring the literal token ``"RMS"``.

    Parameters
    ----------
    source : str | Path
        Path to a convergence file, or to a directory containing one
        (``filename`` is looked up inside it).
    filename : str | sequence of str, optional
        Name of the convergence file looked up when ``source`` is a
        directory (ignored if ``source`` is a file path). May be a list or
        tuple of candidate names; the first existing one is used (see
        :func:`find_cnv_file`). Default ``None`` = :data:`CNV_DEFAULT_NAMES`,
        i.e. ``["femtic.cnv", "FEMTIC-DABIC.cnv"]``.
    columnar : bool, optional
        If True, also build a ``"data"`` entry: a dict mapping each header
        column name to a 1-D ``np.ndarray`` of that column's values across
        the whole convergence history (row order preserved), e.g.
        ``cnv["data"]["RMS"]`` for the full nRMS trace. Default False --
        the per-row ``"rows"`` list already covers most uses, so this is
        opt-in extra work/memory for convergence-curve plotting and
        similar whole-column access.

    Returns
    -------
    dict with keys:

        ``"columns"`` : dict[str, int]
            Canonical column name -> 0-based index (see
            ``_CNV_CANONICAL_PATTERNS``; an unrecognised header token is
            kept verbatim, trailing ``#`` stripped, e.g. a genuinely novel
            future column). Only columns present in *this* file's header
            appear here -- e.g. no ``"Beta"``/``"Distortion"`` keys for a
            without-distortion run.
        ``"rows"`` : list[dict[str, float]]
            One dict per data row, keyed by the same names as
            ``"columns"``. ``"Iter"``/``"Retrial"`` are integer-valued
            floats (round cleanly with ``int(...)``).
        ``"data"`` : dict[str, np.ndarray], only present if ``columnar=True``
            Column name -> array of that column's values over all rows,
            same names as ``"columns"``.

    Raises
    ------
    FileNotFoundError
        If ``source`` is a directory that holds none of the candidate files
        (the message names them), or a file path that does not exist.
    ValueError
        If no header row (a line naming both an "Iter"-like and an
        "RMS"-like column, matched case-insensitively) is found before
        the first data row.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-02.
    Updated: Claude Sonnet 5 (Anthropic), 2026-09-07 -- case-insensitive,
    substring-based header/column matching (see docstring above).
    """
    path = Path(source)
    if path.is_dir():
        found = find_cnv_file(path, filename)
        if found is None:
            raise FileNotFoundError(
                f"read_cnv: no convergence file in {path} "
                f"(tried: {', '.join(cnv_names(filename))})")
        path = found

    columns: Optional[dict] = None
    rows: list = []

    with open(path, "r", errors="ignore") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            if columns is None:
                _low = [tok.lower() for tok in tokens]
                _has_iter = any("iter" in tok for tok in _low)
                _has_rms  = any("rms" in tok for tok in _low)
                if _has_iter and _has_rms:
                    columns = {_cnv_canonical_name(tok): i
                               for i, tok in enumerate(tokens)}
                continue  # any line before the header is found is a
                          # comment/blank row, header-detection or not
            try:
                row = {name: float(tokens[idx]) for name, idx in columns.items()}
            except (ValueError, IndexError):
                continue  # trailing comment / malformed row
            rows.append(row)

    if columns is None:
        raise ValueError(
            f"read_cnv: no header row (naming both an 'Iter'-like and an "
            f"'RMS'-like column, case-insensitive) found in {path}."
        )

    result = {"columns": columns, "rows": rows}
    if columnar:
        result["data"] = {
            name: np.array([row[name] for row in rows], dtype=float)
            for name in columns
        }
    return result


def get_nrms(directory=None, filename=None):
    '''
    Get best (smallest) nRMS from FEMTIC run.

    Parameters
    ----------
    directory : string, optional
        Directory containing FEMTIC convergence file. The default is None.
    filename : str | sequence of str, optional
        Name of the convergence file (or list of candidate names; first
        existing wins). The default is ``None`` = :data:`CNV_DEFAULT_NAMES`.

    Returns
    -------
    num_best : int
        Iteration number with the smallest nRMS.
    nrm_best : float
        The corresponding (smallest) nRMS value.

    Notes
    -----
    Column positions are read from femtic.cnv's own header row via
    :func:`read_cnv`, so this works regardless of FEMTIC version or
    whether distortion parameters (the ``Beta``/``Distortion`` columns)
    are present -- previously hardcoded indices (``misft=nline[7]``,
    ``nrmse=nline[8]``) silently matched only the with-distortion column
    layout. Fixed 2026-09-02.
    '''
    if directory is None:
        sys.exit('get_nrms: No directory given! Exit.')

    try:
        cnv = read_cnv(directory, filename=filename)
        rows = cnv["rows"]
    except ValueError:
        rows = []

    if len(rows) == 0:
        print (resolve_cnv_path(directory, filename), ' is empty!')
        num_best = -1
        nrm_best = 1e32
    else:
        nrmse = np.array([r["RMS"] for r in rows])
        index_min = int(np.argmin(nrmse))
        nrm_best = float(nrmse[index_min])
        num_best = int(round(rows[index_min]["Iter"]))

    return num_best, nrm_best

def read_cnv_last(source, filename=None):
    """Last data row of a convergence file, or None.

    The row is the dict of :func:`read_cnv` (canonical column names as keys,
    e.g. ``row["Iter"]``, ``row["Alpha"]``, ``row["RMS"]``), found by the
    column names of the file's own header, not by column numbers. This is
    the value the scripts take as the result of a finished inversion (final
    iteration and nRMS).

    ``source`` is a convergence file or a directory; for a directory,
    ``filename`` (one name or a list of candidates, default
    :data:`CNV_DEFAULT_NAMES`) says which file to look for. None is returned
    if there is no such file, if it has no usable header row, or if it has
    no data row; use :func:`find_cnv_file` to tell the first case apart.
    """
    try:
        rows = read_cnv(source, filename=filename)["rows"]
    except (ValueError, OSError):
        return None
    return rows[-1] if rows else None


def _detect_block_format(region_line: str) -> str:
    """Detect whether a resistivity-block region line is v4 or v5 format.

    v4 format (isotropic only)::

        ireg  rho  rho_lo  rho_hi  n  flag          (6 columns, col[1] is float rho)

    v5 format (iso / transverse-iso / general anisotropy)::

        ireg  aniso_type  ...                        (col[1] is int 0/1/2)

    Detection heuristic: if the second token is an integer 0, 1, or 2 **and** the
    third token looks like a float, the line is v5; otherwise v4.

    Returns ``"v4"`` or ``"v5"``.
    """
    parts = region_line.split()
    if len(parts) < 3:
        return "v4"
    try:
        second = int(parts[1])
    except ValueError:
        return "v4"
    if second not in (0, 1, 2):
        return "v4"
    # Second column is 0/1/2 — could still be v4 if resistivity happens to be 0,1,2
    # (extremely unlikely in practice, but disambiguate by checking col[1] for v4's
    # weighting constant n which is typically 1.0, vs aniso_type which is a small int).
    # The safest check: in v5 col[2] is a float resistivity (>0), in v4 col[1] IS rho.
    try:
        float(parts[2])
        return "v5"
    except ValueError:
        return "v4"


# ---------------------------------------------------------------------------
# Anisotropy-type constants (mirrors ResistivityBlockAnisotropic enums)
# ---------------------------------------------------------------------------
_ANISO_ISO = 0      # isotropic
_ANISO_TI  = 1      # transverse isotropy (rhoXX, rhoYY, strike, dip)
_ANISO_GA  = 2      # general anisotropy  (rhoXX, rhoYY, rhoZZ, strike, dip, slant)


def _parse_region_line_v4(line: str) -> tuple[int, float, float, float, float, int]:
    """Parse one v4 region line.

    Format::

        ireg  rho  rho_lower  rho_upper  n  flag

    Returns
    -------
    (ireg, rho, rho_lower, rho_upper, n, flag)
    """
    parts = line.split()
    if len(parts) < 6:
        raise ValueError(f"Invalid v4 region line (need ≥6 columns): {line!r}")
    ireg      = int(parts[0])
    rho       = float(parts[1])
    rho_lower = float(parts[2])
    rho_upper = float(parts[3])
    n         = float(parts[4])
    flag      = int(parts[5])
    return ireg, rho, rho_lower, rho_upper, n, flag


def _parse_region_line_v5(line: str) -> dict:
    """Parse one v5 region line.

    Returns a dict with keys:

    ``ireg``, ``aniso_type``, ``rho_lo``, ``rho_hi``, ``flag``,
    ``rhoXX``, ``rhoYY``, ``rhoZZ`` (Ω·m),
    ``strike``, ``dip``, ``slant`` (degrees),
    ``fix_rhoXX``, ``fix_rhoYY``, ``fix_rhoZZ``,
    ``fix_strike``, ``fix_dip``, ``fix_slant`` (int 0/1).

    For isotropic cells (``aniso_type == 0``): rhoYY = rhoZZ = rhoXX,
    strike = dip = slant = 0.0, all per-parameter fix flags = 0.

    For TI cells (``aniso_type == 1``): rhoZZ = rhoXX, slant = 0.0,
    fix_rhoZZ = 0, fix_slant = 0.
    """
    parts = line.split()
    if len(parts) < 2:
        raise ValueError(f"Invalid v5 region line (too short): {line!r}")
    ireg       = int(parts[0])
    aniso_type = int(parts[1])

    result = dict(
        ireg=ireg, aniso_type=aniso_type,
        rhoXX=0.0, rhoYY=0.0, rhoZZ=0.0,
        strike=0.0, dip=0.0, slant=0.0,
        rho_lo=0.0, rho_hi=0.0, flag=0,
        fix_rhoXX=0, fix_rhoYY=0, fix_rhoZZ=0,
        fix_strike=0, fix_dip=0, fix_slant=0,
    )

    if aniso_type == _ANISO_ISO:
        # ireg  0  rho  rho_lo  rho_hi  flag
        if len(parts) < 6:
            raise ValueError(f"v5 ISO region line needs ≥6 columns: {line!r}")
        rho            = float(parts[2])
        result["rhoXX"]  = rho
        result["rhoYY"]  = rho
        result["rhoZZ"]  = rho
        result["rho_lo"] = float(parts[3])
        result["rho_hi"] = float(parts[4])
        result["flag"]   = int(parts[5])

    elif aniso_type == _ANISO_TI:
        # ireg  1  rhoXX  rhoYY  strike  dip  rho_lo  rho_hi
        #        fix_rhoXX  fix_rhoYY  fix_strike  fix_dip
        if len(parts) < 12:
            raise ValueError(f"v5 TI region line needs ≥12 columns: {line!r}")
        result["rhoXX"]     = float(parts[2])
        result["rhoYY"]     = float(parts[3])
        result["rhoZZ"]     = float(parts[2])   # TI: rhoZZ = rhoXX
        result["strike"]    = float(parts[4])
        result["dip"]       = float(parts[5])
        result["slant"]     = 0.0
        result["rho_lo"]    = float(parts[6])
        result["rho_hi"]    = float(parts[7])
        result["fix_rhoXX"] = int(parts[8])
        result["fix_rhoYY"] = int(parts[9])
        result["fix_strike"]= int(parts[10])
        result["fix_dip"]   = int(parts[11])

    elif aniso_type == _ANISO_GA:
        # ireg  2  rhoXX  rhoYY  rhoZZ  strike  dip  slant  rho_lo  rho_hi
        #        fix_rhoXX  fix_rhoYY  fix_rhoZZ  fix_strike  fix_dip  fix_slant
        if len(parts) < 16:
            raise ValueError(f"v5 GA region line needs ≥16 columns: {line!r}")
        result["rhoXX"]      = float(parts[2])
        result["rhoYY"]      = float(parts[3])
        result["rhoZZ"]      = float(parts[4])
        result["strike"]     = float(parts[5])
        result["dip"]        = float(parts[6])
        result["slant"]      = float(parts[7])
        result["rho_lo"]     = float(parts[8])
        result["rho_hi"]     = float(parts[9])
        result["fix_rhoXX"]  = int(parts[10])
        result["fix_rhoYY"]  = int(parts[11])
        result["fix_rhoZZ"]  = int(parts[12])
        result["fix_strike"] = int(parts[13])
        result["fix_dip"]    = int(parts[14])
        result["fix_slant"]  = int(parts[15])
    else:
        raise ValueError(f"Unknown aniso_type {aniso_type} in v5 region line: {line!r}")

    return result


def _parse_region_line(line: str, fmt: str = "v4") -> tuple[int, float, float, float, float, int]:
    """Parse one region line, returning the v4-compatible 6-tuple.

    For v5 lines, ``rho`` in the returned tuple is ``rhoXX`` (the primary
    resistivity used for inversion bookkeeping); the full anisotropic
    parameters are accessible via :func:`_parse_region_line_v5`.

    Parameters
    ----------
    line
        Raw text line from the resistivity block file.
    fmt
        ``"v4"`` (default) or ``"v5"``.

    Returns
    -------
    (ireg, rho, rho_lower, rho_upper, n, flag)
        ``n`` is 1.0 for v5 lines (field not present in v5 format).
    """
    if fmt == "v5":
        d = _parse_region_line_v5(line)
        return d["ireg"], d["rhoXX"], d["rho_lo"], d["rho_hi"], 1.0, d["flag"]
    return _parse_region_line_v4(line)


def _format_region_line_v5(d: dict) -> str:
    """Format a v5 region line from the dict produced by :func:`_parse_region_line_v5`."""
    aniso_type = int(d["aniso_type"])
    ireg       = int(d["ireg"])
    if aniso_type == _ANISO_ISO:
        return (
            f" {ireg:9d}         {aniso_type:1d}"
            f"   {d['rhoXX']:.6e}   {d['rho_lo']:.6e}   {d['rho_hi']:.6e}"
            f"         {int(d['flag'])}"
        )
    elif aniso_type == _ANISO_TI:
        return (
            f" {ireg:9d}         {aniso_type:1d}"
            f"        {d['rhoXX']:.6e}   {d['rhoYY']:.6e}"
            f"   {d['strike']:.6e}   {d['dip']:.6e}"
            f"   {d['rho_lo']:.6e}   {d['rho_hi']:.6e}"
            f"         {int(d['fix_rhoXX'])}"
            f"         {int(d['fix_rhoYY'])}"
            f"         {int(d['fix_strike'])}"
            f"         {int(d['fix_dip'])}"
        )
    elif aniso_type == _ANISO_GA:
        return (
            f" {ireg:9d}         {aniso_type:1d}"
            f"        {d['rhoXX']:.6e}   {d['rhoYY']:.6e}   {d['rhoZZ']:.6e}"
            f"   {d['strike']:.6e}   {d['dip']:.6e}   {d['slant']:.6e}"
            f"   {d['rho_lo']:.6e}   {d['rho_hi']:.6e}"
            f"         {int(d['fix_rhoXX'])}"
            f"         {int(d['fix_rhoYY'])}"
            f"         {int(d['fix_rhoZZ'])}"
            f"         {int(d['fix_strike'])}"
            f"         {int(d['fix_dip'])}"
            f"         {int(d['fix_slant'])}"
        )
    else:
        raise ValueError(f"Unknown aniso_type {aniso_type}")


def _format_region_line(
    ireg: int,
    rho: float,
    rho_lower: float,
    rho_upper: float,
    n: float,
    flag: int,
) -> str:
    """Format a v4 region line in FEMTIC resistivity block style."""
    return (
        f" {ireg:9d}        {rho:.6e}   {rho_lower:.6e}   {rho_upper:.6e}   "
        f"{n:.6e} {flag:9d}"
    )


def _infer_ocean_present(region1_line: str, fmt: str = "v4") -> bool:
    """Infer whether region 1 is an 'ocean' fixed block.

    Heuristic (conservative):
    - flag == 1 (fixed)
    - rho <= 1 Ωm (very conductive, typical ocean ~0.25 Ωm)

    This can be overridden by passing ``ocean=True`` or ``ocean=False`` to
    :func:`read_model` / :func:`insert_model`.
    """
    _, rho, _, _, _, flag = _parse_region_line(region1_line, fmt=fmt)
    return (flag == 1) and (rho <= 1.0)


def read_model(
    model_file: str | Path,
    model_trans: str = "log10",
    out: bool = True,
    *,
    ocean: bool | None = None,
    include_fixed: bool = False,
) -> np.ndarray:
    """Read a FEMTIC ``resistivity_block_iterX.dat`` and return a model vector.

    FEMTIC resistivity blocks define ``nreg`` regions. Each region has a resistivity
    value (ρ) and additional metadata columns. Regions may be marked *fixed* via a
    ``flag`` column (typically ``flag == 1``).

    Common conventions are:

    - region 0: **air** (always treated as fixed by this helper)
    - region 1: **ocean** (often fixed, but **may be absent** in some setups)

    In addition, **other fixed regions** may exist (e.g., prescribed background blocks).
    Therefore, this function no longer assumes that only air (and maybe ocean) are fixed.

    Default behaviour (``include_fixed=False``):

    - always excludes region 0 (air),
    - excludes any region with ``flag == 1``,
    - additionally excludes region 1 if it is treated as ocean (auto-inferred unless
      overridden via ``ocean=...``).

    Parameters
    ----------
    model_file
        Path to FEMTIC resistivity block file.
    model_trans
        Either ``"log10"`` (default) to return ``log10(rho)``, or ``"none"`` to
        return ``rho`` in Ωm.
    out
        If True, print a short info line.
    ocean
        If ``None`` (default), attempt to infer whether region 1 is ocean.
        If ``True`` / ``False``, force ocean-present / ocean-absent handling.
        Note that fixed-ness is still governed by the region flag: a fixed region
        (``flag == 1``) stays fixed even if ``ocean=False``.
    include_fixed
        If True, include *all* regions (including air and any fixed regions).

    Returns
    -------
    np.ndarray
        1-D vector of model parameters in region-index order (selected regions only).

    Notes
    -----
    Ocean inference is intentionally conservative (see :func:`_infer_ocean_present`).
    If the heuristic mis-classifies region 1, pass ``ocean=True`` or ``ocean=False``.
    """
    model_path = Path(model_file)

    with model_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        hdr_parts = header.split()
        if len(hdr_parts) < 2:
            raise ValueError(f"Invalid resistivity block header: {hdr_parts!r}")
        nelem = int(hdr_parts[0])
        nreg = int(hdr_parts[1])

        # Skip element->region mapping
        for _ in range(nelem):
            f.readline()

        if nreg <= 0:
            raise ValueError("No regions in resistivity block (nreg<=0).")

        # Peek at the first region line to detect v4 / v5 format
        first_region_line = f.readline()
        if not first_region_line:
            raise ValueError("Unexpected EOF before first region line.")
        fmt = _detect_block_format(first_region_line)

        region_lines: list[str] = []
        region_rho = np.zeros(nreg, dtype=float)
        region_flag = np.zeros(nreg, dtype=int)

        # Re-process the already-read first line, then continue
        all_region_lines = [first_region_line] + [f.readline() for _ in range(nreg - 1)]
        for i, line in enumerate(all_region_lines):
            if not line:
                raise ValueError(
                    f"Unexpected EOF while reading region lines: expected {nreg}, got {i}."
                )
            ireg, rho, _, _, _, flag = _parse_region_line(line, fmt=fmt)
            if ireg != i:
                raise ValueError(f"Expected region index {i} at line {i}, got {ireg}.")
            region_lines.append(line)
            region_rho[i] = rho
            region_flag[i] = flag

    # Decide whether region 1 is treated as ocean (optional)
    ocean_present = False
    if nreg > 1:
        if ocean is None:
            ocean_present = _infer_ocean_present(region_lines[1], fmt=fmt)
        else:
            ocean_present = bool(ocean)

    # Determine fixed regions: air + flagged fixed + optional ocean
    fixed_mask = np.zeros(nreg, dtype=bool)
    fixed_mask[0] = True  # air always fixed here
    fixed_mask |= (region_flag == 1)
    if nreg > 1 and ocean_present:
        fixed_mask[1] = True

    if include_fixed:
        sel = np.arange(nreg, dtype=int)
    else:
        sel = np.where(~fixed_mask)[0]

    rho_sel = region_rho[sel].astype(float, copy=False)

    if model_trans.lower() == "log10":
        out_vec = np.log10(rho_sel)
    elif model_trans.lower() in ("none", "rho"):
        out_vec = rho_sel
    else:
        raise ValueError(f"Unknown model_trans={model_trans!r}; use 'log10' or 'none'.")

    if out:
        n_fixed = int(fixed_mask.sum())
        print(
            f"read_model: file={model_path.name}, fmt={fmt}, nelem={nelem}, nreg={nreg}, "
            f"ocean_present={ocean_present}, fixed={n_fixed}, returned={out_vec.size}."
        )

    return out_vec


def summarise_model_file(
    path: str | Path,
    *,
    ocean: bool | None = None,
    out: bool = True,
) -> dict:
    """Summarise the cell counts in a FEMTIC ``resistivity_block_iterXX.dat``.

    Counts how many mesh elements fall into each category:

    - **air**         — region 0 (always fixed)
    - **ocean**       — region 1 when inferred / forced as ocean
    - **other fixed** — any other region with ``flag == 1``
    - **parameters**  — free (unfixed) regions used in the inversion

    Parameters
    ----------
    path : str or Path
        Path to a ``resistivity_block_iterXX.dat`` file.
    ocean : bool | None
        If None (default), auto-infer whether region 1 is ocean via
        :func:`_infer_ocean_present`.  Pass ``True`` / ``False`` to override.
    out : bool
        If True, print a formatted summary table to stdout.

    Returns
    -------
    dict with keys:

    ``file``, ``nelem``, ``nreg``,
    ``n_air``, ``n_ocean``, ``n_other_fixed``, ``n_params``,
    ``ocean_present``, ``ocean_rho``,
    ``region_rho`` (list[float]), ``region_flag`` (list[int])
    """
    import collections

    model_path = Path(path)
    with model_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    idx = 0
    hdr = lines[idx].split(); idx += 1
    if len(hdr) < 2:
        raise ValueError(f"Invalid resistivity block header: {hdr!r}")
    nelem = int(hdr[0])
    nreg  = int(hdr[1])

    elem_region: list[int] = []
    for _ in range(nelem):
        parts = lines[idx].split(); idx += 1
        elem_region.append(int(parts[1]))

    region_rho:   list[float] = []
    region_flag:  list[int]   = []
    region_lines: list[str]   = []
    # Detect format from first region line
    fmt = _detect_block_format(lines[idx]) if nreg > 0 else "v4"
    for i in range(nreg):
        line = lines[idx]; idx += 1
        ireg, rho, _, _, _, flag = _parse_region_line(line, fmt=fmt)
        region_rho.append(rho)
        region_flag.append(flag)
        region_lines.append(line)

    ocean_present = False
    ocean_rho_val = None
    if nreg > 1:
        ocean_present = _infer_ocean_present(region_lines[1], fmt=fmt) if ocean is None else bool(ocean)
        if ocean_present:
            ocean_rho_val = region_rho[1]

    fixed = [False] * nreg
    fixed[0] = True
    for i in range(nreg):
        if region_flag[i] == 1:
            fixed[i] = True
    if ocean_present and nreg > 1:
        fixed[1] = True

    reg_counts: collections.Counter = collections.Counter(elem_region)
    n_air         = reg_counts.get(0, 0)
    n_ocean       = reg_counts.get(1, 0) if ocean_present else 0
    n_other_fixed = sum(
        reg_counts.get(i, 0)
        for i in range(nreg)
        if fixed[i] and i != 0 and not (i == 1 and ocean_present)
    )
    n_params = sum(
        reg_counts.get(i, 0) for i in range(nreg) if not fixed[i]
    )

    summary = {
        "file":          model_path.name,
        "nelem":         nelem,
        "nreg":          nreg,
        "n_air":         n_air,
        "n_ocean":       n_ocean,
        "n_other_fixed": n_other_fixed,
        "n_params":      n_params,
        "ocean_present": ocean_present,
        "ocean_rho":     ocean_rho_val,
        "region_rho":    region_rho,
        "region_flag":   region_flag,
    }

    if out:
        _print_model_summary(summary)

    return summary


def _print_model_summary(s: dict) -> None:
    """Print a formatted model-cell count table (used by summarise_model_file)."""
    n_check = s["n_air"] + s["n_ocean"] + s["n_other_fixed"] + s["n_params"]
    ocean_str = (
        f"yes (rho={s['ocean_rho']:.4g} Ω·m)" if s["ocean_present"] else "no"
    )
    print(f"\n{'─' * 60}")
    print(f"  File          : {s['file']}")
    print(f"  Total cells   : {s['nelem']:>10,d}   ({s['nreg']} regions)")
    print(f"  Ocean inferred: {ocean_str}")
    print(f"  ┌─────────────────────────────────────────┐")
    print(f"  │  Air cells        : {s['n_air']:>10,d}            │")
    print(f"  │  Ocean cells      : {s['n_ocean']:>10,d}            │")
    print(f"  │  Other fixed      : {s['n_other_fixed']:>10,d}            │")
    print(f"  │  Parameters (free): {s['n_params']:>10,d}            │")
    print(f"  │─────────────────────────────────────────│")
    print(f"  │  Check sum        : {n_check:>10,d}            │")
    print(f"  └─────────────────────────────────────────┘")
    if n_check != s["nelem"]:
        print(f"  *** WARNING: check sum {n_check} ≠ nelem {s['nelem']} ***")


def insert_model(
    template: str = "resistivity_block_iter0.dat",
    model: np.ndarray | Sequence[float] | None = None,
    model_file: Optional[str] = None,
    model_name: str = "",
    out: bool = True,
    *,
    ocean: bool | None = None,
    air_rho: float = 1.0e9,
    ocean_rho: float = 2.5e-1,
) -> None:
    """Insert a (log10) resistivity vector into a FEMTIC resistivity block file.

    The input ``model`` is interpreted as **log10(ρ)** values for *free* regions.

    Fixed-region handling (updated):

    - region 0 (air) is always treated as fixed by this helper and written as ``air_rho``.
    - any region with ``flag == 1`` in the template is treated as fixed and preserved.
    - region 1 is additionally treated as fixed and written as ``ocean_rho`` if it is
      treated as ocean (auto-inferred unless overridden via ``ocean=...``).

    This update supports **additional fixed blocks** beyond air/ocean.

    The template's metadata columns (lower/upper bounds, ``n``, and flag) are preserved;
    only the resistivity value is replaced for free regions (and optionally air/ocean).

    Parameters
    ----------
    template
        Template block file to read header, mapping and region metadata from.
    model
        1-D array-like of **log10(ρ)** values for *free* regions (i.e., regions that
        are not fixed by the rules above).
    model_file
        Output file name. If None, derived from ``template`` and ``model_name``.
    model_name
        Optional suffix for output file naming.
    out
        If True, print small info.
    ocean
        If ``None`` (default), infer whether region 1 is ocean (see
        :func:`_infer_ocean_present`). If ``True`` / ``False``, force ocean-present /
        ocean-absent handling.
    air_rho
        Resistivity enforced for region 0 (air).
    ocean_rho
        Resistivity enforced for region 1 if treated as ocean.

    Returns
    -------
    None
        Writes the modified resistivity block to ``model_file``.
    """
    if model is None:
        raise ValueError("insert_model: 'model' must be provided (free-region vector).")

    model_arr = np.asarray(model, dtype=float).ravel()

    template_path = Path(template)
    if model_file is None:
        stem = template_path.name
        if model_name:
            model_file = f"{stem}.{model_name}"
        else:
            model_file = f"{stem}.new"
    out_path = Path(model_file)

    # Read the entire template into memory first so that opening the output
    # file for writing (which truncates it) cannot corrupt the template even
    # when template == model_file (in-place rewrite of referencemodel.dat).
    with template_path.open("r", encoding="utf-8", errors="replace") as fin:
        template_lines = fin.readlines()

    if not template_lines:
        raise ValueError(f"insert_model: template file is empty: {template_path}")

    header = template_lines[0]
    hdr_parts = header.split()
    if len(hdr_parts) < 2:
        raise ValueError(f"Invalid resistivity block header: {hdr_parts!r}")
    nelem = int(hdr_parts[0])
    nreg = int(hdr_parts[1])

    if nreg <= 0:
        raise ValueError("No regions in resistivity block (nreg<=0).")

    # Parse element->region mapping and region lines from the in-memory list.
    elem_lines = template_lines[1 : 1 + nelem]
    region_start = 1 + nelem

    # Detect v4 / v5 format from the first region line
    fmt = _detect_block_format(template_lines[region_start]) if nreg > 0 else "v4"

    # reg_meta holds either:
    #   v4: (ireg, rho, lo, hi, n, flag)   tuples
    #   v5: the full dict from _parse_region_line_v5 (preserves all aniso fields)
    reg_meta_v4: list[tuple[int, float, float, float, float, int]] = []
    reg_meta_v5: list[dict] = []
    reg_lines: list[str] = []
    region_flag_list: list[int] = []

    for i in range(nreg):
        idx = region_start + i
        if idx >= len(template_lines):
            raise ValueError(
                f"Unexpected EOF while reading region lines: expected {nreg}, got {i}."
            )
        line = template_lines[idx]
        ireg, rho, lo, hi, nn, flag = _parse_region_line(line, fmt=fmt)
        if ireg != i:
            raise ValueError(f"Expected region index {i} at line {i}, got {ireg}.")
        reg_lines.append(line)
        region_flag_list.append(flag)
        if fmt == "v5":
            reg_meta_v5.append(_parse_region_line_v5(line))
        else:
            reg_meta_v4.append((ireg, rho, lo, hi, nn, flag))

    with out_path.open("w", encoding="utf-8") as fout:
        # Write header and element->region mapping unchanged
        fout.write(header)
        for line in elem_lines:
            fout.write(line)

        # Determine whether region 1 is treated as ocean (optional)
        ocean_present = False
        if nreg > 1:
            if ocean is None:
                ocean_present = _infer_ocean_present(reg_lines[1], fmt=fmt)
            else:
                ocean_present = bool(ocean)

        region_flag = np.array(region_flag_list, dtype=int)

        fixed_mask = np.zeros(nreg, dtype=bool)
        fixed_mask[0] = True  # air always fixed here
        fixed_mask |= (region_flag == 1)
        if nreg > 1 and ocean_present:
            fixed_mask[1] = True

        free_idx = np.where(~fixed_mask)[0].tolist()
        n_free = len(free_idx)
        n_fixed = int(fixed_mask.sum())

        if model_arr.size != n_free:
            raise ValueError(
                "insert_model: size mismatch for free-region model."
                f"  template: nreg={nreg}, fmt={fmt}, fixed={n_fixed}, free={n_free}  "
                f"provided model size={model_arr.size}  "
                "Hint: your template may contain additional fixed regions (flag==1). "
                "Use read_model(...) on the same template to get a consistent free vector."
            )

        # Write regions, preserving metadata; replace rho for free regions (and air/ocean)
        model_ptr = 0
        for i in range(nreg):
            ireg = i
            is_fixed = bool(fixed_mask[ireg])
            is_air   = (ireg == 0)
            is_ocean = (ireg == 1 and ocean_present)

            if fmt == "v5":
                d = dict(reg_meta_v5[i])  # copy so we can mutate
                if is_air:
                    d["rhoXX"] = d["rhoYY"] = d["rhoZZ"] = float(air_rho)
                elif is_ocean:
                    d["rhoXX"] = d["rhoYY"] = d["rhoZZ"] = float(ocean_rho)
                elif not is_fixed:
                    new_rho = float(10.0 ** model_arr[model_ptr])
                    model_ptr += 1
                    # For TI/GA cells scale rhoYY and rhoZZ by the same log10 ratio
                    # as rhoXX (preserve relative anisotropy), unless the cell is
                    # actually isotropic in the template.
                    if d["aniso_type"] == _ANISO_ISO:
                        d["rhoXX"] = d["rhoYY"] = d["rhoZZ"] = new_rho
                    else:
                        ratio = new_rho / d["rhoXX"] if d["rhoXX"] > 0 else 1.0
                        d["rhoYY"] = d["rhoYY"] * ratio
                        d["rhoZZ"] = d["rhoZZ"] * ratio
                        d["rhoXX"] = new_rho
                fout.write(_format_region_line_v5(d) + "\n")
            else:
                ireg_, rho0, lo, hi, nn, flag = reg_meta_v4[i]
                if is_air:
                    rho = float(air_rho)
                elif is_ocean:
                    rho = float(ocean_rho)
                elif is_fixed:
                    rho = float(rho0)
                else:
                    rho = float(10.0 ** model_arr[model_ptr])
                    model_ptr += 1
                fout.write(_format_region_line(ireg, rho, lo, hi, nn, flag) + "\n")

    if out:
        print(f"File {out_path} successfully written.")
        print(
            f"insert_model: fmt={fmt}, nreg={nreg}, ocean_present={ocean_present}, "
            f"fixed={n_fixed}, free={n_free}."
        )


def convert_resistivity_block_to_anisotropic(
    model_file_in: str | Path,
    model_file_out: str | Path,
    *,
    aniso_regions: Sequence[int] | None = None,
    aniso_type: int = _ANISO_TI,
    rhoYY_ratio: float = 1.0,
    rhoZZ_ratio: float = 1.0,
    strike: float = 0.0,
    dip: float = 0.0,
    slant: float = 0.0,
    fix_strike: bool = True,
    fix_dip: bool = True,
    fix_slant: bool = True,
    fix_rho_from_flag: bool = True,
    out: bool = True,
) -> Path:
    """Convert a v4 (isotropic-only) resistivity block to v5 (anisotropic) format.

    Author: Claude (Anthropic). Generated 2026-09-11 for Volker Rath (DIAS).
    AI-generated code — please review before production use (see the
    IMPORTANT CAVEAT below and the matching module-docstring changelog entry).

    FEMTIC's anisotropic build reads ``resistivity_block_iterX.dat`` in the
    "v5" per-region layout (``ireg  aniso_type  ...``, see
    :func:`_parse_region_line_v5` / :func:`_format_region_line_v5`) instead
    of the plain isotropic "v4" layout (``ireg  rho  rho_lo  rho_hi  n  flag``)
    used by the standard (non-anisotropic) build. This helper rewrites a
    v4 file into v5 so it can be fed to an anisotropy-capable FEMTIC build.

    By default (``aniso_regions=None``) this is a **pure format conversion**:
    every region is written with ``aniso_type=0`` (v5-isotropic) and the same
    resistivity, bounds, and fix flag as in the input file — the model is
    physically unchanged, only the file layout changes. This matches how the
    FEMTIC-anisotropic example files were derived from their isotropic
    originals (mesh.dat/observe.dat/element→region mapping identical;
    only the resistivity-parameter section reformatted).

    Passing ``aniso_regions`` additionally marks the given region indices as
    transverse-isotropic (``aniso_type=1``, the default) or generally
    anisotropic (``aniso_type=2``), using the same ``rhoXX`` as the original
    isotropic value, ``rhoYY = rhoXX * rhoYY_ratio`` (and, for general
    anisotropy, ``rhoZZ = rhoXX * rhoZZ_ratio``), and the given rotation
    angles. With the defaults (``rhoYY_ratio=rhoZZ_ratio=1.0``,
    ``strike=dip=slant=0.0``) the marked regions remain numerically
    isotropic but are flagged as anisotropic cell types — exactly how the
    shipped ``Anisotropic/resistivity_block_iter0.dat`` example marks its
    boundary regions, presumably so that they can later be perturbed away
    from isotropy (e.g. by hand or in a subsequent inversion step) without a
    further file-format change.

    Parameters
    ----------
    model_file_in
        Path to a v4 (isotropic) ``resistivity_block_iterX.dat``.
    model_file_out
        Path to write the v5 (anisotropic-format) file to.
    aniso_regions
        Region indices (0-based, matching the file's own numbering) to mark
        as anisotropic. ``None`` (default) converts the format only, leaving
        every region at ``aniso_type=0``.
    aniso_type
        ``_ANISO_TI`` (1, transverse isotropy) or ``_ANISO_GA`` (2, general
        anisotropy) — applied to every region listed in ``aniso_regions``.
    rhoYY_ratio, rhoZZ_ratio
        Multiplicative ratios applied to the original (isotropic) resistivity
        to obtain ``rhoYY`` and ``rhoZZ`` for marked regions. ``rhoZZ_ratio``
        is only used when ``aniso_type == _ANISO_GA``.
    strike, dip, slant
        Rotation angles in degrees applied to marked regions. ``slant`` is
        only used when ``aniso_type == _ANISO_GA``.
    fix_strike, fix_dip, fix_slant
        Whether the corresponding rotation angle is held fixed (not
        inverted) for marked regions. ``fix_slant`` is only used for
        ``_ANISO_GA``.
    fix_rho_from_flag
        If True (default), ``fix_rhoXX``/``fix_rhoYY``(``/fix_rhoZZ``) for
        marked regions are copied from the original v4 ``flag`` column
        (0 = free, 1 = fixed), matching the input file's own fixed/free
        bookkeeping. If False, the principal resistivities of marked
        regions are always left free (0) regardless of the input flag.
    out
        If True, print a short summary line.

    Returns
    -------
    Path
        ``Path(model_file_out)``.

    Raises
    ------
    ValueError
        If ``model_file_in`` is already in v5 format, if ``aniso_type`` is
        not ``_ANISO_TI``/``_ANISO_GA``, or if ``aniso_regions`` contains an
        index outside ``[0, nreg)``.
    """
    if aniso_type not in (_ANISO_TI, _ANISO_GA):
        raise ValueError(
            f"convert_resistivity_block_to_anisotropic: aniso_type must be "
            f"_ANISO_TI ({_ANISO_TI}) or _ANISO_GA ({_ANISO_GA}), got {aniso_type!r}."
        )

    in_path = Path(model_file_in)
    out_path = Path(model_file_out)

    # Read the entire input file into memory first (mirrors insert_model's
    # approach) so that in-place conversion (model_file_out == model_file_in)
    # cannot truncate the source before it has been fully parsed.
    with in_path.open("r", encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    if not lines:
        raise ValueError(f"convert_resistivity_block_to_anisotropic: empty file: {in_path}")

    header = lines[0]
    hdr_parts = header.split()
    if len(hdr_parts) < 2:
        raise ValueError(f"Invalid resistivity block header: {hdr_parts!r}")
    nelem = int(hdr_parts[0])
    nreg = int(hdr_parts[1])

    if nreg <= 0:
        raise ValueError("No regions in resistivity block (nreg<=0).")

    elem_lines = lines[1 : 1 + nelem]
    region_start = 1 + nelem
    region_lines = lines[region_start : region_start + nreg]
    if len(region_lines) != nreg:
        raise ValueError(
            f"Unexpected EOF while reading region lines: expected {nreg}, got {len(region_lines)}."
        )

    fmt = _detect_block_format(region_lines[0])
    if fmt == "v5":
        raise ValueError(
            f"convert_resistivity_block_to_anisotropic: {in_path} is already "
            "in v5 (anisotropic) format — nothing to convert."
        )

    aniso_set: set[int] = set()
    if aniso_regions is not None:
        aniso_set = {int(r) for r in aniso_regions}
        bad = sorted(r for r in aniso_set if not (0 <= r < nreg))
        if bad:
            raise ValueError(
                f"convert_resistivity_block_to_anisotropic: aniso_regions "
                f"contains out-of-range indices for nreg={nreg}: {bad}."
            )

    with out_path.open("w", encoding="utf-8") as fout:
        fout.write(header)
        for line in elem_lines:
            fout.write(line)

        for i in range(nreg):
            ireg, rho, lo, hi, _n, flag = _parse_region_line_v4(region_lines[i])
            if ireg != i:
                raise ValueError(f"Expected region index {i} at line {i}, got {ireg}.")

            if i not in aniso_set:
                d = dict(
                    ireg=ireg, aniso_type=_ANISO_ISO,
                    rhoXX=rho, rhoYY=rho, rhoZZ=rho,
                    strike=0.0, dip=0.0, slant=0.0,
                    rho_lo=lo, rho_hi=hi, flag=flag,
                    fix_rhoXX=0, fix_rhoYY=0, fix_rhoZZ=0,
                    fix_strike=0, fix_dip=0, fix_slant=0,
                )
            else:
                fix_rho = int(flag) if fix_rho_from_flag else 0
                d = dict(
                    ireg=ireg, aniso_type=int(aniso_type),
                    rhoXX=rho, rhoYY=rho * rhoYY_ratio, rhoZZ=rho * rhoZZ_ratio,
                    strike=float(strike), dip=float(dip), slant=float(slant),
                    rho_lo=lo, rho_hi=hi, flag=flag,
                    fix_rhoXX=fix_rho, fix_rhoYY=fix_rho, fix_rhoZZ=fix_rho,
                    fix_strike=int(fix_strike), fix_dip=int(fix_dip), fix_slant=int(fix_slant),
                )

            fout.write(_format_region_line_v5(d) + "\n")

    if out:
        print(
            f"convert_resistivity_block_to_anisotropic: wrote {out_path} "
            f"(nelem={nelem}, nreg={nreg}, aniso_type={aniso_type}, "
            f"marked_anisotropic={len(aniso_set)})."
        )

    return out_path


# ============================================================================
# SECTION 1B: FEMTIC resistivity-block model workflow (read → NPZ → modify → write)
# ============================================================================


def read_model_to_npz(
    model_file: str | Path,
    npz_file: str | Path,
    *,
    model_trans: str = "log10",
    ocean: bool | None = None,
    air_rho: float = 1.0e9,
    ocean_rho: float = 2.5e-1,
    out: bool = True,
) -> Path:
    """Read a FEMTIC resistivity block file and write a compact NPZ representation.

    This is step (1) of the 3-step model workflow:

        (1) read FEMTIC model → NPZ
        (2) modify model in NPZ (free regions only)
        (3) write FEMTIC model from NPZ (+ updated NPZ)

    The produced NPZ is designed to be **compatible with precision-matrix sampling**
    conventions:

    - It stores the full region table (ρ, bounds, n, flag) and the element→region
      mapping, so the file can be reconstructed exactly.
    - It stores ``fixed_mask`` and ``free_idx`` so downstream modification and
      sampling can operate strictly on the *free* parameters.
    - It stores ``model_free`` in the chosen transform space (default: log10(ρ))
      for direct use as a parameter vector in sampling / inversion.

    Parameters
    ----------
    model_file
        Path to ``resistivity_block_iterX.dat``.
    npz_file
        Output NPZ path (written with ``np.savez_compressed``).
    model_trans
        Parameterisation for the stored free vector:

        - ``"log10"`` (default): store ``log10(ρ)`` for free regions.
        - ``"none"`` / ``"rho"``: store ρ in Ωm for free regions.
    ocean
        If None (default), infer whether region 1 is an ocean block.
        If True / False, force the decision.
    air_rho, ocean_rho
        Conventional resistivities used when enforcing fixed air/ocean on write.
        Stored in metadata so later steps are consistent.
    out
        If True, print a one-line summary.

    Returns
    -------
    Path
        Path to the written NPZ file.

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-01-02 (UTC)
    """
    struct = _read_resistivity_block_struct(
        model_file=model_file,
        model_trans=model_trans,
        ocean=ocean,
        air_rho=air_rho,
        ocean_rho=ocean_rho,
        out=out,
    )
    _save_resistivity_block_npz(struct, npz_file=npz_file, out=out)
    return Path(npz_file)


def modify_model_npz(
    npz_in: str | Path,
    npz_out: str | Path,
    *,
    method: str = "precision_sample",
    # --- general modifiers
    set_free: np.ndarray | Sequence[float] | None = None,
    add_sigma: float | np.ndarray | Sequence[float] | None = None,
    rng: Generator | None = None,
    seed: int | None = None,
    # --- precision sampling options
    roughness: str | Path | None = None,
    R: np.ndarray | scipy.sparse.sparray | None = None,
    n_samples: int = 1,
    add_to_current: bool = True,
    lam: float = 1.0e-5,
    lam_mode: str = "fixed",
    lam_alpha: float | None = None,
    lam_statistic: str = "median",
    lam_min: float = 0.0,
    solver_method: str = "cg",
    solver_kwargs: dict | None = None,
    precond: str | None = None,
    precond_kwargs: dict | None = None,
    scale: float = 1.0,
    enforce_air_ocean: bool = True,
    out: bool = True,
) -> Path:
    """Modify a resistivity-block NPZ (free regions only) and write an updated NPZ.

    This is step (2) of the 3-step model workflow.

    The modification always respects fixed regions: **only entries in ``free_idx``**
    may change. Fixed regions (air/ocean and any ``flag==1`` blocks) are preserved.

    Supported methods
    -----------------
    ``method`` (case-insensitive) selects the update rule:

    - ``"set_free"``:
        Replace the free-parameter vector with ``set_free`` (in the NPZ' transform
        space, i.e. log10(ρ) by default).

    - ``"add_noise"``:
        Add i.i.d. Gaussian noise to the free vector:
            ``m_free_new = m_free + N(0, add_sigma)``
        where ``add_sigma`` can be a scalar or length ``n_free``.

    - ``"precision_sample"`` (default):
        Draw a perturbation from the Gaussian prior induced by a roughness matrix:

            δ ~ N(0, (R.T R + λ I)^{-1})

        using the precision-matrix sampler from ``ensembles.py`` (if available).
        The diagonal shift λ is chosen according to ``lam_mode`` and friends
        (notably ``lam_mode='scaled_median_diag'``).

        The update is then either:

        - additive: ``m_free_new = m_free + scale * δ`` (default), or
        - replacement: ``m_free_new = scale * δ`` if ``add_to_current=False``.

    Roughness / precision compatibility
    -----------------------------------
    The roughness matrix can be provided in two ways:

    - ``roughness=...``: path to FEMTIC ``roughening_matrix.out`` (parsed with
      :func:`get_roughness`).
    - ``R=...``: matrix already in memory.

    The sampler expects the number of columns of R to match the number of model
    parameters being sampled. This function supports both common situations:

    - ``R.shape[1] == n_free`` (already restricted): used as-is.
    - ``R.shape[1] == nreg`` (includes fixed): internally sliced to free columns.

    Parameters
    ----------
    npz_in, npz_out
        Input and output NPZ files.
    method
        One of ``set_free``, ``add_noise``, ``precision_sample``.
    set_free
        Free-parameter vector for ``method='set_free'``.
    add_sigma
        Noise level for ``method='add_noise'`` (scalar or length n_free).
    rng
        Random number generator. If None, uses ``default_rng(seed)`` (or an
        unseeded generator when ``seed`` is also None).
    seed
        Convenience integer seed.  Ignored when ``rng`` is provided.  Pass an
        integer for reproducible draws.
    roughness, R
        Roughness matrix source for ``method='precision_sample'``.
    n_samples
        Number of samples drawn (only the first is applied; remaining are ignored).
        This is mainly for convenience / debugging.
    add_to_current
        If True (default), add the draw to the current free model. If False, replace.
    lam, lam_mode, lam_alpha, lam_statistic, lam_min
        Diagonal shift controls passed to the precision sampler.
    solver_method, solver_kwargs
        Precision solver controls passed through to the sampler.
    precond, precond_kwargs
        Optional convenience arguments for iterative preconditioning. If provided,
        they are injected into ``solver_kwargs`` as ``{'precond': precond, 'precond_kwargs': precond_kwargs}``
        unless those keys are already present.
    scale
        Multiplier applied to the draw before applying it to the free model.
    enforce_air_ocean
        If True, enforce ``air_rho`` / ``ocean_rho`` for region 0/1 (if ocean-present),
        regardless of their values in the NPZ.
    out
        If True, print status.

    Returns
    -------
    Path
        Path to the updated NPZ.

    Raises
    ------
    ValueError
        If inputs are inconsistent (missing R for precision sampling, size mismatch, etc).

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-01-02 (UTC)
    """
    rng = default_rng(seed) if rng is None else rng

    struct = _load_resistivity_block_npz(npz_in)
    meta = struct["meta"]
    free_idx = struct["free_idx"]
    fixed_mask = struct["fixed_mask"]
    model_trans = meta.get("model_trans", "log10")

    m_free = struct["model_free"].astype(float, copy=True)

    meth = str(method).strip().lower()
    if meth in {"set", "set_free", "replace"}:
        if set_free is None:
            raise ValueError("modify_model_npz(method='set_free'): 'set_free' must be provided.")
        m_new = np.asarray(set_free, dtype=float).ravel()
        if m_new.size != m_free.size:
            raise ValueError(
                f"modify_model_npz(set_free): size mismatch: got {m_new.size}, expected {m_free.size}."
            )
        m_free_new = m_new

    elif meth in {"add_noise", "noise", "gauss", "gaussian"}:
        if add_sigma is None:
            raise ValueError("modify_model_npz(method='add_noise'): 'add_sigma' must be provided.")
        sig = np.asarray(add_sigma, dtype=float)
        if sig.ndim == 0:
            eps = rng.standard_normal(size=m_free.size) * float(sig)
        else:
            sig = sig.ravel()
            if sig.size != m_free.size:
                raise ValueError(
                    f"modify_model_npz(add_noise): add_sigma must be scalar or length {m_free.size}, got {sig.size}."
                )
            eps = rng.standard_normal(size=m_free.size) * sig
        m_free_new = m_free + eps

    elif meth in {"precision_sample", "precision", "rtr", "prior"}:
        # Acquire roughness matrix
        if R is None:
            if roughness is None:
                raise ValueError(
                    "modify_model_npz(method='precision_sample') requires 'R' or 'roughness=...'."
                )
            R_use = get_roughness(str(roughness), spformat="csc", out=out)
        else:
            R_use = R

        # Restrict to free parameters if required
        nreg = int(struct["region_rho"].size)
        nfree = int(free_idx.size)
        if R_use.shape[1] == nreg:
            R_use = R_use[:, free_idx]
        elif R_use.shape[1] != nfree:
            raise ValueError(
                "modify_model_npz(precision_sample): R has incompatible number of columns. "
                f"Got {R_use.shape[1]}, expected {nfree} (free) or {nreg} (all regions)."
            )

        # Import sampling tools from ensembles.py (preferred implementation)
        sampler = _import_precision_sampler()

        kw = dict(solver_kwargs or {})
        if precond is not None and ("precond" not in kw) and ("mprec" not in kw):
            kw["precond"] = str(precond)
        if precond_kwargs is not None and ("precond_kwargs" not in kw):
            kw["precond_kwargs"] = dict(precond_kwargs)

        draw = sampler(
            R_use,
            n_samples=int(n_samples),
            lam=float(lam),
            solver_method=str(solver_method),
            solver_kwargs=kw,
            lam_mode=str(lam_mode),
            lam_alpha=lam_alpha,
            lam_statistic=str(lam_statistic),
            lam_min=float(lam_min),
            rng=rng,
        )
        delta = np.asarray(draw[0], dtype=float).ravel()
        if delta.size != m_free.size:
            raise RuntimeError(
                f"Precision sampler returned wrong size: got {delta.size}, expected {m_free.size}."
            )

        if add_to_current:
            m_free_new = m_free + float(scale) * delta
        else:
            m_free_new = float(scale) * delta

    else:
        raise ValueError(f"modify_model_npz: unsupported method={method!r}.")

    # Apply update to region resistivities while preserving fixed regions
    region_rho = struct["region_rho"].astype(float, copy=True)

    if model_trans.lower() == "log10":
        rho_free = 10.0 ** m_free_new
    elif model_trans.lower() in {"none", "rho"}:
        rho_free = m_free_new
    else:
        raise ValueError(f"modify_model_npz: unknown model_trans={model_trans!r} in NPZ meta.")

    region_rho[free_idx] = rho_free

    if enforce_air_ocean:
        air_rho = float(meta.get("air_rho", 1.0e9))
        ocean_rho = float(meta.get("ocean_rho", 2.5e-1))
        ocean_present = bool(meta.get("ocean_present", False))
        region_rho[0] = air_rho
        if ocean_present and region_rho.size > 1:
            region_rho[1] = ocean_rho

    # Store back into struct
    struct["region_rho"] = region_rho
    struct["model_free"] = np.asarray(m_free_new, dtype=float)
    struct["fixed_mask"] = np.asarray(fixed_mask, dtype=bool)

    # History / provenance
    hist = list(meta.get("history", []))
    hist.append(
        {
            "timestamp_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "action": "modify_model_npz",
            "method": str(method),
            "lam_mode": str(lam_mode),
            "lam": float(lam),
            "scale": float(scale),
            "add_to_current": bool(add_to_current),
        }
    )
    meta["history"] = hist
    struct["meta"] = meta

    _save_resistivity_block_npz(struct, npz_file=npz_out, out=out)
    return Path(npz_out)


def write_model_from_npz(
    npz_file: str | Path,
    model_file: str | Path,
    *,
    also_write_npz: str | Path | None = None,
    out: bool = True,
) -> Path:
    """Write a FEMTIC resistivity block from an NPZ representation.

    This is step (3) of the 3-step model workflow.

    The output file is a standard ``resistivity_block_iterX.dat``-style block:

    - header line: ``nelem nreg``
    - element→region mapping (nelem lines)
    - region table (nreg lines with ρ and metadata)

    Parameters
    ----------
    npz_file
        NPZ produced by :func:`read_model_to_npz` and optionally updated by
        :func:`modify_model_npz`.
    model_file
        Output FEMTIC resistivity block file.
    also_write_npz
        If provided, write an additional NPZ copy (useful for provenance when
        you want the NPZ to sit next to the written FEMTIC file). If None, no
        extra NPZ is written.
    out
        If True, print status.

    Returns
    -------
    Path
        Path to the written FEMTIC model file.

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-01-02 (UTC)
    """
    struct = _load_resistivity_block_npz(npz_file)
    _write_resistivity_block_struct(struct, model_file=model_file, out=out)

    if also_write_npz is not None:
        _save_resistivity_block_npz(struct, npz_file=also_write_npz, out=out)

    return Path(model_file)


def _read_resistivity_block_struct(
    model_file: str | Path,
    *,
    model_trans: str = "log10",
    ocean: bool | None = None,
    air_rho: float = 1.0e9,
    ocean_rho: float = 2.5e-1,
    out: bool = True,
) -> dict:
    """Low-level reader producing a complete in-memory structure for a resistivity block."""
    model_path = Path(model_file)

    with model_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline().split()
        if len(header) < 2:
            raise ValueError(f"Invalid resistivity block header: {header!r}")
        nelem = int(header[0])
        nreg = int(header[1])

        elem_region = np.empty(nelem, dtype=np.int32)
        for i in range(nelem):
            parts = f.readline().split()
            if len(parts) < 2:
                raise ValueError(f"Invalid element-region line at element {i}: {parts!r}")
            ie = int(parts[0])
            ir = int(parts[1])
            if ie != i:
                # FEMTIC typically uses 0..nelem-1, but don't hard-fail if different.
                # We still store in file order.
                pass
            elem_region[i] = ir

        region_rho = np.empty(nreg, dtype=np.float64)
        region_lo = np.empty(nreg, dtype=np.float64)
        region_hi = np.empty(nreg, dtype=np.float64)
        region_n = np.empty(nreg, dtype=np.float64)
        region_flag = np.empty(nreg, dtype=np.int32)

        # Peek at first region line to detect format
        first_region_line = f.readline()
        if not first_region_line:
            raise ValueError("Unexpected EOF before first region line (_read_resistivity_block_struct).")
        fmt = _detect_block_format(first_region_line)

        region_lines: list[str] = []
        all_rlines = [first_region_line] + [f.readline() for _ in range(nreg - 1)]
        for i, line in enumerate(all_rlines):
            if not line:
                raise ValueError(f"Unexpected EOF while reading region lines at i={i}.")
            ireg, rho, lo, hi, nn, flag = _parse_region_line(line, fmt=fmt)
            if ireg != i:
                raise ValueError(f"Expected region index {i} but got {ireg}.")
            region_lines.append(line)
            region_rho[i] = rho
            region_lo[i] = lo
            region_hi[i] = hi
            region_n[i] = nn
            region_flag[i] = flag

    # Ocean inference (optional)
    ocean_present = False
    if nreg > 1:
        if ocean is None:
            ocean_present = _infer_ocean_present(region_lines[1], fmt=fmt)
        else:
            ocean_present = bool(ocean)

    fixed_mask = np.zeros(nreg, dtype=bool)
    fixed_mask[0] = True
    fixed_mask |= (region_flag == 1)
    if nreg > 1 and ocean_present:
        fixed_mask[1] = True

    free_idx = np.where(~fixed_mask)[0].astype(np.int32)

    if model_trans.lower() == "log10":
        model_free = np.log10(region_rho[free_idx])
    elif model_trans.lower() in {"none", "rho"}:
        model_free = region_rho[free_idx].copy()
    else:
        raise ValueError(f"Unknown model_trans={model_trans!r}; use 'log10' or 'none'.")

    meta = {
        "source_model_file": str(model_path),
        "model_trans": str(model_trans),
        "ocean_present": bool(ocean_present),
        "air_rho": float(air_rho),
        "ocean_rho": float(ocean_rho),
        "created_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "history": [
            {
                "timestamp_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "action": "read_model_to_npz",
                "model_file": str(model_path),
            }
        ],
    }

    if out:
        print(
            f"_read_resistivity_block_struct: file={model_path.name}, fmt={fmt}, nelem={nelem}, nreg={nreg}, "
            f"ocean_present={ocean_present}, fixed={int(fixed_mask.sum())}, free={int(free_idx.size)}."
        )

    return {
        "nelem": int(nelem),
        "nreg": int(nreg),
        "fmt": fmt,                          # "v4" or "v5"
        "region_lines_raw": region_lines,    # original text lines (needed for v5 round-trip)
        "elem_region": elem_region,
        "region_rho": region_rho,
        "region_lo": region_lo,
        "region_hi": region_hi,
        "region_n": region_n,
        "region_flag": region_flag,
        "fixed_mask": fixed_mask,
        "free_idx": free_idx,
        "model_free": np.asarray(model_free, dtype=np.float64),
        "meta": meta,
    }


def _write_resistivity_block_struct(struct: dict, model_file: str | Path, *, out: bool = True) -> None:
    """Low-level writer for the resistivity-block structure."""
    out_path = Path(model_file)

    nelem = int(struct["nelem"])
    nreg = int(struct["nreg"])
    elem_region = np.asarray(struct["elem_region"], dtype=np.int64).ravel()
    region_rho = np.asarray(struct["region_rho"], dtype=np.float64).ravel()
    region_lo = np.asarray(struct["region_lo"], dtype=np.float64).ravel()
    region_hi = np.asarray(struct["region_hi"], dtype=np.float64).ravel()
    region_n = np.asarray(struct["region_n"], dtype=np.float64).ravel()
    region_flag = np.asarray(struct["region_flag"], dtype=np.int64).ravel()

    if elem_region.size != nelem:
        raise ValueError(f"_write_resistivity_block_struct: elem_region size mismatch: {elem_region.size} vs {nelem}.")
    if region_rho.size != nreg:
        raise ValueError(f"_write_resistivity_block_struct: region arrays size mismatch: {region_rho.size} vs {nreg}.")

    fmt = struct.get("fmt", "v4")
    region_lines_raw: list[str] | None = struct.get("region_lines_raw", None)

    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"{nelem:10d} {nreg:10d}\n")
        for i in range(nelem):
            f.write(f"{i:10d} {int(elem_region[i]):10d}\n")
        for i in range(nreg):
            if fmt == "v5" and region_lines_raw is not None:
                # Parse the stored raw line, update rhoXX (and scale YY/ZZ), re-format
                d = _parse_region_line_v5(region_lines_raw[i])
                new_rhoXX = float(region_rho[i])
                if d["aniso_type"] == _ANISO_ISO:
                    d["rhoXX"] = d["rhoYY"] = d["rhoZZ"] = new_rhoXX
                else:
                    ratio = new_rhoXX / d["rhoXX"] if d["rhoXX"] > 0 else 1.0
                    d["rhoYY"] = d["rhoYY"] * ratio
                    d["rhoZZ"] = d["rhoZZ"] * ratio
                    d["rhoXX"] = new_rhoXX
                f.write(_format_region_line_v5(d) + "\n")
            else:
                f.write(
                    _format_region_line(
                        ireg=int(i),
                        rho=float(region_rho[i]),
                        rho_lower=float(region_lo[i]),
                        rho_upper=float(region_hi[i]),
                        n=float(region_n[i]),
                        flag=int(region_flag[i]),
                    )
                    + "\n"
                )

    if out:
        print(f"_write_resistivity_block_struct: wrote {out_path} (fmt={fmt}, nelem={nelem}, nreg={nreg}).")


def _save_resistivity_block_npz(struct: dict, *, npz_file: str | Path, out: bool = True) -> None:
    """Save resistivity-block structure to NPZ with JSON metadata."""
    npz_path = Path(npz_file)

    meta_json = json.dumps(struct["meta"], sort_keys=True)
    np.savez_compressed(
        npz_path,
        nelem=np.asarray(struct["nelem"], dtype=np.int64),
        nreg=np.asarray(struct["nreg"], dtype=np.int64),
        elem_region=np.asarray(struct["elem_region"], dtype=np.int32),
        region_rho=np.asarray(struct["region_rho"], dtype=np.float64),
        region_lo=np.asarray(struct["region_lo"], dtype=np.float64),
        region_hi=np.asarray(struct["region_hi"], dtype=np.float64),
        region_n=np.asarray(struct["region_n"], dtype=np.float64),
        region_flag=np.asarray(struct["region_flag"], dtype=np.int32),
        fixed_mask=np.asarray(struct["fixed_mask"], dtype=np.bool_),
        free_idx=np.asarray(struct["free_idx"], dtype=np.int32),
        model_free=np.asarray(struct["model_free"], dtype=np.float64),
        meta_json=np.asarray(meta_json, dtype=object),
    )

    if out:
        print(f"_save_resistivity_block_npz: wrote {npz_path}.")


def _load_resistivity_block_npz(npz_file: str | Path) -> dict:
    """Load resistivity-block NPZ created by :func:`read_model_to_npz`."""
    p = Path(npz_file)
    with np.load(p, allow_pickle=True) as z:
        meta_json = z["meta_json"].item()
        meta = json.loads(meta_json) if isinstance(meta_json, str) else json.loads(str(meta_json))
        return {
            "nelem": int(np.asarray(z["nelem"]).ravel()[0]),
            "nreg": int(np.asarray(z["nreg"]).ravel()[0]),
            "elem_region": np.asarray(z["elem_region"], dtype=np.int32),
            "region_rho": np.asarray(z["region_rho"], dtype=np.float64),
            "region_lo": np.asarray(z["region_lo"], dtype=np.float64),
            "region_hi": np.asarray(z["region_hi"], dtype=np.float64),
            "region_n": np.asarray(z["region_n"], dtype=np.float64),
            "region_flag": np.asarray(z["region_flag"], dtype=np.int32),
            "fixed_mask": np.asarray(z["fixed_mask"], dtype=bool),
            "free_idx": np.asarray(z["free_idx"], dtype=np.int32),
            "model_free": np.asarray(z["model_free"], dtype=np.float64),
            "meta": meta,
        }


def _import_precision_sampler() -> Callable[..., np.ndarray]:
    """Import the preferred precision-matrix sampler from ``ensembles.py``.

    Returns a function with signature compatible with::

        sampler(R, n_samples=..., lam=..., solver_method=..., solver_kwargs=...,
                lam_mode=..., lam_alpha=..., lam_statistic=..., lam_min=..., rng=...)

    The current preferred implementation is ``ensembles.sample_rtr_full_rank``.
    """
    try:
        # Local import to avoid hard dependency during non-UQ use.
        import ensembles  # type: ignore

        if hasattr(ensembles, "sample_rtr_full_rank"):
            return ensembles.sample_rtr_full_rank  # type: ignore[attr-defined]
        raise ImportError("ensembles.sample_rtr_full_rank not found.")
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Precision sampler not available. Ensure ensembles.py is importable "
            "and provides sample_rtr_full_rank (cleaned version with lam_mode support)."
        ) from exc


def modify_data_fcn(
    template_file: str = "observe.dat",
    draw_from: Sequence[float | str] = ("normal", 0.0, 1.0),
    scalfac: float = 1.0,
    out: bool = True,
    *,
    rng: Generator | None = None,
    seed: int | None = None,
) -> None:
    """
    Simpler variant of :func:`modify_data` using existing error columns scaled
    by a factor `scalfac`.

    Parameters
    ----------
    template_file : str
        FEMTIC observe.dat path.
    draw_from : sequence
        Noise distribution spec.  The first element names the distribution;
        subsequent elements are parameters.  Supported distributions:

        - ``("normal", loc, scale)`` — Gaussian N(loc, scale²); ``loc`` and
          ``scale`` are *additive* offsets/factors applied on top of the
          per-datum error-scaled value.  In the typical case ``("normal", 0.0,
          1.0)`` the draw is simply ``Normal(val, err * scalfac)``.
        - ``("uniform", a, b)`` — Uniform[a, b] multiplied element-wise with
          the scaled error (centred draw: a=−1, b=1 gives the full ±err band).

        The ``loc`` / ``a`` / ``b`` parameters are provided for future
        extensibility; the usual setting is ``("normal", 0.0, 1.0)``.
    scalfac : float
        Scale factor applied to existing error columns before sampling.
        The effective standard deviation for datum *i* is
        ``err_i * scalfac``.
    out : bool
        If True, print status messages.
    rng : numpy.random.Generator, optional
        Random number generator.  Preferred over ``seed`` when the caller
        manages the generator directly.  If both ``rng`` and ``seed`` are
        None a fresh generator is created (non-reproducible).
    seed : int, optional
        Convenience seed.  Ignored when ``rng`` is provided.  Pass an integer
        for reproducible output.

    Notes
    -----
    This function preserves the existing relative error structure, only scales
    it and draws noise accordingly.  It is a simpler alternative to
    :func:`modify_data` that does not require re-parsing the file into an
    internal representation.

    Legacy: it takes the observation type from the first line of the file
    only, so it handles files with a single block type.  Station lines with
    4 to 6 tokens (owner / E-type columns) are recognised since 2026-10-22,
    but files with several blocks (e.g. MT plus the dummy VTF block of the
    ``OWNER_ELEMENT -1`` layout) need :func:`modify_data`.
    """
    # ---- RNG setup -------------------------------------------------------
    if rng is None:
        rng = default_rng(seed)

    # ---- parse draw_from -------------------------------------------------
    draw_seq = list(draw_from)
    dist_name = str(draw_seq[0]).lower() if draw_seq else "normal"
    if dist_name not in ("normal", "uniform"):
        raise ValueError(
            f"modify_data_fcn: unsupported draw_from distribution {draw_seq[0]!r}. "
            "Use 'normal' or 'uniform'."
        )

    if template_file is None:
        template_file = "observe.dat"

    with open(template_file, "r") as file:
        content = file.readlines()

    line0 = content[0].split()
    obs_type = line0[0]

    start_lines_datablock: list[int] = []
    for number, line in enumerate(content, 0):
        l = line.split()
        if len(l) == 2:
            start_lines_datablock.append(number)
            if out:
                print(" data block", l[0], "with", l[1], "sites begins at line", number)
        if "END" in l:
            start_lines_datablock.append(number - 1)
            if out:
                print(" no further data block in file")

    def _draw_one(val: float, err_scaled: float) -> float:
        """Draw a single perturbed datum using the configured distribution."""
        if not np.isfinite(err_scaled) or err_scaled <= 0.0:
            return val
        if dist_name == "normal":
            return float(rng.normal(loc=val, scale=err_scaled))
        else:  # uniform
            a = float(draw_seq[1]) if len(draw_seq) > 1 else -1.0
            b = float(draw_seq[2]) if len(draw_seq) > 2 else 1.0
            return float(val + rng.uniform(a, b) * err_scaled)

    num_datablock = len(start_lines_datablock) - 1
    for block in np.arange(num_datablock):
        start_block = start_lines_datablock[block]
        end_block = start_lines_datablock[block + 1]
        data_block = content[start_block:end_block]

        if out:
            print(np.shape(data_block))
        start_lines_site: list[int] = []
        num_freqs: list[int] = []
        for number, line in enumerate(data_block, 0):
            l = line.split()
            if len(l) in (4, 5, 6):   # ID H-ID [owner] [E-type] X Y
                if out:
                    print(l)
                start_lines_site.append(number)
                num_freqs.append(int(data_block[number + 1].split()[0]))
                if out:
                    print("  site", l[0], "begins at line", number)
            if "END" in l:
                start_lines_datablock.append(number - 1)
                if out:
                    print(" no further site block in file")
        if out:
            print("\n")

        num_sites = len(start_lines_site)
        for site in np.arange(num_sites):
            start_site = start_lines_site[site]
            end_site = start_site + num_freqs[site] + 2
            site_block = data_block[start_site:end_site]

            if "MT" in obs_type:
                dat_length = 8
                num_freq = int(site_block[1].split()[0])
                if out:
                    print("   site ", site, "has", num_freq, "frequencies")

                obs: list[list[float]] = []
                for line in site_block[2:]:
                    tmp = [float(x) for x in line.split()]
                    obs.append(tmp)

                for line in obs:
                    for ii in range(1, dat_length + 1):
                        val = line[ii]
                        err_scaled = line[ii + dat_length] * scalfac
                        line[ii] = _draw_one(val, err_scaled)

                for f in range(num_freq - 1):
                    site_block[f + 2] = "    ".join(
                        f"{x:.8E}" for x in obs[f]
                    ) + "\n"

            elif "VTF" in obs_type:
                dat_length = 4
                num_freq = int(site_block[1].split()[0])
                if out:
                    print("   site ", site, "has", num_freq, "frequencies")

                obs = []
                for line in site_block[2:]:
                    tmp = [float(x) for x in line.split()]
                    obs.append(tmp)

                for line in obs:
                    for ii in range(1, dat_length + 1):
                        val = line[ii]
                        err_scaled = line[ii + dat_length] * scalfac
                        line[ii] = _draw_one(val, err_scaled)

                for f in range(num_freq - 1):
                    site_block[f + 2] = "    ".join(
                        f"{x:.8E}" for x in obs[f]
                    ) + "\n"
            else:
                sys.exit(f"modify_data_fcn: {obs_type} not yet implemented! Exit.")

            data_block[start_site:end_site] = site_block

        content[start_block:end_block] = data_block

    with open(template_file, "w") as f:
        f.writelines(content)

    if out:
        print(f"File {template_file} successfully written.")


def get_femtic_sorted(files: Sequence[str], out: bool = True) -> list[str]:
    """
    Sort FEMTIC sensitivity matrix files of the form 'sensMatFreqXXXX'
    by their integer suffix and return a sorted list.

    Parameters
    ----------
    files : sequence of str
        File names.
    out : bool
        If True, print the sorted list.

    Returns
    -------
    listfiles : list of str
        Sorted file names.
    """
    numbers = [int(f[11:]) for f in files]
    numbers = sorted(numbers)

    listfiles = [f"sensMatFreq{ii}" for ii in numbers]
    if out:
        print(listfiles)

    return listfiles


def get_femtic_sites(
    imp_file: str = "result_MT.txt",
    vtf_file: str = "result_VTF.txt",
    pt_file: str = "results_PT.txt",
) -> None:
    """
    Generate sites_XXX.txt files from FEMTIC results files.

    Parameters
    ----------
    imp_file : str
        MT result file -> sites_MT.txt
    vtf_file : str
        VTF result file -> sites_VTF.txt
    pt_file : str
        PT result file -> sites_PT.txt

    Notes
    -----
    The function mirrors the original femtic.py behaviour but fixes some
    minor robustness issues. It writes files where each line is

        sitename sitename

    for each unique site encountered in the corresponding results file.
    """
    # MT
    if len(imp_file) > 0 and os.path.exists(imp_file):
        with open(imp_file, "r") as filein_imp:
            site = ""
            fileout_imp = open(imp_file.replace("results", "sites"), "w")
            filein_imp.readline()
            for line in filein_imp:
                nextsite = line.strip().split()[0]
                if nextsite != site:
                    fileout_imp.write(nextsite + " " + nextsite + "\n")
                    site = nextsite
            fileout_imp.close()
    else:
        if len(imp_file) > 0:
            print(imp_file, "does not exist!")
        else:
            print("imp_file not defined!")

    # VTF
    if len(vtf_file) > 0 and os.path.exists(vtf_file):
        with open(vtf_file, "r") as filein_vtf:
            site = ""
            fileout_vtf = open(vtf_file.replace("results", "sites"), "w")
            filein_vtf.readline()
            for line in filein_vtf:
                nextsite = line.strip().split()[0]
                if nextsite != site:
                    fileout_vtf.write(nextsite + " " + nextsite + "\n")
                    site = nextsite
            fileout_vtf.close()
    else:
        if len(vtf_file) > 0:
            print(vtf_file, "does not exist!")
        else:
            print("vtf_file not defined!")

    # PT
    if len(pt_file) > 0 and os.path.exists(pt_file):
        with open(pt_file, "r") as filein_pt:
            site = ""
            fileout_pt = open(pt_file.replace("results", "sites"), "w")
            filein_pt.readline()
            for line in filein_pt:
                nextsite = line.strip().split()[0]
                if nextsite != site:
                    fileout_pt.write(nextsite + " " + nextsite + "\n")
                    site = nextsite
            fileout_pt.close()
    else:
        if len(pt_file) > 0:
            print(pt_file, "does not exist!")
        else:
            print("pt_file not defined!")


def get_femtic_data(
    data_file: str,
    site_file: str,
    data_type: str = "rhophas",
    out: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Read FEMTIC results (MT, VTF or PT) and site information.

    Parameters
    ----------
    data_file : str
        results_XXX.txt file from FEMTIC.
    site_file : str
        site metadata CSV-like file with columns:
            name, lat, lon, elev, num
    data_type : {"rhophas", "imp", "vtf", "pt"}
        Type of FEMTIC results file.
    out : bool
        If True, print debugging info.

    Returns
    -------
    data_dict : dict
        Dictionary containing:
            - "sites": site indices (0-based)
            - "frq": frequencies
            - "per": periods
            - "lat", "lon", "elv"
            - "num": site index (0-based)
            - "nam": site name
            - "cal", "obs", "err" (arrays of appropriate shape)
    """
    data: list[list[float]] = []
    with open(data_file, "r") as f:
        iline = -1
        for line in f:
            iline += 1
            if iline == 0:
                continue
            l = [float(x) for x in line.split()]
            l[0] = int(l[0])
            data.append(l)
    data_arr = np.asarray(data, dtype=float)

    info: list[list[float | str]] = []
    with open(site_file, "r") as f:
        for line in f:
            l = line.split(",")
            l[1] = float(l[1])
            l[2] = float(l[2])
            l[3] = float(l[3])
            l[4] = int(l[4])
            info.append(l)
    info_arr = np.asarray(info, dtype=object)

    sites = np.unique(data_arr[:, 0]).astype(int) - 1

    head_dict: Dict[str, np.ndarray] = {
        "sites": sites,
        "frq": data_arr[:, 1],
        "per": 1.0 / data_arr[:, 1],
        "lat": np.asarray(info_arr[:, 1], dtype=float),
        "lon": np.asarray(info_arr[:, 2], dtype=float),
        "elv": np.asarray(info_arr[:, 3], dtype=float),
        "num": data_arr[:, 0].astype(int) - 1,
        "nam": np.asarray(info_arr[:, 0])[sites.astype(int)],
    }

    dtyp = data_type.lower()
    if "rhophas" in dtyp:
        type_dict = {
            "cal": data_arr[:, 2:10],
            "obs": data_arr[:, 10:18],
            "err": data_arr[:, 18:26],
        }
    elif "imp" in dtyp:
        ufact = 1.0e-4 / (4.0 * np.pi)
        type_dict = {
            "cal": ufact * data_arr[:, 2:10],
            "obs": ufact * data_arr[:, 10:18],
            "err": ufact * data_arr[:, 18:26],
        }
    elif "vtf" in dtyp:
        type_dict = {
            "cal": data_arr[:, 2:6],
            "obs": data_arr[:, 6:10],
            "err": data_arr[:, 10:14],
        }
    elif "pt" in dtyp:
        type_dict = {
            "cal": data_arr[:, 2:6],
            "obs": data_arr[:, 6:10],
            "err": data_arr[:, 10:14],
        }
    else:
        sys.exit(f"get_femtic_data: data type {dtyp} not implemented! Exit.")

    data_dict = {**head_dict, **type_dict}
    if out:
        print("get_femtic_data: loaded", data_type, "with shape", data_arr.shape)
    return data_dict


def collect_forward_response(
    result_files: Dict[str, str],
    site_file: str,
    data_kind: str = "rhophas",
    out: bool = True,
) -> Tuple[np.ndarray, list]:
    """
    Flatten one FEMTIC member's *calculated* forward response across one
    or more observation types into a single 1-D vector.

    Intended for building an ensemble data matrix (n_members, n_data) for
    ensemble-native sensitivity measures (e.g. SimRC / correlation
    sensitivity, Bobe, Keller & Van De Vijver, 2021,
    Geophysical Prospecting, doi:10.1111/1365-2478.13068) directly from
    per-member ``result_XXX.txt`` files, with no Jacobian required.

    Parameters
    ----------
    result_files : dict
        Mapping ``{data_type: path}`` for the ``result_XXX.txt`` files
        present in one ensemble member's run directory, e.g.
        ``{"rhophas": "run_003/result_MT.txt", "vtf": "run_003/result_VTF.txt"}``.
        Only entries whose path exists are used; a member missing every
        requested type raises ``FileNotFoundError``.
    site_file : str
        Site metadata file shared across the ensemble (see
        :func:`get_femtic_data`) -- normally identical for every member,
        since only the model (and hence the calculated response) differs
        across an RTO/GST ensemble, not the site geometry.
    data_kind : str, optional
        Passed to :func:`get_femtic_data` as ``data_type`` for every
        entry in ``result_files`` whose key does not itself look like a
        recognised type (``"imp"``/``"vtf"``/``"pt"``/``"rhophas"``); use
        per-type dict keys (e.g. ``"vtf"``) to mix types in one call.
    out : bool, optional
        Print a one-line summary per data type read.

    Returns
    -------
    d_cal : ndarray, shape (n_data,)
        Concatenated, flattened "cal" (calculated/forward) values across
        all data types found, in the order ``result_files`` is iterated
        (dict insertion order) -- this order must be identical for every
        ensemble member for the resulting per-member vectors to line up
        column-for-column.
    manifest : list of (str, int)
        ``(data_type, n_values)`` pairs recording how ``d_cal`` was
        assembled, for sanity-checking that every member produced the
        same composition/length before stacking into an ensemble matrix.

    Raises
    ------
    FileNotFoundError
        If none of the paths in ``result_files`` exist.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-08
    """
    chunks: list[np.ndarray] = []
    manifest: list[Tuple[str, int]] = []

    for dtyp, path in result_files.items():
        if not os.path.isfile(path):
            continue
        kind = dtyp if dtyp.lower() in ("imp", "vtf", "pt", "rhophas") else data_kind
        dd = get_femtic_data(path, site_file, data_type=kind, out=out)
        vals = np.asarray(dd["cal"], dtype=float).ravel()
        chunks.append(vals)
        manifest.append((dtyp, vals.size))

    if not chunks:
        raise FileNotFoundError(
            f"collect_forward_response: none of {list(result_files.values())} "
            f"exist."
        )

    d_cal = np.concatenate(chunks)
    if out:
        print(f"collect_forward_response: assembled {d_cal.size} values from "
              f"{[m[0] for m in manifest]}")

    return d_cal, manifest


def centroid_tetrahedron(nodes: np.ndarray) -> np.ndarray:
    """
    Compute centroid of a tetrahedron given node coordinates.

    Parameters
    ----------
    nodes : ndarray, shape (4, 3) or (3, 4)
        Node coordinates of the tetrahedron. Both shapes are accepted;
        the function will transpose if needed.

    Returns
    -------
    centre : ndarray, shape (3,)
        Centroid coordinates.
    """
    arr = np.asarray(nodes, dtype=float)
    if arr.shape == (3, 4):
        arr = arr.T
    if arr.shape != (4, 3):
        sys.exit("centroid_tetrahedron: Nodes shape must be (4,3) or (3,4)! Exit.")
    centre = np.mean(arr, axis=0)
    return centre


# ============================================================================
# SECTION 2: roughness / prior covariance / matrix tools
# Canonical implementations live in ensembles.py; imported here for
# backward-compatible access via femtic.<name>().
# ============================================================================

try:
    from ensembles import (  # type: ignore
        get_roughness,
        make_prior_cov,
        prune_inplace,
        prune_rebuild,
        dense_to_csr,
        save_spilu,
        load_spilu,
        matrix_reduce,
        check_sparse_matrix,
    )
except ImportError:  # pragma: no cover
    raise ImportError(
        "femtic.py requires ensembles.py to be importable for matrix/roughness tools. "
        "Ensure ensembles.py is on sys.path."
    )


# ============================================================================
# SECTION 4: mesh.dat + resistivity_block_iterX.dat → NPZ
# ============================================================================


#: Module-wide default for the optional x/y column swap of read_femtic_mesh().
#: False (default) = node coordinates exactly as stored in mesh.dat.
#: True = swap the first two columns on read (legacy femtic_viz.py behaviour,
#: for meshes stored as x = northing, y = easting, so that nodes[:, 0] is the
#: easting and nodes[:, 1] the northing). A script can set it once
#: (``fem.MESH_SWAP_XY = True``) and every reader/plotter picks it up.
MESH_SWAP_XY: bool = False


def read_femtic_mesh(
    mesh_path: str,
    swap_xy: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read a FEMTIC TETRA mesh file and return node coordinates and connectivity.

    This is the only mesh reader of the package: femtic_viz.py and the
    scripts call it (femtic_viz.py wraps the result in its ``FemticMesh``).

    Parameters
    ----------
    mesh_path : str
        Path to the mesh file (usually "mesh.dat").
    swap_xy : bool or None
        Swap the first two node-coordinate columns after reading.
        None (default) = use the module-level ``MESH_SWAP_XY`` (False).
        Only needed for meshes stored as (x = northing, y = easting); the
        result is then ``nodes[:, 0]`` = easting, ``nodes[:, 1]`` = northing.

    Returns
    -------
    nodes : ndarray, shape (nn, 3)
        Node coordinates [x, y, z] (z positive down), columns swapped if
        requested.
    conn : ndarray, shape (nelem, 4)
        Tetrahedral connectivity (0-based node indices).
    """
    if swap_xy is None:
        swap_xy = MESH_SWAP_XY
    with open(mesh_path, "r", errors="ignore") as f:
        header = f.readline().strip()
        if header.upper() != "TETRA":
            raise ValueError(f"Unsupported mesh type '{header}', expected 'TETRA'.")

        nn_line = f.readline().split()
        if not nn_line:
            raise ValueError("Missing node count after 'TETRA' header.")
        nn = int(nn_line[0])

        nodes = np.empty((nn, 3), dtype=float)
        for _ in range(nn):
            line = f.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading node coordinates.")
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Node line has too few columns: {line!r}")
            idx = int(parts[0])
            x, y, z = map(float, parts[1:4])
            if not (0 <= idx < nn):
                raise ValueError(f"Node index {idx} out of range 0..{nn-1}.")
            nodes[idx] = (x, y, z)

        nelem_line = f.readline().split()
        if not nelem_line:
            raise ValueError("Missing element count line after node block.")
        nelem = int(nelem_line[0])

        conn = np.empty((nelem, 4), dtype=int)
        for _ in range(nelem):
            line = f.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading element block.")
            parts = line.split()
            # element id, (optional extra indices), then the 4 vertex node ids
            if len(parts) < 5:
                raise ValueError(f"Element line has too few columns: {line!r}")
            ie = int(parts[0])
            n1, n2, n3, n4 = map(int, parts[-4:])
            if not (0 <= ie < nelem):
                raise ValueError(f"Element index {ie} out of range 0..{nelem-1}.")
            conn[ie] = (n1, n2, n3, n4)

    if swap_xy:
        nodes = nodes[:, [1, 0, 2]]
    return nodes, conn


def read_resistivity_block(block_path: str) -> Dict[str, np.ndarray]:
    """
    Read a FEMTIC resistivity_block_iterX.dat and return region-based data.

    Parameters
    ----------
    block_path : str
        Path to resistivity_block_iterX.dat file.

    Returns
    -------
    data : dict
        Keys:
            "nelem", "nreg",
            "region_of_elem",
            "region_rho", "region_rho_lower", "region_rho_upper",
            "region_n", "region_flag"
    """
    with open(block_path, "r", errors="ignore") as f:
        first = f.readline().split()
        if len(first) < 2:
            raise ValueError("First line must contain 'nelem nreg'.")
        nelem = int(first[0])
        nreg = int(first[1])

        region_of_elem = np.empty(nelem, dtype=int)
        for _ in range(nelem):
            line = f.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading element-region map.")
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Element-region line has too few columns: {line!r}")
            ie = int(parts[0])
            ireg = int(parts[1])
            if not (0 <= ie < nelem):
                raise ValueError(f"Element index {ie} out of range 0..{nelem-1}.")
            region_of_elem[ie] = ireg

        region_rho = np.empty(nreg, dtype=float)
        region_rho_lower = np.empty(nreg, dtype=float)
        region_rho_upper = np.empty(nreg, dtype=float)
        region_n = np.empty(nreg, dtype=float)
        region_flag = np.empty(nreg, dtype=int)
        # v5 per-block anisotropy arrays (filled for all blocks; zero for ISO)
        region_aniso_type = np.zeros(nreg, dtype=int)
        region_rhoYY = np.empty(nreg, dtype=float)
        region_rhoZZ = np.empty(nreg, dtype=float)
        region_strike = np.zeros(nreg, dtype=float)
        region_dip    = np.zeros(nreg, dtype=float)
        region_slant  = np.zeros(nreg, dtype=float)

        # Detect format from first region line
        first_region_line = f.readline()
        if not first_region_line:
            raise ValueError("Unexpected EOF before first region line (read_resistivity_block).")
        fmt = _detect_block_format(first_region_line)
        all_rlines = [first_region_line] + [f.readline() for _ in range(nreg - 1)]

        for line in all_rlines:
            if not line:
                raise ValueError("Unexpected EOF while reading region lines.")
            ireg, rho, rho_min, rho_max, n, flag = _parse_region_line(line, fmt=fmt)
            if not (0 <= ireg < nreg):
                raise ValueError(f"Region index {ireg} out of range 0..{nreg-1}.")
            region_rho[ireg] = rho
            region_rho_lower[ireg] = rho_min
            region_rho_upper[ireg] = rho_max
            region_n[ireg] = n
            region_flag[ireg] = flag
            if fmt == "v5":
                d = _parse_region_line_v5(line)
                region_aniso_type[ireg] = d["aniso_type"]
                region_rhoYY[ireg]      = d["rhoYY"]
                region_rhoZZ[ireg]      = d["rhoZZ"]
                region_strike[ireg]     = d["strike"]
                region_dip[ireg]        = d["dip"]
                region_slant[ireg]      = d["slant"]
            else:
                region_rhoYY[ireg] = rho
                region_rhoZZ[ireg] = rho

    result = {
        "nelem": np.array(nelem, dtype=int),
        "nreg": np.array(nreg, dtype=int),
        "fmt": fmt,
        "region_of_elem": region_of_elem,
        "region_rho": region_rho,
        "region_rho_lower": region_rho_lower,
        "region_rho_upper": region_rho_upper,
        "region_n": region_n,
        "region_flag": region_flag,
    }
    if fmt == "v5":
        result.update({
            "region_aniso_type": region_aniso_type,
            "region_rhoYY":      region_rhoYY,
            "region_rhoZZ":      region_rhoZZ,
            "region_strike":     region_strike,
            "region_dip":        region_dip,
            "region_slant":      region_slant,
        })
    return result


def build_element_arrays(
    nodes: np.ndarray,
    conn: np.ndarray,
    region_of_elem: np.ndarray,
    region_rho: np.ndarray,
    region_rho_lower: np.ndarray,
    region_rho_upper: np.ndarray,
    region_n: np.ndarray,
    region_flag: np.ndarray,
    clip_eps: float = 1.0e-30,
) -> Dict[str, np.ndarray]:
    """
    Build per-element arrays (centroids, log10 resistivity, bounds, flags, n).

    Parameters
    ----------
    nodes : ndarray, shape (nn, 3)
    conn : ndarray, shape (nelem, 4)
    region_of_elem : ndarray, shape (nelem,)
    region_rho, region_rho_lower, region_rho_upper : ndarray, shape (nreg,)
    region_n : ndarray, shape (nreg,)
    region_flag : ndarray, shape (nreg,)
    clip_eps : float
        Values smaller than this are clipped before log10.

    Returns
    -------
    arrays : dict
        Element-based arrays, including:
            centroid, region, log10_resistivity,
            rho_lower, rho_upper, flag, n
    """
    nodes = np.asarray(nodes, dtype=float)
    conn = np.asarray(conn, dtype=int)
    region_of_elem = np.asarray(region_of_elem, dtype=int)

    nelem = conn.shape[0]
    if region_of_elem.shape[0] != nelem:
        raise ValueError("region_of_elem length does not match number of elements.")

    coords = nodes[conn]
    centroid = coords.mean(axis=1)

    rho = np.clip(region_rho, clip_eps, np.inf)
    rho_min = np.clip(region_rho_lower, clip_eps, np.inf)
    rho_max = np.clip(region_rho_upper, clip_eps, np.inf)

    rid = region_of_elem
    rho_elem = rho[rid]
    rho_min_elem = rho_min[rid]
    rho_max_elem = rho_max[rid]
    n_elem = region_n[rid]
    flag_elem = region_flag[rid]

    log10_rho = np.log10(rho_elem)
    log10_rho_min = np.log10(rho_min_elem)
    log10_rho_max = np.log10(rho_max_elem)

    return {
        "centroid": centroid,
        "region": rid,
        "log10_resistivity": log10_rho,
        "rho_lower": log10_rho_min,
        "rho_upper": log10_rho_max,
        "flag": flag_elem,
        "n": n_elem,
    }


def tet_volumes(nodes: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Compute the volume of each tetrahedron (vectorised).

    Uses the scalar triple product: V = |det([b-a, c-a, d-a])| / 6.

    Parameters
    ----------
    nodes : ndarray, shape (nn, 3)
        Node coordinates.
    conn : ndarray, shape (nelem, 4)
        Tetrahedral connectivity (0-based node indices).

    Returns
    -------
    vol : ndarray, shape (nelem,)
        Absolute volumes in the same units as the node coordinates cubed.
    """
    v = nodes[conn]                        # (nelem, 4, 3)
    a, b, c, d = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    cross = np.cross(b - a, c - a)         # (nelem, 3)
    det   = (cross * (d - a)).sum(axis=1)  # (nelem,)
    return np.abs(det) / 6.0


def build_region_geometry(
    nodes: np.ndarray,
    conn: np.ndarray,
    elem_region: np.ndarray,
    free_idx: np.ndarray,
) -> tuple:
    """Compute volume-weighted centroid and total volume for each free region.

    Parameters
    ----------
    nodes : ndarray, shape (nn, 3)
        Node coordinates.
    conn : ndarray, shape (nelem, 4)
        Tetrahedral connectivity (0-based node indices).
    elem_region : ndarray, shape (nelem,)
        Region index assigned to each element.
    free_idx : ndarray, shape (n_free,)
        Ordered sequence of region indices that are free (inversion parameters).

    Returns
    -------
    region_ctr : ndarray, shape (n_free, 3)
        Volume-weighted centroid ``[x, y, z]`` for each free region.
    region_vol : ndarray, shape (n_free,)
        Total volume (m³) for each free region.  Regions with no assigned
        elements receive centroid ``[0, 0, 0]`` and volume ``0``.
    """
    elem_ctr = nodes[conn].mean(axis=1)        # (nelem, 3)
    elem_vol = tet_volumes(nodes, conn)         # (nelem,)

    n_free = len(free_idx)
    region_ctr = np.zeros((n_free, 3), dtype=float)
    region_vol = np.zeros(n_free,      dtype=float)

    for k, ireg in enumerate(free_idx):
        sel = elem_region == ireg
        if np.any(sel):
            vols = elem_vol[sel]
            region_vol[k] = vols.sum()
            region_ctr[k] = (vols[:, np.newaxis] * elem_ctr[sel]).sum(axis=0) / region_vol[k]

    return region_ctr, region_vol


def brick_mask(
    centroids: np.ndarray,
    *,
    center: Sequence[float],
    axes: Sequence[float],
    angles_deg: Sequence[float] = (0.0, 0.0, 0.0),
    convention: Literal["zyx", "sds"] = "zyx",
) -> np.ndarray:
    """Compute a boolean mask for points inside a rotated rectangular prism (brick).

    The brick is defined by its centre, half-extents along each local axis, and
    a rotation that maps local axes to global coordinates.  The containment test
    in the local frame is:

        |x'| ≤ a  AND  |y'| ≤ b  AND  |z'| ≤ c

    Parameters
    ----------
    centroids : ndarray, shape (n, 3)
        Point coordinates (typically element or region centroids).
    center : sequence of float
        Brick centre ``(cx, cy, cz)`` in the same coordinate system as centroids.
    axes : sequence of float
        Half-extents ``(a, b, c)`` along the local x, y, z axes.  Must be positive.
    angles_deg : sequence of float, optional
        Rotation angles in degrees.  Interpretation depends on ``convention``.
        Default is no rotation.
    convention : {"zyx", "sds"}
        Rotation convention — same options as :func:`ellipsoid_mask`.

        - ``"zyx"``: intrinsic Z-Y-X (yaw, pitch, roll).
        - ``"sds"``: strike/dip/slant.

    Returns
    -------
    ndarray, shape (n,)
        Boolean mask where True indicates the point lies inside (or on) the brick.

    Raises
    ------
    ValueError
        If input shapes or parameters are invalid.
    """
    pts = np.asarray(centroids, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"brick_mask: centroids must have shape (n,3); got {pts.shape}.")

    c = np.asarray(list(center), dtype=float).ravel()
    if c.size != 3:
        raise ValueError(f"brick_mask: center must have length 3; got {c.size}.")

    ax = np.asarray(list(axes), dtype=float).ravel()
    if ax.size != 3:
        raise ValueError(f"brick_mask: axes must have length 3; got {ax.size}.")
    if np.any(ax <= 0.0) or not np.all(np.isfinite(ax)):
        raise ValueError("brick_mask: axes must be finite and > 0.")

    conv = str(convention).strip().lower()
    if conv == "zyx":
        R = _rotation_matrix_zyx(angles_deg)
    elif conv == "sds":
        R = _rotation_matrix_sds(angles_deg)
    else:
        raise ValueError(f"brick_mask: unsupported convention={convention!r}.")

    local = (pts - c[None, :]) @ R   # (n, 3) in rotated frame
    return (
        (np.abs(local[:, 0]) <= ax[0]) &
        (np.abs(local[:, 1]) <= ax[1]) &
        (np.abs(local[:, 2]) <= ax[2])
    )


def _rotation_matrix_zyx(angles_deg: Sequence[float]) -> np.ndarray:
    """Return a 3x3 rotation matrix for intrinsic Z-Y-X (yaw-pitch-roll) rotations.

    Parameters
    ----------
    angles_deg : sequence of float
        Three angles in degrees interpreted as ``(yaw_z, pitch_y, roll_x)``.
        The rotations are applied in the order:

            1) yaw about global z-axis
            2) pitch about global y-axis
            3) roll about global x-axis

        The returned matrix ``R`` maps **local** coordinates to **global** coordinates:

            p_global = R @ p_local

        Therefore, to transform a global point into the local ellipsoid frame, use:

            p_local = R.T @ (p_global - center)

    Returns
    -------
    ndarray, shape (3, 3)
        Rotation matrix.

    Notes
    -----
    This convention is chosen because it is common in geoscience workflows and easy
    to invert (via transpose). If you need a different convention, implement a
    dedicated helper and use it in :func:`ellipsoid_mask`.
    """
    ang = np.asarray(list(angles_deg), dtype=float).ravel()
    if ang.size != 3:
        raise ValueError(f"_rotation_matrix_zyx: expected 3 angles, got {ang.size}.")
    yaw, pitch, roll = np.deg2rad(ang)

    cz, sz = float(np.cos(yaw)), float(np.sin(yaw))
    cy, sy = float(np.cos(pitch)), float(np.sin(pitch))
    cx, sx = float(np.cos(roll)), float(np.sin(roll))

    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)

    # Intrinsic Z-Y-X
    return Rz @ Ry @ Rx


def _rotation_matrix_sds(angles_deg: Sequence[float]) -> np.ndarray:
    """Return a 3x3 rotation matrix for strike/dip/slant angles.

    Parameters
    ----------
    angles_deg : sequence of float
        Three angles in degrees interpreted as ``(strike, dip, slant)``.

        This uses a common geophysical Euler-angle convention:

            R = Rz(strike) @ Rx(dip) @ Rz(slant)

        where rotations are **right-handed** about the indicated axes, and the
        returned matrix ``R`` maps **local** coordinates to **global** coordinates:

            p_global = R @ p_local

        To transform a global point into the local ellipsoid frame:

            p_local = R.T @ (p_global - center)

    Returns
    -------
    ndarray, shape (3, 3)
        Rotation matrix.

    Notes
    -----
    The meaning of strike depends on your coordinate system. This implementation
    treats ``strike`` as a right-handed rotation about the +z axis in the model
    coordinate system.

    If your strike is defined clockwise from North (common in geology), convert
    to a mathematical CCW-from +x convention before calling, e.g.:

        strike_math = 90.0 - strike_geo
    """
    ang = np.asarray(list(angles_deg), dtype=float).ravel()
    if ang.size != 3:
        raise ValueError(f"_rotation_matrix_sds: expected 3 angles, got {ang.size}.")
    strike, dip, slant = np.deg2rad(ang)

    cz1, sz1 = float(np.cos(strike)), float(np.sin(strike))
    cx, sx = float(np.cos(dip)), float(np.sin(dip))
    cz2, sz2 = float(np.cos(slant)), float(np.sin(slant))

    Rz1 = np.array([[cz1, -sz1, 0.0], [sz1, cz1, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    Rz2 = np.array([[cz2, -sz2, 0.0], [sz2, cz2, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    return Rz1 @ Rx @ Rz2


def ellipsoid_mask(
    centroids: np.ndarray,
    *,
    center: Sequence[float],
    axes: Sequence[float],
    angles_deg: Sequence[float] = (0.0, 0.0, 0.0),
    convention: Literal["zyx", "sds"] = "zyx",
) -> np.ndarray:
    """Compute a boolean mask for points inside a rotated ellipsoid.

    Parameters
    ----------
    centroids : ndarray, shape (n, 3)
        Point coordinates (typically element centroids).
    center : sequence of float
        Ellipsoid centre ``(cx, cy, cz)`` in the same coordinate system as centroids.
    axes : sequence of float
        Semi-axis lengths ``(a, b, c)``. Must be positive.
    angles_deg : sequence of float, optional
        Rotation angles in degrees. Interpretation depends on ``convention``.
        Default is no rotation.
    convention : {"zyx", "sds"}
        Rotation convention.

        - ``"zyx"``: intrinsic Z-Y-X (yaw, pitch, roll), see :func:`_rotation_matrix_zyx`.
        - ``"sds"``: strike/dip/slant, see :func:`_rotation_matrix_sds`.

    Returns
    -------
    ndarray, shape (n,)
        Boolean mask where True indicates the point lies inside (or on) the ellipsoid:

            (x/a)^2 + (y/b)^2 + (z/c)^2 <= 1

        after translating by ``center`` and rotating into the ellipsoid frame.

    Raises
    ------
    ValueError
        If input shapes or parameters are invalid.
    """
    pts = np.asarray(centroids, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"ellipsoid_mask: centroids must have shape (n,3); got {pts.shape}.")

    c = np.asarray(list(center), dtype=float).ravel()
    if c.size != 3:
        raise ValueError(f"ellipsoid_mask: center must have length 3; got {c.size}.")

    ax = np.asarray(list(axes), dtype=float).ravel()
    if ax.size != 3:
        raise ValueError(f"ellipsoid_mask: axes must have length 3; got {ax.size}.")
    if np.any(ax <= 0.0) or not np.all(np.isfinite(ax)):
        raise ValueError("ellipsoid_mask: axes must be finite and > 0.")

    conv = str(convention).strip().lower()
    if conv == "zyx":
        R = _rotation_matrix_zyx(angles_deg)
    elif conv == "sds":
        R = _rotation_matrix_sds(angles_deg)
    else:
        raise ValueError(f"ellipsoid_mask: unsupported convention={convention!r}.")

    # Transform to local ellipsoid coordinates: p_local = R^T (p - c)
    local = (pts - c[None, :]) @ R  # (p-c) @ R == (R^T (p-c))^T, but we need per-row
    # Above uses row-vectors; equivalent to local_i = (p_i-c) * R
    # Test quadratic form
    q = (local[:, 0] / ax[0]) ** 2 + (local[:, 1] / ax[1]) ** 2 + (local[:, 2] / ax[2]) ** 2
    return q <= 1.0


def ellipsoid_fill_element_npz(
    npz_in: str | Path,
    npz_out: str | Path,
    *,
    center: Sequence[float],
    axes: Sequence[float],
    angles_deg: Sequence[float] = (0.0, 0.0, 0.0),
    angle_convention: Literal["zyx", "sds"] = "zyx",
    fill_value: float,
    fill_space: Literal["log10", "rho"] = "log10",
    fill_flag: int = 0,
    fill_bounds: tuple[float, float] | None = None,
    fill_n: float = 1.0,
    respect_fixed: bool = True,
    out: bool = True,
) -> Path:
    """Fill an ellipsoidal region (by element centroids) in an *element* NPZ model.

    This helper operates on the NPZ format produced by :func:`mesh_and_block_to_npz`,
    i.e. the file that contains:

    - ``nodes``, ``conn`` (mesh)
    - ``region_of_elem`` and per-region tables (``region_rho``, bounds, flags, ...)
    - per-element arrays (``centroid``, ``log10_resistivity``, ...)

    Because FEMTIC resistivity blocks are region-based, a *spatially local* edit is
    implemented by:

    1) creating a **new region** with the requested resistivity (``fill_value``),
    2) re-assigning elements whose centroids fall inside the ellipsoid to that new region,
    3) updating the per-element arrays so they remain consistent.

    Fixed-region compatibility
    --------------------------
    If ``respect_fixed=True`` (default), elements belonging to fixed regions are not
    re-assigned. Fixed regions are defined as:

    - region 0 (air) always treated as fixed for this operation
    - any region with ``region_flag == 1``

    Parameters
    ----------
    npz_in, npz_out
        Input and output NPZ paths.
    center, axes, angles_deg, angle_convention
        Ellipsoid parameters; see :func:`ellipsoid_mask`.
    fill_value
        Fill value for the new region. Interpreted according to ``fill_space``.
    fill_space
        ``"log10"`` (default) means ``fill_value`` is log10(ρ) and is converted to ρ.
        ``"rho"`` means ``fill_value`` is ρ in Ωm.
    fill_flag
        Region flag for the new region (default 0 = free). Use 1 to make the filled
        region fixed in subsequent workflows.
    fill_bounds
        Optional (rho_lower, rho_upper) bounds for the new region (in Ωm). If None,
        bounds are set equal to the fill resistivity.
    fill_n
        Region ``n`` value written for the new region (stored as float).
    respect_fixed
        If True, do not re-assign elements that belong to fixed regions.
    out
        If True, print a one-line summary.

    Returns
    -------
    Path
        Path to the written NPZ.

    Raises
    ------
    KeyError
        If required NPZ fields are missing.
    ValueError
        If shapes/parameters are inconsistent.

    Author: Volker Rath (DIAS)
    Created with the help of ChatGPT (GPT-5 Thinking) on 2026-01-03 (UTC)
    """
    p_in = Path(npz_in)
    with np.load(p_in, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}

    required = [
        "nodes",
        "conn",
        "region_of_elem",
        "region_rho",
        "region_rho_lower",
        "region_rho_upper",
        "region_n",
        "region_flag",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"ellipsoid_fill_element_npz: NPZ missing required fields: {missing}")

    nodes = np.asarray(data["nodes"], dtype=float)
    conn = np.asarray(data["conn"], dtype=int)
    region_of_elem = np.asarray(data["region_of_elem"], dtype=int).ravel()

    nelem = int(region_of_elem.size)
    if conn.shape[0] != nelem:
        raise ValueError(
            "ellipsoid_fill_element_npz: conn and region_of_elem inconsistent: "
            f"conn has {conn.shape[0]} elements, region_of_elem has {nelem}."
        )

    # Centroids: use stored centroids if present, otherwise compute.
    if "centroid" in data:
        centroid = np.asarray(data["centroid"], dtype=float)
        if centroid.shape != (nelem, 3):
            raise ValueError(
                f"ellipsoid_fill_element_npz: centroid shape mismatch: {centroid.shape} vs ({nelem},3)."
            )
    else:
        centroid = nodes[conn].mean(axis=1)

    # Compute mask for elements inside ellipsoid
    inside = ellipsoid_mask(centroid, center=center, axes=axes, angles_deg=angles_deg, convention=angle_convention)

    region_rho = np.asarray(data["region_rho"], dtype=float).ravel()
    region_rho_lo = np.asarray(data["region_rho_lower"], dtype=float).ravel()
    region_rho_hi = np.asarray(data["region_rho_upper"], dtype=float).ravel()
    region_n = np.asarray(data["region_n"], dtype=float).ravel()
    region_flag = np.asarray(data["region_flag"], dtype=int).ravel()

    nreg_old = int(region_rho.size)
    if any(arr.size != nreg_old for arr in [region_rho_lo, region_rho_hi, region_n, region_flag]):
        raise ValueError("ellipsoid_fill_element_npz: region arrays must all have length nreg.")

    # Determine elements allowed to change
    if respect_fixed:
        fixed_regions = set([0])
        fixed_regions.update(np.where(region_flag == 1)[0].tolist())
        can_change = ~np.isin(region_of_elem, np.asarray(sorted(fixed_regions), dtype=int))
        sel = inside & can_change
    else:
        sel = inside

    # Convert fill value to rho
    fs = str(fill_space).strip().lower()
    if fs == "log10":
        rho_fill = float(10.0 ** float(fill_value))
    elif fs in {"rho", "none"}:
        rho_fill = float(fill_value)
    else:
        raise ValueError(f"ellipsoid_fill_element_npz: fill_space must be 'log10' or 'rho', got {fill_space!r}.")

    if not np.isfinite(rho_fill) or rho_fill <= 0.0:
        raise ValueError("ellipsoid_fill_element_npz: fill resistivity must be finite and > 0.")

    if fill_bounds is None:
        rho_lo_fill = rho_fill
        rho_hi_fill = rho_fill
    else:
        rho_lo_fill = float(fill_bounds[0])
        rho_hi_fill = float(fill_bounds[1])

    # Append new region
    new_reg = nreg_old
    region_rho = np.concatenate([region_rho, np.array([rho_fill], dtype=float)])
    region_rho_lo = np.concatenate([region_rho_lo, np.array([rho_lo_fill], dtype=float)])
    region_rho_hi = np.concatenate([region_rho_hi, np.array([rho_hi_fill], dtype=float)])
    region_n = np.concatenate([region_n, np.array([float(fill_n)], dtype=float)])
    region_flag = np.concatenate([region_flag, np.array([int(fill_flag)], dtype=int)])

    # Reassign selected elements to new region
    region_of_elem_new = region_of_elem.copy()
    region_of_elem_new[sel] = int(new_reg)

    # Update derived per-element arrays if they exist
    rid = region_of_elem_new
    clip_eps = 1.0e-30
    rho_clip = np.clip(region_rho, clip_eps, np.inf)
    rho_lo_clip = np.clip(region_rho_lo, clip_eps, np.inf)
    rho_hi_clip = np.clip(region_rho_hi, clip_eps, np.inf)

    log10_rho = np.log10(rho_clip[rid])
    log10_rho_lo = np.log10(rho_lo_clip[rid])
    log10_rho_hi = np.log10(rho_hi_clip[rid])
    flag_elem = region_flag[rid]
    n_elem = region_n[rid]

    # Write output NPZ preserving all keys, updating the consistent ones
    data["nreg"] = np.array(int(new_reg + 1), dtype=int)
    data["region_rho"] = region_rho
    data["region_rho_lower"] = region_rho_lo
    data["region_rho_upper"] = region_rho_hi
    data["region_n"] = region_n
    data["region_flag"] = region_flag
    data["region_of_elem"] = region_of_elem_new

    if "region" in data:
        data["region"] = region_of_elem_new
    if "log10_resistivity" in data:
        data["log10_resistivity"] = log10_rho
    if "rho_lower" in data:
        data["rho_lower"] = log10_rho_lo
    if "rho_upper" in data:
        data["rho_upper"] = log10_rho_hi
    if "flag" in data:
        data["flag"] = flag_elem
    if "n" in data:
        data["n"] = n_elem
    if "centroid" not in data:
        data["centroid"] = centroid

    p_out = Path(npz_out)
    np.savez_compressed(p_out, **data)

    if out:
        n_inside = int(inside.sum())
        n_sel = int(sel.sum())
        print(
            f"ellipsoid_fill_element_npz: in={p_in.name}, out={p_out.name}, "
            f"inside={n_inside}, modified={n_sel}, new_region={new_reg}."
        )

    return p_out
def save_element_npz_with_mesh_and_regions(
    out_path: str,
    nodes: np.ndarray,
    conn: np.ndarray,
    block: Dict[str, np.ndarray],
    arrays: Dict[str, np.ndarray],
) -> None:
    """
    Save mesh, region data, and element arrays into a compressed NPZ file.

    Parameters
    ----------
    out_path : str
        Output npz path.
    nodes : ndarray, shape (nn, 3)
    conn : ndarray, shape (nelem, 4)
    block : dict
        Region-level data from :func:`read_resistivity_block`.
    arrays : dict
        Element arrays from :func:`build_element_arrays`.
    """
    np.savez_compressed(
        out_path,
        nodes=nodes,
        conn=conn,
        nelem=block["nelem"],
        nreg=block["nreg"],
        region_of_elem=block["region_of_elem"],
        region_rho=block["region_rho"],
        region_rho_lower=block["region_rho_lower"],
        region_rho_upper=block["region_rho_upper"],
        region_n=block["region_n"],
        region_flag=block["region_flag"],
        **arrays,
    )


def mesh_and_block_to_npz(
    mesh_path: str,
    rho_block_path: str,
    out_npz: str,
) -> None:
    """
    High-level helper: mesh.dat + resistivity_block_iterX.dat → element NPZ.

    Parameters
    ----------
    mesh_path : str
        FEMTIC mesh.dat.
    rho_block_path : str
        FEMTIC resistivity_block_iterX.dat.
    out_npz : str
        Output npz file.
    """
    nodes, conn = read_femtic_mesh(mesh_path)
    block = read_resistivity_block(rho_block_path)
    arrays = build_element_arrays(
        nodes=nodes,
        conn=conn,
        region_of_elem=block["region_of_elem"],
        region_rho=block["region_rho"],
        region_rho_lower=block["region_rho_lower"],
        region_rho_upper=block["region_rho_upper"],
        region_n=block["region_n"],
        region_flag=block["region_flag"],
    )
    save_element_npz_with_mesh_and_regions(out_npz, nodes, conn, block, arrays)


# ============================================================================
# SECTION 5: NPZ → VTK/VTU
# ============================================================================


def npz_to_unstructured_grid(npz_path: str):
    """
    Build a PyVista UnstructuredGrid from a FEMTIC NPZ file.

    Parameters
    ----------
    npz_path : str
        NPZ created by :func:`mesh_and_block_to_npz`.

    Returns
    -------
    grid : pyvista.UnstructuredGrid
        Unstructured grid with cell_data fields.
    """
    try:
        import pyvista as pv
    except Exception as exc:  # pragma: no cover
        raise ImportError("pyvista is required for VTK export.") from exc

    data = np.load(npz_path)
    if "nodes" not in data or "conn" not in data:
        raise KeyError("NPZ must at least contain 'nodes' and 'conn'.")

    nodes = np.asarray(data["nodes"], dtype=float)
    conn = np.asarray(data["conn"], dtype=int)

    nelem = conn.shape[0]
    if conn.shape[1] != 4:
        raise ValueError("Connectivity must have 4 nodes per element (tetra).")

    n_per_cell = 4
    cells = np.hstack(
        [np.full((nelem, 1), n_per_cell, dtype=np.int64), conn.astype(np.int64)]
    ).ravel()

    try:
        celltypes = np.full(nelem, pv.CellType.TETRA, dtype=np.uint8)
    except Exception:  # old pyvista
        celltypes = np.full(nelem, 10, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, celltypes, nodes)

    preferred_keys = [
        "log10_resistivity",
        "rho_lower",
        "rho_upper",
        "flag",
        "n",
        "region",
        "region_of_elem",
    ]
    for key in preferred_keys:
        if key in data:
            arr = np.asarray(data[key])
            if arr.shape[0] == nelem:
                name = "region" if key == "region_of_elem" else key
                grid.cell_data[name] = arr

    return grid


def save_vtk_from_npz(
    npz_path: str,
    out_vtu: str,
    out_legacy: Optional[str] = None,
    scalar_name: str = "log10_resistivity",
) -> None:
    """
    Export a FEMTIC NPZ model to VTK/VTU unstructured grid file(s).

    Parameters
    ----------
    npz_path : str
    out_vtu : str
        VTU output file.
    out_legacy : str, optional
        Optional legacy .vtk file.
    scalar_name : str
        Name of scalar to use for plotting.
    """
    grid = npz_to_unstructured_grid(npz_path)
    grid.save(out_vtu)
    print("Wrote VTU:", out_vtu)

    if out_legacy is not None:
        grid.save(out_legacy)
        print("Wrote legacy VTK:", out_legacy)

    if scalar_name in grid.cell_data:
        print(f"Scalar '{scalar_name}' available for plotting.")
    else:
        print(f"Scalar '{scalar_name}' not present in grid.cell_data.")


# ============================================================================
# ============================================================================
# SECTION 6: NPZ ↔ HDF5 / NetCDF
# ============================================================================


def npz_to_hdf5(
    npz_path: str,
    hdf5_path: str,
    group: str = "femtic_model",
    compression: str = "gzip",
    compression_opts: int = 4,
) -> None:
    """
    Write all arrays from a FEMTIC NPZ file to an HDF5 file.

    Parameters
    ----------
    npz_path : str
        Input NPZ file created by :func:`mesh_and_block_to_npz`.
    hdf5_path : str
        Output HDF5 file.
    group : str, optional
        Name of the top-level group into which all datasets are written.
    compression : str, optional
        HDF5 compression method for datasets (default "gzip").
    compression_opts : int, optional
        Compression level (only used for some compressors such as "gzip").

    Notes
    -----
    - Each key in the NPZ is written as one dataset under the given group.
    - Scalar values (0-D arrays) are written as scalar datasets.
    - Basic attributes "source_npz" and "created_by" are attached to the group.

    Author: Volker Rath (DIAS)
    Created by ChatGPT (GPT-5 Thinking) on 2025-12-12
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("h5py is required for npz_to_hdf5().") from exc

    data = np.load(npz_path)
    with h5py.File(hdf5_path, "w") as h5:
        g = h5.create_group(group)
        g.attrs["source_npz"] = str(npz_path)
        g.attrs["created_by"] = "femtic.npz_to_hdf5"

        for key in data.files:
            arr = data[key]
            if arr.shape == ():
                dset = g.create_dataset(key, data=arr[()])
            else:
                dset = g.create_dataset(
                    key,
                    data=arr,
                    compression=compression,
                    compression_opts=compression_opts,
                )
            dset.attrs["dtype"] = str(arr.dtype)


def hdf5_to_npz(
    hdf5_path: str,
    npz_path: str,
    group: str = "femtic_model",
) -> None:
    """
    Convert a FEMTIC-style HDF5 file back to NPZ.

    Parameters
    ----------
    hdf5_path : str
        Input HDF5 file previously written by :func:`npz_to_hdf5`.
    npz_path : str
        Output NPZ file path.
    group : str, optional
        Name of the group that contains the FEMTIC datasets. If the group
        is not found, the HDF5 root is used instead.

    Notes
    -----
    The function simply restores one NPZ field per dataset contained in
    the group.

    Author: Volker Rath (DIAS)
    Created by ChatGPT (GPT-5 Thinking) on 2025-12-12
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("hdf5_to_npz requires the 'h5py' package.") from exc

    import numpy as _np

    with h5py.File(hdf5_path, "r") as h5:
        if group in h5:
            g = h5[group]
        else:
            g = h5
        arrays: dict[str, _np.ndarray] = {}
        for key, item in g.items():
            if isinstance(item, h5py.Dataset):
                arrays[key] = _np.array(item[()])

    _np.savez(npz_path, **arrays)


def read_h5_sensitivity(
    h5_path: str,
    group: str | None = None,
    cumsens_key: str = "raw",
    jacobian_key: str = "jacobian",
    error_key: str | None = "data_errors",
    normalize: bool = False,
    out: bool = True,
) -> np.ndarray:
    """
    Read (or derive) a per-free-parameter cumulative sensitivity vector,
    either from a FEMTIC ``results_iterX.h5`` file's precomputed
    ``/model/sensitivity/*`` datasets, or derived from a ``jacobian.h5``
    file's raw Jacobian.

    Schema
    ------
    As of 2026-09-13 this schema is settled (see
    :mod:`Section 6a <femtic>`/``OutputHDF5.h`` in the FEMTIC C++ source
    tree) -- this function was originally written against a provisional
    schema before that pipeline existed; the defaults below now match the
    real files, and the ``*_key``/``group`` arguments remain configurable
    for anyone reading an older or customised export. Two alternative
    contents are supported, tried in this order:

    1. A pre-computed 1-D dataset ``cumsens_key`` (default ``"raw"``),
       shape ``(n_free,)`` -- used as-is if present. FEMTIC itself writes
       exactly this at ``results_iterX.h5``'s ``/model/sensitivity/raw``
       (and ``/model/sensitivity/volume_normalised`` as an alternative --
       pass ``cumsens_key="volume_normalised"`` for the volume-normalised
       version), whenever sensitivity was computed for that iteration; see
       ``getSensitivityScalarValuesReduced()``/``outputModelToHDF5()`` in
       the FEMTIC C++ source. `group` defaults to `None`, which this
       function's lookup treats as "try the file root, then
       ``model/sensitivity`` automatically" -- so
       ``read_h5_sensitivity("results_iter7.h5")`` with no other arguments
       works out of the box against FEMTIC's own output.
    2. A 2-D Jacobian/sensitivity-matrix dataset ``jacobian_key`` (default
       ``"jacobian"``), shape ``(n_data, n_free)``, with entries
       G_ij = d(log d_i) / d(log m_j) -- the standard FEMTIC sensitivity
       convention (cf. Christiansen & Auken, 2012, Geophysics 77, WB171).
       This matches ``jacobian.h5``'s ``/jacobian`` dataset (root-level, no
       group needed -- see ``outputJacobianToHDF5()``). The cumulative
       sensitivity is then computed here as

           S_j = sum_i |G_ij|                      (error_key is None)
           S_j = sum_i |G_ij| / sigma_i             (error_key given)

       i.e. optionally weighted by the inverse of a 1-D per-datum error
       vector ``error_key`` (default ``"data_errors"``, shape
       ``(n_data,)``, matching ``jacobian.h5``'s ``/data_errors``),
       matching the error-normalised sensitivity used by Christiansen &
       Auken (2012) and Oldenburg & Li (1999). If ``error_key`` is set but
       the dataset is absent, an unweighted sum is used with a printed
       warning.

    Note that the two paths above normally come from two DIFFERENT files
    (``results_iterX.h5`` for the precomputed path, ``jacobian.h5`` for the
    raw-Jacobian path) -- point `h5_path` at whichever file has the
    information you want; this function does not merge the two.

    Parameters
    ----------
    h5_path : str
        Path to a ``results_iterX.h5`` (precomputed path) or ``jacobian.h5``
        (raw-Jacobian path) file.
    group : str or None, optional
        HDF5 group containing the sensitivity dataset(s). ``None``
        (default) tries the file root first, then ``"model/sensitivity"``
        (the precomputed dataset's real location in ``results_iterX.h5``).
        Pass an explicit group to override either lookup.
    cumsens_key : str, optional
        Dataset name for a pre-computed cumulative sensitivity vector
        (default ``"raw"``; pass ``"volume_normalised"`` for the
        volume-normalised alternative FEMTIC also writes).
    jacobian_key : str, optional
        Dataset name for the raw Jacobian/sensitivity matrix, used only
        if ``cumsens_key`` is not found.
    error_key : str or None, optional
        Dataset name for a 1-D per-datum error vector used to weight the
        Jacobian sum (``None`` disables weighting).
    normalize : bool, optional
        If True, divide the returned vector by its own maximum (so it
        runs from 0 to 1). Off by default so that per-member magnitudes
        remain comparable before ensemble aggregation -- normalise after
        aggregating across members instead, if at all (see
        ``femtic_ens_post.py``'s SENS_NORMALIZE).
    out : bool, optional
        Print a one-line summary.

    Returns
    -------
    cum_sens : ndarray, shape (n_free,)
        Cumulative sensitivity per free parameter, in the same
        cell/region ordering as the corresponding
        ``resistivity_block_iterX.dat`` / :func:`read_model` output.

    Raises
    ------
    FileNotFoundError
        If ``h5_path`` does not exist.
    KeyError
        If neither ``cumsens_key`` nor ``jacobian_key`` is found (in
        ``group``, at the root, or -- for ``cumsens_key`` -- under
        ``model/sensitivity``).

    See Also
    --------
    read_results_model : reads the whole ``/model`` group at once (including
        both sensitivity datasets, when present), if you need more than
        just the cumulative sensitivity vector.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-08.
    Updated 2026-09-13 (schema settled; defaults now match FEMTIC's real
    ``results_iterX.h5``/``jacobian.h5`` output; automatic
    ``model/sensitivity`` fallback added) by Claude Sonnet 5 (Anthropic).
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_h5_sensitivity requires the 'h5py' package.") from exc

    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"read_h5_sensitivity: {h5_path} not found.")

    def _lookup(h5, key):
        """
        Try, in order: the explicit `group` (if given), the file root, and
        -- only for the precomputed cumsens_key path, since that's the one
        real dataset name that moved when model_iterX.h5 was merged into
        results_iterX.h5 -- "model/sensitivity" (skipped for jacobian_key/
        error_key, which always live at jacobian.h5's root).
        """
        candidate_groups = [group] if group is not None else []
        candidate_groups.append(None)  # root
        if key == cumsens_key:
            candidate_groups.append("model/sensitivity")
        for grp in candidate_groups:
            if grp is None:
                if key in h5:
                    return np.asarray(h5[key][()])
            elif grp in h5 and key in h5[grp]:
                return np.asarray(h5[grp][key][()])
        return None


    with h5py.File(h5_path, "r") as h5:
        cum_sens = _lookup(h5, cumsens_key)
        if cum_sens is not None:
            if out:
                print(f"read_h5_sensitivity: using precomputed '{cumsens_key}' "
                      f"from {h5_path}  shape={cum_sens.shape}")
        else:
            jac = _lookup(h5, jacobian_key)
            if jac is None:
                raise KeyError(
                    f"read_h5_sensitivity: neither '{cumsens_key}' nor "
                    f"'{jacobian_key}' found in {h5_path} "
                    f"(group={group!r})."
                )
            jac = np.abs(jac)
            if error_key is not None:
                err = _lookup(h5, error_key)
                if err is None:
                    print(f"  WARNING: '{error_key}' not found in {h5_path} -- "
                          f"using unweighted |Jacobian| sum.")
                else:
                    err = np.asarray(err, dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        jac = jac / err[:, np.newaxis]
                    jac[~np.isfinite(jac)] = 0.0
            cum_sens = np.sum(jac, axis=0)
            if out:
                print(f"read_h5_sensitivity: derived cumulative sensitivity from "
                      f"'{jacobian_key}' {jac.shape} in {h5_path}  "
                      f"-> shape={cum_sens.shape}")

    cum_sens = np.asarray(cum_sens, dtype=float).ravel()
    if normalize:
        _mx = np.nanmax(cum_sens)
        if _mx > 0:
            cum_sens = cum_sens / _mx

    if out:
        print(f"  cumulative sensitivity range: "
              f"[{np.nanmin(cum_sens):.4e}, {np.nanmax(cum_sens):.4e}]")

    return cum_sens


# ============================================================================
# SECTION 6a: results_iterX.h5 readers (model + data + distortion)
# ============================================================================
#
# As of 2026-09-13, FEMTIC's C++ HDF5 output (``_HDF5_OUT``, all three active
# source trees: femtic_v4_src, femtic_v5_src, femtic_dabic_v2.7_src) writes
# ONE file per iteration, ``results_iterX.h5``, with three sibling top-level
# groups -- replacing the older, separate ``model_iterX.h5`` +
# ``data_iterX.h5`` pair (``distortion_iterX.dat`` is still ALSO written
# separately, unchanged, alongside the new HDF5 embedding). This is the
# schema that :func:`read_h5_sensitivity` above called "provisional" -- it
# is now settled; see ``OutputHDF5.h`` (``outputResultsToHDF5``) in the
# FEMTIC C++ source tree for the authoritative, currently-maintained schema
# comment, which the readers below mirror field-for-field.
#
#   /model/metadata             -- attrs: iterNum, nElem, nNodes, nBlocks,
#                                   anisotropic (v5 only; absent on v4/dabic)
#   /model/element_block_map    -- int[nElem]
#   /model/blocks               -- compound[nBlocks]: blockID, resistivity,
#                                   rho_min, rho_max, weight, type
#                                   (+ rho_xx, rho_yy, rho_zz, strike, dip,
#                                   slant on v5 only)
#   /model/mesh/node_coords     -- double[nNodes, 3]
#   /model/mesh/elem_nodes      -- int[nElem, nNodesPerElem]
#   /model/sensitivity/raw               -- double[nBlocks] (only present
#   /model/sensitivity/volume_normalised -- double[nBlocks]  when sensitivity
#                                            was computed this iteration)
#
#   /data/metadata   -- attrs: nRows, iterNum, nMissingCalc
#   /data/data       -- compound[nRows]: freq, datatype, site_id, site_x,
#                        site_y, site_z, re_val, im_val, re_err, im_err,
#                        cal_re, cal_im, component (dataset itself absent
#                        when nRows == 0)
#
#   /distortion/metadata -- attrs: iterNum, nRows, type
#   /distortion/params   -- compound[nRows]: site_id, param1..param4,
#                            isFixed (group entirely absent when distortion
#                            estimation was disabled for the run)
#
# Older ``model_iterX.h5``/``data_iterX.h5`` files (written before
# 2026-09-13) are also readable here: they have the same dataset content but
# at the file root instead of under ``/model``/``/data``, and never have a
# ``/distortion`` group -- the readers below fall back to the root
# transparently, so old and new files both work with the same call.

RESULTS_H5_DATATYPE_NAMES: dict[int, str] = {
    0: "MT",
    1: "APP_RES_AND_PHS",
    2: "HTF",
    3: "VTF",
    4: "PT",
    5: "NMT",
    6: "NMT2",
    7: "NMT2_APP_RES_AND_PHS",
}

RESULTS_H5_COMPONENT_NAMES: dict[str, list[str]] = {
    "MT":                   ["Zxx", "Zxy", "Zyx", "Zyy"],
    "NMT2":                 ["Zxx", "Zxy", "Zyx", "Zyy"],
    "APP_RES_AND_PHS":      ["rhoXX", "rhoXY", "rhoYX", "rhoYY",
                              "phsXX", "phsXY", "phsYX", "phsYY"],
    "NMT2_APP_RES_AND_PHS": ["rhoXX", "rhoXY", "rhoYX", "rhoYY",
                              "phsXX", "phsXY", "phsYX", "phsYY"],
    "HTF":                  ["Txx", "Txy", "Tyx", "Tyy"],
    "VTF":                  ["Tzx", "Tzy"],
    "PT":                   ["PTxx", "PTxy", "PTyx", "PTyy"],
    "NMT":                  ["Yx", "Yy"],
}

# AnalysisControl::TypeOfDistortion, as written to /distortion/metadata "type"
RESULTS_H5_DISTORTION_TYPE_NAMES: dict[int, str] = {
    0: "NO_DISTORTION",
    1: "ESTIMATE_DISTORTION_MATRIX_DIFFERENCE",
    2: "ESTIMATE_GAINS_AND_ROTATIONS",
    3: "ESTIMATE_GAINS_ONLY",
}


def _h5_open_source(source, h5py_module):
    """
    Return ``(h5_obj, should_close)`` for `source`, which may be a path
    (``str``/``Path``) or an already-open ``h5py.File``/``h5py.Group``
    (the latter lets :func:`read_results_hdf5` open the file once and hand
    the same handle to each sub-reader).
    """
    if isinstance(source, (str, Path)):
        return h5py_module.File(source, "r"), True
    return source, False


def _h5_find_group(h5, h5py_module, new_name: str, root_markers: Sequence[str]):
    """
    Return the group to read from: ``h5[new_name]`` if present AND it is
    actually an ``h5py.Group`` (current schema, e.g.
    ``"model"``/``"data"``/``"distortion"``); otherwise `h5` itself if it
    already looks like that group (pre-2026-09-13 files, whose content sits
    at the root -- detected via `root_markers`, e.g. ``("metadata",
    "blocks")`` for the model group); otherwise ``None``.

    The explicit ``isinstance(..., Group)`` check matters for one specific
    legacy case: the old, standalone ``data_iterX.h5`` wrote its rows to a
    top-level DATASET literally named ``/data`` (not a group) -- so
    ``"data" in h5`` is true for such a file, but ``h5["data"]`` is a
    Dataset, not a Group, and callers here always expect a Group (they index
    into it with ``g["metadata"]`` etc). Without this check that legacy file
    would be silently mis-detected as the new schema and then fail with a
    confusing TypeError several lines later instead of falling through to
    the root-marker fallback below, where it belongs.
    """
    if new_name in h5 and isinstance(h5[new_name], h5py_module.Group):
        return h5[new_name]
    if all(marker in h5 for marker in root_markers):
        return h5
    return None


def read_results_model(source, *, out: bool = True) -> dict:
    """
    Read the ``/model`` group of a ``results_iterX.h5`` file (or an older,
    standalone ``model_iterX.h5``).

    Parameters
    ----------
    source : str, Path, h5py.File, or h5py.Group
        Path to a ``results_iterX.h5``/``model_iterX.h5`` file, or an
        already-open h5py file/group (as passed internally by
        :func:`read_results_hdf5`).
    out : bool, optional
        Print a one-line summary.

    Returns
    -------
    dict with keys:
        iterNum, nElem, nNodes, nBlocks : int
        anisotropic : bool or None
            None if the "anisotropic" attribute is absent (v4/dabic v2.7
            runs, which have no anisotropic resistivity blocks).
        element_block_map : ndarray, shape (nElem,)
        blocks : structured ndarray, shape (nBlocks,)
            Fields: blockID, resistivity, rho_min, rho_max, weight, type,
            and (v5 only) rho_xx, rho_yy, rho_zz, strike, dip, slant.
        node_coords : ndarray, shape (nNodes, 3)
        elem_nodes : ndarray, shape (nElem, nNodesPerElem)
        sensitivity_raw, sensitivity_volume_normalised : ndarray or None
            Shape (nBlocks,) each; None if sensitivity was not computed
            this iteration (see FEMTIC's ``doesCalculateSensitivity()``).

    Raises
    ------
    KeyError
        If no ``/model`` group (or root-level fallback content) is found.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-13
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_results_model requires the 'h5py' package.") from exc

    h5, should_close = _h5_open_source(source, h5py)
    try:
        g = _h5_find_group(h5, h5py, "model", ("metadata", "blocks"))
        if g is None:
            raise KeyError(
                f"read_results_model: no '/model' group (or root-level "
                f"model content) found in {getattr(h5, 'filename', source)!r}."
            )

        meta = dict(g["metadata"].attrs)
        result = {
            "iterNum": int(meta.get("iterNum", -1)),
            "nElem": int(meta.get("nElem", 0)),
            "nNodes": int(meta.get("nNodes", 0)),
            "nBlocks": int(meta.get("nBlocks", 0)),
            "anisotropic": bool(meta["anisotropic"]) if "anisotropic" in meta else None,
            "element_block_map": np.asarray(g["element_block_map"][()]),
            "blocks": np.asarray(g["blocks"][()]),
            "node_coords": np.asarray(g["mesh/node_coords"][()]),
            "elem_nodes": np.asarray(g["mesh/elem_nodes"][()]),
            "sensitivity_raw": (
                np.asarray(g["sensitivity/raw"][()]) if "sensitivity" in g else None
            ),
            "sensitivity_volume_normalised": (
                np.asarray(g["sensitivity/volume_normalised"][()])
                if "sensitivity" in g else None
            ),
        }
    finally:
        if should_close:
            h5.close()

    if out:
        sens_note = ", sensitivity present" if result["sensitivity_raw"] is not None else ""
        aniso_note = (
            f", anisotropic={result['anisotropic']}" if result["anisotropic"] is not None else ""
        )
        print(f"read_results_model: iter {result['iterNum']}: "
              f"{result['nElem']} elements, {result['nNodes']} nodes, "
              f"{result['nBlocks']} blocks{aniso_note}{sens_note}")

    return result


def read_h5_block_volumes(
    h5_path,
    *,
    check_sensitivity: bool = True,
    rtol: float = 1.0e-4,
    out: bool = True,
) -> dict:
    """
    Volume of every resistivity block of a ``results_iterX.h5`` file.

    FEMTIC does not write the block volumes themselves, but the file holds
    the mesh and the element-to-block map, so they are summed here:

        vol[b] = sum of tet_volumes() over the elements e with
                 /model/element_block_map[e] == b

    The result has one entry per block, in the same index space as the
    ``/model/sensitivity/raw`` and ``.../volume_normalised`` datasets
    (``nBlocks`` entries), so it can be reduced to the free parameters
    with exactly the same mapping as a sensitivity vector, e.g.
    ``femtic_ens_post.py``'s ``_sens_to_free()``. Fixed blocks (air,
    ocean) are included. The unit is that of the node coordinates cubed
    (FEMTIC meshes are in metres, i.e. m^3).

    Only tetrahedral meshes are handled: the first four columns of
    ``/model/mesh/elem_nodes`` are taken as the vertices (a second-order
    tetrahedron with its edge nodes after the vertices therefore works
    too), and the node indices must be 0-based.

    Consistency check
    -----------------
    If ``check_sensitivity`` is True and both ``/model/sensitivity/raw``
    and ``/model/sensitivity/volume_normalised`` are present (same length
    as ``nBlocks``), the ratio raw / volume_normalised is compared with the
    volumes from the mesh for all blocks where both are positive. FEMTIC
    defines the second dataset as the first divided by the block volume,
    so the two must agree. The largest relative deviation is returned and
    printed; a deviation above ``rtol`` gives a printed WARNING (not an
    exception). If the ratio ``raw / volume_normalised / vol`` is the
    same constant everywhere but not 1, the two use different volume units;
    if it varies, the element-to-block map is probably not in the
    index space of the sensitivity datasets (e.g. blockID is a
    permutation) -- see ``femtic_ens_post.py``'s ``_sens_block_order()``.

    Parameters
    ----------
    h5_path : str or Path
        A ``results_iterX.h5`` file (an older ``model_iterX.h5`` with the
        model content at the root works as well).
    check_sensitivity : bool, optional
        Compare with raw / volume_normalised when both are present.
    rtol : float, optional
        Relative deviation above which the check prints a warning.
    out : bool, optional
        Print a one-line summary and the outcome of the check.

    Returns
    -------
    dict with keys:
        volume : ndarray, shape (nBlocks,)
            Block volumes (m^3); 0 for a block without elements.
        n_elem, n_blocks : int
        n_empty : int
            Number of blocks without any element.
        n_unassigned : int
            Elements whose block index is outside 0..nBlocks-1 (not
            counted in any block).
        check : dict or None
            None if the check was not possible. Else n_compared (blocks
            compared), max_rel_dev (max |raw/vn/vol - 1|), ratio_median
            (median of raw/vn/vol) and ok (max_rel_dev <= rtol).

    Raises
    ------
    FileNotFoundError
        If ``h5_path`` does not exist.
    KeyError
        If no ``/model`` group (or root-level fallback content) is found,
        or the mesh / element-block map is missing in it.
    ValueError
        If the mesh arrays are inconsistent (shape, indices out of range).

    Author: Claude Sonnet 5.5 (Anthropic), 2026-11-15.
    AI-generated code -- review before production use.
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_h5_block_volumes requires the 'h5py' package.") from exc

    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"read_h5_block_volumes: {h5_path} not found.")

    sens_raw = sens_vn = None
    h5, should_close = _h5_open_source(h5_path, h5py)
    try:
        g = _h5_find_group(h5, h5py, "model", ("metadata", "blocks"))
        if g is None:
            raise KeyError(
                f"read_h5_block_volumes: no '/model' group (or root-level "
                f"model content) found in {h5_path!r}."
            )
        meta = dict(g["metadata"].attrs)
        elem_block = np.asarray(g["element_block_map"][()], dtype=np.int64).ravel()
        nodes = np.asarray(g["mesh/node_coords"][()], dtype=float)
        conn = np.asarray(g["mesh/elem_nodes"][()], dtype=np.int64)
        n_blocks = int(meta.get("nBlocks", 0))
        if n_blocks <= 0 and "blocks" in g:
            n_blocks = int(np.asarray(g["blocks"][()]).shape[0])
        if check_sensitivity and "sensitivity" in g:
            sg = g["sensitivity"]
            if "raw" in sg:
                sens_raw = np.asarray(sg["raw"][()], dtype=float).ravel()
            if "volume_normalised" in sg:
                sens_vn = np.asarray(sg["volume_normalised"][()], dtype=float).ravel()
    finally:
        if should_close:
            h5.close()

    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError(
            f"read_h5_block_volumes: node_coords has shape {nodes.shape}, "
            f"expected (nNodes, 3)."
        )
    if conn.ndim != 2 or conn.shape[1] < 4:
        raise ValueError(
            f"read_h5_block_volumes: elem_nodes has shape {conn.shape}; "
            f"tetrahedra (>= 4 columns) are required."
        )
    if conn.shape[0] != elem_block.size:
        raise ValueError(
            f"read_h5_block_volumes: {conn.shape[0]} elements in elem_nodes "
            f"but {elem_block.size} in element_block_map."
        )
    tet = conn[:, :4]
    if tet.size and (tet.min() < 0 or tet.max() >= nodes.shape[0]):
        raise ValueError(
            f"read_h5_block_volumes: element node indices {tet.min()}.."
            f"{tet.max()} outside 0..{nodes.shape[0] - 1} (0-based indices "
            f"expected)."
        )
    if n_blocks <= 0:
        n_blocks = int(elem_block.max()) + 1 if elem_block.size else 0

    elem_vol = tet_volumes(nodes, tet)
    assigned = (elem_block >= 0) & (elem_block < n_blocks)
    n_unassigned = int(elem_block.size - np.count_nonzero(assigned))
    volume = np.bincount(
        elem_block[assigned], weights=elem_vol[assigned], minlength=n_blocks
    ).astype(float)
    n_empty = int(np.count_nonzero(volume <= 0.0))

    check = None
    check_note = ""
    if sens_raw is not None and sens_vn is not None:
        if sens_raw.size == n_blocks and sens_vn.size == n_blocks:
            sel = (
                np.isfinite(sens_raw) & np.isfinite(sens_vn)
                & (sens_raw > 0.0) & (sens_vn > 0.0) & (volume > 0.0)
            )
            if np.any(sel):
                ratio = sens_raw[sel] / sens_vn[sel] / volume[sel]
                dev = float(np.max(np.abs(ratio - 1.0)))
                check = dict(
                    n_compared=int(np.count_nonzero(sel)),
                    max_rel_dev=dev,
                    ratio_median=float(np.median(ratio)),
                    ok=bool(dev <= rtol),
                )
                if check["ok"]:
                    check_note = (
                        f"; raw/volume_normalised == mesh volume for "
                        f"{check['n_compared']} blocks "
                        f"(max rel. dev. {dev:.2e})"
                    )
                else:
                    check_note = (
                        f"; WARNING raw/volume_normalised differs from the "
                        f"mesh volume (max rel. dev. {dev:.3e}, median "
                        f"ratio {check['ratio_median']:.4e}, "
                        f"{check['n_compared']} blocks compared)"
                    )
        else:
            check_note = (
                f"; sensitivity check skipped (datasets have "
                f"{sens_raw.size}/{sens_vn.size} entries, nBlocks={n_blocks})"
            )

    if out:
        print(
            f"read_h5_block_volumes: {elem_block.size} elements, "
            f"{n_blocks} blocks, total volume {volume.sum():.6e}, "
            f"{n_empty} empty block(s), {n_unassigned} unassigned "
            f"element(s){check_note}"
        )

    return dict(
        volume=volume,
        n_elem=int(elem_block.size),
        n_blocks=int(n_blocks),
        n_empty=n_empty,
        n_unassigned=n_unassigned,
        check=check,
    )


def read_results_data(source, *, out: bool = True, decode_labels: bool = True) -> dict:
    """
    Read the ``/data`` group of a ``results_iterX.h5`` file (or an older,
    standalone ``data_iterX.h5``).

    Parameters
    ----------
    source : str, Path, h5py.File, or h5py.Group
        Path to a ``results_iterX.h5``/``data_iterX.h5`` file, or an
        already-open h5py file/group.
    out : bool, optional
        Print a one-line summary (including a warning if `nMissingCalc` > 0).
    decode_labels : bool, optional
        If True (default), also return human-readable ``datatype_name`` and
        ``component_name`` string arrays alongside the raw integer codes
        (see :data:`RESULTS_H5_DATATYPE_NAMES` / :data:`RESULTS_H5_COMPONENT_NAMES`).

    Returns
    -------
    dict with keys:
        iterNum, nRows, nMissingCalc : int
            `nMissingCalc` counts rows where no PE reported a calculated
            value for that datum (should be 0 in a normal run -- see the
            WARNING logged by FEMTIC itself when this is nonzero).
        rows : structured ndarray, shape (nRows,)
            Fields: freq, datatype, site_id, site_x, site_y, site_z,
            re_val, im_val, re_err, im_err, cal_re, cal_im, component.
            `re_val`/`im_val` and `re_err`/`im_err` are the OBSERVED value
            and its standard error; `cal_re`/`cal_im` are the CALCULATED
            (forward-modelled) response for the same datum -- added
            2026-09-13, absent from pre-2026-09-13 ``data_iterX.h5`` files
            (in which case this function raises, since `cal_re`/`cal_im`
            cannot be reconstructed after the fact).
        datatype_name, component_name : ndarray of str, shape (nRows,)
            Only present if `decode_labels` is True and `nRows` > 0.

    Notes
    -----
    `cal_im` is 0 (not NaN) for real-valued datatypes (APP_RES_AND_PHS, PT).
    NaN in `cal_re`/`cal_im` indicates a genuinely missing calculated value
    for that row (see `nMissingCalc` above), not a real-valued datatype.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-13
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_results_data requires the 'h5py' package.") from exc

    h5, should_close = _h5_open_source(source, h5py)
    try:
        g = _h5_find_group(h5, h5py, "data", ("metadata",))
        if g is None:
            # Oldest fallback: pre-2026-09-13 data_iterX.h5 kept nRows/iterNum
            # as attributes directly on the file root, with no /metadata
            # subgroup at all.
            if "data" in h5 or ("nRows" in h5.attrs and "iterNum" in h5.attrs):
                g = h5
                meta = dict(h5.attrs)
            else:
                raise KeyError(
                    f"read_results_data: no '/data' group (or root-level "
                    f"data content) found in {getattr(h5, 'filename', source)!r}."
                )
        else:
            meta = dict(g["metadata"].attrs) if "metadata" in g else dict(g.attrs)

        nRows = int(meta.get("nRows", 0))
        nMissingCalc = int(meta.get("nMissingCalc", 0))
        rows = np.asarray(g["data"][()]) if "data" in g and nRows > 0 else np.array([])

        result = {
            "iterNum": int(meta.get("iterNum", -1)),
            "nRows": nRows,
            "nMissingCalc": nMissingCalc,
            "rows": rows,
        }

        if decode_labels and nRows > 0:
            if "cal_re" not in rows.dtype.names:
                raise KeyError(
                    "read_results_data: this file predates the 2026-09-13 "
                    "schema change and has no cal_re/cal_im fields -- "
                    "calculated response values cannot be reconstructed "
                    "after the fact. Re-run FEMTIC to get a results_iterX.h5 "
                    "with calculated values, or pass decode_labels=False and "
                    "ignore cal_re/cal_im if you only need the observed data."
                )
            dtype_name = np.array(
                [RESULTS_H5_DATATYPE_NAMES.get(int(d), f"UNKNOWN({d})") for d in rows["datatype"]]
            )
            component_name = np.array([
                (RESULTS_H5_COMPONENT_NAMES[dt][c]
                 if dt in RESULTS_H5_COMPONENT_NAMES and c < len(RESULTS_H5_COMPONENT_NAMES[dt])
                 else f"c{c}")
                for dt, c in zip(dtype_name, rows["component"])
            ])
            result["datatype_name"] = dtype_name
            result["component_name"] = component_name
    finally:
        if should_close:
            h5.close()

    if out:
        warn = f"  WARNING: {nMissingCalc} row(s) missing a calculated value!" if result["nMissingCalc"] else ""
        print(f"read_results_data: iter {result['iterNum']}: {result['nRows']} rows{warn}")

    return result


def read_results_distortion(source, *, out: bool = True) -> dict | None:
    """
    Read the ``/distortion`` group of a ``results_iterX.h5`` file.

    There is no pre-2026-09-13 equivalent (distortion parameters were only
    ever written to the text file ``distortion_iterX.dat``, not embedded in
    HDF5) -- this returns ``None`` whenever the group is absent, which
    covers both older files and runs with distortion estimation disabled.

    Parameters
    ----------
    source : str, Path, h5py.File, or h5py.Group
        Path to a ``results_iterX.h5`` file, or an already-open h5py
        file/group.
    out : bool, optional
        Print a one-line summary.

    Returns
    -------
    dict or None
        None if the run had no distortion estimation (or predates this
        group). Otherwise, a dict with keys:
            iterNum, nRows : int
            type : int
                Raw ``AnalysisControl::TypeOfDistortion`` code.
            type_name : str
                Human-readable name, see
                :data:`RESULTS_H5_DISTORTION_TYPE_NAMES`.
            rows : structured ndarray, shape (nRows,)
                Fields: site_id, param1, param2, param3, param4, isFixed.
                Meaning of param1..4 depends on `type_name` -- mirrors
                ``ObservedData::outputDistortionParams()``
                (``distortion_iterX.dat``) field-for-field:
                    ESTIMATE_DISTORTION_MATRIX_DIFFERENCE: Cxx, Cxy, Cyx, Cyy
                    ESTIMATE_GAINS_AND_ROTATIONS: ExGain, EyGain,
                        ExRotation(deg), EyRotation(deg)
                    ESTIMATE_GAINS_ONLY: ExGain, EyGain; param3/4 unused (0.0)

    Author: Claude Sonnet 5 (Anthropic), 2026-09-13
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_results_distortion requires the 'h5py' package.") from exc

    h5, should_close = _h5_open_source(source, h5py)
    try:
        g = _h5_find_group(h5, h5py, "distortion", ("metadata", "params"))
        if g is None:
            result = None
        else:
            meta = dict(g["metadata"].attrs)
            nRows = int(meta.get("nRows", 0))
            typeCode = int(meta.get("type", -1))
            rows = np.asarray(g["params"][()]) if "params" in g and nRows > 0 else np.array([])
            result = {
                "iterNum": int(meta.get("iterNum", -1)),
                "nRows": nRows,
                "type": typeCode,
                "type_name": RESULTS_H5_DISTORTION_TYPE_NAMES.get(typeCode, f"UNKNOWN({typeCode})"),
                "rows": rows,
            }
    finally:
        if should_close:
            h5.close()

    if out:
        if result is None:
            print("read_results_distortion: no /distortion group in this file "
                  "(distortion estimation disabled, or a pre-2026-09-13 file).")
        else:
            print(f"read_results_distortion: iter {result['iterNum']}: "
                  f"{result['nRows']} rows, type={result['type_name']}")

    return result


def read_results_hdf5(h5_path: str | Path, *, out: bool = True) -> dict:
    """
    Read a full ``results_iterX.h5`` file: model, data, and (if present)
    distortion, in one call, opening the file only once.

    Also accepts older, standalone ``model_iterX.h5``/``data_iterX.h5``
    files for backward compatibility (see :func:`read_results_model` /
    :func:`read_results_data`); in that case whichever group is absent from
    the given file comes back as None.

    Parameters
    ----------
    h5_path : str or Path
        Path to the ``results_iterX.h5`` (or legacy ``model_iterX.h5`` /
        ``data_iterX.h5``) file.
    out : bool, optional
        Print a one-line summary (and forward `out` to each sub-reader).

    Returns
    -------
    dict with keys "model", "data", "distortion"
        Each is either the corresponding sub-reader's return value, or
        None if that group is not present in this file.

    Raises
    ------
    FileNotFoundError
        If `h5_path` does not exist.

    Author: Claude Sonnet 5 (Anthropic), 2026-09-13
    """
    try:
        import h5py
    except Exception as exc:  # pragma: no cover
        raise ImportError("read_results_hdf5 requires the 'h5py' package.") from exc

    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"read_results_hdf5: {h5_path} not found.")

    with h5py.File(h5_path, "r") as h5:
        model = read_results_model(h5, out=out) if _h5_find_group(h5, h5py, "model", ("metadata", "blocks")) is not None else None
        data = read_results_data(h5, out=out) if _h5_find_group(h5, h5py, "data", ("metadata",)) is not None else None
        distortion = read_results_distortion(h5, out=out)

    if out:
        print(f"read_results_hdf5: {h5_path} -> "
              f"model={'yes' if model is not None else 'no'}, "
              f"data={'yes' if data is not None else 'no'}, "
              f"distortion={'yes' if distortion is not None else 'no'}")

    return {"model": model, "data": data, "distortion": distortion}


def npz_to_netcdf(
    npz_path: str,
    netcdf_path: str,
) -> None:
    """
    Convert a FEMTIC NPZ file to a NetCDF file with simple, named dimensions.

    Parameters
    ----------
    npz_path : str
        Input NPZ file created by :func:`mesh_and_block_to_npz`.
    netcdf_path : str
        Output NetCDF file (NetCDF4 format).

    Notes
    -----
    The function tries to create meaningful dimensions when the standard FEMTIC
    NPZ layout is present:

    - "node", "xyz" for ``nodes`` (nn, 3)
    - "cell", "nne" for ``conn`` (nelem, 4)
    - "cell" for cell-based 1-D arrays (e.g. ``log10_resistivity``)
    - "region" for region-based arrays (e.g. ``region_rho``)

    Any remaining arrays are stored using automatically generated dimensions.

    Author: Volker Rath (DIAS)
    Created by ChatGPT (GPT-5 Thinking) on 2025-12-12
    """
    try:
        from netCDF4 import Dataset
    except Exception as exc:  # pragma: no cover
        raise ImportError("netCDF4 is required for npz_to_netcdf().") from exc

    import numpy as _np

    data = np.load(npz_path)

    ds = Dataset(netcdf_path, "w", format="NETCDF4")
    ds.setncattr("source_npz", str(npz_path))
    ds.setncattr("created_by", "femtic.npz_to_netcdf")

    def ensure_dim(name: str, size: int) -> None:
        """Create a dimension if it does not yet exist."""
        if name not in ds.dimensions:
            ds.createDimension(name, size)

    # Nodes: (nn, 3) → dims ("node", "xyz")
    if "nodes" in data:
        nodes = data["nodes"]
        if nodes.ndim == 2:
            nn, nxyz = nodes.shape
            ensure_dim("node", nn)
            ensure_dim("xyz", nxyz)
            var = ds.createVariable("nodes", "f8", ("node", "xyz"))
            var[:, :] = nodes

    # Connectivity: (nelem, 4) → dims ("cell", "nne")
    if "conn" in data:
        conn = data["conn"]
        if conn.ndim == 2:
            nelem, nne = conn.shape
            ensure_dim("cell", nelem)
            ensure_dim("nne", nne)
            var = ds.createVariable("conn", "i4", ("cell", "nne"))
            var[:, :] = conn

    # Element centroids: (nelem, 3) → dims ("cell", "xyz")
    if "centroid" in data and "cell" in ds.dimensions and "xyz" in ds.dimensions:
        cent = data["centroid"]
        if cent.shape == (len(ds.dimensions["cell"]), len(ds.dimensions["xyz"])):
            var = ds.createVariable("centroid", "f8", ("cell", "xyz"))
            var[:, :] = cent

    # Scalars nelem / nreg
    if "nelem" in data:
        var = ds.createVariable("nelem", "i4")
        var[...] = int(data["nelem"])
    if "nreg" in data:
        var = ds.createVariable("nreg", "i4")
        var[...] = int(data["nreg"])

    # Region-based arrays
    if "nreg" in data:
        nreg = int(data["nreg"])
        ensure_dim("region", nreg)
        region_keys = [
            "region_rho",
            "region_rho_lower",
            "region_rho_upper",
            "region_n",
            "region_flag",
        ]
        for key in region_keys:
            if key in data:
                arr = data[key]
                if arr.ndim == 1 and arr.shape[0] == nreg:
                    dtype = "f8" if arr.dtype.kind in "fc" else "i4"
                    var = ds.createVariable(key, dtype, ("region",))
                    var[:] = arr

    # Cell-based arrays
    if "cell" in ds.dimensions:
        nelem = len(ds.dimensions["cell"])
        cell_keys = [
            "region_of_elem",
            "log10_resistivity",
            "rho_lower",
            "rho_upper",
            "flag",
            "n",
        ]
        for key in cell_keys:
            if key in data:
                arr = data[key]
                if arr.ndim == 1 and arr.shape[0] == nelem:
                    dtype = "f8" if arr.dtype.kind in "fc" else "i4"
                    var = ds.createVariable(key, dtype, ("cell",))
                    var[:] = arr

    # Any remaining arrays that have not yet been written
    written = set(ds.variables.keys())
    for key in data.files:
        if key in written:
            continue

        arr = data[key]
        if arr.shape == ():
            var = ds.createVariable(key, "f8")
            var[...] = arr[()]
            continue

        dims = []
        for iax, size in enumerate(arr.shape):
            dname = f"{key}_dim{iax}"
            ensure_dim(dname, size)
            dims.append(dname)
        dtype = "f8" if arr.dtype.kind in "fc" else "i4"
        var = ds.createVariable(key, dtype, tuple(dims))
        var[...] = arr

    ds.close()


def netcdf_to_npz(
    netcdf_path: str,
    npz_path: str,
) -> None:
    """
    Convert a NetCDF file written by :func:`npz_to_netcdf` back to NPZ.

    Parameters
    ----------
    netcdf_path : str
        Input NetCDF file (NetCDF4 format).
    npz_path : str
        Output NPZ file path.

    Notes
    -----
    This helper is deliberately simple: it converts each NetCDF variable to
    one NPZ field with the same name. Masked values (if any) are filled with
    ``NaN`` before being written.

    Author: Volker Rath (DIAS)
    Created by ChatGPT (GPT-5 Thinking) on 2025-12-12
    """
    try:
        from netCDF4 import Dataset
    except Exception as exc:  # pragma: no cover
        raise ImportError("netcdf_to_npz requires the 'netCDF4' package.") from exc

    import numpy as _np
    import numpy.ma as _ma

    ds = Dataset(netcdf_path, "r")
    arrays: dict[str, _np.ndarray] = {}
    try:
        for name, var in ds.variables.items():
            data = var[...]
            if isinstance(data, _ma.MaskedArray):
                data = data.filled(_np.nan)
            arrays[name] = _np.array(data)
    finally:
        ds.close()

    _np.savez(npz_path, **arrays)


def write_femtic_mesh(
    out_path: str,
    nodes: np.ndarray,
    conn: np.ndarray,
) -> None:
    """
    Write a FEMTIC-style mesh.dat from nodes and connectivity.

    Parameters
    ----------
    out_path : str
    nodes : ndarray, shape (nn, 3)
    conn : ndarray, shape (nelem, 4)
    """
    nodes = np.asarray(nodes, dtype=float)
    conn = np.asarray(conn, dtype=int)
    nn = nodes.shape[0]
    nelem = conn.shape[0]

    with open(out_path, "w") as f:
        f.write("TETRA\n")
        f.write(f"{nn:d}\n")
        for i in range(nn):
            x, y, z = nodes[i]
            f.write(f"{i:d} {x:.8e} {y:.8e} {z:.8e}\n")

        f.write(f"{nelem:d}\n")
        for ie in range(nelem):
            n1, n2, n3, n4 = conn[ie]
            f.write(f"{ie:d} -1 -1 -1 -1 {n1:d} {n2:d} {n3:d} {n4:d}\n")


def write_resistivity_block(
    out_path: str,
    nelem: int,
    nreg: int,
    region_of_elem: np.ndarray,
    region_rho: np.ndarray,
    region_rho_lower: np.ndarray,
    region_rho_upper: np.ndarray,
    region_n: np.ndarray,
    region_flag: np.ndarray,
    float_fmt: str = "{:.6g}",
    *,
    block_fmt: str = "v4",
    region_rhoYY: np.ndarray | None = None,
    region_rhoZZ: np.ndarray | None = None,
    region_aniso_type: np.ndarray | None = None,
    region_strike: np.ndarray | None = None,
    region_dip: np.ndarray | None = None,
    region_slant: np.ndarray | None = None,
    region_fix_flags: np.ndarray | None = None,
) -> None:
    """Write a FEMTIC resistivity_block_iterX.dat from region arrays.

    Supports both **v4** (isotropic-only) and **v5** (anisotropic) formats.

    Parameters
    ----------
    out_path : str
    nelem, nreg : int
    region_of_elem : ndarray, shape (nelem,)
    region_rho, region_rho_lower, region_rho_upper : ndarray, shape (nreg,)
        For v5 these correspond to rhoXX, lo, hi.
    region_n : ndarray, shape (nreg,)
        v4 only (weighting constant n). Ignored for v5.
    region_flag : ndarray, shape (nreg,)
        Fixed-block flag (0 = free, 1 = fixed).
    float_fmt : str
        Python format string for floats (v4 only).
    block_fmt : ``"v4"`` or ``"v5"``
        Output format.  When ``"v5"``, the keyword-only arrays below are used.
    region_rhoYY, region_rhoZZ : ndarray, shape (nreg,), optional
        v5 principal resistivities. Defaults to rho (isotropic) if not supplied.
    region_aniso_type : ndarray of int, shape (nreg,), optional
        0 = ISO, 1 = TI, 2 = GA. Defaults to 0 (all isotropic).
    region_strike, region_dip, region_slant : ndarray, shape (nreg,), optional
        Euler angles in degrees. Defaults to 0.0.
    region_fix_flags : ndarray of int, shape (nreg, 6), optional
        Per-parameter fix flags for v5:
        columns → [fix_rhoXX, fix_rhoYY, fix_rhoZZ, fix_strike, fix_dip, fix_slant].
        Defaults to all 0 (unfixed).
    """
    region_of_elem   = np.asarray(region_of_elem, dtype=int)
    region_rho       = np.asarray(region_rho, dtype=float)
    region_rho_lower = np.asarray(region_rho_lower, dtype=float)
    region_rho_upper = np.asarray(region_rho_upper, dtype=float)
    region_n         = np.asarray(region_n, dtype=float)
    region_flag      = np.asarray(region_flag, dtype=int)

    if region_of_elem.shape[0] != nelem:
        raise ValueError("region_of_elem length does not match nelem.")
    for arr in [region_rho, region_rho_lower, region_rho_upper, region_n, region_flag]:
        if arr.shape[0] != nreg:
            raise ValueError("Region arrays must all have length nreg.")

    with open(out_path, "w") as f:
        f.write(f"{nelem:d} {nreg:d}\n")
        for ie in range(nelem):
            f.write(f"{ie:d} {int(region_of_elem[ie]):d}\n")

        if block_fmt == "v5":
            _rhoYY  = np.asarray(region_rhoYY,  dtype=float) if region_rhoYY  is not None else region_rho.copy()
            _rhoZZ  = np.asarray(region_rhoZZ,  dtype=float) if region_rhoZZ  is not None else region_rho.copy()
            _atype  = np.asarray(region_aniso_type, dtype=int) if region_aniso_type is not None else np.zeros(nreg, dtype=int)
            _strike = np.asarray(region_strike, dtype=float) if region_strike is not None else np.zeros(nreg)
            _dip    = np.asarray(region_dip,    dtype=float) if region_dip    is not None else np.zeros(nreg)
            _slant  = np.asarray(region_slant,  dtype=float) if region_slant  is not None else np.zeros(nreg)
            _fix    = np.asarray(region_fix_flags, dtype=int) if region_fix_flags is not None else np.zeros((nreg, 6), dtype=int)
            if _fix.ndim == 1:
                _fix = _fix.reshape(nreg, 6)
            for ireg in range(nreg):
                d = dict(
                    ireg=ireg,
                    aniso_type=int(_atype[ireg]),
                    rhoXX=float(region_rho[ireg]),
                    rhoYY=float(_rhoYY[ireg]),
                    rhoZZ=float(_rhoZZ[ireg]),
                    strike=float(_strike[ireg]),
                    dip=float(_dip[ireg]),
                    slant=float(_slant[ireg]),
                    rho_lo=float(region_rho_lower[ireg]),
                    rho_hi=float(region_rho_upper[ireg]),
                    flag=int(region_flag[ireg]),
                    fix_rhoXX=int(_fix[ireg, 0]),
                    fix_rhoYY=int(_fix[ireg, 1]),
                    fix_rhoZZ=int(_fix[ireg, 2]),
                    fix_strike=int(_fix[ireg, 3]),
                    fix_dip=int(_fix[ireg, 4]),
                    fix_slant=int(_fix[ireg, 5]),
                )
                f.write(_format_region_line_v5(d) + "\n")
        else:
            for ireg in range(nreg):
                rho  = float_fmt.format(region_rho[ireg])
                rmin = float_fmt.format(region_rho_lower[ireg])
                rmax = float_fmt.format(region_rho_upper[ireg])
                nval = int(region_n[ireg])
                flag = int(region_flag[ireg])
                f.write(f"{ireg:d} {rho} {rmin} {rmax} {nval:d} {flag:d}\n")


def npz_to_femtic(
    npz_path: str,
    mesh_out: str,
    rho_block_out: str,
    fmt: str = "{:.6g}",
) -> None:
    """
    Reconstruct FEMTIC mesh.dat and resistivity_block_iterX.dat from NPZ.

    Parameters
    ----------
    npz_path : str
    mesh_out : str
    rho_block_out : str
    fmt : str
        Float format for resistivities and bounds.
    """
    data = np.load(npz_path)

    required = [
        "nodes",
        "conn",
        "nelem",
        "nreg",
        "region_of_elem",
        "region_rho",
        "region_rho_lower",
        "region_rho_upper",
        "region_n",
        "region_flag",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"NPZ is missing required arrays: {missing}")

    nodes = data["nodes"]
    conn = data["conn"]
    nelem = int(data["nelem"])
    nreg = int(data["nreg"])
    region_of_elem = data["region_of_elem"]
    region_rho = data["region_rho"]
    region_rho_lower = data["region_rho_lower"]
    region_rho_upper = data["region_rho_upper"]
    region_n = data["region_n"]
    region_flag = data["region_flag"]

    write_femtic_mesh(mesh_out, nodes, conn)
    write_resistivity_block(
        rho_block_out,
        nelem,
        nreg,
        region_of_elem,
        region_rho,
        region_rho_lower,
        region_rho_upper,
        region_n,
        region_flag,
        fmt=fmt,
    )


"""
read_data.py

Read, perturb, and rewrite FEMTIC-style observation files (typically ``observe.dat``).

The FEMTIC observation file format used here consists of one or more *blocks*.
Each block starts with a header line

    <OBS_TYPE>  <N_SITES>

where ``OBS_TYPE`` is one of ``MT``, ``VTF``, or ``PT``. A block contains one or
more *site* sections, each of the form:

- a site (station) line of 4, 5 or 6 tokens (kept verbatim); see
  "Station-line layouts" below
- a line containing the number of frequencies (integer); ``0`` is allowed
  (dummy station, no data rows)
- ``N_FREQ`` data rows

Each data row is assumed to contain:

- frequency (first column)
- ``dat_length`` data values
- ``dat_length`` error values (standard deviations, σ)

so the minimum number of numeric columns is ``1 + 2 * dat_length``.

Station-line layouts
--------------------
FEMTIC station lines (manual v4.3, slides 36-45) are::

    MT, PT :  ID  H-ID  [owner]  [E-type]  X_km  Y_km
    VTF    :  ID  H-ID  [owner]            X_km  Y_km

``owner`` (0 = downward, 1 = upward element) is present if control.dat has
``OWNER_ELEMENT -1``; ``E-type`` (0 = horizontal, 1 = tangential electric
field) is present if it has ``ELEC_FIELD -1`` (not for VTF).  With
``OWNER_ELEMENT -1`` the "dummy VTF" trick of manual slides 55-58 works: the
H-ID of an MT station points to a VTF station at the same place that has
its own owner type and no data (``nfreq = 0``).

The parser (:func:`_parse_site_header_tokens`) recognises, from the token
count of each station line:

- 4 tokens, ``ID H-ID X Y`` (both IDs integers) -> plain FEMTIC layout
- 5 tokens -> ``ID H-ID owner X Y``
- 6 tokens -> ``ID H-ID owner E-type X Y``
- 4 tokens, ``name x_m y_m z_m`` (``H-ID`` not an integer) -> legacy layout
  written by :func:`edi_list_to_observe_dat` up to 2026-10-22 (now only with
  ``header_layout="legacy"``)

A 5-token MT/PT line is ambiguous (owner only, or E-type only).  It is read
as owner unless the file's VTF block shows that there is no owner column
(4-token VTF lines), or the caller says otherwise with ``owner_column`` /
``elec_column`` (also accepted by :func:`read_observe_dat` and the functions
that call it).  Site dicts carry the parsed fields in ``site["header"]``.

For ``MT`` blocks (``dat_length=8``), the data columns are assumed to be ordered as
real/imag pairs:

    Zxx_re, Zxx_im, Zxy_re, Zxy_im, Zyx_re, Zyx_im, Zyy_re, Zyy_im

and similarly for errors.

Derived MT quantities (optional)
--------------------------------
For MT sites the parser can compute and attach derived quantities to each site dict:

1) Phase tensor Φ and bootstrap standard deviations per element
2) Determinant impedance (Berdichevsky invariant):
       Zdet = sqrt(det(Z)) = sqrt(Zxx*Zyy - Zxy*Zyx)
   and bootstrap standard deviations of Re/Im
3) SSQ impedance (Rung-Arunwan / Szarka & Menvielle invariant):
       Zssq = sqrt( (Zxx^2 + Zxy^2 + Zyx^2 + Zyy^2) / 2 )
   and bootstrap standard deviations of Re/Im

Bootstrap here means Monte-Carlo resampling consistent with the per-component
standard deviations provided in the file: for each draw we perturb the real/imag
parts independently by ``Normal(0, σ)`` and recompute the derived quantity.

This module provides:

- :func:`read_observe_dat`   -> parse file into a nested dict structure
- :func:`sites_as_dict_list` -> flatten sites into a list of dicts (EDI-like convenience)
- :func:`modify_data`        -> overwrite error columns from relative errors (optional),
                               draw Gaussian perturbations, and rewrite the file

Author: Volker Rath (DIAS)
Created with the help of ChatGPT (GPT-5 Thinking) on 2025-12-31

Provenance:
    2025-12-31  vrath / ChatGPT (GPT-5 Thinking)   Created.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                modify_data: reset-then-perturb is now strictly two-pass
                per site -- every error column slated for reset is
                computed from the as-read data before any perturbation
                draw is made, rather than interleaved column-by-column
                with the draws. For MT and VTF (interleaved Re/Im pairs),
                the reset sigma is now derived from the pair's complex
                magnitude (sigma_re = sigma_im = rel_pair * |Z| or |T|)
                and shared by both columns, instead of each column using
                abs() of its own individual value -- the previous
                per-column form could give the Re and Im part of one
                complex quantity very different, magnitude-dependent
                errors whenever one part happened to be numerically small
                (and, combined with a mismatched `errors` vector, silently
                mixed up different components' errors -- see
                femtic_rto_prep_readme.md, 2026-09-17). A mismatch between
                a pair's Re/Im entries in `errors` now raises a warning
                naming the pair and site. PT is unaffected: its columns
                are independent real numbers (no Re/Im pairing), so the
                original per-column sigma = rel_k * abs(val_k) still
                applies unchanged. Confirmed the no-reset path
                (errors=([],[],[])) is bit-for-bit unchanged: with
                `rel is None`, Pass 1 is a no-op and Pass 2 draws straight
                from the file's own (possibly Re/Im-asymmetric, e.g.
                empirically-derived) error columns exactly as before --
                the pairing/magnitude logic only ever engages inside the
                reset (Pass 1) branch.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Added `derive_pt_from_z` (default False): when True and
                the file has both an MT and a PT block, PT's per-site
                data is overridden, after the normal reset/perturb pass,
                by the phase tensor of the already-perturbed Z of the
                matching MT site (matched by site name, then by nearest
                frequency within rtol=1e-6). PT's error column is left
                untouched by this option. Sites/frequencies with no MT
                match, or a singular Re(Z), keep their
                independently-perturbed PT value (fallback), with a
                message printed when out=True. AI-generated; please
                review before production use.
    2026-09-17  Claude Sonnet 5 (Anthropic)
                Fixed IndexError in modify_data: obs_type-driven
                `errors[0]`/`errors[1]`/`errors[2]` indexing crashed as
                soon as any block was read if `errors` was a bare `[]`
                (a caller's shorthand for "no reset for any type") rather
                than the nominal length-3 [MT, VTF, PT] sequence -- hit in
                practice via femtic_rto_prep.py's RESET_ERRORS=False
                branch (see its 2026-09-17 entry below for the matching
                config-side fix). Each slot is now fetched defensively
                (out-of-range -> [], i.e. no reset for that obs_type)
                instead of indexing errors[...] directly; confirmed
                errors=[], errors=([],[],[]), and the default
                ([],[],[]) now all run without error and give
                bit-for-bit identical output for the same seed.
                AI-generated; please review before production use.
"""

_OBS_DATALEN: dict[str, int] = {
    "MT": 8,
    "VTF": 4,
    "PT": 4,
}


_COMPONENT_LABELS: dict[str, list[str]] = {
    # Conventional MT complex impedance ordering (real/imag pairs).
    "MT": ["Zxx_re", "Zxx_im", "Zxy_re", "Zxy_im", "Zyx_re", "Zyx_im", "Zyy_re", "Zyy_im"],
    # Labels for VTF/PT can vary between workflows; keep generic but stable.
    "VTF": ["c0", "c1", "c2", "c3"],
    "PT": ["c0", "c1", "c2", "c3"],
}


def _is_block_header(tokens: list[str]) -> bool:
    """Return True if a tokenized line is a FEMTIC data-block header.

    Parameters
    ----------
    tokens : list of str
        Tokens obtained by splitting a line.

    Returns
    -------
    bool
        True if the token sequence matches the expected block-header pattern.

    Notes
    -----
    A block-header line is recognized as:

    - exactly two tokens
    - first token in {'MT', 'VTF', 'PT'}
    - second token parseable as int (number of sites)

    This heuristic deliberately avoids mis-detecting other lines.
    """
    if len(tokens) != 2:
        return False
    if tokens[0] not in _OBS_DATALEN:
        return False
    try:
        int(tokens[1])
    except Exception:
        return False
    return True


#: Block keywords that FEMTIC knows (manual v4.3, slides 36-45) but that this
#: reader does not handle.  They are reported with a clear message instead of
#: failing later as a "bad station line".
_UNSUPPORTED_BLOCKS: tuple[str, ...] = ("APP_RES_AND_PHS", "HTF")

#: Block types whose station lines may carry the electric-field-type column
#: (``ELEC_FIELD -1`` in control.dat).  VTF and HTF stations never do.
_E_TYPE_BLOCKS: tuple[str, ...] = ("MT", "PT", "APP_RES_AND_PHS")


def _is_int_token(tok: str) -> bool:
    """Return True if *tok* is a plain (ASCII) decimal integer such as ``12`` or ``-3``."""
    t = tok[1:] if tok[:1] in ("+", "-") else tok
    return bool(t) and t.isascii() and t.isdigit()


def _resolve_header_columns(
    obs_type: str | None,
    ntok: int,
    owner_column: bool | None = None,
    elec_column: bool | None = None,
    owner_hint: bool | None = None,
) -> tuple[bool, bool]:
    """Decide which optional columns a FEMTIC station line of *ntok* tokens has.

    The station line is ``ID H-ID [owner] [E-type] X Y`` (the E-type column
    does not exist for VTF/HTF).  *ntok* - 4 optional columns are present:

    - 0 columns: neither.
    - 2 columns: owner and E-type (MT, PT only).
    - 1 column: owner **or** E-type (MT, PT); always owner for VTF.  For
      MT/PT the choice is, in this order: ``owner_column`` if given, else
      ``elec_column`` if given, else ``owner_hint`` (taken from the file's
      VTF block by :func:`read_observe_dat`), else owner.

    Parameters
    ----------
    obs_type : str or None
        Block type (``"MT"``, ``"VTF"``, ``"PT"``) or None if unknown (treated
        like MT).
    ntok : int
        Number of tokens of the station line.
    owner_column, elec_column : bool or None
        Caller's statement about control.dat (``OWNER_ELEMENT -1`` /
        ``ELEC_FIELD -1``); None = not stated.  ``elec_column`` is ignored for
        VTF/HTF blocks because they never have that column.
    owner_hint : bool or None
        Whether the file's VTF block has an owner column (None = unknown).

    Returns
    -------
    (has_owner, has_elec) : tuple of bool

    Raises
    ------
    ValueError
        If *ntok* is impossible for the block type, or contradicts the
        caller's statements.
    """
    can_elec = obs_type is None or obs_type in _E_TYPE_BLOCKS
    n_opt = int(ntok) - 4
    n_max = 2 if can_elec else 1
    if n_opt < 0 or n_opt > n_max:
        kind = obs_type if obs_type else "station"
        raise ValueError(
            f"{ntok} tokens in a {kind} station line; expected "
            f"{'4 to 6 (ID H-ID [owner] [E-type] X Y)' if can_elec else '4 or 5 (ID H-ID [owner] X Y)'}."
        )

    def _conflict() -> ValueError:
        return ValueError(
            f"{ntok} tokens in a {obs_type or 'station'} station line contradict "
            f"owner_column={owner_column}, elec_column={elec_column}."
        )

    if n_opt == 0:
        if owner_column is True or (can_elec and elec_column is True):
            raise _conflict()
        return False, False

    if n_opt == 2:  # only possible when can_elec
        if owner_column is False or elec_column is False:
            raise _conflict()
        return True, True

    # n_opt == 1
    if not can_elec:
        if owner_column is False:
            raise _conflict()
        return True, False
    if owner_column is not None:
        has_owner = bool(owner_column)
        if elec_column is not None and bool(elec_column) == has_owner:
            raise _conflict()
    elif elec_column is not None:
        has_owner = not bool(elec_column)
    elif owner_hint is not None:
        has_owner = bool(owner_hint)
    else:
        has_owner = True
    return has_owner, not has_owner


def _parse_site_header_tokens(
    tokens: Sequence[str],
    obs_type: str | None = None,
    *,
    layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
    owner_hint: bool | None = None,
) -> dict[str, Any]:
    """Parse the tokens of one observe.dat station line.

    Parameters
    ----------
    tokens : sequence of str
        The whitespace-split station line.
    obs_type : str, optional
        Block type; decides whether an E-type column is possible.
    layout : {"auto", "femtic", "legacy"}
        ``"femtic"``: ``ID H-ID [owner] [E-type] X_km Y_km`` (4 to 6 tokens).
        ``"legacy"``: ``name x_m y_m z_m`` as written by
        :func:`edi_list_to_observe_dat` (exactly 4 tokens).
        ``"auto"`` (default): legacy if there are 4 tokens and ID or H-ID is
        not an integer, FEMTIC otherwise.
    owner_column, elec_column, owner_hint
        See :func:`_resolve_header_columns`.

    Returns
    -------
    dict with keys

    - ``layout``  : ``"femtic"`` or ``"legacy"``
    - ``name``    : str, first token (the station ID for FEMTIC layouts)
    - ``hid``     : int or None, station ID for the horizontal magnetic field
    - ``owner``   : int or None, owner-element type (0 downward, 1 upward)
    - ``elec``    : int or None, electric-field type (0 horizontal, 1 tangential)
    - ``x_km``, ``y_km`` : float or None, station position (FEMTIC layouts)
    - ``x_m``, ``y_m``, ``z_m`` : float or None (legacy layout; z positive down)
    - ``ntok``    : int, number of tokens

    Raises
    ------
    ValueError
        If the tokens do not fit the layout.
    """
    toks = [str(t) for t in tokens]
    n = len(toks)
    if layout not in ("auto", "femtic", "legacy"):
        raise ValueError(f"site_header_layout must be 'auto', 'femtic' or 'legacy', got {layout!r}.")

    if layout == "auto":
        is_legacy = n == 4 and not (_is_int_token(toks[0]) and _is_int_token(toks[1]))
    else:
        is_legacy = layout == "legacy"

    if is_legacy:
        if n != 4:
            raise ValueError(f"legacy station line needs 4 tokens (name x y z), got {n}.")
        try:
            x_m, y_m, z_m = float(toks[1]), float(toks[2]), float(toks[3])
        except ValueError as e:
            raise ValueError(
                f"legacy station line {toks!r}: x, y, z are not numbers. If this is a FEMTIC "
                f"'ID H-ID X Y' line, check that ID and H-ID are integers or pass "
                f"site_header_layout='femtic'."
            ) from e
        return {
            "layout": "legacy", "name": toks[0], "hid": None, "owner": None, "elec": None,
            "x_km": None, "y_km": None, "x_m": x_m, "y_m": y_m, "z_m": z_m, "ntok": n,
        }

    if n < 4 or n > 6:
        raise ValueError(
            f"expected 4 to 6 tokens in a station line (ID H-ID [owner] [E-type] X Y), got {n}."
        )
    has_owner, has_elec = _resolve_header_columns(
        obs_type, n, owner_column, elec_column, owner_hint
    )
    if not _is_int_token(toks[0]):
        raise ValueError(f"station ID {toks[0]!r} is not an integer.")
    if not _is_int_token(toks[1]):
        raise ValueError(f"station ID for the H field {toks[1]!r} is not an integer.")
    hid = int(toks[1])
    i = 2
    owner: int | None = None
    elec: int | None = None
    if has_owner:
        if toks[i] not in ("0", "1"):
            raise ValueError(
                f"owner-element type {toks[i]!r} is not 0 or 1 (token {i + 1}). If this line has "
                f"no owner column, check owner_column / elec_column."
            )
        owner = int(toks[i])
        i += 1
    if has_elec:
        if toks[i] not in ("0", "1"):
            raise ValueError(
                f"electric-field type {toks[i]!r} is not 0 or 1 (token {i + 1}). If this line has "
                f"no E-type column, check owner_column / elec_column."
            )
        elec = int(toks[i])
        i += 1
    try:
        x_km, y_km = float(toks[i]), float(toks[i + 1])
    except ValueError as e:
        raise ValueError(f"X / Y {toks[i:i + 2]!r} are not numbers.") from e
    return {
        "layout": "femtic", "name": toks[0], "hid": hid, "owner": owner, "elec": elec,
        "x_km": x_km, "y_km": y_km, "x_m": None, "y_m": None, "z_m": None, "ntok": n,
    }


def _owner_hint_from_lines(lines: list[str], block_starts: list[int]) -> bool | None:
    """Tell from the first VTF station line whether the file has an owner column.

    VTF station lines are ``ID H-ID [owner] X Y``: 4 tokens -> no owner
    column, 5 -> owner column.  Used to resolve 5-token MT/PT lines, which
    could be owner-only or E-type-only.  Returns None if there is no VTF
    block, no VTF station, or an unusual token count.

    Parameters
    ----------
    lines : list of str
        All lines of the file.
    block_starts : list of int
        Start line of every block, followed by the END line as sentinel.
    """
    for bi in range(len(block_starts) - 1):
        if lines[block_starts[bi]].split()[0] != "VTF":
            continue
        for k in range(block_starts[bi] + 1, block_starts[bi + 1]):
            toks = lines[k].split()
            if toks:
                if len(toks) == 4:
                    return False
                if len(toks) == 5:
                    return True
                return None
    return None


def _rel_err_array(
    err_spec: Sequence[float] | Sequence[int] | np.ndarray,
    dat_length: int,
) -> np.ndarray | None:
    """Normalize a relative-error specification to a length-``dat_length`` array.

    Parameters
    ----------
    err_spec : sequence or ndarray
        Relative error specification. Supported forms are:

        - empty (length 0): return None (do not overwrite existing error columns)
        - scalar (length 1): broadcast to length ``dat_length``
        - vector (length ``dat_length``): used component-wise
    dat_length : int
        Number of data components per frequency for the current observation type.

    Returns
    -------
    ndarray or None
        Relative error array of shape ``(dat_length,)`` or None if no overwrite.

    Raises
    ------
    ValueError
        If a non-empty vector is provided but does not have length 1 or ``dat_length``.
    """
    a = np.asarray(err_spec, dtype=float).ravel()
    if a.size == 0:
        return None
    if a.size == 1:
        return np.repeat(float(a.item()), dat_length)
    if a.size != dat_length:
        raise ValueError(f"Relative error length must be 1 or {dat_length}, got {a.size}")
    return a


def _spec_slot(spec: Any, idx: int) -> Any:
    """Element ``idx`` of a ``[MT, VTF, PT]`` specification.

    ``[]`` if *spec* is None or shorter than ``idx + 1`` (an empty ``errors``,
    ``err_floor`` or ``err_ceil`` means "nothing for any block type").
    """
    if spec is None:
        return []
    try:
        return spec[idx]
    except IndexError:
        return []


def _err_limit_array(
    spec: Sequence[float | None] | np.ndarray | None,
    dat_length: int,
    what: str,
) -> np.ndarray | None:
    """Normalise an error floor / ceiling specification to ``(dat_length,)``.

    *spec* is empty (-> None: no limit), one value (all components) or one
    value per column.  ``None`` / NaN entries mean "no limit for this column".
    Negative or infinite values raise ``ValueError``.  Returns None when no
    column has a limit.
    """
    if spec is None:
        return None
    a = np.asarray(spec, dtype=float).ravel()      # None -> nan
    if a.size == 0:
        return None
    if a.size == 1:
        a = np.repeat(float(a.item()), dat_length)
    elif a.size != dat_length:
        raise ValueError(
            f"{what}: length must be 0, 1 or {dat_length}, got {a.size}")
    if np.any(np.isinf(a)) or np.any(a[np.isfinite(a)] < 0.0):
        raise ValueError(
            f"{what}: limits must be >= 0 and finite (use None for 'no limit'); "
            f"got {a.tolist()}")
    return None if np.all(np.isnan(a)) else a


def _pair_limits(arr: np.ndarray | None, what: str) -> np.ndarray | None:
    """Give Re and Im column of each complex pair the same limit.

    ``arr`` has the interleaved (Re, Im) layout of MT / VTF.  Like the shared
    sigma of the reset, a pair with different entries gets their mean (with a
    warning); a pair with a single NaN gets the other value.
    """
    import warnings

    if arr is None:
        return None
    out = arr.copy()
    for j in range(arr.size // 2):
        a, b = float(arr[2 * j]), float(arr[2 * j + 1])
        if np.isnan(a) and np.isnan(b):
            continue
        if np.isnan(a) or np.isnan(b) or not np.isclose(a, b):
            v = float(np.nanmean([a, b]))
            warnings.warn(
                f"{what}: Re ({a}) and Im ({b}) of component {j} differ; "
                f"the limit is shared by the pair, using {v!r}.",
                stacklevel=3,
            )
        else:
            v = a
        out[2 * j] = out[2 * j + 1] = v
    return out


def _find_end_index(lines: list[str]) -> int:
    """Return the index of the first line containing token ``END`` (exclusive boundary).

    Parameters
    ----------
    lines : list of str
        File lines including newlines.

    Returns
    -------
    int
        Index of the first ``END`` line. If no such line exists, returns ``len(lines)``.

    Notes
    -----
    The returned index is intended to be used as an exclusive upper bound when slicing.
    """
    for i, line in enumerate(lines):
        if "END" in line.split():
            return i
    return len(lines)


def _format_float(v: float) -> str:
    """Format a float in a stable scientific notation used for rewritten data rows.

    Parameters
    ----------
    v : float
        Value to format.

    Returns
    -------
    str
        Formatted float string.
    """
    return f"{float(v):.8E}"


def _format_row(values: Sequence[float]) -> str:
    """Format a numeric row as a whitespace-separated FEMTIC data line.

    Parameters
    ----------
    values : sequence of float
        Numeric values, expected to begin with frequency, followed by data and errors.

    Returns
    -------
    str
        A single formatted line **including** the trailing newline character.
    """
    return "    ".join(_format_float(v) for v in values) + "\n"


def _mt_data_to_tensor(data_row: np.ndarray) -> np.ndarray:
    """Convert one MT data row (length 8: re/im pairs) to a 2x2 complex tensor.

    Parameters
    ----------
    data_row : ndarray
        One row of MT data values with length 8 and ordering:
        ``Zxx_re, Zxx_im, Zxy_re, Zxy_im, Zyx_re, Zyx_im, Zyy_re, Zyy_im``.

    Returns
    -------
    ndarray
        Complex tensor ``Z`` of shape (2, 2) with entries:
        ``[[Zxx, Zxy], [Zyx, Zyy]]``.
    """
    zxx = complex(float(data_row[0]), float(data_row[1]))
    zxy = complex(float(data_row[2]), float(data_row[3]))
    zyx = complex(float(data_row[4]), float(data_row[5]))
    zyy = complex(float(data_row[6]), float(data_row[7]))
    return np.array([[zxx, zxy], [zyx, zyy]], dtype=np.complex128)


def _phase_tensor_from_Z(Z: np.ndarray) -> np.ndarray:
    """Compute the phase tensor Φ from an MT impedance tensor Z.

    Parameters
    ----------
    Z : ndarray
        Complex impedance tensor of shape (2, 2).

    Returns
    -------
    ndarray
        Phase tensor Φ of shape (2, 2), real-valued.

    Notes
    -----
    Using the standard definition:

        Z = X + iY,   Φ = X^{-1} Y

    where X=Re(Z) and Y=Im(Z).
    """
    X = np.real(Z).astype(float)
    Y = np.imag(Z).astype(float)
    try:
        phi = np.linalg.solve(X, Y)
    except np.linalg.LinAlgError:
        phi = np.full((2, 2), np.nan, dtype=float)
    return phi


def _zdet_from_Z(Z: np.ndarray) -> complex:
    """Compute determinant impedance invariant Zdet = sqrt(det(Z))."""
    detZ = Z[0, 0] * Z[1, 1] - Z[0, 1] * Z[1, 0]
    return complex(np.sqrt(detZ))


def _zssq_from_Z(Z: np.ndarray) -> complex:
    """Compute SSQ impedance invariant Zssq = sqrt((sum(Zij^2))/2)."""
    ssq = (Z[0, 0] ** 2 + Z[0, 1] ** 2 + Z[1, 0] ** 2 + Z[1, 1] ** 2) / 2.0
    return complex(np.sqrt(ssq))


def _bootstrap_mt_derived(
    data: np.ndarray,
    error: np.ndarray,
    *,
    n_boot: int,
    rng: Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap MT-derived quantities using per-component standard deviations.

    Parameters
    ----------
    data : ndarray
        MT data array of shape (nfreq, 8) in re/im pairs order.
    error : ndarray
        MT error array of shape (nfreq, 8), interpreted as std deviations per numeric component.
    n_boot : int
        Number of bootstrap draws.
    rng : numpy.random.Generator
        RNG used for resampling.

    Returns
    -------
    phi_std : ndarray
        Standard deviation of phase tensor elements, shape (nfreq, 2, 2).
    zdet_std_re : ndarray
        Standard deviation of Re(Zdet), shape (nfreq,).
    zdet_std_im : ndarray
        Standard deviation of Im(Zdet), shape (nfreq,).
    zssq_std_reim : ndarray
        Standard deviations of Re/Im(Zssq), shape (nfreq, 2).

    Notes
    -----
    The implementation perturbs each real/imag component independently by Normal(0, σ).
    """
    nfreq = int(data.shape[0])
    phi_boot = np.full((n_boot, nfreq, 2, 2), np.nan, dtype=float)
    zdet_boot = np.full((n_boot, nfreq), np.nan, dtype=np.complex128)
    zssq_boot = np.full((n_boot, nfreq), np.nan, dtype=np.complex128)

    sigma = np.asarray(error, dtype=float)
    # a component marked "not used" (error <= 0, FEMTIC convention) or without a
    # finite error is not perturbed (a negative scale would raise in numpy)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0.0), sigma, 0.0)
    base = np.asarray(data, dtype=float)

    for b in range(n_boot):
        pert = base + rng.normal(loc=0.0, scale=sigma, size=base.shape)
        for i in range(nfreq):
            Z = _mt_data_to_tensor(pert[i, :])
            phi_boot[b, i, :, :] = _phase_tensor_from_Z(Z)
            zdet_boot[b, i] = _zdet_from_Z(Z)
            zssq_boot[b, i] = _zssq_from_Z(Z)

    phi_std = np.nanstd(phi_boot, axis=0, ddof=1)

    zdet_std_re = np.nanstd(np.real(zdet_boot), axis=0, ddof=1)
    zdet_std_im = np.nanstd(np.imag(zdet_boot), axis=0, ddof=1)

    zssq_std_re = np.nanstd(np.real(zssq_boot), axis=0, ddof=1)
    zssq_std_im = np.nanstd(np.imag(zssq_boot), axis=0, ddof=1)
    zssq_std_reim = np.stack([zssq_std_re, zssq_std_im], axis=1)

    return phi_std, zdet_std_re, zdet_std_im, zssq_std_reim


def _augment_mt_site(
    site: dict[str, Any],
    *,
    n_boot: int,
    rng: Generator,
) -> None:
    """Compute MT derived quantities and attach them to the site dict in-place.

    Parameters
    ----------
    site : dict
        Site dictionary with keys ``data`` and ``error`` for MT (shapes (nfreq,8)).
    n_boot : int
        Number of bootstrap draws for error estimates. If <= 0, errors are not computed
        (only the point estimates are attached).
    rng : numpy.random.Generator
        RNG used for bootstrap resampling.
    """
    data = np.asarray(site["data"], dtype=float)
    err = np.asarray(site["error"], dtype=float)
    nfreq = int(site["nfreq"])

    phi = np.full((nfreq, 2, 2), np.nan, dtype=float)
    zdet = np.full(nfreq, np.nan + 1j * np.nan, dtype=np.complex128)
    zssq = np.full(nfreq, np.nan + 1j * np.nan, dtype=np.complex128)

    for i in range(nfreq):
        Z = _mt_data_to_tensor(data[i, :])
        phi[i, :, :] = _phase_tensor_from_Z(Z)
        zdet[i] = _zdet_from_Z(Z)
        zssq[i] = _zssq_from_Z(Z)

    site["phase_tensor"] = phi
    site["Zdet"] = zdet
    site["Zssq"] = zssq

    if n_boot and n_boot > 0:
        phi_std, zdet_std_re, zdet_std_im, zssq_std_reim = _bootstrap_mt_derived(
            data,
            err,
            n_boot=int(n_boot),
            rng=rng,
        )
        site["phase_tensor_err"] = phi_std
        site["Zdet_err"] = zdet_std_re.astype(float) + 1j * zdet_std_im.astype(float)
        site["Zssq_err"] = zssq_std_reim[:, 0].astype(float) + 1j * zssq_std_reim[:, 1].astype(float)


def read_observe_dat(
    path: str | Path,
    *,
    compute_mt_derived: bool = True,
    bootstrap_n: int = 200,
    bootstrap_rng: Generator | None = None,
    bootstrap_seed: int | None = None,
    site_header_layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> dict[str, Any]:
    """Parse a FEMTIC-style ``observe.dat`` into a structured nested dictionary.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the observation file.
    site_header_layout : {"auto", "femtic", "legacy"}
        How station lines are read; see :func:`_parse_site_header_tokens`.
        ``"auto"`` (default) takes ``ID H-ID [owner] [E-type] X Y`` with 4, 5
        or 6 tokens, and the older ``name x y z`` layout of
        :func:`edi_list_to_observe_dat` when ID or H-ID is not an integer.
    owner_column : bool or None
        True if the station lines carry the owner-element column
        (``OWNER_ELEMENT -1`` in control.dat), False if not, None (default)
        to detect it from the token count.
    elec_column : bool or None
        Same for the electric-field-type column (``ELEC_FIELD -1``; MT and PT
        only).  Needed only for 5-token MT/PT lines that hold E-type but no
        owner column; those are otherwise read as owner (unless the VTF block
        shows there is no owner column).
    compute_mt_derived : bool
        If True, compute and attach MT derived quantities (phase tensor, Zdet, Zssq)
        to each MT site dictionary.
    bootstrap_n : int
        Number of bootstrap draws for MT derived-error estimates. If <= 0, errors are
        not computed (point estimates only).
    bootstrap_rng : numpy.random.Generator, optional
        RNG used for bootstrap resampling.  Preferred over ``bootstrap_seed`` when the
        caller manages the generator.  If both are None, ``default_rng(0)`` is used for
        reproducible error estimates.
    bootstrap_seed : int, optional
        Convenience integer seed for the bootstrap RNG.  Ignored when ``bootstrap_rng``
        is provided.  Pass an integer to override the default seed of 0.

    Returns
    -------
    dict
        Parsed structure with keys:

        - ``preamble_lines`` : list[str]
            Any lines before the first detected block header (kept verbatim).
        - ``blocks`` : list[dict]
            Each block dict contains:

            - ``obs_type`` : str
            - ``n_sites_header`` : int
            - ``header_line`` : str (verbatim)
            - ``sites`` : list[dict]

        - ``end_line`` : str or None
            The ``END`` line (verbatim) if present.
        - ``tail_lines`` : list[str]
            Lines after ``END`` (kept verbatim).

        Each site dict contains:

        - ``site_header_tokens`` : list[str]
        - ``site_header_line`` : str (verbatim; written back unchanged, so
          owner / E-type columns survive :func:`write_observe_dat`)
        - ``header`` : dict, parsed station line (``layout``, ``name``,
          ``hid``, ``owner``, ``elec``, ``x_km``, ``y_km``, ...; see
          :func:`_parse_site_header_tokens`)
        - ``nfreq`` : int (0 for a dummy station; then ``freq`` etc. are empty)
        - ``freq`` : ndarray, shape (nfreq,)
        - ``data`` : ndarray, shape (nfreq, dat_length)
        - ``error`` : ndarray, shape (nfreq, dat_length)
        - ``extras`` : list[list[float]]
            Any numeric columns after the expected ``1 + 2*dat_length`` values per row.
        - ``component_labels`` : list[str]

        If ``obs_type`` is MT and ``compute_mt_derived`` is True, additional keys are added:

        - ``phase_tensor`` : ndarray, shape (nfreq, 2, 2)
        - ``phase_tensor_err`` : ndarray, shape (nfreq, 2, 2)  (bootstrap std), if bootstrap_n > 0
        - ``Zdet`` : complex ndarray, shape (nfreq,)
        - ``Zdet_err`` : complex ndarray, shape (nfreq,)   (std(Re) + i*std(Im)), if bootstrap_n > 0
        - ``Zssq`` : complex ndarray, shape (nfreq,)
        - ``Zssq_err`` : complex ndarray, shape (nfreq,)   (std(Re) + i*std(Im)), if bootstrap_n > 0

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file cannot be parsed according to the expected layout.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    if bootstrap_rng is None:
        boot_rng = default_rng(0 if bootstrap_seed is None else int(bootstrap_seed))
    else:
        boot_rng = bootstrap_rng

    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    if not lines:
        raise ValueError(f"Empty file: {p}")

    end_idx = _find_end_index(lines)
    end_line = lines[end_idx] if end_idx < len(lines) else None
    tail_lines = lines[end_idx + 1 :] if end_idx + 1 < len(lines) else []

    # Detect block headers up to END.
    block_starts: list[int] = []
    for i in range(0, end_idx):
        toks = lines[i].split()
        if _is_block_header(toks):
            block_starts.append(i)
        elif len(toks) == 2 and toks[0] in _UNSUPPORTED_BLOCKS and _is_int_token(toks[1]):
            raise ValueError(
                f"Block '{toks[0]}' at line {i + 1} in {p} is part of the FEMTIC observe.dat "
                f"format but is not supported by this reader (supported: "
                f"{', '.join(_OBS_DATALEN)})."
            )

    if not block_starts:
        raise ValueError(f"No data blocks detected in {p}.")

    preamble_lines = lines[: block_starts[0]]

    # Append the END boundary as a sentinel for slicing.
    block_starts.append(end_idx)

    # A VTF block with / without owner column settles 5-token MT/PT lines.
    owner_hint = _owner_hint_from_lines(lines, block_starts)

    blocks: list[dict[str, Any]] = []
    for bi in range(len(block_starts) - 1):
        start = block_starts[bi]
        stop = block_starts[bi + 1]
        block_lines = lines[start:stop]

        hdr_toks = block_lines[0].split()
        if not _is_block_header(hdr_toks):
            raise ValueError(f"Expected block header at line {start + 1} in {p}")

        obs_type = hdr_toks[0]
        n_sites_header = int(hdr_toks[1])
        dat_length = _OBS_DATALEN[obs_type]
        component_labels = _COMPONENT_LABELS.get(obs_type, [f"c{i}" for i in range(dat_length)])

        sites: list[dict[str, Any]] = []
        li = 1  # cursor within block_lines (after header)
        while li < len(block_lines):
            toks = block_lines[li].split()

            # Skip blank lines inside block.
            if len(toks) == 0:
                li += 1
                continue

            # Station line: ID H-ID [owner] [E-type] X Y (4 to 6 tokens), or the
            # legacy "name x y z".  The line itself is kept verbatim.
            try:
                header = _parse_site_header_tokens(
                    toks,
                    obs_type,
                    layout=site_header_layout,
                    owner_column=owner_column,
                    elec_column=elec_column,
                    owner_hint=owner_hint,
                )
            except ValueError as e:
                raise ValueError(
                    f"Cannot parse site header at line {start + li + 1} in {p}: {e}"
                ) from e

            site_header_line = block_lines[li]
            site_header_tokens = toks[:]
            if li + 1 >= len(block_lines):
                raise ValueError(f"Unexpected end of block after site header near line {start + li + 1} in {p}")

            try:
                nfreq = int(block_lines[li + 1].split()[0])
            except Exception as e:
                raise ValueError(
                    f"Cannot read number of frequencies after site header near line {start + li + 1} in {p}: {e}"
                ) from e

            data_start = li + 2
            data_stop = data_start + nfreq
            if data_stop > len(block_lines):
                raise ValueError(
                    f"Site near line {start + li + 1} in {p} claims {nfreq} frequencies, "
                    f"but block ends early."
                )

            freq = np.empty(nfreq, dtype=float)
            data = np.empty((nfreq, dat_length), dtype=float)
            error = np.empty((nfreq, dat_length), dtype=float)
            extras: list[list[float]] = []

            for ri, row_line in enumerate(block_lines[data_start:data_stop]):
                row_toks = row_line.split()
                try:
                    row = [float(x) for x in row_toks]
                except Exception as e:
                    raise ValueError(f"Non-numeric data row at line {start + data_start + ri + 1} in {p}: {e}") from e

                expected = 1 + 2 * dat_length
                if len(row) < expected:
                    raise ValueError(
                        f"Data row at line {start + data_start + ri + 1} has {len(row)} columns "
                        f"but expected at least {expected} (freq + {dat_length} data + {dat_length} error)."
                    )

                freq[ri] = row[0]
                data[ri, :] = row[1 : 1 + dat_length]
                error[ri, :] = row[1 + dat_length : 1 + 2 * dat_length]
                extras.append(row[1 + 2 * dat_length :])

            site_dict: dict[str, Any] = {
                "obs_type": obs_type,
                "site_header_tokens": site_header_tokens,
                "site_header_line": site_header_line,
                "header": header,
                "nfreq": nfreq,
                "freq": freq,
                "data": data,
                "error": error,
                "extras": extras,
                "component_labels": component_labels,
                "nfreq_line": block_lines[li + 1],
            }

            if compute_mt_derived and obs_type == "MT" and nfreq > 0:
                _augment_mt_site(site_dict, n_boot=int(bootstrap_n), rng=boot_rng)

            sites.append(site_dict)
            li = data_stop  # move to next site

        blocks.append(
            {
                "obs_type": obs_type,
                "n_sites_header": n_sites_header,
                "header_line": block_lines[0],
                "sites": sites,
            }
        )

    return {
        "path": str(p),
        "preamble_lines": preamble_lines,
        "blocks": blocks,
        "end_line": end_line,
        "tail_lines": tail_lines,
    }


def sites_as_dict_list(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a parsed observe.dat structure into a list of per-site dictionaries.

    Parameters
    ----------
    parsed : dict
        Output from :func:`read_observe_dat`.

    Returns
    -------
    list of dict
        A list where each element corresponds to one site section. Each dict contains
        (at least) keys: ``obs_type``, ``site_header_tokens``, ``nfreq``, ``freq``,
        ``data``, ``error``, and ``component_labels``.
    """
    sites: list[dict[str, Any]] = []
    for block in parsed.get("blocks", []):
        for site in block.get("sites", []):
            sites.append(site)
    return sites


def _site_header_to_meta(
    site_header_tokens: list[str],
    header: dict[str, Any] | None = None,
    obs_type: str | None = None,
) -> dict[str, Any]:
    """
    Parse FEMTIC site header tokens into a small metadata dict.

    Parameters
    ----------
    site_header_tokens : list of str
        Tokens of the station line as read from observe.dat.
    header : dict, optional
        Parsed station line (``site["header"]`` from :func:`read_observe_dat`).
        If None, the tokens are parsed here with automatic layout detection
        (:func:`_parse_site_header_tokens`).
    obs_type : str, optional
        Block type, used only when *header* is None.

    Returns
    -------
    meta : dict
        Contains:

        - ``name``       : str - station name / ID (first token)
        - ``xyz``        : ndarray shape (3,) or None — Cartesian coordinates
          in the **FEMTIC model frame** (metres).  The z-axis points
          **downward**, so ``xyz[2]`` is positive for points below the datum
          and **negative** for surface/near-surface stations.
          Relation to geodetic elevation: ``xyz[2] == -elev_m``.
          For FEMTIC station lines (``ID H-ID [owner] [E-type] X Y``, X and
          Y in km) the file holds no z: ``xyz = [X*1000, Y*1000, nan]``.
        - ``elev_m``     : float or None — geodetic elevation in metres above
          datum (z-up convention), derived as ``-xyz[2]``; None if the
          station line has no z.
        - ``raw_tokens`` : list[str] — verbatim token list
        - ``layout``     : ``"femtic"`` or ``"legacy"`` (``name x y z``)
        - ``hid``, ``owner``, ``elec`` : int or None - station ID for the H
          field, owner-element type, electric-field type (None if the column
          is absent)
        - ``x_km``, ``y_km`` : float or None - FEMTIC station position (km)

    Notes
    -----
    FEMTIC uses a right-handed coordinate system with **z positive downward**
    (depth), consistent with the FEM mesh stored in ``mesh.dat``.  EDI files
    store elevation with the opposite sign (positive upward).  When building
    a legacy ``name x y z`` site header from EDI metadata the correct mapping
    is::

        z_femtic = -elev_m          # e.g. elev_m=500 m → z=-500 m

    Any code that writes the site header must apply this negation; omitting it
    silently places the station at an incorrect (sub-surface) position.

    Before 2026-10-22 the tokens of a FEMTIC ``ID H-ID X Y`` line were read as
    ``name x y z``, which gave ``xyz = [H-ID, X_km, Y_km]``.
    """
    if header is None:
        try:
            header = _parse_site_header_tokens(site_header_tokens, obs_type)
        except ValueError:
            # Unparseable tokens: keep the old lenient behaviour (name only).
            header = {"layout": "unknown", "hid": None, "owner": None, "elec": None,
                      "x_km": None, "y_km": None}

    xyz = None
    elev_m = None
    if header["layout"] == "legacy":
        xyz = np.asarray([header["x_m"], header["y_m"], header["z_m"]], dtype=float)
        elev_m = float(-xyz[2])
    elif header["x_km"] is not None and header["y_km"] is not None:
        xyz = np.asarray([1000.0 * header["x_km"], 1000.0 * header["y_km"], np.nan], dtype=float)

    return {
        "name": str(site_header_tokens[0]),
        "xyz": xyz,
        "elev_m": elev_m,
        "raw_tokens": site_header_tokens[:],
        "layout": header["layout"],
        "hid": header["hid"],
        "owner": header["owner"],
        "elec": header["elec"],
        "x_km": header["x_km"],
        "y_km": header["y_km"],
    }


def _mt_arrays_to_complex_tensors(
    data: np.ndarray,
    err: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert MT real/imag pair arrays to complex 2x2 tensors per frequency.

    Parameters
    ----------
    data : ndarray, shape (nfreq, 8)
        Columns: Zxx_re, Zxx_im, Zxy_re, Zxy_im, Zyx_re, Zyx_im, Zyy_re, Zyy_im
    err : ndarray, shape (nfreq, 8)
        Same ordering as data, standard deviations for each real/imag component.

    Returns
    -------
    Z : ndarray, shape (nfreq, 2, 2), complex128
        Complex impedance tensor per frequency.
    Zerr : ndarray, shape (nfreq, 2, 2), complex128
        Complex “error tensor” with std(Re) + i*std(Im) for each component.
    """
    d = np.asarray(data, dtype=float)
    e = np.asarray(err, dtype=float)
    if d.shape[1] != 8 or e.shape[1] != 8:
        raise ValueError("_mt_arrays_to_complex_tensors: expected (nfreq, 8) for MT data/error.")

    Zxx = d[:, 0] + 1j * d[:, 1]
    Zxy = d[:, 2] + 1j * d[:, 3]
    Zyx = d[:, 4] + 1j * d[:, 5]
    Zyy = d[:, 6] + 1j * d[:, 7]

    Z = np.empty((d.shape[0], 2, 2), dtype=np.complex128)
    Z[:, 0, 0] = Zxx
    Z[:, 0, 1] = Zxy
    Z[:, 1, 0] = Zyx
    Z[:, 1, 1] = Zyy

    Zxxe = e[:, 0] + 1j * e[:, 1]
    Zxye = e[:, 2] + 1j * e[:, 3]
    Zyxe = e[:, 4] + 1j * e[:, 5]
    Zyye = e[:, 6] + 1j * e[:, 7]

    Zerr = np.empty((e.shape[0], 2, 2), dtype=np.complex128)
    Zerr[:, 0, 0] = Zxxe
    Zerr[:, 0, 1] = Zxye
    Zerr[:, 1, 0] = Zyxe
    Zerr[:, 1, 1] = Zyye

    return Z, Zerr


def _mt_rhoa_phase_from_Z(
    freq: np.ndarray,
    Z: np.ndarray,
    Zerr: np.ndarray | None = None,
    *,
    n_mc: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Compute apparent resistivity and phase from complex impedance tensors.

    Uses:
        rhoa = |Z|^2 / (mu0 * omega),  omega = 2*pi*f
        phase = atan2(Im(Z), Re(Z)) in degrees

    If Zerr is provided, uncertainty is estimated by Monte Carlo assuming
    independent Gaussian errors in Re and Im with std given by Zerr.

    Parameters
    ----------
    freq : ndarray, shape (nfreq,)
        Frequencies in Hz.
    Z : ndarray, shape (nfreq, 2, 2)
        Complex impedance tensor.
    Zerr : ndarray, shape (nfreq, 2, 2), optional
        Complex error tensor std(Re) + i*std(Im) per component.
    n_mc : int
        Number of Monte Carlo draws (per frequency) for derived error estimates.
    seed : int
        RNG seed.

    Returns
    -------
    out : dict
        Keys:
        - rhoa : ndarray (nfreq, 2, 2)
        - phase_deg : ndarray (nfreq, 2, 2)
        - rhoa_err : ndarray (nfreq, 2, 2) or None
        - phase_err_deg : ndarray (nfreq, 2, 2) or None
    """
    f = np.asarray(freq, dtype=float).ravel()
    if f.ndim != 1:
        raise ValueError("_mt_rhoa_phase_from_Z: freq must be 1D.")
    if Z.shape[0] != f.size:
        raise ValueError("_mt_rhoa_phase_from_Z: Z and freq size mismatch.")

    mu0 = 4.0e-7 * np.pi
    omega = 2.0 * np.pi * f
    omega = omega[:, None, None]

    absZ2 = np.abs(Z) ** 2
    rhoa = absZ2 / (mu0 * omega)
    phase_deg = np.degrees(np.arctan2(Z.imag, Z.real))

    rhoa_err = None
    phase_err_deg = None

    if Zerr is not None and n_mc > 0:
        rng = default_rng(int(seed))
        sig_re = np.asarray(Zerr.real, dtype=float)
        sig_im = np.asarray(Zerr.imag, dtype=float)
        # components marked "not used" (error <= 0) are not perturbed
        sig_re = np.where(np.isfinite(sig_re) & (sig_re > 0.0), sig_re, 0.0)
        sig_im = np.where(np.isfinite(sig_im) & (sig_im > 0.0), sig_im, 0.0)

        rhoa_samp = np.empty((n_mc, f.size, 2, 2), dtype=float)
        ph_samp = np.empty((n_mc, f.size, 2, 2), dtype=float)

        # vectorized MC: draw Re/Im perturbations
        for j in range(n_mc):
            d_re = rng.normal(loc=0.0, scale=sig_re)
            d_im = rng.normal(loc=0.0, scale=sig_im)
            Zj = (Z.real + d_re) + 1j * (Z.imag + d_im)

            rhoa_samp[j, ...] = (np.abs(Zj) ** 2) / (mu0 * omega)
            ph_samp[j, ...] = np.degrees(np.arctan2(Zj.imag, Zj.real))

        rhoa_err = rhoa_samp.std(axis=0, ddof=1)
        phase_err_deg = ph_samp.std(axis=0, ddof=1)

    return {
        "rhoa": rhoa,
        "phase_deg": phase_deg,
        "rhoa_err": rhoa_err,
        "phase_err_deg": phase_err_deg,
    }


def observe_to_site_viz_list(
    observe_path: str | Path,
    *,
    obs_type: Literal["MT", "VTF", "PT"] = "MT",
    compute_mt_derived: bool = True,
    bootstrap_n: int = 200,
    bootstrap_seed: int = 0,
    add_rhoa_phase: bool = True,
    mc_n: int = 200,
    mc_seed: int = 0,
    skip_empty: bool = True,
    site_header_layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> list[dict[str, Any]]:
    """Read observe.dat and return a per-site list of plot-ready dictionaries.

    This is the most convenient entry point for visualisation routines that loop
    over sites and plot curves vs period / frequency.

    Parameters
    ----------
    observe_path : str or pathlib.Path
        Path to ``observe.dat``.
    obs_type : {"MT", "VTF", "PT"}
        Which block type to return.  Sites belonging to other block types in the
        same file are silently skipped.
    compute_mt_derived : bool
        If True, the parser computes and attaches MT-derived fields (phase
        tensor, Zdet, Zssq) — including bootstrap error estimates when
        ``bootstrap_n > 0``.
    bootstrap_n : int
        Number of bootstrap draws for MT-derived error estimates (passed to
        :func:`read_observe_dat`).  Set to 0 to skip error computation.
    bootstrap_seed : int
        Integer seed for the parser's bootstrap RNG.
    add_rhoa_phase : bool
        If True **and** ``obs_type == "MT"``, compute apparent resistivity
        (``rhoa``) and impedance phase (``phase_deg``) for each site via
        :func:`_mt_rhoa_phase_from_Z`, including Monte Carlo uncertainty
        estimates when ``mc_n > 0``.
    mc_n : int
        Number of Monte Carlo draws for rhoa / phase error propagation.
        Set to 0 to skip error computation.
    mc_seed : int
        Integer seed for the Monte Carlo RNG used in rhoa / phase error
        propagation.
    skip_empty : bool
        If True (default), stations with 0 frequencies (the dummy VTF
        stations of the ``OWNER_ELEMENT -1`` layout) are left out, since
        there is nothing to plot.  Set False to keep them (empty arrays).
    site_header_layout, owner_column, elec_column
        Station-line layout options, forwarded to :func:`read_observe_dat`
        (default: automatic detection).

    Returns
    -------
    sites_viz : list of dict
        One dict per site of type ``obs_type``.  Every dict contains:

        Common fields (all obs types)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        - ``obs_type`` : str — ``"MT"``, ``"VTF"``, or ``"PT"``
        - ``name``   : str - site name / ID from the header
        - ``xyz``    : ndarray shape (3,) or None — site Cartesian coordinates
          in the **FEMTIC model frame** (metres).  ``xyz[2]`` follows the
          **z-positive-downward** convention used internally by FEMTIC:
          surface stations have ``xyz[2] < 0``.  Relation to geodetic
          elevation: ``xyz[2] == -elev_m``.  For FEMTIC station lines
          (``ID H-ID [owner] [E-type] X Y``, km) there is no z in the file:
          ``xyz = [X*1000, Y*1000, nan]``.
        - ``elev_m`` : float or None — geodetic elevation above datum in
          metres (z-up), i.e. ``-xyz[2]``.  Provided as a convenience alias
          so callers working with EDI-style metadata do not need to negate
          ``xyz[2]`` manually.  None for FEMTIC station lines.
        - ``hid``, ``owner``, ``elec_type`` : int or None - station ID for the
          H field, owner-element type, electric-field type from the station
          line (None if the column is absent)
        - ``x_km``, ``y_km`` : float or None - FEMTIC station position (km)
        - ``nfreq``  : int — number of frequencies
        - ``freq``   : ndarray (nfreq,) — frequencies in Hz
        - ``per``    : ndarray (nfreq,) — periods in s (= 1 / freq)
        - ``data``   : ndarray (nfreq, dat_length) — raw observed values
        - ``error``  : ndarray (nfreq, dat_length) — raw per-component std devs
        - ``component_labels`` : list[str]

        MT-specific fields (when ``obs_type == "MT"``)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        - ``Z``    : ndarray (nfreq, 2, 2), complex — impedance tensors
        - ``Zerr`` : ndarray (nfreq, 2, 2), complex — std(Re)+i*std(Im) per component

        MT fields added when ``add_rhoa_phase=True``
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        - ``rhoa``          : ndarray (nfreq, 2, 2) — apparent resistivity (Ω m)
        - ``phase_deg``     : ndarray (nfreq, 2, 2) — impedance phase (°)
        - ``rhoa_err``      : ndarray (nfreq, 2, 2) or None — MC std of rhoa
        - ``phase_err_deg`` : ndarray (nfreq, 2, 2) or None — MC std of phase

        MT-derived fields added by the parser when ``compute_mt_derived=True``
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        - ``phase_tensor``     : ndarray (nfreq, 2, 2)
        - ``phase_tensor_err`` : ndarray (nfreq, 2, 2) — bootstrap std (if bootstrap_n > 0)
        - ``Zdet``             : complex ndarray (nfreq,)
        - ``Zdet_err``         : complex ndarray (nfreq,) — std(Re)+i*std(Im) (if bootstrap_n > 0)
        - ``Zssq``             : complex ndarray (nfreq,)
        - ``Zssq_err``         : complex ndarray (nfreq,) — std(Re)+i*std(Im) (if bootstrap_n > 0)

    Raises
    ------
    FileNotFoundError
        If ``observe_path`` does not exist.
    ValueError
        If the file cannot be parsed or contains no block of the requested type.
    """
    obs_type = str(obs_type).upper()
    if obs_type not in _OBS_DATALEN:
        raise ValueError(
            f"observe_to_site_viz_list: obs_type={obs_type!r} not supported. "
            f"Choose from {list(_OBS_DATALEN)}."
        )

    parsed = read_observe_dat(
        observe_path,
        compute_mt_derived=bool(compute_mt_derived),
        bootstrap_n=int(bootstrap_n),
        bootstrap_seed=int(bootstrap_seed),
        site_header_layout=site_header_layout,
        owner_column=owner_column,
        elec_column=elec_column,
    )

    sites_viz: list[dict[str, Any]] = []

    for site in sites_as_dict_list(parsed):
        # Filter to the requested block type.
        if str(site.get("obs_type", "")).upper() != obs_type:
            continue

        # Dummy stations (0 frequencies) carry no data.
        if skip_empty and int(site["nfreq"]) == 0:
            continue

        # ---- meta --------------------------------------------------------
        meta = _site_header_to_meta(
            site["site_header_tokens"], site.get("header"), obs_type
        )

        freq = np.asarray(site["freq"], dtype=float)
        # Guard against zero or negative frequencies (should not occur in
        # well-formed files, but avoids division-by-zero in period).
        with np.errstate(divide="ignore", invalid="ignore"):
            per = np.where(freq > 0.0, 1.0 / freq, np.nan)

        entry: dict[str, Any] = {
            "obs_type": obs_type,
            "name": meta["name"],
            "xyz": meta["xyz"],
            # elev_m: geodetic elevation (z-up, metres).  FEMTIC stores z with
            # the opposite sign (z positive downward), so elev_m == -xyz[2].
            # Provided as a convenience alias for EDI-style workflows.
            "elev_m": meta["elev_m"],
            "hid": meta["hid"],
            "owner": meta["owner"],
            "elec_type": meta["elec"],
            "x_km": meta["x_km"],
            "y_km": meta["y_km"],
            "nfreq": int(site["nfreq"]),
            "freq": freq,
            "per": per,
            "data": np.asarray(site["data"], dtype=float),
            "error": np.asarray(site["error"], dtype=float),
            "component_labels": list(site.get("component_labels", [])),
        }

        # ---- MT-specific processing --------------------------------------
        if obs_type == "MT":
            data = np.asarray(site["data"], dtype=float)
            err = np.asarray(site["error"], dtype=float)

            Z, Zerr = _mt_arrays_to_complex_tensors(data, err)
            entry["Z"] = Z
            entry["Zerr"] = Zerr

            # Propagate parser-attached MT-derived fields verbatim.
            for _key in (
                "phase_tensor", "phase_tensor_err",
                "Zdet", "Zdet_err",
                "Zssq", "Zssq_err",
            ):
                if _key in site:
                    entry[_key] = site[_key]

            # rhoa / phase (+ MC errors)
            if add_rhoa_phase:
                _rp = _mt_rhoa_phase_from_Z(
                    freq,
                    Z,
                    Zerr if mc_n > 0 else None,
                    n_mc=int(mc_n),
                    seed=int(mc_seed),
                )
                entry["rhoa"] = _rp["rhoa"]
                entry["phase_deg"] = _rp["phase_deg"]
                entry["rhoa_err"] = _rp["rhoa_err"]          # None if mc_n == 0
                entry["phase_err_deg"] = _rp["phase_err_deg"]  # None if mc_n == 0

        sites_viz.append(entry)

    return sites_viz


def summarise_observe_dat(
    path_or_parsed: "str | Path | dict[str, Any]",
    *,
    out: bool = True,
    site_header_layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> dict:
    """Summarise the data content of a FEMTIC ``observe.dat``.

    Reports the number of sites, frequencies, and data values per observation
    type (MT, VTF, PT), plus global totals.

    Parameters
    ----------
    path_or_parsed : str, Path, or already-parsed dict
        Either a filesystem path to an ``observe.dat`` (will be parsed with
        ``compute_mt_derived=False`` for speed) or a dict previously returned
        by :func:`read_observe_dat`.
    out : bool
        If True, print a formatted summary table to stdout.
    site_header_layout, owner_column, elec_column
        Station-line layout options, forwarded to :func:`read_observe_dat`
        when a path is given (default: automatic detection).

    Returns
    -------
    dict with keys:

    ``path`` (str),
    ``blocks`` (list[dict]) — one entry per obs-type block, each with:

        ``obs_type`` (str),
        ``n_sites`` (int),
        ``n_sites_empty`` (int)  - stations with 0 frequencies (dummy stations),
        ``dat_length`` (int)  — number of data values per frequency per site,
        ``n_freq_per_site`` (list[int])  — nfreq for each site,
        ``n_freq_total`` (int)  — sum of nfreq across all sites,
        ``n_data_total`` (int)  - n_freq_total x dat_length,
        ``n_data_used`` (int)   - number of those values with an error > 0
        (FEMTIC does not use a datum whose error is <= 0)

    ``n_sites_total`` (int),
    ``n_freq_total`` (int),
    ``n_data_total`` (int)   - total length of the data vector,
    ``n_data_used`` (int)    - of which used by FEMTIC (error > 0)
    """
    if isinstance(path_or_parsed, dict):
        parsed = path_or_parsed
        src_path = parsed.get("path", "<in-memory>")
    else:
        parsed = read_observe_dat(
            path_or_parsed,
            compute_mt_derived=False,
            bootstrap_n=0,
            site_header_layout=site_header_layout,
            owner_column=owner_column,
            elec_column=elec_column,
        )
        src_path = str(path_or_parsed)

    block_summaries: list[dict] = []
    for blk in parsed["blocks"]:
        obs_type  = blk["obs_type"]
        sites     = blk["sites"]
        dat_len   = _OBS_DATALEN.get(obs_type, 0)
        nfreqs    = [s["nfreq"] for s in sites]
        n_freq_total = sum(nfreqs)
        n_used = 0
        for _s in sites:
            _e = np.asarray(_s.get("error", []), dtype=float)
            n_used += int(np.sum(_e > 0.0)) if _e.size else 0
        block_summaries.append({
            "obs_type":       obs_type,
            "n_sites":        len(sites),
            "n_sites_empty":  sum(1 for n in nfreqs if n == 0),
            "dat_length":     dat_len,
            "n_freq_per_site": nfreqs,
            "n_freq_total":   n_freq_total,
            "n_data_total":   n_freq_total * dat_len,
            "n_data_used":    n_used,
        })

    n_sites_total = sum(b["n_sites"]      for b in block_summaries)
    n_freq_total  = sum(b["n_freq_total"] for b in block_summaries)
    n_data_total  = sum(b["n_data_total"] for b in block_summaries)
    n_data_used   = sum(b["n_data_used"] for b in block_summaries)

    summary = {
        "path":          src_path,
        "blocks":        block_summaries,
        "n_sites_total": n_sites_total,
        "n_freq_total":  n_freq_total,
        "n_data_total":  n_data_total,
        "n_data_used":   n_data_used,
    }

    if out:
        _print_observe_summary(summary)

    return summary


def _print_observe_summary(s: dict) -> None:
    """Print a formatted observe.dat statistics table."""
    fname = Path(s["path"]).name
    print(f"\n{'─' * 60}")
    print(f"  File          : {fname}")
    print(f"  ┌──────────┬────────┬────────┬──────────┬──────────┐")
    print(f"  │ Obs type │ Sites  │ d/freq │ Freq tot │ Data tot │")
    print(f"  ├──────────┼────────┼────────┼──────────┼──────────┤")
    for b in s["blocks"]:
        nfreqs = b["n_freq_per_site"]
        freq_range = (
            f"{min(nfreqs)}–{max(nfreqs)}"
            if len(set(nfreqs)) > 1
            else str(nfreqs[0]) if nfreqs else "—"
        )
        print(
            f"  │ {b['obs_type']:<8s} │ {b['n_sites']:>6d} │ "
            f"{b['dat_length']:>6d} │ {b['n_freq_total']:>8d} │ "
            f"{b['n_data_total']:>8d} │"
        )
        # Per-site freq range on a sub-line if sites differ
        if len(set(nfreqs)) > 1:
            print(f"  │          │        │  nfreq range: {freq_range:<28s}│")
    print(f"  ├──────────┴────────┴────────┼──────────┼──────────┤")
    print(f"  │ Total                      │ {s['n_freq_total']:>8d} │ {s['n_data_total']:>8d} │")
    print(f"  └────────────────────────────┴──────────┴──────────┘")
    print(f"  Sites total   : {s['n_sites_total']:>8d}")
    if s.get("n_data_used", s["n_data_total"]) != s["n_data_total"]:
        print(f"  Data used     : {s['n_data_used']:>8d} of {s['n_data_total']} "
              f"(the others have an error <= 0: not used by FEMTIC)")
    empty = [(b["obs_type"], b.get("n_sites_empty", 0)) for b in s["blocks"] if b.get("n_sites_empty", 0)]
    if empty:
        txt = ", ".join(f"{t} {n}" for t, n in empty)
        print(f"  Dummy sites   : {txt} (0 frequencies)")


def write_observe_dat(parsed: dict[str, Any], path: str | Path) -> None:
    """Write a parsed (and possibly modified) observe.dat structure to disk.

    Parameters
    ----------
    parsed : dict
        Parsed structure produced by :func:`read_observe_dat` (potentially modified).
    path : str or pathlib.Path
        Output path to write.

    Notes
    -----
    - Preamble lines, header lines, site header lines, the END line, and tail lines are
      written back verbatim where available.  Site header (station) lines are
      never rewritten, so the owner-element / E-type columns of the
      ``OWNER_ELEMENT -1`` / ``ELEC_FIELD -1`` layouts, and dummy stations
      with ``0`` frequencies (no data rows), are preserved.
    - Data rows are rewritten in a clear numeric layout: frequency first, then values,
      then errors, and finally any extra numeric columns if present.
    - Floats are formatted in scientific notation with 8 digits after the decimal.

    **z-convention (z positive downward)**
        FEMTIC uses a coordinate system in which the z-axis points
        **downward**.  Surface and near-surface stations therefore have a
        *negative* z coordinate in the site header.  Geodetic elevation
        (z-up, as stored in EDI ``ELEV=`` fields) must be **negated** before
        writing::

            z_femtic = -elev_m

        This function does not rewrite site header lines (they are preserved
        verbatim), so it cannot correct a wrong sign introduced upstream.  A
        warning is issued if any legacy ``name x y z`` site header is detected
        to have a positive z value, which is almost certainly a sign error for
        MT survey stations.  FEMTIC station lines (``ID H-ID [owner] [E-type]
        X Y``) have no z and are not checked.
    """
    import warnings

    out = Path(path)

    out_lines: list[str] = []
    out_lines.extend(parsed.get("preamble_lines", []))

    blocks = parsed.get("blocks", [])
    for block in blocks:
        obs_type = str(block["obs_type"])
        dat_length = _OBS_DATALEN.get(obs_type)
        if dat_length is None:
            raise NotImplementedError(f"write_observe_dat: obs_type={obs_type!r} not supported")

        # Keep original header line if present; otherwise create a minimal one.
        header_line = block.get("header_line")
        if header_line is None:
            n_sites = len(block.get("sites", []))
            header_line = f"{obs_type}    {n_sites}\n"
        if not header_line.endswith("\n"):
            header_line = header_line + "\n"
        out_lines.append(header_line)

        for site in block.get("sites", []):
            shl = site.get("site_header_line", "")
            # Defensive check: warn if z coordinate appears to be positive
            # (z-up / geodetic sign), which indicates a likely negation error.
            # Only the legacy "name x y z" layout has a z; a FEMTIC station
            # line "ID H-ID [owner] [E-type] X Y" has none (its 4th token is
            # Y, or the owner / E-type column), so it is not checked.
            _toks = shl.split()
            _hdr = site.get("header")
            if _hdr is not None:
                _legacy = _hdr.get("layout") == "legacy"
            else:
                _legacy = len(_toks) == 4 and not (
                    _is_int_token(_toks[0]) and _is_int_token(_toks[1])
                )
            if _legacy and len(_toks) >= 4:
                try:
                    _z_val = float(_toks[3])
                    if _z_val > 0.0:
                        import warnings
                        warnings.warn(
                            f"write_observe_dat: site '{_toks[0]}' has z={_z_val:g} m "
                            f"(positive z in FEMTIC = below datum).  If this value "
                            f"came from geodetic elevation, it must be negated: "
                            f"z_femtic = -elev_m.",
                            stacklevel=2,
                        )
                except (ValueError, IndexError):
                    pass
            if not shl.endswith("\n"):
                shl = shl + "\n"
            out_lines.append(shl)

            nfl = site.get("nfreq_line")
            if nfl is None:
                nfl = f"{int(site['nfreq'])}\n"
            if not nfl.endswith("\n"):
                nfl = nfl + "\n"
            out_lines.append(nfl)

            freq = np.asarray(site["freq"], dtype=float).ravel()
            data = np.asarray(site["data"], dtype=float)
            err = np.asarray(site["error"], dtype=float)
            extras = site.get("extras", [])

            nfreq = int(site["nfreq"])
            if freq.size != nfreq or data.shape[0] != nfreq or err.shape[0] != nfreq:
                raise ValueError("write_observe_dat: inconsistent nfreq vs array shapes in site data")

            for i in range(nfreq):
                row_vals: list[float] = [float(freq[i])]
                row_vals.extend([float(x) for x in data[i, :].tolist()])
                row_vals.extend([float(x) for x in err[i, :].tolist()])

                extra_row = extras[i] if i < len(extras) else []
                row_vals.extend([float(x) for x in extra_row])

                out_lines.append(_format_row(row_vals))

    end_line = parsed.get("end_line")
    if end_line is not None:
        if not end_line.endswith("\n"):
            end_line = end_line + "\n"
        out_lines.append(end_line)

    out_lines.extend(parsed.get("tail_lines", []))

    out.write_text("".join(out_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# EDI → observe.dat conversion
# ---------------------------------------------------------------------------

#: Conversion factor: mV km⁻¹ nT⁻¹  →  SI Ω  (multiply EDI Z by this)
#: FEMTIC observe.dat stores Z in SI units (Ω); EDI files use MT field units.
#: Z_SI = Z_MT * mu0 * 1e3
_Z_MT_TO_SI: float = 4.0e-7 * np.pi * 1.0e3   # ≈ 1.2566e-3


def _edi_Z_to_observe_row(
    Z: np.ndarray,
    Z_err: np.ndarray | None,
    err_kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one frequency's complex 2×2 Z tensor to an 8-element flat row.

    Parameters
    ----------
    Z : ndarray, shape (2, 2), complex
        Impedance tensor in **SI Ω** (after unit conversion from EDI field units).
    Z_err : ndarray, shape (2, 2), complex or real, or None
        Error tensor.  If complex, real/imag parts are std(Re)/std(Im).
        If real-valued, treated as the same std for both real and imaginary.
        If ``None``, a zeros row is returned.
    err_kind : {"var", "std"}
        How errors are stored in the EDI dict.  ``"var"`` → take sqrt first;
        ``"std"`` → use directly.

    Returns
    -------
    data_row : ndarray, shape (8,)
        [Zxx_re, Zxx_im, Zxy_re, Zxy_im, Zyx_re, Zyx_im, Zyy_re, Zyy_im]
    err_row : ndarray, shape (8,)
        Same layout, standard deviations.
    """
    order = [(0, 0), (0, 1), (1, 0), (1, 1)]
    data_row = np.empty(8, dtype=float)
    err_row = np.zeros(8, dtype=float)

    for k, (i, j) in enumerate(order):
        data_row[2 * k]     = Z[i, j].real
        data_row[2 * k + 1] = Z[i, j].imag

    if Z_err is not None:
        Ze = np.asarray(Z_err, dtype=complex if np.iscomplexobj(Z_err) else float)
        for k, (i, j) in enumerate(order):
            if Ze.dtype == complex or np.iscomplexobj(Ze):
                re_std = Ze[i, j].real
                im_std = Ze[i, j].imag
            else:
                re_std = Ze[i, j].real
                im_std = re_std
            if err_kind == "var":
                re_std = float(np.sqrt(np.maximum(re_std, 0.0)))
                im_std = float(np.sqrt(np.maximum(im_std, 0.0)))
            err_row[2 * k]     = float(re_std)
            err_row[2 * k + 1] = float(im_std)

    return data_row, err_row


def edi_list_to_observe_dat(
    edi_list: list[dict[str, Any]],
    path: str | Path,
    *,
    x_key: str = "x_m",
    y_key: str = "y_m",
    fallback_x: float = 0.0,
    fallback_y: float = 0.0,
    obs_type: str = "MT",
    preamble: str | list[str] | None = None,
    header_layout: str = "femtic",
    dummy_vtf: bool = False,
    site_type: str = "land",
    dummy_id_offset: int = 1000,
    owner_type: int | None = None,
    elec_type: int | None = None,
    id_map_file: str | Path | None = None,
    invalid: str = "drop",
    invalid_se: float = -1.0,
    invalid_sentinel: float | None = 1.0e30,
) -> list[dict[str, Any]]:
    """Write a list of EDI site dicts to a FEMTIC-style ``observe.dat`` file.

    Station lines follow the FEMTIC manual (v4.3, slide 36): ``ID H-ID
    [owner] [E-type] X_km Y_km``.  With ``dummy_vtf=True`` the file also gets
    the dummy VTF stations of manual slides 55-58 (``OWNER_ELEMENT -1``), so
    that E and H of every MT station are interpolated in different elements.
    ``header_layout="legacy"`` gives the old ``name x y z`` station line.

    Each EDI dict is the structure returned by :func:`data_proc.load_edi`.
    Only MT impedance data (``Z`` / ``Z_err``) is currently supported;
    tipper and phase-tensor blocks are silently ignored.

    Parameters
    ----------
    edi_list : list of dict
        One dict per site, each as returned by ``data_proc.load_edi``.
        Required keys per dict:

        - ``freq``    : ndarray (nfreq,) — frequencies in Hz
        - ``Z``       : ndarray (nfreq, 2, 2), complex — impedance in
          **MT field units** (mV km⁻¹ nT⁻¹) as stored by ``load_edi``.
        - ``Z_err``   : ndarray (nfreq, 2, 2) or None — errors (variance or
          std depending on ``err_kind``).
        - ``err_kind``: ``"var"`` (default from ``load_edi``) or ``"std"``.
        - ``station`` : str - site name.  Written to the station line only
          for ``header_layout="legacy"``; otherwise it appears in the returned
          list and in ``id_map_file``.
        - ``elev_m``  : float or None — geodetic elevation (m above datum,
          **z-up**).  Legacy layout only: negated automatically,
          ``z_femtic = -elev_m``.  The FEMTIC station line has no z.

        Optional position keys (see ``x_key`` / ``y_key``):

        - Model-frame x and y coordinates in metres.  If absent, ``fallback_x``
          / ``fallback_y`` are used and a warning is issued.

    path : str or pathlib.Path
        Output file path.  Overwrites any existing file.
    x_key : str
        Key in each EDI dict holding the model-frame x coordinate (metres).
        Default is ``"x_m"``.  Common alternatives: ``"x"``, ``"east_m"``.
    y_key : str
        Key in each EDI dict holding the model-frame y coordinate (metres).
        Default is ``"y_m"``.  Common alternatives: ``"y"``, ``"north_m"``.
    fallback_x, fallback_y : float
        Values used when ``x_key`` / ``y_key`` are absent from an EDI dict.
        A :class:`UserWarning` is issued per affected site.
    obs_type : str
        Block type to write.  Currently only ``"MT"`` is supported.
    preamble : str or list of str or None
        Optional text lines written verbatim before the data block(s).
        Useful for adding comments or FEMTIC control-file references.
        If a single string, it is split on ``\\n``.  Each line will have a
        trailing newline appended if absent.
    header_layout : {"femtic", "legacy"}
        ``"femtic"`` (default): ``ID  H-ID  [owner]  [E-type]  X_km  Y_km``
        with consecutive IDs 1..N in the order the sites are written; X and Y
        are the model-frame ``x_key`` / ``y_key`` values converted from
        metres to km.  ``"legacy"``: ``name  x_m  y_m  z_m`` as written
        before 2026-10-22 (not the layout FEMTIC itself reads;
        :func:`read_observe_dat` still accepts it).
    dummy_vtf : bool
        If True (``header_layout="femtic"`` only): write the layout for
        ``OWNER_ELEMENT -1``.  Each MT station gets owner type 0 (land) or 1
        (seafloor) and H-ID = ID + ``dummy_id_offset``; a ``VTF`` block with
        one dummy station per MT station follows (ID = H-ID = MT ID + offset,
        same X/Y, owner type 1 for land / 0 for seafloor, ``0`` frequencies).
        Manual slides 55-58.  Set ``OWNER_ELEMENT -1`` in control.dat.
    site_type : {"land", "seafloor"}
        Decides the owner types when ``dummy_vtf`` is True (land: E from the
        downward element, H from the upward one; seafloor: the other way
        round).
    dummy_id_offset : int
        Offset between MT ID and dummy VTF ID.  Must be >= the number of
        sites written, so that the dummy IDs do not collide with MT IDs.
    owner_type : int or None
        0 or 1: write this owner-element type for every MT station, with
        H-ID = ID (``OWNER_ELEMENT -1`` without dummy stations).  None (default):
        no owner column.  Not combined with ``dummy_vtf``.
    elec_type : int or None
        0 (horizontal) or 1 (tangential): write this electric-field type
        column for every MT station (``ELEC_FIELD -1``).  None: no column.
    id_map_file : str, Path or None
        If given, write a CSV ``id,name,x_m,y_m,elev_m`` linking the station
        IDs to the EDI station names (the FEMTIC file keeps only the IDs).
    invalid : {"drop", "mark"}
        How invalid data are written (see Notes, "Invalid data").
        ``"drop"`` (default; the behaviour before 2026-11-20): a frequency
        with a non-finite value or error in any impedance component is left
        out of the file.  ``"mark"``: such a component (and one with an error
        <= 0) stays in the file with ``invalid_se`` as its error, so that
        FEMTIC does not use it, and the valid components of that frequency
        are kept.
    invalid_se : float
        Error written for a marked component (``invalid="mark"``); must be
        negative (FEMTIC manual: "If SE is negative, the corresponding
        component is not used in the inversion").  Default -1.0.
    invalid_sentinel : float or None
        Values of Z or Z_err with an absolute value above this are invalid
        data markers (``data_proc.save_edi`` writes 1.0E32; ``load_edi`` keeps
        them if called with ``drop_invalid_periods=False``) and are handled
        like non-finite numbers.  Default 1e30, as in ``load_edi``; None
        switches the test off.

    Returns
    -------
    list of dict
        One dict per site written: ``id``, ``hid``, ``name``, ``x_m``,
        ``y_m``, ``elev_m`` (None if absent), ``nfreq``, and (since
        2026-11-20) ``n_dropped`` (frequencies left out for invalid data) and
        ``n_marked`` (real numbers written with ``invalid_se``).  Before
        2026-10-22 the function returned None.

    Raises
    ------
    ValueError
        If ``obs_type`` is not ``"MT"``, ``invalid`` is not ``"drop"`` or
        ``"mark"``, or ``invalid_se`` is not negative.  A site without any
        usable frequency is skipped with a warning.
    NotImplementedError
        If ``obs_type`` other than ``"MT"`` is requested (VTF/PT not yet
        implemented).

    Notes
    -----
    **Unit conversion**
        ``load_edi`` returns ``Z`` in MT field units (mV km⁻¹ nT⁻¹).
        FEMTIC ``observe.dat`` stores Z in SI units (Ω).  The conversion
        applied here is::

            Z_SI = Z_MT × μ₀ × 10³       (μ₀ = 4π × 10⁻⁷ H m⁻¹)

        i.e. ``Z_SI ≈ Z_MT × 1.2566 × 10⁻³``.

    **Invalid data**
        FEMTIC has no marker value for invalid data: it uses a datum (each of
        the 8 real numbers Re/Im Zxx..Zyy of a frequency) only if its error
        is > 0, and the manual says that a negative error means "not used".
        The value itself is not tested, and C++ stream input does not read
        ``nan``/``inf`` text, so non-finite numbers must never be written.
        Strategy ``invalid="drop"`` leaves out every frequency in which a
        value or an error is non-finite; errors that are exactly 0 (e.g. a
        component that was invalid at all frequencies and zeroed by
        ``data_proc.load_edi``) are written as 0, which FEMTIC also skips.
        Strategy ``invalid="mark"`` keeps the frequency: a component with a
        non-finite value or error is written as value 0.0 with
        ``invalid_se``, a component with an error <= 0 keeps its value and
        gets ``invalid_se`` too.  A frequency in which nothing is usable is
        left out in both cases.  Use ``"mark"`` to keep the valid components
        of a partly invalid frequency (e.g. only Zxy missing); ``"drop"``
        gives the smaller, simpler file.

    **z-convention (legacy layout only)**
        EDI elevation ``elev_m`` is geodetic (positive upward).  FEMTIC uses
        z positive downward, so the site header z is written as ``-elev_m``.
        Sites with ``elev_m = None`` are placed at ``z = 0.0`` with a warning.
        The FEMTIC layout has no z: FEMTIC places the stations itself.

    **IDs**
        Sites skipped for lack of usable data get no ID; the IDs of the written
        sites are consecutive from 1 (as expected by the results readers,
        e.g. :func:`get_femtic_data`).  The block header now counts the sites
        actually written (before 2026-10-22 it counted all input sites).

    **Frequency ordering**
        Frequencies are written in the order they appear in ``edi["freq"]``.
        Pass ``freq_order="inc"`` to :func:`data_proc.load_edi` for ascending
        frequency (FEMTIC convention).

    **FT convention**
        The function assumes all EDI dicts are already in the standard
        e⁻ⁱωᵗ convention (as guaranteed by ``load_edi`` after Phoenix
        correction).  No additional sign correction is applied.

    Examples
    --------
    >>> import data_proc as dp
    >>> import femtic as fem
    >>>
    >>> edi_files = ["SITE01.edi", "SITE02.edi"]
    >>> edis = [dp.load_edi(f, manufacturer="metronix") for f in edi_files]
    >>>
    >>> # Attach model-frame XY (e.g. from a projection step)
    >>> for edi, (x, y) in zip(edis, [(1000.0, 2000.0), (3000.0, 4000.0)]):
    ...     edi["x_m"] = x
    ...     edi["y_m"] = y
    >>>
    >>> sites = fem.edi_list_to_observe_dat(edis, "observe.dat")
    >>>
    >>> # Dummy-VTF layout for a land survey (control.dat: OWNER_ELEMENT -1)
    >>> sites = fem.edi_list_to_observe_dat(
    ...     edis, "observe.dat", dummy_vtf=True, site_type="land",
    ...     id_map_file="observe_ids.csv")
    """
    import warnings

    obs_type = str(obs_type).upper()
    if obs_type != "MT":
        raise NotImplementedError(
            f"edi_list_to_observe_dat: obs_type={obs_type!r} is not yet supported. "
            f"Only 'MT' is currently implemented."
        )

    layout = str(header_layout).lower()
    if layout not in ("femtic", "legacy"):
        raise ValueError(
            f"edi_list_to_observe_dat: header_layout must be 'femtic' or 'legacy', "
            f"got {header_layout!r}."
        )
    site_type = str(site_type).lower()
    if site_type not in ("land", "seafloor"):
        raise ValueError(
            f"edi_list_to_observe_dat: site_type must be 'land' or 'seafloor', got {site_type!r}."
        )
    invalid = str(invalid).lower()
    if invalid not in ("drop", "mark"):
        raise ValueError(
            f"edi_list_to_observe_dat: invalid must be 'drop' or 'mark', got {invalid!r}."
        )
    invalid_se = float(invalid_se)
    if not invalid_se < 0.0:
        raise ValueError(
            f"edi_list_to_observe_dat: invalid_se must be negative (FEMTIC: negative error = "
            f"datum not used), got {invalid_se!r}."
        )
    for _nm, _val in (("owner_type", owner_type), ("elec_type", elec_type)):
        if _val is not None and _val not in (0, 1):
            raise ValueError(f"edi_list_to_observe_dat: {_nm} must be 0, 1 or None, got {_val!r}.")
    if layout == "legacy" and (dummy_vtf or owner_type is not None or elec_type is not None):
        raise ValueError(
            "edi_list_to_observe_dat: dummy_vtf / owner_type / elec_type need "
            "header_layout='femtic'."
        )
    if dummy_vtf and owner_type is not None:
        raise ValueError(
            "edi_list_to_observe_dat: with dummy_vtf=True the owner types follow site_type; "
            "do not pass owner_type."
        )

    out = Path(path)
    lines: list[str] = []

    # ---- preamble -----------------------------------------------------------
    if preamble is not None:
        if isinstance(preamble, str):
            preamble_lines: list[str] = preamble.split("\n")
        else:
            preamble_lines = list(preamble)
        for pl in preamble_lines:
            lines.append(pl if pl.endswith("\n") else pl + "\n")

    # ---- collect the sites (positions, data rows) ---------------------------
    recs: list[dict[str, Any]] = []
    for edi in edi_list:
        # -- station name
        name = str(edi.get("station") or "UNKNOWN")

        # -- model-frame XY
        if x_key in edi:
            x_m = float(edi[x_key])
        else:
            warnings.warn(
                f"edi_list_to_observe_dat: site '{name}' has no key '{x_key}'; "
                f"using fallback_x={fallback_x}.",
                UserWarning,
                stacklevel=2,
            )
            x_m = float(fallback_x)

        if y_key in edi:
            y_m = float(edi[y_key])
        else:
            warnings.warn(
                f"edi_list_to_observe_dat: site '{name}' has no key '{y_key}'; "
                f"using fallback_y={fallback_y}.",
                UserWarning,
                stacklevel=2,
            )
            y_m = float(fallback_y)

        # -- elevation (EDI z-up).  Use explicit None checks: elev_m=0.0
        # (sea-level station) is valid and must not be treated as absent.
        elev_m = edi.get("elev_m")
        if elev_m is None:
            elev_m = edi.get("elev")
        z_femtic = 0.0
        if layout == "legacy":
            if elev_m is None:
                warnings.warn(
                    f"edi_list_to_observe_dat: site '{name}' has no elevation; "
                    f"using z=0.0 (surface at datum).",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                z_femtic = -float(elev_m)   # EDI z-up -> FEMTIC z-down

        # -- frequencies and impedance
        freq = np.asarray(edi["freq"], dtype=float).ravel()
        Z_mt = np.asarray(edi["Z"], dtype=np.complex128)   # (nfreq, 2, 2), mV/km/nT
        Z_err_raw = edi.get("Z_err")
        err_kind = str(edi.get("err_kind", "var"))
        if invalid_sentinel is not None:
            # 1e32 markers (load_edi with drop_invalid_periods=False) are finite
            # numbers: make them NaN so that they are treated as invalid data
            _sent = (np.abs(Z_mt.real) > invalid_sentinel) | (np.abs(Z_mt.imag) > invalid_sentinel)
            if _sent.any():
                Z_mt = np.where(_sent, complex(np.nan, np.nan), Z_mt)

        # Convert Z from MT field units to SI Ohm
        # (a variance scales with the square of the unit factor, a standard
        # deviation with the factor itself; _edi_Z_to_observe_row takes the
        # square root of variances)
        Z_si = Z_mt * _Z_MT_TO_SI
        _err_scale = _Z_MT_TO_SI ** 2 if err_kind == "var" else _Z_MT_TO_SI
        # Real-valued errors (what load_edi / set_errors give) must stay real:
        # _edi_Z_to_observe_row then uses the same value for Re and Im.  A cast
        # to complex made it read Im = 0, i.e. zero errors for Im(Z).
        if Z_err_raw is None:
            Z_err_si = None
        else:
            _ze = np.asarray(Z_err_raw)
            if not np.iscomplexobj(_ze):
                _ze = _ze.astype(float)
            if invalid_sentinel is not None:
                if np.iscomplexobj(_ze):
                    _ze = (np.where(np.abs(_ze.real) > invalid_sentinel, np.nan, _ze.real)
                           + 1j * np.where(np.abs(_ze.imag) > invalid_sentinel, np.nan, _ze.imag))
                else:
                    _ze = np.where(np.abs(_ze) > invalid_sentinel, np.nan, _ze)
            Z_err_si = _ze * _err_scale

        # ---- invalid data -------------------------------------------------
        # One row of 8 data and 8 errors per frequency; a complex component
        # (Re/Im pair) is bad if the value or the error of either part is
        # not finite (FEMTIC reads neither nan nor inf).
        nf_all = freq.size
        data_all = np.empty((nf_all, 8), dtype=float)
        err_all = np.empty((nf_all, 8), dtype=float)
        for fi in range(nf_all):
            Z_err_f = Z_err_si[fi] if Z_err_si is not None else None
            data_all[fi], err_all[fi] = _edi_Z_to_observe_row(Z_si[fi], Z_err_f, err_kind)
        bad_pair = ~(np.isfinite(data_all[:, 0::2]) & np.isfinite(data_all[:, 1::2])
                     & np.isfinite(err_all[:, 0::2]) & np.isfinite(err_all[:, 1::2]))   # (nf, 4)
        bad_num = np.repeat(bad_pair, 2, axis=1)                                      # (nf, 8)
        n_marked = 0
        if invalid == "drop":
            keep = ~bad_pair.any(axis=1)
            unused = np.zeros_like(bad_num)
        else:
            # not used by FEMTIC: non-finite, or an error that is not > 0
            unused = bad_num | ~(err_all > 0.0)
            keep = ~unused.all(axis=1)
            data_all[bad_num] = 0.0
            err_all[unused] = invalid_se
            n_marked = int(unused[keep].sum())
        if not np.any(keep):
            warnings.warn(
                f"edi_list_to_observe_dat: site '{name}' has no usable frequency "
                f"(invalid={invalid!r}); skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        n_dropped = int(nf_all - keep.sum())
        freq = freq[keep]
        data_all = data_all[keep]
        err_all = err_all[keep]

        nfreq = len(freq)
        rows: list[str] = []
        for fi in range(nfreq):
            row_vals: list[float] = [float(freq[fi])] + data_all[fi].tolist() + err_all[fi].tolist()
            rows.append(_format_row(row_vals))

        recs.append({
            "name": name, "x_m": x_m, "y_m": y_m,
            "elev_m": None if elev_m is None else float(elev_m),
            "z_femtic": z_femtic, "nfreq": nfreq, "rows": rows,
            "n_dropped": n_dropped, "n_marked": n_marked,
        })

    n_sites = len(recs)
    if dummy_vtf and int(dummy_id_offset) < n_sites:
        raise ValueError(
            f"edi_list_to_observe_dat: dummy_id_offset={dummy_id_offset} must be >= the "
            f"number of sites ({n_sites}), otherwise dummy IDs collide with MT IDs."
        )

    # ---- MT block ------------------------------------------------------------
    # The count in the block header is the number of sites actually written.
    lines.append(f"{obs_type}    {n_sites}\n")
    if dummy_vtf:
        mt_owner: int | None = 0 if site_type == "land" else 1
        vtf_owner = 1 if site_type == "land" else 0
    else:
        mt_owner = owner_type
        vtf_owner = None

    result: list[dict[str, Any]] = []
    for k, rec in enumerate(recs):
        sid = k + 1
        hid = sid + int(dummy_id_offset) if dummy_vtf else sid
        if layout == "legacy":
            # name  x  y  z  (not the FEMTIC layout; kept for old workflows)
            lines.append(f"{rec['name']}    {rec['x_m']:.4f}    {rec['y_m']:.4f}    {rec['z_femtic']:.4f}\n")
        else:
            cols = [str(sid), str(hid)]
            if mt_owner is not None:
                cols.append(str(mt_owner))
            if elec_type is not None:
                cols.append(str(int(elec_type)))
            cols.append(f"{rec['x_m'] / 1000.0:.6f}")
            cols.append(f"{rec['y_m'] / 1000.0:.6f}")
            lines.append("  ".join(cols) + "\n")
        lines.append(f"{rec['nfreq']}\n")
        lines.extend(rec["rows"])
        result.append({
            "id": sid, "hid": hid, "name": rec["name"], "x_m": rec["x_m"],
            "y_m": rec["y_m"], "elev_m": rec["elev_m"], "nfreq": rec["nfreq"],
            "n_dropped": rec["n_dropped"], "n_marked": rec["n_marked"],
        })

    # ---- dummy VTF block -----------------------------------------------------
    if dummy_vtf and n_sites > 0:
        lines.append(f"VTF    {n_sites}\n")
        for r in result:
            did = r["hid"]
            lines.append(
                f"{did}  {did}  {vtf_owner}  {r['x_m'] / 1000.0:.6f}  {r['y_m'] / 1000.0:.6f}\n"
            )
            lines.append("0\n")

    # ---- END ----------------------------------------------------------------
    lines.append("END\n")

    out.write_text("".join(lines), encoding="utf-8")

    if id_map_file is not None:
        with open(id_map_file, "w", encoding="utf-8") as fh:
            fh.write("id,name,x_m,y_m,elev_m\n")
            for r in result:
                elev = "" if r["elev_m"] is None else f"{r['elev_m']:.4f}"
                fh.write(f"{r['id']},{r['name']},{r['x_m']:.4f},{r['y_m']:.4f},{elev}\n")

    return result


def modify_data(
    template_file: str | Path = "observe.dat",
    *,
    errors: Sequence[Sequence[float] | np.ndarray] = ([], [], []),
    err_floor: Sequence[Sequence[float | None] | np.ndarray] = ([], [], []),
    err_ceil: Sequence[Sequence[float | None] | np.ndarray] = ([], [], []),
    err_limit_ref: str = "offdiag",
    draw_from: Sequence[float | str] = ("normal", 0.0, 1.0),
    scalfac: float = 1.0,
    method: str | None = None,
    rng: Generator | None = None,
    seed: int | None = None,
    out: bool = True,
    return_sites: bool = False,
    compute_mt_derived: bool = True,
    bootstrap_n: int = 200,
    bootstrap_rng: Generator | None = None,
    bootstrap_seed: int | None = None,
    derive_pt_from_z: bool = False,
    site_header_layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> list[dict[str, Any]] | None:
    """Perturb a FEMTIC-style observation file (``observe.dat``) and rewrite it in-place.

    For each datum ``d`` with associated standard deviation ``σ`` the perturbation is:

        ``d_new = Normal(d, σ)``

    If *relative* errors are provided via ``errors`` for the current observation type,
    the error columns are overwritten before drawing perturbations:

        ``σ := abs(d) * rel_error``

    If ``scalfac`` is provided (> 1.0), the effective error is scaled **before** drawing:

        ``σ_eff := σ * scalfac``

    This mirrors the behaviour of :func:`modify_data_fcn` and is useful for inflating
    uncertainties prior to ensemble generation.

    Parameters
    ----------
    template_file : str or pathlib.Path
        Path to the observation file. The file is rewritten **in-place**.
    errors : sequence of length 3
        ``[errors_MT, errors_VTF, errors_PT]``. Each element can be:

        - [] (empty): keep existing per-datum error columns
        - [scalar]: broadcast to all components
        - [vector]: component-wise relative errors (length MT=8, VTF/PT=4)

        Reset is a strict prerequisite of perturbation: for every site, all
        error columns to be reset are computed first, from a snapshot of the
        as-read data, in a pass that completes before any perturbation draw
        is made. Perturbation then reads only from that finalized error
        array, never from a partially-updated one.

        MT and VTF columns are interleaved complex pairs (``Zxx_re,
        Zxx_im, Zxy_re, Zxy_im, ...`` / ``Tzx_re, Tzx_im, Tzy_re,
        Tzy_im``). For these, the reset error is **shared by the Re and Im
        column of each pair** and is computed from the pair's complex
        magnitude, not from each column's own value:
        ``sigma_re = sigma_im = rel_pair * |Z|`` (or ``|T|``), with
        ``rel_pair`` taken as the mean of the pair's two ``errors`` entries
        (they should normally be equal; a mismatch triggers a warning).
        This avoids the previous per-column behaviour, where a component's
        Re and Im parts could get different, magnitude-dependent errors
        purely because one part happened to be numerically smaller than
        the other. PT has no Re/Im split (``PTxx, PTxy, PTyx, PTyy`` are
        each independent real numbers), so its four columns keep the
        original per-column treatment: ``sigma_k = rel_k * abs(val_k)``.
    err_floor, err_ceil : sequence of length 3
        Lower and upper limit of the errors, ``[MT, VTF, PT]`` like ``errors``
        (each element: ``[]`` = no limit, ``[x]`` = all components, or one
        value per column; ``None`` for a column = no limit there; for MT and
        VTF the Re and Im column of a pair share one limit, like the reset).
        They act on the errors as they are after the reset from ``errors``
        (or on the errors read from the file where ``errors`` is empty), and
        before the perturbation, so the drawn noise and the written error
        column both follow the limits:

            ``sigma := min(max(sigma, floor), ceil)``

        - **MT**: with ``err_limit_ref="offdiag"`` (default) the limits are
          *fractions of* ``sqrt(|Zxy| * |Zyx|)`` of the same site and
          frequency (the amplitude of the as-read off-diagonal elements), so
          a floor of 0.03 is 3 % of that amplitude for every component; this
          is the usual floor of MT inversion and it follows the frequency
          dependence of Z.  Frequencies for which that amplitude is zero or
          not finite are left as they are.  With ``err_limit_ref="abs"`` they
          are absolute, in ohm (observe.dat holds SI impedance; 1 mV/km/nT =
          4*pi*1e-4 ohm).
        - **VTF** and **PT**: always absolute (dimensionless), whatever
          ``err_limit_ref`` says.
        - Errors that are not finite or <= 0 (components FEMTIC does not use;
          also those of data that are exactly zero after the reset) are never
          changed, so a limit cannot bring unused data back.
        - ``scalfac`` is applied after the limits and scales only the
          perturbation, not the written errors.
        - A floor above the ceiling of the same column raises ``ValueError``.

        With ``out=True`` the number of errors raised / lowered is printed per
        block.  Defaults: no limits (results as before).
    err_limit_ref : {"offdiag", "abs"}
        Unit of the MT limits, see above.
    draw_from : sequence
        Noise distribution spec.  The first element names the distribution;
        subsequent elements are parameters.  Supported distributions:

        - ``("normal", loc, scale)`` — Gaussian; ``loc`` is an additive offset
          applied to the datum value (normally 0.0) and ``scale`` multiplies the
          per-datum sigma (normally 1.0).  The effective draw is:
          ``Normal(val + loc, σ_eff * scale)``.
        - ``("uniform", a, b)`` — Uniform perturbation scaled by ``σ_eff``:
          ``val + Uniform(a, b) * σ_eff``.

        The default ``("normal", 0.0, 1.0)`` reproduces the original behaviour.
    scalfac : float
        Multiplicative scale factor applied to each per-datum sigma **before**
        drawing.  The effective standard deviation is ``σ_eff = σ * scalfac``.
        Defaults to 1.0 (no scaling).
    method : str, optional
        Deprecated.  Accepted for backward compatibility with older callers (e.g.
        ``ensembles.generate_data_ensemble``) but has no effect.  Use ``draw_from``
        to select the perturbation distribution.
    rng : numpy.random.Generator, optional
        Random number generator used for perturbations.  Preferred over
        ``seed`` when the caller manages the generator.  If both are None a
        fresh (non-reproducible) generator is created.
    seed : int, optional
        Convenience integer seed.  Ignored when ``rng`` is provided.
    out : bool
        If True, print basic status messages about detected blocks and sites.
    return_sites : bool
        If True, return a flattened list of per-site dictionaries (see
        :func:`sites_as_dict_list`). If False, return None.
    compute_mt_derived : bool
        If True, compute and attach MT derived quantities (phase tensor, Zdet, Zssq)
        to each MT site dictionary after perturbation.
    bootstrap_n : int
        Number of bootstrap draws for MT derived-error estimates. If <= 0, errors are
        not computed (point estimates only).
    bootstrap_rng : numpy.random.Generator, optional
        RNG used for bootstrap resampling.  If None, ``default_rng(bootstrap_seed)``
        is used (or a seeded-0 generator when ``bootstrap_seed`` is also None).
    bootstrap_seed : int, optional
        Convenience seed for the bootstrap RNG.  Ignored when ``bootstrap_rng``
        is provided.
    derive_pt_from_z : bool
        If True and the file contains both an ``MT`` block and a ``PT`` block,
        replace each PT site's independently-drawn data with the phase
        tensor computed from the *already-perturbed* impedance ``Z`` of the
        matching MT site (matched by site name, then by frequency; matching
        is exact for the name and uses the nearest frequency within a
        relative tolerance of ``1e-6``). This runs as a final pass, after
        every block (including PT) has already gone through the normal
        reset/perturb path above, so it is a strict override, not a
        replacement of that path:

        - PT rows with no matching MT site or no matching MT frequency keep
          their independently-perturbed value (a graceful fallback; a
          message is printed when ``out`` is True).
        - PT's ``error`` column (whether reset via ``errors[2]`` or left as
          read from the file) is **not** touched by this option -- it still
          reflects the requested/nominal PT uncertainty even though the
          overridden data now comes from ``Z`` rather than from that
          uncertainty.
        - Use this when a downstream step needs the ensemble's PT values to
          be physically consistent with its perturbed impedances (e.g. a
          joint MT+PT diagnostic on the same ensemble member), instead of
          PT and Z being perturbed independently of one another.
        Defaults to False (PT is perturbed independently, as before).
    site_header_layout, owner_column, elec_column
        Station-line layout options, forwarded to :func:`read_observe_dat`
        (default: automatic detection of ``ID H-ID [owner] [E-type] X Y``).
        Station lines are written back verbatim, so owner / E-type columns
        are kept; dummy stations with 0 frequencies (``OWNER_ELEMENT -1``
        layout) pass through unchanged.

    Returns
    -------
    list of dict or None
        If ``return_sites`` is True, returns a flattened list of per-site dictionaries
        after perturbation. Otherwise returns None.
    """
    import warnings

    # ---- RNG setup -------------------------------------------------------
    rng = default_rng(seed) if rng is None else rng
    if bootstrap_rng is None:
        boot_rng = default_rng(0 if bootstrap_seed is None else int(bootstrap_seed))
    else:
        boot_rng = bootstrap_rng

    # ---- backward-compat: 'method' param (accepted but unused) -----------
    if method is not None:
        warnings.warn(
            "modify_data: the 'method' parameter is deprecated and has no effect. "
            "Use 'draw_from' to select the perturbation distribution.",
            DeprecationWarning,
            stacklevel=2,
        )

    # ---- parse draw_from -------------------------------------------------
    draw_seq = list(draw_from)
    dist_name = str(draw_seq[0]).lower() if draw_seq else "normal"
    if dist_name not in ("normal", "uniform"):
        raise ValueError(
            f"modify_data: unsupported draw_from distribution {draw_seq[0]!r}. "
            "Use 'normal' or 'uniform'."
        )
    # For normal: optional (loc_offset, scale_factor) after distribution name.
    _loc_offset = float(draw_seq[1]) if len(draw_seq) > 1 else 0.0
    _scale_factor = float(draw_seq[2]) if len(draw_seq) > 2 else 1.0
    # For uniform: (a, b) multipliers of σ_eff.
    _unif_a = float(draw_seq[1]) if len(draw_seq) > 1 else -1.0
    _unif_b = float(draw_seq[2]) if len(draw_seq) > 2 else 1.0

    _ref_mode = str(err_limit_ref).strip().lower()
    if _ref_mode not in ("offdiag", "abs"):
        raise ValueError(
            f"modify_data: err_limit_ref must be 'offdiag' or 'abs', got {err_limit_ref!r}")

    parsed = read_observe_dat(
        template_file,
        compute_mt_derived=False,  # recompute after perturbation
        bootstrap_n=0,
        bootstrap_rng=boot_rng,
        site_header_layout=site_header_layout,
        owner_column=owner_column,
        elec_column=elec_column,
    )
    blocks = parsed["blocks"]

    if out:
        print(f"Detected {len(blocks)} data block(s) in {parsed['path']}.")

    for bi, block in enumerate(blocks):
        obs_type = str(block["obs_type"])
        dat_length = _OBS_DATALEN.get(obs_type)
        if dat_length is None:
            raise NotImplementedError(f"modify_data: obs_type={obs_type!r} not supported")

        # Select relative errors for this block type (if given). `errors`
        # is nominally a length-3 [MT, VTF, PT] sequence, but callers have
        # passed a bare `[]` for "no reset at all" -- guard against any
        # short/empty `errors` here instead of indexing errors[0..2]
        # directly, so obs_type-agnostic "no reset" inputs don't crash.
        def _errors_slot(idx: int) -> Sequence[float]:
            try:
                return errors[idx]
            except IndexError:
                return []

        rel: np.ndarray | None
        if obs_type == "MT":
            rel = _rel_err_array(_errors_slot(0), dat_length)
        elif obs_type == "VTF":
            rel = _rel_err_array(_errors_slot(1), dat_length)
        elif obs_type == "PT":
            rel = _rel_err_array(_errors_slot(2), dat_length)
        else:
            rel = None

        # MT and VTF store interleaved (Re, Im) pairs per complex component;
        # PT columns are independent real numbers (no Re/Im split).
        is_complex_pairs = obs_type in ("MT", "VTF")

        # Error floor / ceiling of this block type (None = no limit).
        lim_lo: np.ndarray | None = None
        lim_hi: np.ndarray | None = None
        _slot = {"MT": 0, "VTF": 1, "PT": 2}.get(obs_type)
        if _slot is not None:
            lim_lo = _err_limit_array(
                _spec_slot(err_floor, _slot), dat_length, f"modify_data: err_floor[{_slot}] ({obs_type})")
            lim_hi = _err_limit_array(
                _spec_slot(err_ceil, _slot), dat_length, f"modify_data: err_ceil[{_slot}] ({obs_type})")
            if is_complex_pairs:
                lim_lo = _pair_limits(lim_lo, f"modify_data: err_floor ({obs_type})")
                lim_hi = _pair_limits(lim_hi, f"modify_data: err_ceil ({obs_type})")
            if lim_lo is not None and lim_hi is not None:
                _both = np.isfinite(lim_lo) & np.isfinite(lim_hi)
                if np.any(lim_lo[_both] > lim_hi[_both]):
                    raise ValueError(
                        f"modify_data: err_floor above err_ceil for {obs_type} "
                        f"(floor {lim_lo.tolist()}, ceil {lim_hi.tolist()})")
        n_floor = n_ceil = n_noref = 0

        if out:
            print(f"Block {bi}: {obs_type} (sites: {len(block.get('sites', []))})")

        for si, site in enumerate(block.get("sites", [])):
            data = np.asarray(site["data"], dtype=float)
            err = np.asarray(site["error"], dtype=float)

            if data.shape != err.shape or data.shape[1] != dat_length:
                raise ValueError("modify_data: inconsistent data/error shapes in site")

            nfreq = int(site["nfreq"])
            if out:
                msg = f"  Site {si}: nfreq={nfreq}"
                if rel is not None:
                    msg += " (overwriting errors from relative errors)"
                print(msg)

            # ---- Pass 1: reset error columns from `rel`, if requested. ---
            # This pass runs to completion, from the as-read `data` only,
            # before Pass 2 draws a single perturbation -- the reset is
            # never interleaved with, or based on, already-perturbed values.
            if rel is not None:
                if is_complex_pairs:
                    n_pairs = dat_length // 2
                    rel_pair = np.empty(n_pairs, dtype=float)
                    for j in range(n_pairs):
                        r_re, r_im = float(rel[2 * j]), float(rel[2 * j + 1])
                        if not np.isclose(r_re, r_im):
                            warnings.warn(
                                f"modify_data: {obs_type} pair {j} (site {si}) has "
                                f"different relative errors for Re ({r_re}) and Im "
                                f"({r_im}); a single shared sigma is derived from the "
                                f"complex magnitude and applied to both parts. Using "
                                f"their mean ({0.5 * (r_re + r_im)!r}). Pass equal "
                                f"values for both columns of a pair to silence this.",
                                stacklevel=2,
                            )
                        rel_pair[j] = 0.5 * (r_re + r_im)

                    for i in range(nfreq):
                        for j in range(n_pairs):
                            k_re, k_im = 2 * j, 2 * j + 1
                            mag = float(np.hypot(data[i, k_re], data[i, k_im]))
                            sigma = mag * rel_pair[j]
                            err[i, k_re] = sigma
                            err[i, k_im] = sigma
                else:
                    for i in range(nfreq):
                        for k in range(dat_length):
                            err[i, k] = abs(float(data[i, k])) * float(rel[k])

            # ---- Pass 1b: error floor / ceiling, on the errors of Pass 1. -
            # Errors that are not finite or <= 0 mean "datum not used" and are
            # skipped. MT limits are fractions of sqrt(|Zxy|*|Zyx|) of the as-read
            # data (columns 2,3 = Zxy Re/Im, 4,5 = Zyx Re/Im) unless "abs".
            if lim_lo is not None or lim_hi is not None:
                for i in range(nfreq):
                    ref = 1.0
                    if obs_type == "MT" and _ref_mode == "offdiag":
                        ref = float(np.sqrt(np.hypot(data[i, 2], data[i, 3])
                                            * np.hypot(data[i, 4], data[i, 5])))
                        if not (np.isfinite(ref) and ref > 0.0):
                            n_noref += 1
                            continue
                    for k in range(dat_length):
                        sk = float(err[i, k])
                        if not (np.isfinite(sk) and sk > 0.0):
                            continue
                        if lim_lo is not None and np.isfinite(lim_lo[k]) and sk < lim_lo[k] * ref:
                            err[i, k] = lim_lo[k] * ref
                            n_floor += 1
                        elif lim_hi is not None and np.isfinite(lim_hi[k]) and sk > lim_hi[k] * ref:
                            err[i, k] = lim_hi[k] * ref
                            n_ceil += 1

            # ---- Pass 2: draw perturbations from the now-finalized sigma. -
            for i in range(nfreq):
                for k in range(dat_length):
                    val = float(data[i, k])
                    sigma_eff = float(err[i, k]) * float(scalfac)

                    if not np.isfinite(sigma_eff) or sigma_eff <= 0.0:
                        continue

                    if dist_name == "normal":
                        data[i, k] = float(
                            rng.normal(loc=val + _loc_offset, scale=sigma_eff * _scale_factor)
                        )
                    else:  # uniform
                        data[i, k] = float(val + rng.uniform(_unif_a, _unif_b) * sigma_eff)

            site["data"] = data
            site["error"] = err

            if compute_mt_derived and obs_type == "MT" and nfreq > 0:
                _augment_mt_site(site, n_boot=int(bootstrap_n), rng=boot_rng)

        if out and (lim_lo is not None or lim_hi is not None):
            msg = (f"  {obs_type}: error limits: {n_floor} value(s) raised to the "
                   f"floor, {n_ceil} lowered to the ceiling")
            if n_noref:
                msg += (f"; {n_noref} frequency(ies) without off-diagonal "
                        f"amplitude left as they are")
            print(msg)

    # ---- Optional: override PT data with phase tensor of the already- ----
    # ---- perturbed Z, matched by site name and frequency. -----------------
    if derive_pt_from_z:
        mt_blocks = [b for b in blocks if str(b["obs_type"]) == "MT"]
        pt_blocks = [b for b in blocks if str(b["obs_type"]) == "PT"]

        if not mt_blocks:
            if out:
                print(
                    "modify_data: derive_pt_from_z=True but no MT block found; "
                    "PT left as independently perturbed."
                )
        elif not pt_blocks:
            if out:
                print("modify_data: derive_pt_from_z=True but no PT block found; nothing to do.")
        else:
            # name -> (freq, perturbed Z data) lookup, built from every MT site.
            mt_lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for mtb in mt_blocks:
                for mt_site in mtb.get("sites", []):
                    name = str(mt_site["site_header_tokens"][0])
                    mt_lookup[name] = (
                        np.asarray(mt_site["freq"], dtype=float),
                        np.asarray(mt_site["data"], dtype=float),
                    )

            n_overridden = 0
            n_fallback = 0
            for ptb in pt_blocks:
                for pt_site in ptb.get("sites", []):
                    pname = str(pt_site["site_header_tokens"][0])
                    if pname not in mt_lookup:
                        n_fallback += int(pt_site["nfreq"])
                        if out:
                            print(
                                f"modify_data: derive_pt_from_z: no matching MT site "
                                f"for PT site {pname!r}; left as independently perturbed."
                            )
                        continue

                    mt_freq, mt_data = mt_lookup[pname]
                    pt_freq = np.asarray(pt_site["freq"], dtype=float)
                    pt_data = np.asarray(pt_site["data"], dtype=float)

                    for i, f in enumerate(pt_freq):
                        j = int(np.argmin(np.abs(mt_freq - f)))
                        if not np.isclose(mt_freq[j], f, rtol=1e-6, atol=0.0):
                            n_fallback += 1
                            continue  # no matching MT frequency -> keep independent draw
                        Z = _mt_data_to_tensor(mt_data[j, :])
                        phi = _phase_tensor_from_Z(Z)
                        if not np.all(np.isfinite(phi)):
                            n_fallback += 1
                            if out:
                                print(
                                    f"modify_data: derive_pt_from_z: singular Re(Z) for "
                                    f"site {pname!r} at freq={f:.6g}; PT row left as "
                                    f"independently perturbed."
                                )
                            continue
                        pt_data[i, :] = [phi[0, 0], phi[0, 1], phi[1, 0], phi[1, 1]]
                        n_overridden += 1

                    pt_site["data"] = pt_data

            if out:
                msg = f"modify_data: derive_pt_from_z: {n_overridden} PT row(s) set from perturbed Z"
                if n_fallback:
                    msg += f", {n_fallback} left independently perturbed (no MT site/frequency match)"
                print(msg + ".")

    # Rewrite in-place (frequency first, values then errors).
    write_observe_dat(parsed, template_file)

    if out:
        print(f"File {template_file} successfully written.")

    if return_sites:
        return sites_as_dict_list(parsed)
    return None

def convert_observe_dat(
    in_path: str | Path,
    out_path: str | Path,
    *,
    compute_mt_derived: bool = True,
    bootstrap_n: int = 200,
    bootstrap_seed: int = 0,
    sites_out: str | Path | None = None,
    site_header_layout: str = "auto",
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> list[dict[str, Any]]:
    """Convert an ``observe.dat`` file to a rewritten output file and return site dicts.

    Parameters
    ----------
    in_path : str or pathlib.Path
        Input observe.dat path.
    out_path : str or pathlib.Path
        Output path to write. The file is written in the same clear numeric layout used
        by :func:`write_observe_dat` (frequency first, then values, then errors).
    compute_mt_derived : bool
        If True, compute and attach MT derived quantities (phase tensor, Zdet, Zssq)
        to each MT site dictionary.
    bootstrap_n : int
        Number of bootstrap draws for MT derived-error estimates. If <= 0, errors are
        not computed (point estimates only).
    bootstrap_seed : int
        Seed for the bootstrap RNG (for reproducibility).
    sites_out : str or pathlib.Path, optional
        If given, save the flattened list of per-site dictionaries. Supported formats:

        - ``.npz`` : saved as a compressed NumPy object array (key: ``sites``)
        - ``.pkl`` : saved via pickle
    site_header_layout, owner_column, elec_column
        Station-line layout options, forwarded to :func:`read_observe_dat`
        (default: automatic detection).

    Returns
    -------
    list of dict
        Flattened list of per-site dictionaries (EDI-like container).
    """
    boot_rng = default_rng(int(bootstrap_seed))
    parsed = read_observe_dat(
        in_path,
        compute_mt_derived=bool(compute_mt_derived),
        bootstrap_n=int(bootstrap_n),
        bootstrap_rng=boot_rng,
        site_header_layout=site_header_layout,
        owner_column=owner_column,
        elec_column=elec_column,
    )
    write_observe_dat(parsed, out_path)
    sites = sites_as_dict_list(parsed)

    if sites_out is not None:
        _save_sites(sites, sites_out)

    return sites


def _save_sites(sites: list[dict[str, Any]], sites_out: str | Path) -> None:
    """Save a site list to disk in either NPZ (object array) or pickle format.

    Parameters
    ----------
    sites : list of dict
        Flattened per-site dictionaries (possibly containing numpy arrays and complex).
    sites_out : str or pathlib.Path
        Output filename. If suffix is ``.npz``, saves an object array under key ``sites``.
        If suffix is ``.pkl``, saves via pickle.

    Raises
    ------
    ValueError
        If the file suffix is not supported.
    """
    out = Path(sites_out)
    suf = out.suffix.lower()
    if suf == ".npz":
        np.savez_compressed(out, sites=np.asarray(sites, dtype=object))
        return
    if suf == ".pkl":
        import pickle

        with out.open("wb") as f:
            pickle.dump(sites, f, protocol=pickle.HIGHEST_PROTOCOL)
        return
    raise ValueError(f"Unsupported sites_out format {out.suffix!r}; use .npz or .pkl")

# ============================================================================
# SECTION: Model-local coordinate helpers
# ============================================================================
# These functions bridge the pure geographic conversions in util.py (which
# know nothing about FEMTIC) and the script-level configuration in
# femtic_mod_plot.py (which holds the mesh-origin UTM coordinates).
#
# Callers pass origin_E / origin_N explicitly so the functions remain
# stateless and testable independent of any script globals.
# ============================================================================

def _utl():
    """Lazy import of util to avoid circular dependencies."""
    import util as _u
    return _u


def utm_to_model(E_m: float, N_m: float,
                 origin_E: float, origin_N: float) -> tuple[float, float]:
    """Translate UTM metres to model-local metres.

    The FEMTIC mesh origin is assumed to coincide with (origin_E, origin_N)
    in the UTM frame of the survey zone.  Model-local axes are aligned with
    UTM east/north.

    Parameters
    ----------
    E_m, N_m         : UTM easting and northing [m]
    origin_E, origin_N : UTM coordinates of the mesh centre [m]

    Returns
    -------
    x_m, y_m : model-local metres

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    return float(E_m) - float(origin_E), float(N_m) - float(origin_N)


def latlon_to_model(lat: float, lon: float,
                    zone: int, northern: bool,
                    origin_E: float, origin_N: float) -> tuple[float, float]:
    """Convert WGS-84 geographic coordinates to model-local metres.

    Chains ``util.latlon_to_utm_zn`` → ``fem.utm_to_model``.

    Parameters
    ----------
    lat, lon           : decimal degrees (positive = N / E)
    zone, northern     : UTM zone and hemisphere (from ``util.utm_zone_from_latlon``)
    origin_E, origin_N : UTM coordinates of the mesh centre [m]

    Returns
    -------
    x_m, y_m : model-local metres

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    E_m, N_m = _utl().latlon_to_utm_zn(lat, lon, zone, northern)
    return utm_to_model(E_m, N_m, origin_E, origin_N)


# Geographic CRS tags: "latlon" = [lat, lon], "lonlat" = [lon, lat]
# (see util.geo_to_latlon).
_GEO_TAGS = ("latlon", "lonlat")


def parse_pos_crs(raw) -> tuple:
    """Parse a position spec into ``(value, crs_str)``.

    Accepts:
      scalar (int / float)   → ``(float, "model")``
      ``(value, "crs")``     → ``(value, crs)``

    Used by ``resolve_pos_x``, ``resolve_pos_y``, ``resolve_pos_point``.

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    if isinstance(raw, (int, float)):
        return float(raw), "model"
    try:
        val, crs = raw
        return val, str(crs)
    except (TypeError, ValueError):
        raise ValueError(
            f"parse_pos_crs: {raw!r} must be a scalar or (value, 'crs') tuple."
        )


def resolve_pos_x(raw,
                  zone: int, northern: bool,
                  origin_E: float, origin_N: float,
                  origin_lat: float, origin_lon: float) -> float:
    """Resolve an x0 position spec (easting / NS curtain) to model-local metres.

    Parameters
    ----------
    raw        : scalar (model-local m) or ``(value, "crs")`` tuple where
                 ``crs`` is ``"model"``, ``"utm"``, ``"latlon"`` or
                 ``"lonlat"``.  For either geographic tag (one number has no
                 order) *value* is a **longitude** in decimal degrees;
                 ``origin_lat`` is used for the northing component.
    zone, northern     : UTM zone and hemisphere
    origin_E, origin_N : UTM coordinates of the mesh centre [m]
    origin_lat, origin_lon : geographic coordinates of the mesh centre [°]

    Returns
    -------
    x_m : model-local easting [m]

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    val, crs = parse_pos_crs(raw)
    if crs == "model":
        return float(val)
    if crs == "utm":
        x_m, _ = utm_to_model(float(val), origin_N, origin_E, origin_N)
        return x_m
    if crs in _GEO_TAGS:
        # val = longitude; hold northing at origin latitude
        _utl().check_lon_in_zone(0.0, float(val), zone)
        x_m, _ = latlon_to_model(origin_lat, float(val),
                                  zone, northern, origin_E, origin_N)
        return x_m
    raise ValueError(
        f"resolve_pos_x: unknown crs={crs!r}. Choose 'model', 'utm', "
        "'latlon' or 'lonlat'."
    )


def resolve_pos_y(raw,
                  zone: int, northern: bool,
                  origin_E: float, origin_N: float,
                  origin_lat: float, origin_lon: float) -> float:
    """Resolve a y0 position spec (northing / EW curtain) to model-local metres.

    Parameters
    ----------
    raw        : scalar (model-local m) or ``(value, "crs")`` tuple where
                 ``crs`` is ``"model"``, ``"utm"``, ``"latlon"`` or
                 ``"lonlat"``.  For either geographic tag (one number has no
                 order) *value* is a **latitude** in decimal degrees;
                 ``origin_lon`` is used for the easting component.
    zone, northern     : UTM zone and hemisphere
    origin_E, origin_N : UTM coordinates of the mesh centre [m]
    origin_lat, origin_lon : geographic coordinates of the mesh centre [°]

    Returns
    -------
    y_m : model-local northing [m]

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    val, crs = parse_pos_crs(raw)
    if crs == "model":
        return float(val)
    if crs == "utm":
        _, y_m = utm_to_model(origin_E, float(val), origin_E, origin_N)
        return y_m
    if crs in _GEO_TAGS:
        # val = latitude; hold easting at origin longitude
        _utl().check_lon_in_zone(
            float(val), _utl().utm_central_meridian(zone), zone)
        _, y_m = latlon_to_model(float(val), origin_lon,
                                  zone, northern, origin_E, origin_N)
        return y_m
    raise ValueError(
        f"resolve_pos_y: unknown crs={crs!r}. Choose 'model', 'utm', "
        "'latlon' or 'lonlat'."
    )


def resolve_pos_point(raw,
                      zone: int, northern: bool,
                      origin_E: float, origin_N: float) -> list[float]:
    """Resolve a plane-slice point [x, y, z] to model-local metres.

    Accepts:
      ``[x, y, z]``               plain list → model-local metres
      ``([x, y, z], "model")``    explicit model-local
      ``([E, N, z], "utm")``      UTM metres for E/N; z model-local
      ``([lat, lon, z], "latlon")``  decimal degrees, latitude first;
                                      z model-local
      ``([lon, lat, z], "lonlat")``  decimal degrees, longitude first;
                                      z model-local

    Parameters
    ----------
    raw                : point spec (see above)
    zone, northern     : UTM zone and hemisphere
    origin_E, origin_N : UTM coordinates of the mesh centre [m]

    Returns
    -------
    [x_m, y_m, z_m] : model-local metres (z positive-down, unchanged)

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    """
    crs = "model"
    pt  = raw
    if (isinstance(raw, (list, tuple)) and len(raw) == 2
            and isinstance(raw[-1], str)):
        pt, crs = raw[0], raw[1]
    pt = list(pt)
    if len(pt) != 3:
        raise ValueError(
            f"resolve_pos_point: 'point' must have 3 elements, got {len(pt)}."
        )
    z_m = float(pt[2])
    if crs == "model":
        return [float(pt[0]), float(pt[1]), z_m]
    if crs == "utm":
        x_m, y_m = utm_to_model(float(pt[0]), float(pt[1]), origin_E, origin_N)
        return [x_m, y_m, z_m]
    if crs in _GEO_TAGS:
        # the tag states the order of pt[0], pt[1]
        lat, lon = _utl().geo_to_latlon(pt[:2], crs, zone)
        x_m, y_m = latlon_to_model(lat, lon,
                                    zone, northern, origin_E, origin_N)
        return [x_m, y_m, z_m]
    raise ValueError(
        f"resolve_pos_point: unknown crs={crs!r}. Choose 'model', 'utm', "
        "'latlon' or 'lonlat'."
    )


def resolve_pos_two_point_profile(p1_raw, p2_raw,
                                   zone: int, northern: bool,
                                   origin_E: float, origin_N: float,
                                   z_top: float = 0.0,
                                   z_bot: float = 20000.0,
                                   dip: float = 90.0) -> dict:
    """Derive a ``plane`` slice spec from two endpoint positions.

    The two endpoints define a fence (curtain) section.  The horizontal
    midpoint of the segment becomes the plane anchor ``point``; the azimuth
    from *p1* to *p2* (clockwise from North) is the ``strike``.  With the
    default ``dip=90`` the plane is strictly vertical; with another ``dip``
    it is the dipping plane through the two points (a fault given by two
    surface points and a dip angle, see below).

    Each endpoint is a CRS-tagged position spec accepted by
    ``resolve_pos_point``.  Accepted forms:

    ``[x, y]``                    plain list → model-local metres
    ``([x, y], "model")``         explicit model-local
    ``([E, N], "utm")``           UTM metres
    ``([lat, lon], "latlon")``    decimal degrees, latitude first
    ``([lon, lat], "lonlat")``    decimal degrees, longitude first

    The *z* component of the anchor is set to ``z_top`` (the midpoint depth),
    and the panel vertical extent is controlled via ``zlim`` in the returned
    dict (``[z_top, z_bot]``).

    Parameters
    ----------
    p1_raw, p2_raw : position specs (see above)
    zone, northern : UTM zone and hemisphere
    origin_E, origin_N : UTM coordinates of the mesh centre [m]
    z_top : float
        Shallowest depth for the slice panel [m, z-positive-down].
        Default 0 (surface).
    z_bot : float
        Deepest depth for the slice panel [m, z-positive-down].
        Default 20 000 m.
    dip : float
        Dip of the plane in degrees below the horizontal, ``0 < dip < 180``
        (default 90 = vertical).  The plane dips towards ``strike + 90``,
        i.e. to the RIGHT of the direction *p1* -> *p2* (right-hand rule),
        by ``dip`` degrees; ``dip = 180 - d`` dips ``d`` degrees to the left
        instead (the same plane as swapping *p1* and *p2* with ``dip = d``).
        For ``dip != 90`` the plane contains the line *p1*-*p2* at depth
        ``z_top`` (default 0 = model reference level; for a trace at
        elevation h use ``z_top = -h``), and ``z_top`` / ``z_bot`` bound the
        panel in depth.  ``0 < dip < 180`` otherwise raises ``ValueError``.

    Returns
    -------
    dict
        A ``kind="plane"`` slice spec (resolved to model-local metres) with
        keys ``kind``, ``point``, ``strike``, ``dip``, ``zlim`` (``dip = 90``)
        or ``ylim`` (``dip != 90``: down-dip range [m] relative to ``point``,
        ``[0, (z_bot - z_top) / sin(dip)]``), ``p1_model``, ``p2_model`` (the
        two resolved endpoint model-local [x, y] pairs, for reference /
        axis-limit computation).

    Raises
    ------
    ValueError
        If the two endpoints are coincident (zero-length segment).

    Notes
    -----
    The horizontal axis of the resulting panel runs along-strike from *p1*
    to *p2*.  Use ``invert_x=True`` in the slice spec to reverse the sense.

    VR 2026-06-19, Claude Sonnet 4.6 (Anthropic)
    Modified 2026-11-12, Claude Sonnet 5.5 (Anthropic) -- new keyword ``dip``
    (dipping plane through the two points); default output unchanged.
    Note 2026-11-15: ``p1_model`` / ``p2_model`` of the result are what
    ``femtic_viz`` uses to limit a fault to the stretch between its defining
    points (slice-spec keys ``limit_km`` / ``alpha_outside`` / ``fade_km``);
    no change here.
    """
    dip = float(dip)
    if not 0.0 < dip < 180.0:
        raise ValueError(
            f"resolve_pos_two_point_profile: dip must satisfy 0 < dip < 180 "
            f"degrees, got {dip!r}."
        )
    # ------------------------------------------------------------------
    # Resolve each endpoint to model-local [x, y] (ignore / discard z)
    # ------------------------------------------------------------------
    def _resolve_xy(raw) -> tuple[float, float]:
        """Accept 2-element (no z) or 3-element (with z) specs."""
        # normalise: allow ([x, y], "crs") as well as ([x, y, z], "crs")
        crs = "model"
        pt  = raw
        if (isinstance(raw, (list, tuple)) and len(raw) == 2
                and isinstance(raw[-1], str)):
            pt, crs = raw[0], raw[1]
        pt = list(pt)
        if len(pt) == 2:
            # inject a dummy z so resolve_pos_point can be reused
            pt_with_z = pt + [0.0]
        elif len(pt) == 3:
            pt_with_z = pt
        else:
            raise ValueError(
                f"resolve_pos_two_point_profile: endpoint must have 2 or 3 "
                f"elements, got {len(pt)}."
            )
        x_m, y_m, _ = resolve_pos_point(
            (pt_with_z, crs) if crs != "model" else pt_with_z,
            zone, northern, origin_E, origin_N,
        )
        return x_m, y_m

    x1, y1 = _resolve_xy(p1_raw)
    x2, y2 = _resolve_xy(p2_raw)

    dx = x2 - x1
    dy = y2 - y1
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        raise ValueError(
            "resolve_pos_two_point_profile: the two endpoints are coincident "
            f"(distance = {seg_len:.3g} m)."
        )

    # ------------------------------------------------------------------
    # Strike: azimuth of the segment, clockwise from North [deg]
    # FEMTIC / geology convention: strike = atan2(dx_east, dy_north)
    # model frame: x = East, y = North  →  dx = Δeasting, dy = Δnorthing
    # ------------------------------------------------------------------
    strike_deg = math.degrees(math.atan2(dx, dy)) % 360.0

    # Midpoint as plane anchor
    x_mid = 0.5 * (x1 + x2)
    y_mid = 0.5 * (y1 + y2)

    if abs(dip - 90.0) >= 1e-6:
        # Dipping plane through the two points (2026-11-12). The viz frame
        # of a plane (femtic_viz._strike_dip_frame) dips towards strike + 90
        # for dip < 90 and towards strike - 90 (by 180 - dip) for dip > 90,
        # so the spec simply carries strike (p1 -> p2) and dip. The panel
        # is bounded by depth [z_top, z_bot]: down-dip distance v from
        # `point` (at depth z_top) is (z - z_top) / sin(dip).
        return {
            "kind":     "plane",
            "point":    [x_mid, y_mid, float(z_top)],
            "strike":   strike_deg,
            "dip":      dip,
            "ylim":     [0.0, (float(z_bot) - float(z_top))
                         / math.sin(math.radians(dip))],
            "p1_model": [x1, y1],
            "p2_model": [x2, y2],
        }

    return {
        "kind":     "plane",
        "point":    [x_mid, y_mid, float(z_top)],
        "strike":   strike_deg,
        "dip":      90.0,
        "zlim":     [float(z_top), float(z_bot)],
        # stash resolved endpoints for downstream use (e.g. xlim computation)
        "p1_model": [x1, y1],
        "p2_model": [x2, y2],
    }


def resolve_slice_positions(slices: list,
                            zone: int, northern: bool,
                            origin_E: float, origin_N: float,
                            origin_lat: float, origin_lon: float,
                            *,
                            verbose: bool = False) -> list:
    """Return a new list of slice specs with all positions in model-local metres.

    Only horizontal position keys (``x0``, ``y0``, ``point``) are converted;
    ``z0`` and all other keys (``xlim``, ``ylim``, ``zlim``, ``title``,
    ``strike``, ``dip``, ``kind``) pass through unchanged.
    The original *slices* list is not mutated.

    For ``kind="profile"`` specs (two-point fence definition), the spec is
    converted into a resolved ``kind="plane"`` dict before being appended:
    vertical (``dip=90``, the default) or, with an optional ``dip`` key
    (0 < dip < 180), the dipping plane through the two points -- a fault
    given by two surface points and a dip (towards the right of p1 -> p2;
    see :func:`resolve_pos_two_point_profile`).  Other keys of the spec,
    e.g. ``overlay`` (see ``femtic_viz.slice_overlay_polylines``), pass
    through -- also ``limit_km``, ``alpha_outside`` and ``fade_km``
    (2026-11-15), which limit a fault to the stretch between p1 and p2: that
    stretch is drawn as given, outside it the opacity falls linearly to
    ``alpha_outside`` (``limit_km`` in km, default 0.0 for a fault, ``None`` =
    no limit; ``alpha_outside`` default 0.25; ``fade_km`` in km, default 2.0,
    0 = abrupt; see ``femtic_viz._fault_limit_range``). The resolved spec
    carries the end points as ``p1_model`` / ``p2_model``, which that code
    needs.  See :func:`resolve_pos_two_point_profile` for the full
    endpoint CRS syntax.

    Parameters
    ----------
    slices                 : list of slice-spec dicts (from ``PLOT_SLICES``)
    zone, northern         : UTM zone and hemisphere
    origin_E, origin_N     : UTM coordinates of the mesh centre [m]
    origin_lat, origin_lon : geographic coordinates of the mesh centre [°]
    verbose                : print conversion details when True

    Returns
    -------
    list of slice-spec dicts with model-local float values for x0, y0, point

    VR 2026-05-23, Claude Sonnet 4.6 (Anthropic)
    Modified 2026-06-19, Claude Sonnet 4.6 (Anthropic) — added kind="profile"
    Modified 2026-11-12, Claude Sonnet 5.5 (Anthropic) -- optional ``dip`` key
    of kind="profile" (dipping plane through the two points).
    """
    resolved = []
    for i, spec in enumerate(slices):
        s    = dict(spec)
        kind = s.get("kind", "map")

        # Normalise reversed-direction aliases: "sn" → "ns", "we" → "ew".
        # Both set invert_x=True (unless the user already set it explicitly).
        if kind in ("sn", "we"):
            kind = "ns" if kind == "sn" else "ew"
            s["kind"]     = kind
            s["invert_x"] = not s.get("invert_x", False)

        # ----------------------------------------------------------------
        # kind = "profile" — two-point vertical fence  →  plane, dip=90
        # ----------------------------------------------------------------
        if kind == "profile":
            if "p1" not in s or "p2" not in s:
                raise ValueError(
                    f"slice[{i}] kind='profile' requires 'p1' and 'p2' keys."
                )
            z_top = float(s.pop("z_top", 0.0))
            z_bot = float(s.pop("z_bot", 20000.0))
            dip   = float(s.pop("dip", 90.0))
            plane_spec = resolve_pos_two_point_profile(
                s.pop("p1"), s.pop("p2"),
                zone, northern, origin_E, origin_N,
                z_top=z_top, z_bot=z_bot, dip=dip,
            )
            # Merge any remaining per-panel overrides (xlim, invert_x, title …)
            # but do NOT let them clobber the geometry keys just derived.
            _geometry_keys = {"kind", "point", "strike", "dip", "zlim",
                               "p1_model", "p2_model"}
            for k, v in s.items():
                if k not in _geometry_keys and k not in ("z_top", "z_bot", "p1", "p2"):
                    plane_spec[k] = v
            s = plane_spec

            if verbose:
                p1m = s["p1_model"]
                p2m = s["p2_model"]
                if abs(float(s["dip"]) - 90.0) >= 1e-6:
                    _d = float(s["dip"])
                    _az = (s["strike"] + (90.0 if _d < 90.0 else -90.0)) % 360.0
                    print(
                        f"  slice[{i}] profile -> dipping plane  "
                        f"p1=({p1m[0]:.0f}, {p1m[1]:.0f}) m  "
                        f"p2=({p2m[0]:.0f}, {p2m[1]:.0f}) m  "
                        f"strike={s['strike']:.1f} deg  "
                        f"dips {min(_d, 180.0 - _d):.1f} deg towards "
                        f"azimuth {_az:.1f}  "
                        f"through depth {s['point'][2]:.0f} m at the trace"
                    )
                else:
                    print(
                        f"  slice[{i}] profile → plane  "
                        f"p1=({p1m[0]:.0f}, {p1m[1]:.0f}) m  "
                        f"p2=({p2m[0]:.0f}, {p2m[1]:.0f}) m  "
                        f"strike={s['strike']:.1f} deg  dip=90  "
                        f"zlim={s['zlim']} m (model-local)"
                    )

            resolved.append(s)
            continue

        # ----------------------------------------------------------------
        # Existing kinds: ns / ew / map / plane
        # ----------------------------------------------------------------
        if kind == "ns" and "x0" in s:
            raw     = s["x0"]
            s["x0"] = resolve_pos_x(raw, zone, northern,
                                     origin_E, origin_N, origin_lat, origin_lon)
            _, crs  = parse_pos_crs(raw)
            if verbose and crs != "model":
                print(f"  slice[{i}] ns  x0: {raw!r}  →  {s['x0']:.1f} m (model-local)")

        if kind == "ew" and "y0" in s:
            raw     = s["y0"]
            s["y0"] = resolve_pos_y(raw, zone, northern,
                                     origin_E, origin_N, origin_lat, origin_lon)
            _, crs  = parse_pos_crs(raw)
            if verbose and crs != "model":
                print(f"  slice[{i}] ew  y0: {raw!r}  →  {s['y0']:.1f} m (model-local)")

        if kind == "plane" and "point" in s:
            raw        = s["point"]
            s["point"] = resolve_pos_point(raw, zone, northern, origin_E, origin_N)
            crs = (raw[1] if (isinstance(raw, (list, tuple))
                               and len(raw) == 2
                               and isinstance(raw[-1], str))
                   else "model")
            if verbose and crs != "model":
                print(f"  slice[{i}] plane point: {raw!r}  →  {s['point']} (model-local)")

        resolved.append(s)
    return resolved



# ============================================================================
# SECTION 6b: Site-list, observe.dat, and mesh-centre helpers
# ============================================================================


def read_site_position(
    observe_file: str,
    site_number: int,
    *,
    owner_column: bool | None = None,
    elec_column: bool | None = None,
) -> tuple[float, float]:
    """Return (x_m, y_m) model-local position for *site_number* from observe.dat.

    The file format alternates between station lines::

        <n>  <h>  [owner]  [E-type]  <x_km>  <y_km>

    (``n`` = station ID, ``h`` = station ID for the horizontal magnetic field,
    usually the same number; ``owner`` / ``E-type`` are present with
    ``OWNER_ELEMENT -1`` / ``ELEC_FIELD -1`` in control.dat) and data blocks.
    This function scans the file linearly, identifies station lines by the
    pattern ``int int [0|1] [0|1] float float`` (4 to 6 tokens), and returns
    the (x, y) pair of the first one whose ID matches *site_number*.  Since the
    MT block comes first in the usual files, the MT station is found before a
    dummy VTF station that sits at the same place.

    Parameters
    ----------
    observe_file : str
        Path to observe.dat.
    site_number : int
        Station ID to find (the first column of the station line).
    owner_column, elec_column : bool or None
        Station-line layout, as in :func:`read_observe_dat` (default: detect
        from the token count; a 5-token MT/PT line is read as owner unless the
        file's VTF block shows there is no owner column).

    Returns
    -------
    x_m, y_m : float
        Model-local coordinates in metres (converted from km).

    Raises
    ------
    FileNotFoundError
        If *observe_file* does not exist.
    ValueError
        If *site_number* is not found in the file.

    Notes
    -----
    Before 2026-10-22 the third and fourth token were always taken as X and
    Y, so a station line with an owner column returned the owner type as x.
    """
    if not os.path.isfile(observe_file):
        raise FileNotFoundError(f"observe.dat not found: {observe_file}")

    with open(observe_file) as fh:
        lines = fh.readlines()

    # Block structure: block keyword lines, and the owner hint from the VTF block.
    end_idx = _find_end_index(lines)
    block_starts = [i for i in range(end_idx) if _is_block_header(lines[i].split())]
    owner_hint = _owner_hint_from_lines(lines, block_starts + [end_idx])

    cur_type: str | None = None
    for i in range(end_idx):
        parts = lines[i].split()
        if _is_block_header(parts):
            cur_type = parts[0]
            continue
        if not 4 <= len(parts) <= 6:
            continue
        if not (_is_int_token(parts[0]) and _is_int_token(parts[1])):
            continue
        try:
            hdr = _parse_site_header_tokens(
                parts,
                cur_type,
                layout="femtic",
                owner_column=owner_column,
                elec_column=elec_column,
                owner_hint=owner_hint,
            )
        except ValueError:
            continue
        if int(parts[0]) == site_number:
            return hdr["x_km"] * 1000.0, hdr["y_km"] * 1000.0

    raise ValueError(
        f"Site {site_number} not found in {observe_file}.  Check SITE_NUMBER."
    )


def read_site_dat(path: str,
                  site_names=None) -> list:
    """Read site positions from a FEMTIC sitelist CSV (mt_make_sitelist.py).

    Format (comma-separated, no header; lines starting with ``#`` ignored)::

        name, lat, lon, elev, sitenum, easting, northing

    where *easting* / *northing* are UTM metres and *lat* / *lon* are
    decimal degrees.

    Parameters
    ----------
    path : str
        Path to the sitelist CSV file.
    site_names : str, list of str, or None
        If given, only rows whose ``name`` field matches are returned.
        None = all rows.

    Returns
    -------
    list of dict
        Each dict has keys ``"name"`` (str), ``"lat"`` (float),
        ``"lon"`` (float), ``"elev"`` (float), ``"sitenum"`` (int),
        ``"easting"`` (float), ``"northing"`` (float).

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If any data line cannot be parsed.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"site.dat not found: {path}")

    if site_names is not None:
        if isinstance(site_names, str):
            site_names = [site_names]
        site_names = set(site_names)

    sites = []
    with open(path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.split("#")[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                raise ValueError(
                    f"{path}:{lineno}: expected 7 columns "
                    f"(name,lat,lon,elev,sitenum,easting,northing), "
                    f"got {len(parts)}: {raw.rstrip()}"
                )
            try:
                name     = parts[0]
                lat      = float(parts[1])
                lon      = float(parts[2])
                elev     = float(parts[3])
                sitenum  = int(parts[4])
                easting  = float(parts[5])
                northing = float(parts[6])
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{lineno}: cannot parse values: {exc}"
                ) from exc
            if site_names is not None and name not in site_names:
                continue
            sites.append(dict(
                name=name, lat=lat, lon=lon, elev=elev,
                sitenum=sitenum, easting=easting, northing=northing,
            ))
    return sites


def estimate_utm_origin(calibration_sites: list,
                        observe_file: str,
                        zone: int,
                        northern: bool,
                        *,
                        site_dat: str | None = None,
                        out: bool = True) -> tuple[float, float]:
    """Estimate UTM coordinates of the FEMTIC mesh centre.

    Two methods are available, selected automatically:

    **Bounding-box centre** (femticPY-compatible, default when
    *calibration_sites* is empty):
        Reads all site UTM coordinates from *site_dat* (the sitelist
        produced by ``mt_make_sitelist.py``) and sets the origin to the
        midpoint of the bounding box::

            origin_E = (E_min + E_max) / 2
            origin_N = (N_min + N_max) / 2

        No model-local positions or ``observe.dat`` are needed.

    **Calibration-site pairs** (classic, used when *calibration_sites* is
    non-empty):
        Each entry provides a site whose model-local position (from
        *observe_file* or inline ``x_km``/``y_km``) and geographic position
        are both known.  The mesh centre satisfies::

            E_site = origin_E + x_m_site
            N_site = origin_N + y_m_site

        With N ≥ 1 sites the least-squares solution is the mean of the N
        implied origins; residuals expose gross coordinate errors.

    Parameters
    ----------
    calibration_sites : list of dict
        Each dict has keys ``"site"`` (int), ``"crs"`` (``"latlon"``,
        ``"lonlat"`` or ``"utm"``), ``"coords"`` ([lat, lon], [lon, lat] or
        [E_m, N_m], as the ``"crs"`` says).  May be empty
        — triggers bounding-box fallback.
    observe_file : str
        Path to observe.dat (used for calibration-site method).
    zone : int
        UTM zone number (used for lat/lon → UTM conversion).
    northern : bool
        Hemisphere flag.
    site_dat : str or None
        Path to FEMTIC sitelist CSV (mt_make_sitelist.py format; used for
        bounding-box method).  If None and *calibration_sites* is empty,
        raises ValueError.
    out : bool
        Print per-site details and result when True.

    Returns
    -------
    origin_E, origin_N : float
        Estimated UTM coordinates of the mesh centre [m].

    Raises
    ------
    ValueError
        If both *calibration_sites* is empty and *site_dat* is None or
        the file contains no sites.
    """
    utl = _utl()

    # ------------------------------------------------------------------
    # Bounding-box centre (femticPY-compatible default)
    # ------------------------------------------------------------------
    if not calibration_sites:
        if site_dat is None:
            raise ValueError(
                "estimate_utm_origin: CALIBRATION_SITES is empty and "
                "site_dat is None — cannot estimate origin."
            )
        rows = read_site_dat(site_dat)
        if not rows:
            raise ValueError(
                f"estimate_utm_origin: site_dat {site_dat!r} is empty."
            )
        eastings  = np.array([r["easting"]  for r in rows])
        northings = np.array([r["northing"] for r in rows])
        origin_E  = float((eastings.min()  + eastings.max())  / 2.0)
        origin_N  = float((northings.min() + northings.max()) / 2.0)
        if out:
            center_lat, center_lon = utl.utm_to_latlon_zn(
                origin_E, origin_N, zone, northern
            )
            print("Estimating mesh-centre UTM origin from sitelist bounding box:")
            print(f"  sites          : {len(rows)}")
            print(f"  E range        : {eastings.min():.1f} \u2013 {eastings.max():.1f} m")
            print(f"  N range        : {northings.min():.1f} \u2013 {northings.max():.1f} m")
            print(f"  UTM_ORIGIN_E   = {origin_E:.1f}")
            print(f"  UTM_ORIGIN_N   = {origin_N:.1f}")
            print(f"  UTM_ORIGIN_LAT = {center_lat:.6f}")
            print(f"  UTM_ORIGIN_LON = {center_lon:.6f}")
            print(f"  Copy these values into the Configuration block.")
            print()
        return origin_E, origin_N

    # ------------------------------------------------------------------
    # Calibration-site pairs
    # ------------------------------------------------------------------
    offsets_E = []
    offsets_N = []

    if out:
        print("Estimating mesh-centre UTM origin from calibration sites:")
        print(f"  {'site':>5}  {'x_model':>10}  {'y_model':>10}  "
              f"{'E_utm':>12}  {'N_utm':>14}  {'dE':>8}  {'dN':>8}")
        print("  " + "-" * 77)

    for entry in calibration_sites:
        site_num = int(entry["site"])
        crs      = str(entry["crs"])
        coords   = list(entry["coords"])

        if "x_km" in entry and "y_km" in entry:
            x_m = float(entry["x_km"]) * 1e3
            y_m = float(entry["y_km"]) * 1e3
        else:
            x_m, y_m = read_site_position(observe_file, site_num)

        if crs in _GEO_TAGS:
            lat_deg, lon_deg = utl.geo_to_latlon(coords, crs, zone)
            E_site, N_site = utl.latlon_to_utm_zn(lat_deg, lon_deg, zone, northern)
        elif crs == "utm":
            E_site, N_site = float(coords[0]), float(coords[1])
        else:
            raise ValueError(
                f"Calibration site {site_num}: unknown crs={crs!r}. "
                f"Use 'latlon', 'lonlat' or 'utm'."
            )

        oE = E_site - x_m
        oN = N_site - y_m
        offsets_E.append(oE)
        offsets_N.append(oN)

        if out:
            print(f"  {site_num:>5}  {x_m/1000:>10.3f}  {y_m/1000:>10.3f}  "
                  f"{E_site:>12.1f}  {N_site:>14.1f}  "
                  f"{oE:>8.1f}  {oN:>8.1f}")

    origin_E = float(np.mean(offsets_E))
    origin_N = float(np.mean(offsets_N))

    if out and len(calibration_sites) > 1:
        print()
        print(f"  {'site':>5}  {'res_E (m)':>10}  {'res_N (m)':>10}")
        print("  " + "-" * 30)
        for entry, oE, oN in zip(calibration_sites, offsets_E, offsets_N):
            print(f"  {int(entry['site']):>5}  "
                  f"{oE - origin_E:>10.2f}  {oN - origin_N:>10.2f}")
        rms_E = float(np.sqrt(np.mean((np.array(offsets_E) - origin_E) ** 2)))
        rms_N = float(np.sqrt(np.mean((np.array(offsets_N) - origin_N) ** 2)))
        print(f"  {'RMS':>5}  {rms_E:>10.2f}  {rms_N:>10.2f}")

    print()
    print(f"  Estimated mesh-centre UTM origin:")
    print(f"    UTM_ORIGIN_E = {origin_E:.1f}")
    print(f"    UTM_ORIGIN_N = {origin_N:.1f}")
    print(f"  Copy these values into the Configuration block.")
    print()

    return origin_E, origin_N


def _point_in_tet(p: np.ndarray, verts: np.ndarray) -> bool:
    """Test whether point *p* lies inside the tetrahedron *verts* (4×3).

    Uses barycentric coordinates: p = v0 + T·λ where T = [v1-v0, v2-v0, v3-v0].
    Point is inside when λ₁ ≥ 0, λ₂ ≥ 0, λ₃ ≥ 0, and λ₁+λ₂+λ₃ ≤ 1.
    A small tolerance (1 × 10⁻¹⁰) is used on each test to handle points
    exactly on faces or edges.

    Parameters
    ----------
    p : np.ndarray, shape (3,)
        Query point in model-local metres.
    verts : np.ndarray, shape (4, 3)
        Node coordinates of the tetrahedron.

    Returns
    -------
    bool
    """
    tol = 1e-10
    v0 = verts[0]
    T  = (verts[1:] - v0).T
    try:
        lam = np.linalg.solve(T, p - v0)
    except np.linalg.LinAlgError:
        return False
    return bool(
        lam[0] >= -tol and lam[1] >= -tol and lam[2] >= -tol
        and lam[0] + lam[1] + lam[2] <= 1.0 + tol
    )


def extract_borehole_log(
    nodes: np.ndarray,
    conn: np.ndarray,
    rho_elem: np.ndarray,
    x_m: float,
    y_m: float,
    z_top: float,
    z_bot: float,
    dz: float,
    *,
    out: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample resistivity along a vertical borehole by point-in-element search.

    For each depth level the function locates the tetrahedron that contains
    the query point ``(x_m, y_m, z)`` and returns the element resistivity.
    Levels that fall outside every tetrahedron (air, below the mesh, etc.)
    are set to ``NaN``.

    The search is accelerated by a bounding-box pre-filter: for each query
    point only the tetrahedra whose axis-aligned bounding box contains
    ``(x_m, y_m)`` *and* whose z-range brackets ``z`` are tested exactly.

    Parameters
    ----------
    nodes : np.ndarray, shape (nn, 3)
        Node coordinate array.
    conn : np.ndarray, shape (nelem, 4)
        Connectivity array (0-based node indices).
    rho_elem : np.ndarray, shape (nelem,)
        Per-element resistivity [Ω·m].
    x_m : float
        Borehole easting [model-local m].
    y_m : float
        Borehole northing [model-local m].
    z_top : float
        Start depth [model-local m, z positive-down].
    z_bot : float
        End depth [model-local m, z positive-down].
    dz : float
        Depth sampling interval [m] (positive).
    out : bool
        Print progress / hit statistics when True.

    Returns
    -------
    depths : np.ndarray, shape (nz,)
        Depth levels [m, z positive-down].
    rho : np.ndarray, shape (nz,)
        Resistivity [Ω·m]; NaN where no element found.
    """
    depths = np.arange(z_top, z_bot + 0.5 * dz, dz)
    rho    = np.full(len(depths), np.nan)

    verts_all = nodes[conn]
    xmin_e = verts_all[:, :, 0].min(axis=1)
    xmax_e = verts_all[:, :, 0].max(axis=1)
    ymin_e = verts_all[:, :, 1].min(axis=1)
    ymax_e = verts_all[:, :, 1].max(axis=1)
    zmin_e = verts_all[:, :, 2].min(axis=1)
    zmax_e = verts_all[:, :, 2].max(axis=1)

    lat_mask = (
        (xmin_e <= x_m) & (x_m <= xmax_e) &
        (ymin_e <= y_m) & (y_m <= ymax_e)
    )
    lat_idx = np.where(lat_mask)[0]

    n_hit = 0
    for i, z in enumerate(depths):
        p = np.array([x_m, y_m, z])
        z_ok  = (zmin_e[lat_idx] <= z) & (z <= zmax_e[lat_idx])
        cands = lat_idx[z_ok]
        for k in cands:
            if _point_in_tet(p, verts_all[k]):
                rho[i] = rho_elem[k]
                n_hit += 1
                break

    if out:
        n_nan = int(np.sum(~np.isfinite(rho)))
        print(f"    borehole ({x_m:.0f}, {y_m:.0f}): "
              f"{len(depths)} levels, {n_hit} hit, {n_nan} outside mesh")
    return depths, rho


# ============================================================================
# SECTION 6c: Ensemble results, reference model and borehole sampling
# ============================================================================
#
# Shared by femtic_ens_post.py (writes the results .npz) and the plotting
# scripts femtic_ens_plot_slices.py / femtic_ens_plot_bh.py and by the nRMS
# method of femtic_data_misfit.py (read it).  Nothing here reads module-level
# user settings: everything a function needs is passed as an argument.
# Plotting counterparts (nRMS histogram, borehole figures) are in
# femtic_viz.py.
#
# AI-generated code (Claude Sonnet 5.5, Anthropic) -- review before
# production use.
# ============================================================================

#: Sentinel air / ocean resistivities used in block files that carry a
#: *statistic* (not a resistivity): a value such as a log10 sensitivity of
#: -0.6 must never coincide with what plot_model_slices() recognises as ocean
#: (log10(ocean_value) +- 0.05) or air (log10 > threshold).
STATS_AIR_RHO = 1.0e30
STATS_AIR_LOG10_THRESH = 29.0
STATS_OCEAN_RHO = 1.0e-30

_ALPHA_EXPR_RE = re.compile(
    r"^\s*([A-Za-z_]\w*)\s*(>=|<=|>|<)\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)

#: Percentile levels used when a results file does not store its own.
DEFAULT_PERCENTILES = (2.3, 15.9, 50.0, 84.1, 97.7)


#: Largest magnitude (km) accepted for a model-local length or a depth in a
#: user setting; anything larger is taken to be a value in metres.
KM_LIMIT = 1000.0

#: The same for [min, max] plot limits, which may span a whole mesh.
KM_LIMIT_RANGE = 5000.0

#: Largest UTM easting / northing (km) accepted in a user setting.
UTM_KM_LIMITS = (2000.0, 20000.0)


class KmUnitError(ValueError):
    """A length setting that looks like metres where km are expected."""


def check_km(value, *, name="length", limit=KM_LIMIT):
    """Return ``value`` unless it is too large to be a length in km.

    Raises :class:`KmUnitError` (a ``ValueError``) if ``abs(value) > limit``:
    settings that used to be in metres would otherwise be read 1000 times too
    large without notice.
    None and non-finite values (``inf`` = "no limit", ``nan``) pass through.
    """
    if (value is not None and np.isfinite(float(value))
            and abs(float(value)) > limit):
        raise KmUnitError(
            f"{name} = {float(value):.10g}: lengths are given in km, "
            f"this looks like metres (largest accepted value {limit:g} km).")
    return value


def utm_km_to_m(easting=None, northing=None, *, name="UTM position"):
    """UTM easting / northing in km -> metres; returns ``(E_m, N_m)``.

    A component given as None stays None. Values beyond
    :data:`UTM_KM_LIMITS` are refused (``ValueError``): they look like metres.
    """
    out = []
    for val, what, limit in zip((easting, northing), ("easting", "northing"),
                                UTM_KM_LIMITS):
        check_km(val, name=f"{name}, {what}", limit=limit)
        out.append(None if val is None else float(val) * 1000.0)
    return out[0], out[1]


def _is_number(v):
    """True for plain int / float / numpy scalars, False for bool and others."""
    return (isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_)))


def _is_crs_tagged(raw):
    """True for ``(value, "crs")`` pairs."""
    return (isinstance(raw, (list, tuple)) and len(raw) == 2
            and isinstance(raw[1], str))


def pos_km_to_m(raw, *, name="position"):
    """Position ``[x, y]`` / ``[x, y, z]`` of a slice entry, km -> metres.

    ``[x, y(, z)]`` / ``(pt, "model")``   model-local km
    ``([E, N(, z)], "utm")``              UTM km, z in km
    ``([lat, lon(, z)], "latlon")``       degrees, latitude first, z in km
    ``([lon, lat(, z)], "lonlat")``       degrees, longitude first, z in km

    Returns the same form (tagged or plain) with lengths in metres, as
    :func:`resolve_pos_point` expects them. None passes through.
    """
    if raw is None:
        return None
    tagged = _is_crs_tagged(raw)
    pt, crs = raw if tagged else (raw, "model")
    pt = list(pt)
    if crs == "model":
        out = [km_to_m(v, name=name) for v in pt]
    elif crs == "utm":
        out = list(utm_km_to_m(pt[0], pt[1], name=name))
        out += [km_to_m(v, name=name) for v in pt[2:]]
    elif crs in _GEO_TAGS:
        out = pt[:2] + [km_to_m(v, name=name) for v in pt[2:]]
    else:
        raise ValueError(
            f"{name} {raw!r}: unknown crs {crs!r}; choose 'model', 'utm', "
            "'latlon' or 'lonlat'.")
    return (out, crs) if tagged else out


def km_to_m(val, *, name="length", limit=KM_LIMIT):
    """Convert a scalar distance in km to metres; None passes through.

    The user settings of the FEMTIC scripts are given in km, while
    femtic_viz.py and the model code work in model-local / UTM metres (like
    mesh.dat). A magnitude above ``limit`` is refused (``ValueError``, see
    :func:`check_km`).
    """
    if val is None:
        return None
    return float(check_km(val, name=name, limit=limit)) * 1000.0


def lim_km_to_m(lim, *, name="limit"):
    """Convert a [min, max] km limit pair to metres; None passes through.

    Magnitudes above :data:`KM_LIMIT_RANGE` are refused (``ValueError``).
    """
    if lim is None:
        return None
    return [km_to_m(v, name=name, limit=KM_LIMIT_RANGE) for v in lim]


def slices_km_to_m(slices):
    """Convert the lengths of a slice list (MOD_SLICES) from km to metres.

    The result is what :func:`resolve_slice_positions` and
    ``femtic_viz.plot_model_slices`` expect. In the input every length is km:

    ``x0``, ``y0``      model-local km, ``(value, "utm")`` in UTM km, or
                        ``(value, "latlon" / "lonlat")`` in degrees
                        (unchanged)
    ``z0``, ``z_top``, ``z_bot``  depth km, positive down
    ``point``, ``p1``, ``p2``     see :func:`pos_km_to_m`
    ``xlim``, ``ylim``, ``zlim``  per-panel limits, km

    All other keys pass through (``limit_km`` / ``fade_km`` are km for the
    plot routine as well). None passes through; the input is not modified.
    A ``kind="plane"`` entry of the plot scripts goes through
    :func:`plane_spec_km_to_m` instead (default extent).

    Changed 2026-11-26 (Claude, Anthropic; AI-generated): UTM positions,
    profile entries and per-panel limits are km too (before: metres).
    """
    if slices is None:
        return None
    out = []
    for i, spec in enumerate(slices):
        spec = dict(spec)
        tag = f"slice[{i}]"
        for key in ("z0", "z_top", "z_bot"):
            if _is_number(spec.get(key)):
                spec[key] = km_to_m(spec[key], name=f"{tag} {key}")
        for axis, key in enumerate(("x0", "y0")):
            val, name = spec.get(key), f"{tag} {key}"
            if _is_number(val):
                spec[key] = km_to_m(val, name=name)
            elif _is_crs_tagged(val):
                v, crs = val
                if crs == "model":
                    spec[key] = (km_to_m(v, name=name), crs)
                elif crs == "utm":
                    pair = (v, None) if axis == 0 else (None, v)
                    spec[key] = (utm_km_to_m(*pair, name=name)[axis], crs)
        for key in ("point", "p1", "p2"):
            if spec.get(key) is not None:
                spec[key] = pos_km_to_m(spec[key], name=f"{tag} {key}")
        for key in ("xlim", "ylim", "zlim"):
            if spec.get(key) is not None:
                spec[key] = lim_km_to_m(spec[key], name=f"{tag} {key}")
        out.append(spec)
    return out


def plane_point_km_to_m(raw, zone=None, northern=None,
                        origin_E=None, origin_N=None):
    """Resolve a MOD_SLICES plane ``point`` to model-local metres [x, y, z].

    Accepted forms (the km scripts' convention: model-local lengths in km):

    ``[x, y]`` / ``[x, y, z]``          model-local km (z = depth, down; 0 if
                                        missing); same as the tag "model"
    ``([x, y, z], "model")``            model-local km
    ``([E, N, z], "utm")``              absolute UTM easting / northing in
                                        km (as for x0 / y0), z in km
    ``([lat, lon, z], "latlon")``       decimal degrees, latitude first,
                                        z in km
    ``([lon, lat, z], "lonlat")``       decimal degrees, longitude first,
                                        z in km

    The UTM and geographic forms need ``zone``, ``northern``, ``origin_E`` and ``origin_N``
    (UTM zone / hemisphere and UTM position of the model origin, [m]).

    Added 2026-11-09, Claude Sonnet 5.5 (Anthropic).
    Changed 2026-11-26: UTM easting / northing in km (before: metres).
    Changed 2026-11-29: "latlon" is [lat, lon] (before: [lon, lat]); new tag
    "lonlat" for [lon, lat].
    """
    crs, pt = "model", raw
    if (isinstance(raw, (list, tuple)) and len(raw) == 2
            and isinstance(raw[1], str)):
        pt, crs = raw
    pt = [float(v) for v in pt]
    if len(pt) not in (2, 3):
        raise ValueError(
            f"plane point must have 2 or 3 elements [x, y(, z)], got {raw!r}")
    pt += [0.0] * (3 - len(pt))
    z_m = km_to_m(pt[2], name="plane point z")
    if crs == "model":
        return [km_to_m(pt[0], name="plane point x"),
                km_to_m(pt[1], name="plane point y"), z_m]
    if crs in ("utm",) + _GEO_TAGS:
        if None in (zone, northern, origin_E, origin_N):
            raise ValueError(
                f"plane point {raw!r} is tagged {crs!r}: UTM zone, hemisphere "
                "and model origin (zone, northern, origin_E, origin_N) are "
                "needed to convert it.")
        if crs == "utm":
            pt[0], pt[1] = utm_km_to_m(pt[0], pt[1], name="plane point")
        return resolve_pos_point(([pt[0], pt[1], z_m], crs),
                                 zone, northern, origin_E, origin_N)
    raise ValueError(
        f"plane point {raw!r}: unknown crs {crs!r}; choose 'model', 'utm', "
        "'latlon' or 'lonlat'.")


def plane_spec_km_to_m(spec, xlim_km=None, ylim_km=None, *,
                       zone=None, northern=None, origin_E=None, origin_N=None):
    """Convert a MOD_SLICES ``kind="plane"`` entry (km) to a plot spec (m).

    Accepted keys (km / degrees): ``point`` = [x, y] or [x, y, z] model-local
    km (default [0, 0] = model origin), or CRS-tagged ``([lat, lon, z],
    "latlon")`` / ``([lon, lat, z], "lonlat")`` / ``([E, N, z], "utm")`` /
    ``([x, y, z], "model")`` (see
    :func:`plane_point_km_to_m`; the tagged UTM / geographic forms need the
    keyword arguments ``zone``, ``northern``, ``origin_E``, ``origin_N``);
    ``strike`` (geographic azimuth, degrees clockwise from north, for every
    dip; default 0), ``dip`` (degrees below the horizontal towards
    strike + 90, default 90), ``invert_x``, ``title``, and optionally
    ``xlim`` = [min, max] along-strike km and ``ylim`` = [min, max] down-dip
    km (dip != 90 only), both relative to ``point``; ``zlim`` = [min, max]
    depth km.

    For a vertical plane (dip = 90) without an explicit ``xlim`` the
    along-strike range is derived from the same limits as the other panels:
    the corners of the xlim_km x ylim_km box (MOD_XLIM x MOD_YLIM) (east x north, model-local
    km) are projected onto the strike direction, so the section covers the
    same ROI. If either of xlim_km / ylim_km is None the whole mesh is
    shown. The depth range follows MOD_ZLIM like every other curtain panel
    (applied inside femtic_viz.plot_model_slices). A dipping plane gets its
    default extent there too (plane cut with the MOD_XLIM x MOD_YLIM x
    MOD_ZLIM box).
    """
    sp = dict(spec)
    sp["point"] = plane_point_km_to_m(
        sp.get("point", [0.0, 0.0]), zone, northern, origin_E, origin_N)
    pt = [v / 1000.0 for v in sp["point"]]       # model-local km
    sp.setdefault("strike", 0.0)
    sp.setdefault("dip", 90.0)
    if "ylim" in sp:
        sp["ylim"] = lim_km_to_m(sp["ylim"])
    if "zlim" in sp:
        sp["zlim"] = lim_km_to_m(sp["zlim"])
    if "xlim" in sp:
        sp["xlim"] = lim_km_to_m(sp["xlim"])
    elif abs(float(sp["dip"]) - 90.0) < 1e-6:
        if xlim_km is not None and ylim_km is not None:
            _s = math.radians(float(sp["strike"]))
            _u = [
                (ex - pt[0]) * math.sin(_s) + (ny - pt[1]) * math.cos(_s)
                for ex in xlim_km
                for ny in ylim_km
            ]
            sp["xlim"] = [min(_u) * 1000.0, max(_u) * 1000.0]
        else:
            sp["xlim"] = None
    return sp


def polylines_km_to_m(polylines):
    """Convert a MOD_POLYLINES dict (km) to the metre dict of plot_model_slices.

    ``polylines`` is ``{name: entry}`` as described for the ``polylines``
    parameter of ``femtic_viz.plot_model_slices``, with the lengths of the
    km scripts (like the plane ``point`` of :func:`plane_point_km_to_m`):

    ``points`` = ``[[x, y(, z)], ...]`` or ``([[x, y(, z)], ...], "model")``
        model-local km, z = depth in km, positive down
    ``([[E, N(, z)], ...], "utm")``
        absolute UTM easting / northing in **km** (2026-11-26; before:
        metres), z in km
    ``([[lat, lon(, z)], ...], "latlon")``
        decimal degrees, **latitude first**, z in km
    ``([[lon, lat(, z)], ...], "lonlat")``
        decimal degrees, **longitude first**, z in km

    ``max_dist`` and ``z_range`` of an entry are km. ``style``, ``label`` and
    ``kinds`` pass through. The result carries every ``points`` as a
    CRS-tagged ``(array, crs)`` in metres (UTM / geographic coordinates are
    converted by ``plot_model_slices`` itself, which knows the UTM zone and
    the model origin). A bare ``points`` value instead of an entry dict is
    accepted as shorthand. ``None`` / ``{}`` -> ``None``. The input is not
    modified.

    Added 2026-11-11, Claude Sonnet 5.5 (Anthropic).
    """
    if not polylines:
        return None
    if not isinstance(polylines, dict):
        raise TypeError(
            f"polylines must be a dict {{name: entry}}, got "
            f"{type(polylines).__name__}.")
    out = {}
    for name, ent in polylines.items():
        ent = dict(ent) if isinstance(ent, dict) else {"points": ent}
        if "points" not in ent:
            raise ValueError(f"polylines[{name!r}]: key 'points' is missing.")
        raw, crs = ent["points"], "model"
        if (isinstance(raw, (list, tuple)) and len(raw) == 2
                and isinstance(raw[1], str)):
            raw, crs = raw
        crs = str(crs).strip().lower()
        if crs not in ("model", "utm") + _GEO_TAGS:
            raise ValueError(
                f"polylines[{name!r}]: unknown CRS tag {crs!r}; choose "
                "'model', 'utm', 'latlon' or 'lonlat'.")
        try:
            arr = np.array(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"polylines[{name!r}]: points are not numeric: {exc}") from exc
        if arr.ndim != 2 or arr.shape[1] not in (2, 3):
            raise ValueError(
                f"polylines[{name!r}]: points must be an (n, 2) or (n, 3) "
                f"array, got shape {arr.shape}.")
        tag = f"polylines[{name!r}]"
        if arr.size and crs == "model":
            check_km(np.nanmax(np.abs(arr[:, :2])), name=tag)
        elif arr.size and crs == "utm":
            utm_km_to_m(np.nanmax(np.abs(arr[:, 0])),
                        np.nanmax(np.abs(arr[:, 1])), name=tag)
        if crs in ("model", "utm"):
            arr[:, :2] *= 1000.0          # km -> m; degrees stay
        if arr.shape[1] == 3:
            if arr.size:
                check_km(np.nanmax(np.abs(arr[:, 2])), name=f"{tag} depth")
            arr[:, 2] *= 1000.0           # depth km -> m for every CRS
        ent["points"] = (arr, crs)
        if ent.get("max_dist") is not None:
            ent["max_dist"] = km_to_m(ent["max_dist"], name=f"{tag} max_dist")
        if ent.get("z_range") is not None:
            ent["z_range"] = lim_km_to_m(ent["z_range"], name=f"{tag} z_range")
        out[name] = ent
    return out


def markers_km_to_m(markers):
    """Convert a MOD_MAP_MARKERS list (km) to the metre list of plot_model_slices.

    ``markers`` is the list of entries described for the ``map_markers``
    parameter of ``femtic_viz.plot_model_slices`` (``latlon`` = [lat, lon]
    or ``lonlat`` = [lon, lat] in degrees, ``marker``, ``color``, ``ms``, ``name``, ``kinds``, other
    Matplotlib ``Line2D`` keywords, ``is_model_centre``), with the lengths of
    the km scripts: ``depth`` (positive down), ``depth_err`` (the +- of the
    depth bar) and ``max_dist`` (distance from a section) are km here, metres
    in ``plot_model_slices``. Everything else passes through unchanged. A
    list of entries is returned (``[]`` for ``None`` / ``[]``); the input is
    not modified. ``TypeError`` for a non-dict entry or a non-sequence.

    Example (Epagny 1996, 2 +- 1 km deep)::

        markers_km_to_m([dict(latlon=[45.9383, 6.0883], marker="*",
                              depth=2.0, depth_err=1.0)])
        # -> depth=2000.0, depth_err=1000.0

    Added 2026-11-15, Claude Sonnet 5.5 (Anthropic).
    """
    if not markers:
        return []
    if isinstance(markers, dict) or not isinstance(markers, (list, tuple)):
        raise TypeError(
            "markers must be a list of dicts, got "
            f"{type(markers).__name__}.")
    out = []
    for i, ent in enumerate(markers):
        if not isinstance(ent, dict):
            raise TypeError(
                f"markers[{i}]: expected a dict, got {type(ent).__name__}.")
        ent = dict(ent)
        for key in ("depth", "depth_err", "max_dist"):
            if ent.get(key) is not None:
                ent[key] = km_to_m(ent[key], name=f"markers[{i}] {key}")
        out.append(ent)
    return out


def parse_alpha_source(expr: str):
    """Parse MOD_ALPHA_SOURCE ("name op value") -> (name, op, value).

    Only a single comparison is allowed; nothing is evaluated. Kept for
    existing callers; the plot scripts use parse_alpha_expression(), which
    also takes several comparisons combined by and / or (2026-12-04 (b)).
    """
    m = _ALPHA_EXPR_RE.match(expr)
    if m is None:
        raise ValueError(
            f"MOD_ALPHA_SOURCE={expr!r}: expected '<name> <op> <value>' "
            f"with op one of > >= < <=, e.g. 'sens_median > -3.'"
        )
    return m.group(1), m.group(2), float(m.group(3))


def alpha_from_condition(
    arr, op: str, thr: float, mode: str, width: float
) -> np.ndarray:
    """Per-free-parameter alpha in [0, 1] from a single comparison.

    Cells satisfying ``arr <op> thr`` get alpha 1. Failing cells get 0
    ("blank") or fade linearly with distance beyond the threshold, reaching
    0 at ``width`` ("fade"). NaN values always get 0.
    """
    arr = np.asarray(arr, dtype=float)
    with np.errstate(invalid="ignore"):
        if op == ">":
            keep, dist = arr > thr, thr - arr
        elif op == ">=":
            keep, dist = arr >= thr, thr - arr
        elif op == "<":
            keep, dist = arr < thr, arr - thr
        else:  # "<="
            keep, dist = arr <= thr, arr - thr
    if mode == "blank":
        alpha = keep.astype(float)
    elif mode == "fade":
        if width <= 0.0:
            raise ValueError("MOD_ALPHA_FADE_WIDTH must be > 0 for 'fade'.")
        alpha = np.where(keep, 1.0, np.clip(1.0 - dist / width, 0.0, 1.0))
    else:
        raise ValueError(
            f"MOD_ALPHA_MODE must be 'blank' or 'fade', got {mode!r}"
        )
    alpha[~np.isfinite(arr)] = 0.0
    return alpha


#: Tokens of an MOD_ALPHA_SOURCE expression (parse_alpha_expression).
_ALPHA_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    r"|(?P<op>>=|<=|>|<)"
    r"|(?P<lp>\()|(?P<rp>\))"
    r"|(?P<and>&&|&)|(?P<or>\|\||\|)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r")"
)

_ALPHA_SYNTAX_HELP = (
    "expected comparisons '<name> <op> <value>' (op one of > >= < <=) "
    "combined with 'and' / 'or' ('and' binds tighter; use parentheses), "
    "e.g. 'sens_median > -3. and err < 0.2'"
)


def _alpha_tokens(expr: str):
    """Tokens (kind, text, position) of an alpha expression; ValueError if
    a piece of the text is none of name, number, operator, and / or, ( )."""
    toks, pos, n = [], 0, len(expr)
    while pos < n and expr[pos:].strip():
        m = _ALPHA_TOKEN_RE.match(expr, pos)
        if m is None or m.end() == pos:
            at = pos + len(expr[pos:]) - len(expr[pos:].lstrip())
            raise ValueError(
                f"MOD_ALPHA_SOURCE={expr!r}: cannot read {expr[at:at + 12]!r} "
                f"at position {at}; {_ALPHA_SYNTAX_HELP}"
            )
        kind = m.lastgroup
        text = m.group(kind)
        if kind == "name" and text.lower() in ("and", "or"):
            kind = text.lower()
        toks.append((kind, text, m.start(kind)))
        pos = m.end()
    return toks


def parse_alpha_expression(expr: str):
    """Parse MOD_ALPHA_SOURCE: comparisons combined by and / or -> tree.

    Grammar (nothing is evaluated)::

        expr   := term   ("or"  term)*
        term   := factor ("and" factor)*
        factor := "(" expr ")" | NAME OP NUMBER          OP: > >= < <=

    ``and`` binds tighter than ``or``; ``&`` / ``&&`` and ``|`` / ``||`` are
    accepted for ``and`` / ``or``, in any case. A single comparison
    ("sens_median > -3.") is the old syntax and gives the same condition as
    parse_alpha_source().

    Returns
    -------
    tree : tuple
        ``("cmp", name, op, value)`` for a comparison, ``("and", (t1, t2,
        ...))`` or ``("or", (t1, t2, ...))`` for combined ones (same-kind
        nodes are merged, so ``a and (b and c)`` is one three-part "and").

    Raises
    ------
    ValueError
        Anything that is not in the grammar, with the position.

    Added 2026-12-04, Claude Sonnet 5.5 (Anthropic).
    """
    if not isinstance(expr, str):
        raise TypeError(
            f"MOD_ALPHA_SOURCE must be a string, got {type(expr).__name__}."
        )
    toks = _alpha_tokens(expr)
    if not toks:
        raise ValueError(f"MOD_ALPHA_SOURCE={expr!r}: empty; {_ALPHA_SYNTAX_HELP}")
    i = [0]  # index of the next token

    def fail(what):
        k = i[0]
        if k < len(toks):
            where = f"at {toks[k][1]!r} (position {toks[k][2]})"
        else:
            where = "at the end"
        raise ValueError(
            f"MOD_ALPHA_SOURCE={expr!r}: {what} {where}; {_ALPHA_SYNTAX_HELP}"
        )

    def take(kind):
        if i[0] < len(toks) and toks[i[0]][0] == kind:
            i[0] += 1
            return toks[i[0] - 1][1]
        return None

    def join(kind, parts):
        flat = []
        for t in parts:
            flat.extend(t[1] if t[0] == kind else (t,))
        return parts[0] if len(flat) == 1 else (kind, tuple(flat))

    def p_factor():
        if take("lp") is not None:
            t = p_expr()
            if take("rp") is None:
                fail("expected ')'")
            return t
        name = take("name")
        if name is None:
            fail("expected a statistic name or '('")
        op = take("op")
        if op is None:
            fail(f"expected one of > >= < <= after '{name}'")
        num = take("num")
        if num is None:
            fail(f"expected a number after '{name} {op}'")
        return ("cmp", name, op, float(num))

    def p_term():
        parts = [p_factor()]
        while take("and") is not None:
            parts.append(p_factor())
        return join("and", parts)

    def p_expr():
        parts = [p_term()]
        while take("or") is not None:
            parts.append(p_term())
        return join("or", parts)

    tree = p_expr()
    if i[0] != len(toks):
        fail("unexpected text")
    return tree


def alpha_expression_names(tree) -> list:
    """Statistic names of an alpha expression tree, once each, in the order
    in which they first appear (``["sens_median", "err"]`` for
    ``"sens_median > -3. and err < 0.2"``)."""
    if tree[0] == "cmp":
        return [tree[1]]
    names: list = []
    for sub in tree[1]:
        for nm in alpha_expression_names(sub):
            if nm not in names:
                names.append(nm)
    return names


def format_alpha_expression(tree, rename=None) -> str:
    """Text of an alpha expression tree, e.g. for a printed summary.

    `rename` maps the names as written to the keys that were used
    ({"sens_median": "sens_median_vn"}); parentheses only where an "or"
    sits inside an "and" or the other way round."""
    rename = rename or {}

    def fmt(t, parent):
        if t[0] == "cmp":
            return f"{rename.get(t[1], t[1])} {t[2]} {t[3]:g}"
        word = f" {t[0]} "
        txt = word.join(fmt(sub, t[0]) for sub in t[1])
        return f"({txt})" if parent not in (None, t[0]) else txt

    return fmt(tree, None)


def _alpha_fade_width(width, name: str) -> float:
    """Fade width of the statistic `name`: `width` is a number (all names)
    or a dict {name: width, "default": width} (names as written in the
    expression)."""
    if isinstance(width, dict):
        if name in width:
            return float(width[name])
        if "default" in width:
            return float(width["default"])
        raise ValueError(
            f"MOD_ALPHA_FADE_WIDTH has no entry for '{name}' and no "
            f"'default' (entries: {sorted(width)})."
        )
    return float(width)


def alpha_from_expression(tree, arrays, mode: str, width) -> np.ndarray:
    """Per-free-parameter alpha in [0, 1] from an alpha expression tree.

    Every comparison gives its own alpha as alpha_from_condition() does
    (1 where it holds; where it fails 0 for "blank", or a linear fade
    reaching 0 at its `width` beyond the threshold for "fade"; NaN -> 0).
    The comparisons are combined with the usual fuzzy rule: "and" = the
    smaller alpha, "or" = the larger. For "blank" (alphas 0 / 1) that is
    exactly the logical and / or. A cell that is NaN in one statistic is
    still shown by an "or" if the other comparison holds.

    Parameters
    ----------
    tree : tuple
        From parse_alpha_expression().
    arrays : dict
        Statistic values per name of the expression, e.g.
        ``{"sens_median": vec1, "err": vec2}`` (same length).
    mode : {"blank", "fade"}
    width : float | dict
        MOD_ALPHA_FADE_WIDTH. A number applies to every comparison; a dict
        {name: width, "default": width} gives one per statistic (needed when
        the statistics have different units; names as written in the
        expression). Used for "fade" only.

    Returns
    -------
    numpy.ndarray
        For a single comparison identical to alpha_from_condition().

    Added 2026-12-04, Claude Sonnet 5.5 (Anthropic).
    """
    if tree[0] == "cmp":
        _, name, op, thr = tree
        if name not in arrays:
            raise KeyError(
                f"alpha expression: no values for '{name}' "
                f"(given: {sorted(arrays)})."
            )
        w = _alpha_fade_width(width, name) if mode == "fade" else 0.0
        return alpha_from_condition(arrays[name], op, thr, mode, w)
    if tree[0] not in ("and", "or"):
        raise ValueError(f"alpha expression: unknown node {tree[0]!r}.")
    parts = [alpha_from_expression(t, arrays, mode, width) for t in tree[1]]
    if any(a.shape != parts[0].shape for a in parts[1:]):
        raise ValueError(
            "alpha expression: the statistics have different lengths "
            f"({sorted({a.shape for a in parts})})."
        )
    comb = np.minimum if tree[0] == "and" else np.maximum
    return comb.reduce(parts)


def write_alpha_block(
    alpha: np.ndarray, template: str, path: str, ocean=None, out: bool = True
) -> None:
    """Write per-free-parameter alpha so the file's RAW values equal alpha.

    insert_model() writes 10**v, and plot_model_slices reads alpha
    files as raw region values -- so v = log10(alpha) (alpha = 0 -> raw 0).
    Air/ocean are written as 1.0 (they are drawn separately anyway).
    """
    with np.errstate(divide="ignore"):
        v = np.where(alpha > 0.0, np.log10(np.maximum(alpha, 1e-300)), -np.inf)
    insert_model(
        template=template,
        model=v,
        model_file=path,
        ocean=ocean,
        air_rho=1.0,
        ocean_rho=1.0,
        out=out,
    )


#: Sensitivity kinds of femtic_ens_post.py (SENS_KIND) -> the suffix that the
#: keys of a kind carry in the results file when SENS_KIND = "both" ("_cum":
#: raw = cumulative sum|J|, "_vn": volume_normalised). With a single kind the
#: keys have no suffix.
SENS_KIND_SUFFIX = {"raw": "_cum", "volume_normalised": "_vn"}

#: Accepted spellings of a kind -> the name used in the file.
SENS_KIND_SPELLING = {"volume_normalized": "volume_normalised"}

#: The kind that kind="auto" takes from a file with both kinds (the default
#: SENS_KIND of femtic_ens_post.py).
SENS_KIND_DEFAULT_BOTH = "volume_normalised"


def normalise_sens_kind(kind):
    """Canonical sensitivity kind: "auto", "raw" or "volume_normalised".

    None means "auto"; "volume_normalized" is accepted as a spelling of
    "volume_normalised". Raises ValueError for anything else.

    Author: Claude Sonnet 5.5 (Anthropic), 2026-11-15.
    """
    k = "auto" if kind is None else str(kind).strip().lower()
    k = SENS_KIND_SPELLING.get(k, k)
    if k not in ("auto", "raw", "volume_normalised"):
        raise ValueError(
            f"sensitivity kind must be 'auto', 'raw' or 'volume_normalised' "
            f"('volume_normalized' is accepted too), got {kind!r}"
        )
    return k


def strip_sens_suffix(key):
    """``"sens_mean_vn"`` -> ``"sens_mean"``; other keys unchanged.

    Removes the kind suffix (see SENS_KIND_SUFFIX) of a sensitivity key, e.g.
    to find the plot style that is set for the plain name.
    """
    if str(key).startswith("sens_"):
        for sfx in SENS_KIND_SUFFIX.values():
            if key.endswith(sfx):
                return key[: -len(sfx)]
    return key


#: Names of the sensitivity statistics of femtic_ens_post.py (since
#: 2026-11-15 (c)): each divided by its own max, log10; sens_cv is linear.
SENS_STAT_NAMES = ("mean", "median", "min", "max", "std", "cv")

_SENS_LEGACY_RE = re.compile(
    r"^(sens_(?:mean|median|min|max|std|cv))_(an|na)((?:_cum|_vn)?)$"
)


def _resolve_sens_core(name, avail, kinds, suffixes, kind):
    """resolve_sens_stat() without the legacy-name handling."""
    if name in avail:
        if not kinds:
            if kind == "auto":
                return name, ""
            return name, (
                f"'{name}': the file does not record which sensitivity kind "
                f"it holds (written before 2026-11-15); used as it is."
            )
        if len(kinds) == 1 and kind not in ("auto", kinds[0]):
            return None, (
                f"the results file holds only the '{kinds[0]}' sensitivity "
                f"but the kind asked for is '{kind}'"
            )
        return name, ""
    if len(kinds) > 1:
        sfx_of = (
            dict(zip(kinds, suffixes))
            if suffixes and len(suffixes) == len(kinds)
            else SENS_KIND_SUFFIX
        )
        eff = SENS_KIND_DEFAULT_BOTH if kind == "auto" else kind
        key = name + sfx_of.get(eff, "")
        if key in avail:
            return key, ""
    return None, ""


def resolve_sens_stat(name, available, *, stored_kinds=None,
                      stored_suffixes=None, kind="auto"):
    """Key of the statistic that a panel / blanking name stands for.

    A results file of femtic_ens_post.py holds one sensitivity kind under
    plain keys (``sens_mean``, ``sens_median``, ``sens_cv``, ...) or, written
    with SENS_KIND = "both", both kinds under suffixed keys
    (``sens_mean_cum`` = raw, ``sens_mean_vn`` = volume_normalised). This
    turns the name a user writes (MOD_STATS_WHAT entry, name in
    MOD_ALPHA_SOURCE) into the key that exists, according to the wanted
    `kind`.

    Rules:

    - A name that is not a ``sens_*`` name is returned as it is if available.
    - A name that is itself available is used as it is -- an explicit
      suffixed name of a "both" file always wins over `kind`. A plain name of
      a file with ONE kind is checked against `kind`: other than "auto" and
      other than the stored kind -> not resolved (a raw map must not be
      drawn when the volume-normalised one was asked for). A file that does
      not say which kind it holds (older than 2026-11-15) is used as it is.
    - A plain name that is not available but exists with a suffix (file with
      both kinds) takes the suffix of `kind`; "auto" means
      SENS_KIND_DEFAULT_BOTH.
    - Names of the two normalisations that femtic_ens_post.py dropped on
      2026-11-15 (c) -- ``sens_<stat>_an`` / ``sens_<stat>_na`` (optionally
      + ``_cum`` / ``_vn``): "_an" is read as the plain statistic of a file
      written since, with a note (the nearest equivalent; each statistic is
      now divided by its own max); "_na" has no equivalent: None, with a
      note. The other way round, a plain ``sens_<stat>`` that an OLD file
      lacks is read from its ``_an`` key, with a note.

    Parameters
    ----------
    name : str
    available : iterable of str
        Keys of the statistic map (``ensemble_stat_map``).
    stored_kinds, stored_suffixes : list of str | None
        ``res["sens_kinds"]`` / ``res["sens_suffixes"]`` of
        read_ensemble_results() (None for older files).
    kind : {"auto", "raw", "volume_normalised"}
        ("volume_normalized" accepted.)

    Returns
    -------
    (key, note) : key is None if nothing fits; note is "" or a short text
        saying why nothing fits / what was substituted. Choosing the kind
        gives no note.

    Author: Claude Sonnet 5.5 (Anthropic), 2026-11-15; legacy names (c).
    """
    kind = normalise_sens_kind(kind)
    avail = set(available)
    if not str(name).startswith("sens_"):
        return (name if name in avail else None), ""
    kinds = list(stored_kinds or [])
    key, note = _resolve_sens_core(name, avail, kinds, stored_suffixes, kind)
    if key is not None or note:
        return key, note
    m = _SENS_LEGACY_RE.match(name)
    if m is not None:  # an old name asked of a file written since (c)
        base = m.group(1) + m.group(3)
        if m.group(2) == "na":
            return None, (
                f"'{name}' is not stored any more (the per-member "
                f"normalisation was dropped on 2026-11-15 (c)); use '{base}'"
            )
        key, note = _resolve_sens_core(base, avail, kinds, stored_suffixes, kind)
        if key is not None:
            return key, (
                f"'{name}' no longer exists (2026-11-15 (c)); '{key}' used: "
                f"the same statistic, divided by its own max"
            )
        return None, note
    # a new name asked of an OLD file: its "_an" key is the nearest one
    key, note = _resolve_sens_core(name + "_an", avail, kinds, stored_suffixes, kind)
    if key is not None:
        return key, (
            f"'{name}' not in the results file (written before 2026-11-15 "
            f"(c)); its nearest equivalent '{key}' is used (there all _an "
            f"statistics were divided by the max of the mean)"
        )
    return None, note


def read_ensemble_results(path, prefix=None, *, percentiles=None, out=True):
    """Read the results .npz written by femtic_ens_post.py.

    Everything the plotting scripts need is rebuilt from the file; nothing is
    recomputed except ``avg / var / err / med / mad / prc``, which are derived
    from the stored members if the file lacks them.

    Parameters
    ----------
    path : str
        Results .npz.
    prefix : str | None
        Key prefix inside the file (femtic_ens_post.py's ENSEMBLE_PREFIX).
        If the file holds no ``<prefix>_ens`` but exactly one other ensemble,
        that one is used.
    percentiles : sequence | None
        Percentile levels assumed when the file does not store
        ``<prefix>_prc_levels`` (default DEFAULT_PERCENTILES); stored levels
        always win.
    out : bool
        Print a short report.

    Returns
    -------
    dict with
        prefix, path
        ens (n_members, n_free)        log10(rho) of the ensemble's models
        pert (n_members, n_free)|None  perturbed models of the same members
        initial (n_members, n_free)|None  initial (starting) models of the same
                                        members, row for row as ``ens``
                                        (ENS_MODEL_SOURCE with "initial" of
                                        femtic_ens_post.py of 2026-12-04)
        reference (n_free,)|None       the unperturbed reference model
                                        (ENS_MODEL_SOURCE with "reference")
        model_source                   "converged" | "perturbed" | "initial"
        stored_models list[str]        the kinds of model the file holds:
                                        the one of ``ens`` first, then
                                        "perturbed", "initial", "reference"
                                        as present (derived from the arrays
                                        of the file)
        avg, var, err, med, mad (n_free,) ; prc (n_prc, n_free) ; prc_levels
        qdiff {key: (n_free,)} ; var_boot, err_boot, var_boot_se | None
        qiter0 {key: (n_free,)}        the iter0 spreads "qdiff0_<lo>_<hi>"
                                        and the ratios "qratio_<lo>_<hi>" =
                                        qdiff / qdiff0 (iterX over iter0,
                                        X = the best-nRMS iteration of each
                                        member) of femtic_ens_post.py of
                                        2026-11-22; {} for older files
        qiter0_info str | None          how they were made (text)
        sens {suffix: (n_free,)} ; simrc_coef, simrc_corr | None
        diff_prior, prior (n_free,) | None  model(ens) - model(prior) and
                                        model(prior), log10(rho), signed
                                        (femtic_ens_post.py of 2026-11-15 (d);
                                        None for older files)
        diff_prior_info [stat, source kind, text] | None  how they were made:
                                        "mean" | "median" of the ensemble;
                                        "reference" | "perturbed" prior
        sens_kinds, sens_suffixes  lists | None: the sensitivity kinds the
                                        ``sens`` keys hold ("raw" and/or
                                        "volume_normalised") and the key
                                        suffix of each ("" for a single
                                        kind, "_cum" / "_vn" for "both");
                                        None for files from before
                                        2026-11-15 (see resolve_sens_stat)
        sens_ranges  {kind: {stat: (min, max)}} | None: the native
                                        [min, max] over the free blocks of
                                        the ensemble mean / median / min /
                                        max / std of each kind; the max is
                                        what the stored sens key of that
                                        statistic was divided by (native
                                        value = 10**key * max). None for
                                        files from before 2026-11-15 (c)
        model_list [[block file, iteration, nRMS], ...] (rows of ``ens``)
        best_index, best_member, best_file, best_iter, best_nrms
        nrms_table [(member, iter, nRMS, status), ...] | None (older files)
        nrms_max float | None
        perturbed_file str | None       name of the perturbed reference file inside
                                        the member directories ("both"/"perturbed")
        initial_file str | None         name of the initial model file inside the
                                        member directories
        reference_file str | None       block file the reference model was read from
        subsample dict | None           random draw: idx (rows of the accepted
                                        members), n_accepted, seed (None = unseeded)

    Raises
    ------
    FileNotFoundError, KeyError, ValueError
        When the file is missing, holds no ensemble or is inconsistent.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"results file not found: {path}")
    try:
        z = np.load(path, allow_pickle=False)
    except (ValueError, OSError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    try:
        keys = set(z.files)
        pk = prefix
        if pk is None or f"{pk}_ens" not in keys:
            cand = sorted(
                k[: -len("_ens")]
                for k in keys
                if k.endswith("_ens") and f"{k[: -len('_ens')]}_avg" in keys
            )
            if len(cand) == 1:
                if out and pk is not None:
                    print(
                        f"  results: no '{pk}_ens' in the file; using its "
                        f"only ensemble, prefix '{cand[0]}'."
                    )
                pk = cand[0]
            else:
                raise KeyError(
                    f"no '{pk}_ens' in {path}. Ensemble prefixes found: "
                    f"{cand if cand else 'none'} -- set ENSEMBLE_PREFIX to "
                    f"one of them."
                )

        def _arr(name):
            return np.asarray(z[f"{pk}_{name}"], dtype=float)

        def _get(name, recompute):
            if f"{pk}_{name}" in keys:
                return _arr(name)
            if out:
                print(f"  results: '{pk}_{name}' not in the file - recomputed.")
            return recompute()

        ens = _arr("ens")  # (n_members, n_free)
        n_members = int(ens.shape[0])
        if n_members == 0:
            raise ValueError("the file holds no ensemble members.")
        model_source = (
            str(z[f"{pk}_model_source"]) if f"{pk}_model_source" in keys
            else "converged"
        )

        pert = None
        if f"{pk}_ens_perturbed" in keys:
            pert = _arr("ens_perturbed")
            if pert.shape != ens.shape:
                if out:
                    print(
                        f"  results: '{pk}_ens_perturbed' has shape "
                        f"{pert.shape}, the ensemble {ens.shape} - ignored."
                    )
                pert = None
        initial = None
        if f"{pk}_ens_initial" in keys:
            initial = _arr("ens_initial")
            if initial.shape != ens.shape:
                if out:
                    print(
                        f"  results: '{pk}_ens_initial' has shape "
                        f"{initial.shape}, the ensemble {ens.shape} - ignored."
                    )
                initial = None
        reference = None
        if f"{pk}_reference" in keys:
            reference = _arr("reference")
            if reference.shape != (ens.shape[1],):
                if out:
                    print(
                        f"  results: '{pk}_reference' has shape "
                        f"{reference.shape}, expected ({ens.shape[1]},) - "
                        f"ignored."
                    )
                reference = None

        avg = _get("avg", lambda: np.mean(ens, axis=0))
        var = _get("var", lambda: np.var(ens, axis=0))
        err = _get("err", lambda: np.sqrt(np.var(ens, axis=0)))
        med = _get("med", lambda: np.median(ens, axis=0))
        mad = _get(
            "mad",
            lambda: np.median(
                np.abs(ens - np.median(ens, axis=0)[np.newaxis, :]), axis=0
            ),
        )
        if f"{pk}_prc_levels" in keys:
            levels = [float(v) for v in np.asarray(z[f"{pk}_prc_levels"]).ravel()]
            if (
                out
                and percentiles is not None
                and levels != [float(v) for v in percentiles]
            ):
                print(
                    f"  results: using the stored percentile levels {levels} "
                    f"instead of {list(percentiles)}."
                )
        else:
            levels = [float(v) for v in (percentiles or DEFAULT_PERCENTILES)]
        prc = _get("prc", lambda: np.percentile(ens, levels, axis=0))
        if prc.shape[0] != len(levels):
            raise ValueError(
                f"'{pk}_prc' has {prc.shape[0]} rows but there are "
                f"{len(levels)} percentile levels - inconsistent file."
            )

        qdiff = {}
        pre = f"{pk}_qdiff_"
        for k in sorted(keys):
            if k.startswith(pre):
                qdiff[k[len(pk) + 1 :]] = np.asarray(z[k], dtype=float)
        qiter0 = {}  # iter0 spreads and the ratio iterX / iter0 (2026-11-22)
        for pre in (f"{pk}_qdiff0_", f"{pk}_qratio_"):
            for k in sorted(keys):
                if k.startswith(pre) and k != f"{pk}_qratio_info":
                    _qv = np.asarray(z[k], dtype=float)
                    if _qv.shape == (ens.shape[1],):
                        qiter0[k[len(pk) + 1 :]] = _qv
                    elif out:
                        print(
                            f"  results: '{k}' has shape {_qv.shape}, "
                            f"expected ({ens.shape[1]},) - ignored."
                        )
        qiter0_info = (
            str(np.asarray(z[f"{pk}_qratio_info"]).ravel()[0])
            if f"{pk}_qratio_info" in keys and qiter0 else None
        )
        var_boot = err_boot = var_boot_se = None
        if f"{pk}_var_boot" in keys:
            var_boot = _arr("var_boot")
            err_boot = (
                _arr("err_boot") if f"{pk}_err_boot" in keys
                else np.sqrt(var_boot)
            )
            if f"{pk}_var_boot_se" in keys:
                var_boot_se = _arr("var_boot_se")
        sens = {}
        pre = f"{pk}_sens_"
        for k in sorted(keys):
            if k.startswith(pre):
                sens[k[len(pre) :]] = np.asarray(z[k], dtype=float)
        # which sensitivity kind(s) the sens keys hold (files from 2026-11-15)
        sens_kinds = sens_suffixes = None
        if f"{pk}_sensitivity_kinds" in keys:
            sens_kinds = [
                str(v) for v in np.asarray(z[f"{pk}_sensitivity_kinds"]).ravel()
            ]
            if f"{pk}_sensitivity_key_suffixes" in keys:
                sens_suffixes = [
                    str(v)
                    for v in np.asarray(z[f"{pk}_sensitivity_key_suffixes"]).ravel()
                ]
        # native ranges behind the max-normalised sens keys (files from
        # 2026-11-15 (c)): kind -> {stat: (min, max)}; None for older files
        sens_ranges = None
        if sens_kinds and f"{pk}_sensitivity_native_range" in keys:
            _nr = np.asarray(z[f"{pk}_sensitivity_native_range"], dtype=float)
            _st = [
                str(v) for v in np.asarray(z[f"{pk}_sensitivity_range_stats"]).ravel()
            ]
            sens_ranges = {
                _kd: {
                    _s: (float(_nr[_i, _j, 0]), float(_nr[_i, _j, 1]))
                    for _j, _s in enumerate(_st)
                }
                for _i, _kd in enumerate(sens_kinds)
            }
        simrc_coef = simrc_corr = None
        if f"{pk}_simrc_coef" in keys and f"{pk}_simrc_corr" in keys:
            simrc_coef, simrc_corr = _arr("simrc_coef"), _arr("simrc_corr")
        # difference to the prior model (files from 2026-11-15 (d))
        diff_prior = prior = diff_prior_info = None
        if f"{pk}_diff_prior" in keys:
            _dp = _arr("diff_prior")
            if _dp.shape == (ens.shape[1],):
                diff_prior = _dp
                if f"{pk}_prior" in keys and _arr("prior").shape == _dp.shape:
                    prior = _arr("prior")
                if f"{pk}_diff_prior_info" in keys:
                    diff_prior_info = [
                        str(v)
                        for v in np.asarray(z[f"{pk}_diff_prior_info"]).ravel()
                    ]
            elif out:
                print(
                    f"  results: '{pk}_diff_prior' has shape {_dp.shape}, "
                    f"expected ({ens.shape[1]},) - ignored."
                )

        # [block file, best iteration, nRMS] per row of ``ens`` (stored as a
        # string array: mixed-type lists are saved that way)
        if f"{pk}_model_list" not in keys:
            raise KeyError(f"'{pk}_model_list' missing from {path}.")
        model_list = [
            [str(r[0]), int(float(r[1])), float(r[2])]
            for r in np.asarray(z[f"{pk}_model_list"]).reshape(-1, 3)
        ]
        if len(model_list) != n_members:
            raise ValueError(
                f"model_list has {len(model_list)} entries but the ensemble "
                f"matrix has {n_members} rows - inconsistent file."
            )
        bi = min(range(len(model_list)), key=lambda i: model_list[i][2])
        best_file = (
            str(z[f"{pk}_best_file"]) if f"{pk}_best_file" in keys
            else model_list[bi][0]
        )
        best_member = (
            str(z[f"{pk}_best_member"]) if f"{pk}_best_member" in keys
            else os.path.basename(os.path.dirname(model_list[bi][0]))
        )
        if f"{pk}_best" in keys:
            sb = _arr("best")
            if sb.shape != ens[bi].shape or not np.allclose(sb, ens[bi]):
                print(
                    "  results: WARNING - stored best vector differs from "
                    "the lowest-nRMS row of the ensemble matrix."
                )

        nrms_table = None
        if f"{pk}_nrms_table" in keys:
            nrms_table = [
                (str(r[0]), int(float(r[1])), float(r[2]), str(r[3]))
                for r in np.asarray(z[f"{pk}_nrms_table"]).reshape(-1, 4)
            ]
        nrms_max = float(z[f"{pk}_nrms_max"]) if f"{pk}_nrms_max" in keys else None
        perturbed_file = (
            str(z[f"{pk}_perturbed_file_name"])
            if f"{pk}_perturbed_file_name" in keys
            else None
        )
        initial_file = (
            str(z[f"{pk}_initial_file_name"])
            if f"{pk}_initial_file_name" in keys
            else None
        )
        reference_file = (
            str(z[f"{pk}_reference_file_name"])
            if f"{pk}_reference_file_name" in keys
            else None
        )
        stored_models = [model_source]
        for _kd, _have in (("perturbed", pert is not None),
                           ("initial", initial is not None),
                           ("reference", reference is not None)):
            if _have and _kd not in stored_models:
                stored_models.append(_kd)
        subsample = None
        if f"{pk}_subsample_idx" in keys:
            _sd = int(z[f"{pk}_subsample_seed"]) if f"{pk}_subsample_seed" in keys else -1
            subsample = dict(
                idx=np.asarray(z[f"{pk}_subsample_idx"], dtype=int),
                n_accepted=(
                    int(z[f"{pk}_subsample_n_accepted"])
                    if f"{pk}_subsample_n_accepted" in keys
                    else None
                ),
                seed=None if _sd < 0 else _sd,
            )
    finally:
        z.close()

    if out:
        print(
            f"results: {path}\n"
            f"  prefix '{pk}', {n_members} members, {ens.shape[1]} free "
            f"parameters, {model_source} models"
            + (", perturbed models too" if pert is not None else "")
            + (", initial models too" if initial is not None else "")
            + (", reference model too" if reference is not None else "")
            + (
                f", random draw from {subsample['n_accepted']} accepted members"
                if subsample is not None
                else ""
            )
            + f"\n  best nRMS {model_list[bi][2]:.4f} ({best_member}, iter "
            f"{model_list[bi][1]})"
        )
    return dict(
        prefix=pk, path=path, ens=ens, pert=pert, model_source=model_source,
        initial=initial, reference=reference, stored_models=stored_models,
        initial_file=initial_file, reference_file=reference_file,
        avg=avg, var=var, err=err, med=med, mad=mad, prc=prc,
        prc_levels=levels, qdiff=qdiff, qiter0=qiter0, qiter0_info=qiter0_info,
        var_boot=var_boot,
        err_boot=err_boot, var_boot_se=var_boot_se, sens=sens,
        sens_kinds=sens_kinds, sens_suffixes=sens_suffixes,
        sens_ranges=sens_ranges,
        simrc_coef=simrc_coef, simrc_corr=simrc_corr,
        diff_prior=diff_prior, prior=prior, diff_prior_info=diff_prior_info,
        model_list=model_list,
        best_index=bi, best_member=best_member, best_file=best_file,
        best_iter=int(model_list[bi][1]), best_nrms=float(model_list[bi][2]),
        nrms_table=nrms_table, nrms_max=nrms_max,
        perturbed_file=perturbed_file, subsample=subsample,
    )


def ensemble_stat_map(res):
    """Plottable statistics of a read_ensemble_results() dict.

    Returns ``(stat_map, value_keys)``: ``stat_map[key] = (vector over the
    free parameters, description)`` for avg / var / err / med / mad, one
    ``p<level>`` key per percentile level, the qdiff_* spreads, the
    bootstrap statistics, ``sens_*``, ``simrc_*``, the iter0 spreads
    ``qdiff0_*`` and the ratios ``qratio_*`` (iterX / iter0), ``diff_prior`` (the signed
    log10 difference ensemble - prior model) and ``abs_diff_prior`` (its
    absolute value, made here) -- whatever the file holds.  ``value_keys``
    are the keys on the resistivity scale (log10(rho): avg, med and the
    percentiles), the ones that make sense as borehole lines.
    """
    stat = {
        "avg": (res["avg"], "mean"),
        "var": (res["var"], "variance"),
        "err": (res["err"], "error (std = sqrt(var))"),
        "med": (res["med"], "median"),
        "mad": (res["mad"], "MAD"),
    }
    value_keys = {"avg", "med"}
    for i, p in enumerate(res["prc_levels"]):
        key = "p" + f"{p:g}".replace(".", "_")
        stat[key] = (res["prc"][i], f"{p:g}th percentile")
        value_keys.add(key)
    for key, val in res["qdiff"].items():
        stat[key] = (val, f"|{key}| spread")
    for key, val in (res.get("qiter0") or {}).items():
        if key.startswith("qratio_"):
            stat[key] = (val, f"spread ratio iterX / iter0 ({key[len('qratio_'):]})")
        else:
            stat[key] = (val, f"|{key}| spread of the iter0 models")
    if res["var_boot"] is not None:
        stat["var_boot"] = (res["var_boot"], "bootstrap variance")
        stat["err_boot"] = (res["err_boot"], "bootstrap error (std)")
    _kind_of = {  # key suffix -> kind (files written with SENS_KIND = "both")
        sfx: kd for kd, sfx in SENS_KIND_SUFFIX.items()
    }
    for key, val in res["sens"].items():
        _kd = ""
        for _sfx, _name in _kind_of.items():
            if key.endswith(_sfx):
                _kd = f", {_name}"
                break
        stat[f"sens_{key}"] = (
            val,
            f"sensitivity {key} ({'linear' if key.startswith('cv') else 'log10'}{_kd})",
        )
    if res["simrc_corr"] is not None:
        stat["simrc_coef"] = (
            res["simrc_coef"], "log10 SimRC cumulative |regression coeff.|")
        stat["simrc_corr"] = (
            res["simrc_corr"], "log10 SimRC cumulative |correlation|")
    _dp = res.get("diff_prior")
    if _dp is not None:
        _info = res.get("diff_prior_info") or []
        _what = (f"{_info[0]}(ens) - prior ({_info[1]})" if len(_info) >= 2
                 else "model(ens) - model(prior)")
        stat["diff_prior"] = (_dp, f"log10 {_what}, signed")
        stat["abs_diff_prior"] = (np.abs(_dp), f"|log10 {_what}|")
    return stat, value_keys


#: Values of the setting ENS_MODEL_SOURCE of the plotting scripts that read a
#: results file (see select_ensemble_source).
ENS_MODEL_SOURCES = ("auto", "converged", "perturbed", "both")


def select_ensemble_source(res, source="auto", *, out=True):
    """Choose which models of a results file are drawn (ENS_MODEL_SOURCE).

    A results file of femtic_ens_post.py holds the converged models, or the
    perturbed models (written with ``ENS_MODEL_SOURCE = "perturbed"``), or the
    converged models with the perturbed ones of the same members in addition
    (``"both"``). This applies the setting of the same name of the plotting
    scripts to the dict ``res`` of read_ensemble_results():

    ``"auto"`` (also ``None``)
        ``res`` unchanged: whatever the file holds.
    ``"converged"``
        The converged models only; the perturbed models of a ``"both"`` file
        are left out (``res["pert"] = None``). A file with perturbed models
        only is an error.
    ``"perturbed"``
        The perturbed models only. A file written with ``"perturbed"`` is
        used as it is. For a ``"both"`` file the perturbed models become the
        ensemble (``res["ens"]``, ``res["model_source"] = "perturbed"``) and
        the statistics ``avg, var, err, med, mad, prc`` are recomputed from
        them; ``qdiff``, ``qiter0``, the bootstrap, ``sens``, SimRC and
        ``diff_prior`` statistics belong to the converged models and are
        dropped.
        ``res["source_swapped"]`` is True, so that a script can give its
        outputs another name. Rows keep
        the order of the members: ``model_list``, ``best_index`` and
        ``best_file`` still describe the converged inversions.
    ``"both"``
        The file must hold the converged and the perturbed models.

    Returns a new dict (``res`` is not changed). Raises ValueError for an
    unknown value, or when the file cannot give what is asked for; the
    message says how the file was made.
    """
    src = "auto" if source is None else str(source).strip().lower()
    if src not in ENS_MODEL_SOURCES:
        raise ValueError(
            f"ENS_MODEL_SOURCE={source!r}: use one of {list(ENS_MODEL_SOURCES)}."
        )
    held = str(res.get("model_source", "converged"))
    has_pert = res.get("pert") is not None
    path = res.get("path", "the results file")
    what = f"{held} models" + (" and perturbed models" if has_pert else "")
    if src == "auto":
        return res
    if src == "converged":
        if held != "converged":
            raise ValueError(
                f"ENS_MODEL_SOURCE = 'converged', but {path} holds {what} "
                f"only (femtic_ens_post.py ran with an ensemble of "
                f"'{held}' models). Use 'auto' or 'perturbed', or the "
                f"results file of the converged run."
            )
        if not has_pert:
            return res
        new = dict(res)
        new["pert"] = None
        new["stored_models"] = [
            k for k in res.get("stored_models", []) if k != "perturbed"
        ]
        if out:
            print("  ENS_MODEL_SOURCE = 'converged': the perturbed models of "
                  "the file are left out.")
        return new
    if src == "both":
        if held != "converged" or not has_pert:
            raise ValueError(
                f"ENS_MODEL_SOURCE = 'both' needs a results file written by "
                f"femtic_ens_post.py with ENS_MODEL_SOURCE = 'both'; {path} "
                f"holds {what}."
            )
        return res
    # src == "perturbed"
    if held == "perturbed":
        return res
    if not has_pert:
        raise ValueError(
            f"ENS_MODEL_SOURCE = 'perturbed', but {path} holds {what} only. "
            f"Run femtic_ens_post.py with ENS_MODEL_SOURCE = 'perturbed' or "
            f"'both'."
        )
    ens = np.asarray(res["pert"], dtype=float)
    levels = list(res["prc_levels"])
    var = np.var(ens, axis=0)
    med = np.median(ens, axis=0)
    new = dict(res)
    new.update(
        ens=ens,
        pert=None,
        model_source="perturbed",
        avg=np.mean(ens, axis=0),
        var=var,
        err=np.sqrt(var),
        med=med,
        mad=np.median(np.abs(ens - med[np.newaxis, :]), axis=0),
        prc=np.percentile(ens, levels, axis=0),
        qdiff={},
        qiter0={},
        qiter0_info=None,
        var_boot=None,
        err_boot=None,
        var_boot_se=None,
        sens={},
        simrc_coef=None,
        simrc_corr=None,
        diff_prior=None,
        prior=None,
        diff_prior_info=None,
        source_swapped=True,
        stored_models=["perturbed"] + [
            k for k in res.get("stored_models", ()) if k in ("initial", "reference")
        ],
    )
    if out:
        print("  ENS_MODEL_SOURCE = 'perturbed': the perturbed models of the "
              "file are drawn alone; their statistics are recomputed.")
    return new


def resolve_results_template(res, template=None, *, ocean=None):
    """Block file that supplies header / region structure for result panels.

    Default: the best member's own block file recorded in the results file.
    ``template`` overrides it, e.g. when the results were moved to another
    machine or the member directories are gone: any resistivity block file of
    this ensemble (same mesh, same free regions) will do -- the panels are
    drawn from the stored vectors, only its structure is used.

    Returns ``(template_path, from_vector)``; ``from_vector`` is True when the
    template is not the best member's own file, so the "best" panel has to be
    rebuilt from the stored best vector.

    Raises FileNotFoundError / ValueError when the file is missing or does not
    belong to this ensemble (other number of free regions).
    """
    best = res["model_list"][res["best_index"]][0]
    tpl = template if template else best
    if not os.path.isfile(tpl):
        raise FileNotFoundError(
            f"template block file not found: {tpl}\n"
            f"  The stored best-member file is {best}.\n"
            f"  Set TEMPLATE_BLOCK to any resistivity block file of this "
            f"ensemble (same mesh and regions)."
        )
    st = _read_resistivity_block_struct(tpl, ocean=ocean, out=False)
    n_free = int(np.asarray(st["free_idx"]).size)
    if n_free != res["ens"].shape[1]:
        raise ValueError(
            f"template {tpl} has {n_free} free regions but the ensemble has "
            f"{res['ens'].shape[1]} - it is not a block file of this ensemble."
        )
    return tpl, os.path.abspath(tpl) != os.path.abspath(best)


def write_nrms_table(path, rows):
    """Write the per-member best-nRMS table as CSV, sorted by nRMS.

    ``rows`` : [(member, best_iter, nrms, status), ...].
    """
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["member", "best_iter", "nrms", "status"])
        for r in sorted(rows, key=lambda r: r[2]):
            w.writerow([r[0], r[1], f"{r[2]:.6f}", r[3]])


def read_nrms_table(path):
    """Read a CSV written by write_nrms_table().

    Returns [(member, best_iter, nrms, status), ...].
    """
    import csv

    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                (r["member"], int(r["best_iter"]), float(r["nrms"]), r["status"])
            )
    return rows


def resolve_origin_and_sites(
    *,
    site_dat=None,
    site_names=None,
    site_number=None,
    observe_file=None,
    origin_e=None,
    origin_n=None,
    origin_lat=None,
    origin_lon=None,
    zone_override=None,
    origin_method="box",
    plot_sites=True,
):
    """Estimate UTM origin from a site list; collect site model-local coords.

    Mirrors the origin-resolution block in femtic_gst_prep.py /
    femtic_rto_prep.py so all scripts behave identically, including the
    observe.dat / site_number fallback when site_dat is absent.

    Parameters (the MOD_* settings of the calling script)
    ----------
    site_dat, site_names, site_number : MOD_SITE_DAT / _NAMES / _NUMBER
    observe_file : observe.dat used for the site_number fallback
    origin_e, origin_n, origin_lat, origin_lon : UTM origin in METRES (this
        function and its results are metres) and decimal degrees; the scripts
        give MOD_UTM_ORIGIN_E / _N in km and convert them with utm_km_to_m()
    zone_override : MOD_UTM_ZONE_OVERRIDE
    origin_method : MOD_ORIGIN_METHOD ("box" | "average" | None)
    plot_sites : True if any site overlay is wanted (MOD_PLOT_SITES_MAPS or
        MOD_PLOT_SITES_SLICES); sites are only collected then

    Returns
    -------
    utm_e, utm_n, utm_lat, utm_lon : float | None
    utm_zone, utm_northern : str | None, bool | None
    site_xys : list of (name, x_m, y_m, elev)
    obs_coords_only : bool
        True if site_xys was populated from observe.dat / MOD_SITE_NUMBER
        rather than MOD_SITE_DAT.
    """
    utl = _utl()
    _e = origin_e
    _n = origin_n
    _lat = origin_lat
    _lon = origin_lon
    _zone, _north = None, None

    if (
        origin_method is not None
        and site_dat
        and os.path.isfile(site_dat)
    ):
        _sdat = read_site_dat(site_dat)
        if _sdat:
            _Es = np.array([d["easting"] for d in _sdat])
            _Ns = np.array([d["northing"] for d in _sdat])
            if origin_method == "box":
                _e = 0.5 * (_Es.min() + _Es.max())
                _n = 0.5 * (_Ns.min() + _Ns.max())
            elif origin_method == "average":
                _e = float(_Es.mean())
                _n = float(_Ns.mean())
            _lats = np.array([d["lat"] for d in _sdat])
            _lons = np.array([d["lon"] for d in _sdat])
            _zone, _north = utl.utm_zone_from_latlon(
                float(_lats.mean()),
                float(_lons.mean()),
                override=zone_override,
            )
            _lat, _lon = utl.utm_to_latlon_zn(_e, _n, _zone, _north)

    if _lat is not None and _lon is not None:
        _zone, _north = utl.utm_zone_from_latlon(
            _lat, _lon, override=zone_override
        )

    site_xys = []
    obs_coords_only = False
    _need_sites = plot_sites
    if _need_sites and site_dat and os.path.isfile(site_dat):
        for row in read_site_dat(site_dat, site_names=site_names):
            sx, sy = utm_to_model(row["easting"], row["northing"], _e, _n)
            site_xys.append((row["name"], sx, sy, float(row.get("elev", 0.0))))
    elif _need_sites and site_number is not None and observe_file:
        _site_nums = (
            site_number
            if isinstance(site_number, (list, tuple))
            else [site_number]
        )
        for _sn in _site_nums:
            sx, sy = read_site_position(observe_file, _sn)
            site_xys.append((_sn, sx, sy, 0.0))
        obs_coords_only = True

    return _e, _n, _lat, _lon, _zone, _north, site_xys, obs_coords_only


class ReferenceModel:
    """Optional reference model drawn next to an ensemble.

    ``path`` is a resistivity block file on the SAME mesh as the ensemble
    (a deterministic inversion, the prior / starting model, a published
    model); its region structure may differ from the members'.  A missing
    file, or one with another element count than the mesh, switches the
    reference off with a message -- the run continues.

    Parameters
    ----------
    path : str | None
        Block file; None = no reference.
    ocean : optional
        Ocean flag passed on to the block-file reader (MOD_OCEAN).
    ocean_rho : float
        Resistivity (Ohm.m) the ocean region is shown with (MOD_OCEAN_RHO).
    """

    def __init__(self, path, *, ocean=None, ocean_rho=0.25):
        self.path = path
        self.ocean = ocean
        self.ocean_rho = float(ocean_rho)
        self._checked = False
        self._ok = False
        self._struct = None

    @property
    def active(self) -> bool:
        """True if the file is set and exists (checked, reported once)."""
        if not self._checked:
            self._checked = True
            if self.path is None:
                pass
            elif not os.path.isfile(self.path):
                print(f"  reference model not found: {self.path} - reference off.")
            else:
                self._ok = True
        return bool(self._ok)

    def disable(self, why: str) -> None:
        """Switch the reference off for the rest of the run, with a message."""
        print(f"  reference model off: {why}")
        self._ok = False

    def struct(self):
        """Region structure of the reference block file (read once); None = off."""
        if not self.active:
            return None
        if self._struct is None:
            self._struct = _read_resistivity_block_struct(
                self.path, ocean=self.ocean, out=False
            )
        return self._struct

    def levels(self, clim=None, levels=None) -> list:
        """Contour levels (log10 Ohm.m) of the reference lines in slices.

        ``levels`` (MOD_REF_LEVELS) if given, else the integer decades
        strictly inside ``clim`` (MOD_CLIM), else inside the range of the
        reference model's own free regions.  The same levels serve every
        panel: the reference is always contoured in its own units, whatever
        a statistics panel shows.
        """
        if levels is not None:
            return [float(v) for v in np.atleast_1d(levels)]
        if clim is not None:
            lo, hi = float(min(clim)), float(max(clim))
        else:
            st = self.struct()
            rho = np.asarray(st["region_rho"], dtype=float)
            keep = np.isfinite(rho) & (rho > 0.0)
            keep[0] = False  # air
            if rho.size > 1 and st["meta"]["ocean_present"]:
                keep[1] = False  # ocean
            lg = np.log10(rho[keep])
            lg = lg[lg <= 8.0]
            if lg.size == 0:
                return []
            lo, hi = float(lg.min()), float(lg.max())
        lev = np.arange(math.floor(lo) + 1, math.ceil(hi), dtype=float)
        if lev.size == 0:
            lev = np.array([0.5 * (lo + hi)])
        return [float(v) for v in lev]

    def slice_kwargs(self, block_file, *, levels=None, clim=None, style=None,
                     label=None) -> dict:
        """plot_model_slices keywords for the reference lines ({} = none).

        The reference must have the element count of the plotted block file
        (same mesh); otherwise it is switched off with a message instead of
        stopping the run.
        """
        if not self.active:
            return {}
        try:
            n_ref, n_blk = _block_nelem(self.path), _block_nelem(block_file)
        except (OSError, ValueError, IndexError) as err:
            self.disable(f"cannot read the block-file headers ({err}).")
            return {}
        if n_ref != n_blk:
            self.disable(
                f"the reference has {n_ref} elements but the model has "
                f"{n_blk} - it must live on the same mesh."
            )
            return {}
        return dict(
            reference_file=self.path,
            reference_levels=self.levels(clim, levels),
            reference_style=dict(style or {}),
            reference_label=label,
            reference_ocean_value=self.ocean_rho,
            reference_air_log10_thresh=8.0,
        )

    def element_log10(self, n_elem):
        """log10(rho) per mesh element (air = NaN, ocean = ``ocean_rho``).

        None when the reference is off or lives on another mesh (then it is
        switched off with a message).  Used for the dashed reference line of
        the borehole figures.
        """
        st = self.struct()
        if st is None:
            return None
        er = np.asarray(st["elem_region"], dtype=np.int64)
        if er.size != int(n_elem):
            self.disable(
                f"the reference has {er.size} elements but the model has "
                f"{int(n_elem)} - it must live on the same mesh."
            )
            return None
        lg = np.log10(np.asarray(st["region_rho"], dtype=float))
        lg[0] = np.nan
        if st["nreg"] > 1 and st["meta"]["ocean_present"]:
            lg[1] = np.log10(self.ocean_rho)
        return lg[er]


def _block_nelem(path) -> int:
    """Element count from the header line of a resistivity block file."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return int(fh.readline().split()[0])


def roi_free_mask(block_file, n_free, mesh_file, *, xlim_km=None,
                  ylim_km=None, zlim_km=None, ocean=None):
    """Boolean mask (n_free,), True where a free parameter lies in the ROI.

    A free parameter counts as inside when its volume-weighted centroid
    (build_region_geometry()) falls into the axis-aligned box given by
    ``xlim_km`` / ``ylim_km`` / ``zlim_km`` (model-local km, None = no limit
    on that axis).  The region layout comes from ``block_file``.

    Returns None (with a printed warning) if the mesh or the region geometry
    cannot be read, or if the block file has another number of free regions
    than ``n_free`` -- callers should then skip the ROI diagnostic rather
    than fail.
    """
    try:
        st = _read_resistivity_block_struct(block_file, ocean=ocean, out=False)
        free_idx = np.asarray(st["free_idx"], dtype=int)
        if free_idx.size != n_free:
            print(
                f"  ROI: free_idx size {free_idx.size} != n_free {n_free} "
                f"- skipping ROI diagnostic."
            )
            return None
        nodes, conn = read_femtic_mesh(mesh_file)
        region_ctr, _ = build_region_geometry(
            nodes, conn, np.asarray(st["elem_region"], dtype=int), free_idx
        )
        mask = np.ones(n_free, dtype=bool)
        for ax, lim in enumerate((xlim_km, ylim_km, zlim_km)):
            lim_m = lim_km_to_m(lim)
            if lim_m is not None:
                mask &= (region_ctr[:, ax] >= min(lim_m)) & (
                    region_ctr[:, ax] <= max(lim_m)
                )
        print(f"  ROI diagnostic: {int(mask.sum())} of {n_free} free "
              f"parameters inside the plot limits.")
        return mask
    except Exception as exc:
        print(
            f"  ROI diagnostic: could not resolve free-parameter geometry "
            f"({type(exc).__name__}: {exc}) - skipping."
        )
        return None


class BoreholeMesh:
    """Mesh arrays for borehole sampling, read once.

    Uses read_femtic_mesh() (default axis handling, see MESH_SWAP_XY):
    nodes[:, 0] = easting, nodes[:, 1] = northing, nodes[:, 2] = z-down
    (model-local metres).  Per-element bounding boxes are cached for the
    lateral pre-filter.  The search is the expensive part of a borehole and is
    done once per borehole: locate() returns element indices, from which every
    statistic and every member reads its values (borehole_values()).
    """

    def __init__(self, mesh_file):
        nodes, conn = read_femtic_mesh(mesh_file)
        verts = nodes[conn]  # (n_elem, 4, 3)
        self.n_elem = int(conn.shape[0])
        self.verts = verts
        for i, ax in enumerate("xyz"):
            setattr(self, ax + "min", verts[:, :, i].min(axis=1))
            setattr(self, ax + "max", verts[:, :, i].max(axis=1))

    def column(self, x_m, y_m):
        """Indices of the elements whose (x, y) bounding box holds the point."""
        return np.where(
            (self.xmin <= x_m)
            & (x_m <= self.xmax)
            & (self.ymin <= y_m)
            & (y_m <= self.ymax)
        )[0]

    def locate(self, x_m, y_m, depths_m, cand=None):
        """Index of the tetrahedron containing (x_m, y_m, z) for each depth.

        Exact barycentric point-in-tetrahedron test (same tolerance as
        extract_borehole_log), vectorised over the candidate elements of the
        column.  Returns an int array, -1 where no element contains the point
        (outside the mesh).
        """
        depths_m = np.asarray(depths_m, dtype=float)
        elem = np.full(depths_m.size, -1, dtype=np.int64)
        if cand is None:
            cand = self.column(x_m, y_m)
        if cand.size == 0:
            return elem
        V = self.verts[cand]  # (nc, 4, 3)
        v0 = V[:, 0, :]
        T = np.transpose(V[:, 1:, :] - v0[:, None, :], (0, 2, 1))  # edge vectors
        det = np.linalg.det(T)
        ok = np.isfinite(det) & (np.abs(det) > 0.0)
        cand, v0, T = cand[ok], v0[ok], T[ok]
        if cand.size == 0:
            return elem
        Tinv = np.linalg.inv(T)
        zmin, zmax = self.zmin[cand], self.zmax[cand]
        tol = 1.0e-10
        for i, z in enumerate(depths_m):
            sel = np.where((zmin <= z) & (z <= zmax))[0]
            if sel.size == 0:
                continue
            lam = np.einsum(
                "nij,nj->ni", Tinv[sel], np.array([x_m, y_m, z]) - v0[sel]
            )
            inside = (lam.min(axis=1) >= -tol) & (lam.sum(axis=1) <= 1.0 + tol)
            hit = np.where(inside)[0]
            if hit.size:
                elem[i] = cand[sel[hit[0]]]
        return elem

    def locate_many(self, x_m, y_m, depths_m):
        """locate() for many horizontal positions at once.

        x_m, y_m : (n_points,) model-local m; depths_m : (n_levels,) m.
        Returns an int array (n_points, n_levels), -1 outside the mesh, with
        the same elements as locate() called point by point.  The candidate
        elements are prepared once for all points.

        Added 2026-12-12, Claude Sonnet 5.5 (Anthropic); AI-generated -- review.
        """
        x = np.asarray(x_m, dtype=float).ravel()
        y = np.asarray(y_m, dtype=float).ravel()
        depths = np.asarray(depths_m, dtype=float).ravel()
        elem = np.full((x.size, depths.size), -1, dtype=np.int64)
        if x.size == 0 or depths.size == 0:
            return elem
        cand = np.where(
            (self.xmin <= x.max()) & (self.xmax >= x.min())
            & (self.ymin <= y.max()) & (self.ymax >= y.min())
            & (self.zmin <= depths.max()) & (self.zmax >= depths.min())
        )[0]
        if cand.size == 0:
            return elem
        V = self.verts[cand]
        v0 = V[:, 0, :]
        T = np.transpose(V[:, 1:, :] - v0[:, None, :], (0, 2, 1))
        det = np.linalg.det(T)
        ok = np.isfinite(det) & (np.abs(det) > 0.0)
        cand, v0, T = cand[ok], v0[ok], T[ok]
        if cand.size == 0:
            return elem
        Tinv = np.linalg.inv(T)
        order = np.argsort(depths, kind="stable")
        zs = depths[order]
        xlo, xhi = self.xmin[cand], self.xmax[cand]
        ylo, yhi = self.ymin[cand], self.ymax[cand]
        zlo, zhi = self.zmin[cand], self.zmax[cand]
        tol = 1.0e-10
        for p in range(x.size):
            sel = np.nonzero(
                (xlo <= x[p]) & (x[p] <= xhi) & (ylo <= y[p]) & (y[p] <= yhi)
            )[0]
            # (element, level) pairs: the levels within each element's z range
            first = np.searchsorted(zs, zlo[sel], side="left")
            cnt = np.searchsorted(zs, zhi[sel], side="right") - first
            total = int(cnt.sum())
            if total == 0:
                continue
            e = np.repeat(sel, cnt)
            lev = np.repeat(first - (np.cumsum(cnt) - cnt), cnt) + np.arange(total)
            q = np.empty((total, 3))
            q[:, 0], q[:, 1], q[:, 2] = x[p], y[p], zs[lev]
            lam = np.einsum("nij,nj->ni", Tinv[e], q - v0[e])
            inside = (lam.min(axis=1) >= -tol) & (lam.sum(axis=1) <= 1.0 + tol)
            e, lev = e[inside], lev[inside]
            # locate() takes the first element: write in reverse so it is kept
            elem[p, order[lev[::-1]]] = cand[e[::-1]]
        return elem

    def surface_m(self, x_m, y_m, dz_m, z_bot_m, elem_region):
        """z (m, z-down) of the top of the first non-air element at (x_m, y_m).

        Coarse scan from the top of the column (air included) downwards, then a
        refinement of the last coarse step at dz/5.  Returns None if the column
        holds no non-air element above z_bot_m.
        """
        cand = self.column(x_m, y_m)
        if cand.size == 0:
            return None
        z0 = float(self.zmin[cand].min())

        def _first_solid(depths):
            el = self.locate(x_m, y_m, depths, cand=cand)
            solid = (el >= 0) & (elem_region[np.maximum(el, 0)] != 0)
            idx = np.where(solid)[0]
            return int(idx[0]) if idx.size else None

        step = max(float(dz_m), 250.0)
        coarse = np.arange(z0, z_bot_m + 0.5 * step, step)
        j = _first_solid(coarse)
        if j is None:
            return None
        if j == 0:
            return float(coarse[0])
        fine = np.arange(coarse[j - 1], coarse[j] + 1e-9, max(float(dz_m) / 5.0, 1.0))
        k = _first_solid(fine)
        return float(fine[k]) if k is not None else float(coarse[j])


def borehole_resolve_xy(spec, utm_e, utm_n, zone, north):
    """(x_m, y_m, lat, lon) of a MOD_BH entry; lat/lon None if unknown.

    ``utm_e, utm_n, zone, north`` : mesh-centre UTM origin and zone.

    Plain floats are model-local km; (value, "utm") in UTM km /
    (value, "latlon") or (value, "lonlat") in degrees, as for MOD_SLICES: x
    is the longitude and y the latitude with either geographic tag. x and y
    must carry the same CRS (the two geographic tags count as the same).
    Changed 2026-11-26: UTM values in km (before: metres).
    """
    xv, xc = parse_pos_crs(spec["x"])
    yv, yc = parse_pos_crs(spec["y"])
    if xc in _GEO_TAGS and yc in _GEO_TAGS:
        xc = yc = "latlon"      # single numbers: no order to distinguish
    if xc != yc:
        raise ValueError(
            f"MOD_BH '{spec.get('name', '?')}': x CRS {xc!r} and y CRS "
            f"{yc!r} must match."
        )
    lat = lon = None
    if xc == "model":
        x_m = km_to_m(xv, name=f"MOD_BH '{spec.get('name', '?')}' x")
        y_m = km_to_m(yv, name=f"MOD_BH '{spec.get('name', '?')}' y")
        if utm_e is not None:
            try:
                lat, lon = _utl().utm_to_latlon_zn(
                    utm_e + x_m, utm_n + y_m, zone, north
                )
            except Exception:
                lat = lon = None
        return x_m, y_m, lat, lon
    if utm_e is None:
        raise ValueError(
            f"MOD_BH '{spec.get('name', '?')}': CRS {xc!r} needs the UTM "
            f"origin (MOD_SITE_DAT + MOD_ORIGIN_METHOD, or "
            f"MOD_UTM_ORIGIN_*)."
        )
    if xc == "utm":
        e_m, n_m = utm_km_to_m(
            xv, yv, name=f"MOD_BH '{spec.get('name', '?')}'")
        x_m, y_m = utm_to_model(e_m, n_m, utm_e, utm_n)
        try:
            lat, lon = _utl().utm_to_latlon_zn(e_m, n_m, zone, north)
        except Exception:
            lat = lon = None
        return x_m, y_m, lat, lon
    if xc == "latlon":
        lat, lon = _utl().geo_to_latlon((xv, yv), "lonlat", zone)
        x_m, y_m = latlon_to_model(lat, lon, zone, north, utm_e, utm_n)
        return x_m, y_m, lat, lon
    raise ValueError(
        f"MOD_BH '{spec.get('name', '?')}': unknown CRS {xc!r}; use plain "
        f"km, 'utm', 'latlon' or 'lonlat'."
    )


def borehole_pos_str(x_m, y_m, lat, lon, utm_e, utm_n, display_coords="model"):
    """Short position text for a panel title, following MOD_DISPLAY_COORDS."""
    if display_coords == "latlon" and lat is not None:
        return f"{lat:.4f}, {lon:.4f} (lat, lon)"
    if display_coords == "utm" and utm_e is not None:
        return f"E {(utm_e + x_m) / 1000.0:.2f}, N {(utm_n + y_m) / 1000.0:.2f} km"
    return f"x {x_m / 1000.0:.2f}, y {y_m / 1000.0:.2f} km"


#: Quantile levels (percent) of the "sigmaN" shortcuts: P(Phi(-N)), P(Phi(N)).
BOREHOLE_SIGMA_Q = {
    "sigma1_lo": 15.8655,
    "sigma1_hi": 84.1345,
    "sigma2_lo": 2.2750,
    "sigma2_hi": 97.7250,
}

#: Draw keys that show the density of the ensemble (the per-depth histogram,
#: borehole_heatmap()): the colour image and its isolines. Either one makes
#: sample_boreholes() compute the histogram.
BOREHOLE_DENSITY_KEYS = ("heatmap", "isolines")


#: Draw keys of the statistics over a disc around the borehole (radius set):
#: mean of log10(rho) (geometric mean) and median.
BOREHOLE_RADIUS_KEYS = ("rad_avg", "rad_med")


def borehole_disc_points(radius_m, n_points=500):
    """(dx, dy) offsets (m) of ``n_points`` points spread evenly by AREA over a
    disc of radius ``radius_m`` (golden-angle spiral; deterministic).

    Equal area per point, so a plain mean / median over the points is area
    weighted and does not depend on how finely the mesh is divided.

    Added 2026-12-12, Claude Sonnet 5.5 (Anthropic); AI-generated -- review.
    """
    n = int(n_points)
    if n < 1:
        raise ValueError(f"borehole radius: n_points must be >= 1, got {n_points!r}.")
    k = np.arange(n)
    r = float(radius_m) * np.sqrt((k + 0.5) / n)
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return r * np.cos(phi), r * np.sin(phi)


def borehole_disc_stats(mat, reg, fixed_log10, free_pos, *, stats, min_frac=0.25):
    """Mean / median over the disc, level by level, for every member.

    mat : (n_members, n_free) log10(rho) of the free regions.
    reg : (n_points, n_levels) region index of the disc points, -1 = no element.
    fixed_log10, free_pos : as for borehole_values().
    stats : any of "avg", "med".
    min_frac : a level is NaN unless at least this fraction of the points (and
        at least one) lies in the ground (in the mesh and not air).

    Returns ``(res, n_ground)``: res[stat] = (n_members, n_levels) log10(rho),
    n_ground = (n_levels,) number of points used.

    Added 2026-12-12, Claude Sonnet 5.5 (Anthropic); AI-generated -- review.
    """
    mat = np.atleast_2d(np.asarray(mat, dtype=float))
    r0 = np.maximum(reg, 0)
    ground = (reg >= 0) & ((free_pos[r0] >= 0) | np.isfinite(fixed_log10[r0]))
    n_ground = ground.sum(axis=0)
    need = max(1, int(np.ceil(float(min_frac) * reg.shape[0] - 1.0e-9)))
    func = {"avg": np.mean, "med": np.median}
    res = {s: np.full((mat.shape[0], reg.shape[1]), np.nan) for s in stats}
    for j in np.where(n_ground >= need)[0]:
        val = borehole_values(
            mat, reg[ground[:, j], j], fixed_log10, free_pos, rho_out=False
        )
        for s in stats:
            res[s][:, j] = func[s](val, axis=1)
    return res, n_ground


def _borehole_radius_request(spec, order, radius_km, radius_stat, name):
    """(radius in m or None, draw keys) of the disc statistics of one entry.

    The entry's "radius" (km) replaces ``radius_km``; None or 0 = off. Keys
    "rad_avg" / "rad_med" listed in "what" are used as listed; otherwise
    "radius_stat" (entry) or ``radius_stat`` decides. ``order`` is returned
    with the keys added (before "ref") or removed.
    """
    listed = [k for k in order if k in BOREHOLE_RADIUS_KEYS]
    r_km = spec.get("radius", radius_km)
    if r_km is None or r_km == 0:
        if listed:
            print(f"  borehole '{name}': {listed} need a radius - not drawn.")
        return None, [k for k in order if k not in BOREHOLE_RADIUS_KEYS]
    r_m = km_to_m(float(r_km), name=f"borehole '{name}' radius")
    if not (np.isfinite(r_m) and r_m > 0.0):
        raise ValueError(
            f"borehole '{name}': radius must be a positive number of km, got {r_km!r}."
        )
    if not listed:
        stat = spec.get("radius_stat", radius_stat)
        stat = [stat] if isinstance(stat, str) else list(stat)
        bad = [v for v in stat if v not in ("avg", "med")]
        if bad or not stat:
            raise ValueError(
                f"borehole '{name}': radius_stat must be 'avg', 'med' or both, "
                f"got {stat!r}."
            )
        add = ["rad_" + v for v in dict.fromkeys(stat)]
        at = order.index("ref") if "ref" in order else len(order)
        order = order[:at] + add + order[at:]
    return r_m, order


def borehole_expand_what(what, value_keys, percentiles):
    """Expand a MOD_BH "what" list to an ordered list of draw keys.

    "percentiles" -> one key per level of ``percentiles``; "avg", "med", single
    percentile keys, "ensemble", "heatmap", "isolines", "ref" and "best" pass
    through. Unknown names are reported and dropped.
    """
    pct_keys = [
        "p" + f"{_p:g}".replace(".", "_")
        for _p in percentiles
        if "p" + f"{_p:g}".replace(".", "_") in value_keys
    ]
    keys = []
    for w in what:
        if w == "percentiles":
            new = pct_keys
        elif w in ("sigma1", "sigma2"):
            new = [w + "_lo", w + "_hi"]
        elif (w in ("ensemble", "best", "ref") or w in BOREHOLE_DENSITY_KEYS
              or w in BOREHOLE_RADIUS_KEYS or w in value_keys):
            new = [w]
        else:
            print(
                f"  MOD_BH: '{w}' is not available (use 'avg', 'med', "
                f"'percentiles', a percentile key {pct_keys}, 'sigma1', "
                f"'sigma2', 'ensemble', 'heatmap', 'isolines', 'best' or "
                f"'ref') - skipped."
            )
            new = []
        keys += [k for k in new if k not in keys]
    return keys


def borehole_values(vec, reg_lvl, fixed_log10, free_pos, rho_out=True):
    """Map free-parameter vector(s) to values along a borehole.

    vec : (..., n_free) log10(rho) of the free regions (a statistic vector
        or the whole ens_matrix).
    reg_lvl : region index per depth level (-1 where no element).
    fixed_log10 : (nreg,) log10(rho) of fixed regions (NaN = air).
    free_pos : (nreg,) position of a region in the free vector, -1 = fixed.

    Returns (..., n_lvl) in Ohm.m (rho_out=True) or log10; NaN for air and
    for levels outside the mesh.
    """
    vec = np.asarray(vec, dtype=float)
    n_lvl = reg_lvl.size
    out = np.full(vec.shape[:-1] + (n_lvl,), np.nan)
    inside = reg_lvl >= 0
    fpos = np.where(inside, free_pos[np.maximum(reg_lvl, 0)], -1)
    is_free = inside & (fpos >= 0)
    is_fixed = inside & (fpos < 0)
    if is_free.any():
        out[..., is_free] = vec[..., fpos[is_free]]
    if is_fixed.any():
        out[..., is_fixed] = fixed_log10[reg_lvl[is_fixed]]
    return 10.0**out if rho_out else out


def borehole_global_xlim(xlim=None, clim=None):
    """Default resistivity range [min, max] (Ohm.m) of the borehole panels.

    ``xlim`` (MOD_BH_XLIM, Ohm.m), else 10**``clim`` (MOD_CLIM, log10), else
    None (auto).
    """
    if xlim is not None:
        return list(xlim)
    if clim is not None:
        return [10.0 ** clim[0], 10.0 ** clim[1]]
    return None


def borehole_edges(spec, ens_rho, cs=None, *, default_bins=40, glob_xlim=None):
    """log10(rho) bin edges of the heat map of one borehole, or None.

    ``spec["heat_bins"]`` (default ``default_bins``, MOD_BH_HEAT_BINS): a list of edges is used
    as given; an int N gives N equal bins across the panel range (entry
    "xlim", else ``glob_xlim``), or across the range of the finite
    member values (ens_rho, Ohm.m) when no range is set. None if there is
    nothing to bin. ``cs`` (colour-scale dict, heat_scale_defaults): edges read from
    a MOD_BH_HEAT_SCALE_FILE (``cs["edges"]``) replace all of the above.
    """
    if cs is not None and cs.get("edges") is not None:
        return np.asarray(cs["edges"], dtype=float)
    bins = spec.get("heat_bins", default_bins)
    if np.ndim(bins) > 0:
        edges = np.asarray(bins, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
            raise ValueError(
                f"MOD_BH '{spec.get('name', '?')}': heat_bins must be an int "
                f"or an increasing list of >= 2 log10(rho) edges."
            )
        return edges
    nb = int(bins)
    if nb < 1:
        raise ValueError(
            f"MOD_BH '{spec.get('name', '?')}': heat_bins must be >= 1."
        )
    xl = spec.get("xlim", glob_xlim)
    if xl is not None:
        lo, hi = np.log10(float(xl[0])), np.log10(float(xl[1]))
    else:
        ok = np.isfinite(ens_rho) & (ens_rho > 0)
        if not ok.any():
            return None
        lg = np.log10(ens_rho[ok])
        lo, hi = float(lg.min()), float(lg.max())
        if hi - lo < 1.0e-6:
            lo, hi = lo - 0.5, hi + 0.5
    return np.linspace(lo, hi, nb + 1)


def borehole_heatmap(ens_rho, edges):
    """Per-depth histogram of the ensemble along a borehole.

    ens_rho : (n_mem, n_lvl) resistivity in Ohm.m, NaN for air / outside.
    edges   : (n_bins + 1,) increasing log10(rho) bin edges.

    Returns (n_lvl, n_bins): fraction of the valid members of each level
    falling into each bin. Members outside the edges are not binned but
    still count in the denominator, so a row sums to less than 1 where part
    of the ensemble lies outside the range (the last bin includes its upper
    edge). Levels without a valid member are NaN.
    """
    ens_rho = np.asarray(ens_rho, dtype=float)
    n_mem, n_lvl = ens_rho.shape
    nb = len(edges) - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        lg = np.log10(ens_rho)
    valid = np.isfinite(lg)
    inside = valid & (lg >= edges[0]) & (lg <= edges[-1])
    idx = np.clip(np.searchsorted(edges, lg, side="right") - 1, 0, nb - 1)
    flat = idx + nb * np.arange(n_lvl)[None, :]
    counts = np.bincount(flat[inside], minlength=n_lvl * nb).reshape(n_lvl, nb)
    n_val = valid.sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = counts / n_val[:, None]
    frac[n_val == 0, :] = np.nan
    return frac


def borehole_stat_vec(key, mat, best_i, percentiles):
    """Free-parameter vector (log10 rho) of draw key ``key`` for the
    ensemble matrix ``mat`` (n_members, n_free): the same statistic that
    ensemble_stat_map() holds for the main ensemble ("avg", "med", a percentile
    key), the sigma quantiles (BOREHOLE_SIGMA_Q) or the member ``best_i``."""
    if key == "best":
        return mat[best_i]
    if key in BOREHOLE_SIGMA_Q:
        return np.percentile(mat, BOREHOLE_SIGMA_Q[key], axis=0)
    if key == "avg":
        return np.mean(mat, axis=0)
    if key == "med":
        return np.median(mat, axis=0)
    for _p in percentiles:
        if key == "p" + f"{_p:g}".replace(".", "_"):
            return np.percentile(mat, _p, axis=0)
    raise KeyError(key)


def borehole_second_source(
    all_rho, mat, best_i, order, lines_main, reg, fixed, fpos, edges, percentiles
):
    """The profile data of the second ensemble (the perturbed models).

    all_rho : (n_mem, n_lvl) its members along the borehole (Ohm.m), or None
    mat : its ens_matrix (n_mem, n_free); best_i : row of the "best" member
    order / lines_main : the draw keys and the lines of the main ensemble --
        the "ref" line (a property of the reference model) is copied from it
    edges : the bin edges (shared with the main ensemble) or None.
    Returns dict(lines, ens, heat, heat_edges, n_ens) like the main profile.
    """
    lines = {}
    for k in order:
        if (k == "ensemble" or k in BOREHOLE_DENSITY_KEYS
                or k in BOREHOLE_RADIUS_KEYS):  # disc: added by the caller
            continue
        if k == "ref":
            lines[k] = lines_main[k]
            continue
        lines[k] = borehole_values(
            borehole_stat_vec(k, mat, best_i, percentiles), reg, fixed, fpos
        )
    heat = None
    if (any(k in BOREHOLE_DENSITY_KEYS for k in order)
            and edges is not None and all_rho is not None):
        heat = borehole_heatmap(all_rho, edges)
    return dict(
        lines=lines,
        ens=all_rho if "ensemble" in order else None,
        heat=heat,
        heat_edges=None if heat is None else edges,
        n_ens=None if all_rho is None else int(np.shape(all_rho)[0]),
    )


def borehole_npz_entry(npz, hdr, hdr0, safe, depth, lines, ens, heat, heat_edges,
                       density_keys=("heatmap",)):
    """Add one borehole's arrays to the .npz dict ``npz`` and its header entry
    to ``hdr`` (same layout as the main ensemble's; ``hdr0`` holds the common
    header fields). ``density_keys`` : the density draw keys of the borehole
    ("heatmap" and / or "isolines"; BOREHOLE_DENSITY_KEYS) listed under
    ``keys`` of the header entry when ``heat`` is not None."""
    npz[f"depth_{safe}"] = depth
    for k, v in lines.items():
        npz[f"{k}_{safe}"] = v
    if ens is not None:
        npz[f"ensemble_{safe}"] = ens
    if heat is not None:
        npz[f"heat_{safe}"] = heat
        npz[f"heat_edges_{safe}"] = heat_edges
    hdr.append(
        dict(
            hdr0,
            keys=list(lines)
            + (["ensemble"] if ens is not None else [])
            + (list(density_keys) if heat is not None else []),
            heat_bins=None if heat is None else int(heat.shape[1]),
        )
    )


def heat_scale_defaults(scale="linear", norm="fraction", vmin=None, vmax=None,
                        cmap="Greys"):
    """Colour-scale settings of the borehole heat maps as a dict.

    scale : "linear" | "sqrt" | "log"      (MOD_BH_HEAT_SCALE)
    norm  : "fraction" | "row_max" | "pdf" | "count" (MOD_BH_HEAT_NORM)
    vmin, vmax : explicit colour limits or None = automatic
    cmap  : colour map name
    edges is always None here (= bins from the entries' own settings); a scale
    file (heat_scale_read) may fill it.  Raises ValueError for unusable values.
    """
    cs = dict(scale=scale, norm=norm, vmin=vmin, vmax=vmax, cmap=cmap,
              edges=None)
    heat_scale_check(cs, "heat map colour scale")
    return cs


def heat_scale_check(cs, where):
    """Validate colour-scale values (e.g. read from a scale file); ``where``
    names their origin in the message. Raises ValueError."""
    if cs["norm"] not in ("fraction", "row_max", "pdf", "count"):
        raise ValueError(
            f"{where}: norm={cs['norm']!r} -- must be 'fraction', 'row_max', "
            f"'pdf' or 'count'."
        )
    if cs["scale"] not in ("linear", "sqrt", "log"):
        raise ValueError(
            f"{where}: scale={cs['scale']!r} -- must be 'linear', 'sqrt' or "
            f"'log'."
        )
    for k in ("vmin", "vmax"):
        if cs[k] is not None and not np.isfinite(float(cs[k])):
            raise ValueError(f"{where}: {k}={cs[k]!r} is not a finite number.")
    if cs["vmin"] is not None and float(cs["vmin"]) < 0:
        raise ValueError(f"{where}: vmin must be >= 0 (or absent).")
    if (
        cs["scale"] == "log"
        and cs["vmin"] is not None
        and float(cs["vmin"]) <= 0
    ):
        raise ValueError(f"{where}: scale 'log' needs vmin > 0.")
    if cs["edges"] is not None:
        e = np.asarray(cs["edges"], dtype=float)
        if e.ndim != 1 or e.size < 2 or not np.all(np.diff(e) > 0):
            raise ValueError(
                f"{where}: edges must be an increasing list of >= 2 "
                f"log10(Ohm.m) values."
            )


def heat_scale_read(path, defaults):
    """Colour-scale settings with the keys of the JSON file ``path`` laid over
    ``defaults`` (heat_scale_defaults()); keys that are absent or null keep the
    configured value.  Raises ValueError if the file is unusable."""
    import json

    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError) as e:
        raise ValueError(f"colour-scale file {path}: cannot be read ({e}).") from e
    if not isinstance(d, dict):
        raise ValueError(f"colour-scale file {path}: expected a JSON object.")
    cs = dict(defaults)
    for k in cs:
        if d.get(k) is not None:
            cs[k] = d[k]
    try:
        heat_scale_check(cs, f"colour-scale file {path}")
    except (ValueError, TypeError) as e:
        raise ValueError(str(e)) from e
    return cs


def heat_scale_write(path, cs, norm, edges, sources, *, ensemble=None, n_members=None):
    """Save the RESOLVED colour scale (``norm`` holds the vmin / vmax actually
    used, ``edges`` the log10(Ohm.m) bin edges or None) as JSON, for another
    run. Same format as femtic_ens_plot.py's BOREHOLE_HEAT_SCALE_FILE.
    ``ensemble`` / ``n_members`` only go into the informational ``info`` block."""
    import json
    import datetime

    cmap = cs["cmap"]
    d = dict(
        scale=cs["scale"],
        norm=cs["norm"],
        vmin=float(norm.vmin),
        vmax=float(norm.vmax),
        cmap=str(getattr(cmap, "name", cmap)),
        edges=None if edges is None else [float(e) for e in edges],
        info=dict(
            written=datetime.datetime.now().isoformat(timespec="seconds"),
            ensemble=ensemble,
            sources=list(sources),
            n_members=n_members,
            edges_unit="log10(Ohm.m)",
            note=(
                "read back by the heat-map scale file setting; every key except info "
                "is optional"
            ),
        ),
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2)
        fh.write("\n")
    print(f"  colour scale written -> {path}")


def heat_scale_init(defaults, scale_file, io_mode, wants_heatmap, *, out=True):
    """Colour-scale settings for the run and the scale-file mode.

    defaults : heat_scale_defaults() of the configuration
    scale_file : path of the JSON scale file or None
    io_mode : "auto" | "read" | "write"   (MOD_BH_HEAT_SCALE_IO)
    wants_heatmap : True if any borehole entry draws the density, as a heat
        map ("heatmap") or as isolines ("isolines")

    Returns ``(cs, io)``: ``cs`` = defaults, laid over by the scale file if it
    is read; ``io`` = "read" | "write" | None (no file, or no density).
    Called before the profiles are built, because the file's bin edges decide
    how they are binned.  Raises FileNotFoundError / ValueError for a file
    that is required (io_mode "read") but missing or unusable.
    """
    cs = dict(defaults)
    if not scale_file or not wants_heatmap:
        return cs, None
    if io_mode == "read" or (io_mode == "auto" and os.path.isfile(scale_file)):
        io = "read"
    else:
        io = "write"
    if io == "read":
        if not os.path.isfile(scale_file):
            raise FileNotFoundError(f"heat-map scale file not found: {scale_file}")
        cs = heat_scale_read(scale_file, defaults)
        if out:
            print(
                f"  colour scale read from {scale_file}: scale={cs['scale']}, "
                f"norm={cs['norm']}, vmin={cs['vmin']}, vmax={cs['vmax']}, "
                f"cmap={cs['cmap']}, "
                + (
                    "bin edges from the file"
                    if cs["edges"] is not None
                    else "bin edges from this run's settings"
                )
            )
    return cs, io


def expand_site_templates(specs, site_dat, utm_e, *, out=True):
    """Expand borehole ``"sites"`` templates to one entry per site.

    ``specs`` : the MOD_BH list.  An entry with a ``"sites"`` key ("all" or a
    list of site names) is a template: it becomes one borehole per site of
    ``site_dat`` (mt_make_sitelist.py CSV), named after the site, positioned
    at the site's UTM coordinates, with all other keys ("z_top", "z_bot",
    "dz", "what", "alpha", "xlim", "style") copied.  ``"n_random"`` / ``"seed"``
    keep only N randomly drawn sites (seed = int makes the draw reproducible).
    Entries without ``"sites"`` pass through.  A template that cannot be
    expanded (no site list, no UTM origin) is reported and dropped.
    """
    result = []
    for tpl in specs:
        if "sites" not in tpl:
            result.append(tpl)
            continue
        if not site_dat or not os.path.isfile(site_dat):
            print("  boreholes: 'sites' needs the site list (MOD_SITE_DAT) - entry skipped.")
            continue
        if utm_e is None:
            print("  boreholes: 'sites' needs the UTM origin - entry skipped.")
            continue
        sel = tpl["sites"]
        if isinstance(sel, str) and sel.strip().lower() == "all":
            want = None
        else:
            want = [sel] if isinstance(sel, str) else [str(v) for v in sel]
        rows = read_site_dat(site_dat, site_names=want)
        if want is not None:
            miss = sorted(set(want) - {str(r["name"]) for r in rows})
            if miss:
                print(f"  boreholes: sites not found in the site list: {miss}")
        nr = tpl.get("n_random")
        if nr is not None and int(nr) < len(rows):
            pick = np.random.default_rng(tpl.get("seed")).choice(
                len(rows), size=int(nr), replace=False
            )
            rows = [rows[i] for i in sorted(pick)]
            print(
                f"  n_random={int(nr)}"
                f"{'' if tpl.get('seed') is not None else ' (no seed, not reproducible)'}"
                f": {[str(r['name']) for r in rows]}"
            )
        if out:
            print(f"  sites template -> {len(rows)} borehole(s)")
        for r in rows:
            t = {
                k: v
                for k, v in tpl.items()
                if k not in ("sites", "n_random", "seed")
            }
            t.update(
                name=str(r["name"]),
                x=(float(r["easting"]) / 1000.0, "utm"),    # km, as MOD_BH
                y=(float(r["northing"]) / 1000.0, "utm"),
            )
            result.append(t)
    return result


def sample_boreholes(
    specs,
    *,
    mesh,
    struct,
    ens,
    stat_map,
    value_keys,
    best_i,
    percentiles,
    utm,
    cs,
    pert=None,
    ref_el=None,
    ref_default=True,
    ocean_rho=0.25,
    zlim_km=None,
    display_coords="model",
    heat_bins=40,
    xlim=None,
    radius_km=None,
    radius_stat=("avg", "med"),
    radius_points=500,
    radius_min_frac=0.25,
):
    """Sample an ensemble (and its statistics) along vertical boreholes.

    This is the numerical half of the borehole figures; draw the result with
    femtic_viz.plan_borehole_figures() / draw_borehole_figures().

    Parameters
    ----------
    specs : list of dict
        Borehole entries (MOD_BH) after expand_site_templates().  Keys:
        name, x / y (model-local km, (value, "utm") in km, or degrees tagged
        "latlon" / "lonlat": x = longitude, y = latitude),
        z_top (km or "surface"), z_bot (km), dz (km), what (list of "avg",
        "med", "percentiles", a percentile key, "sigma1", "sigma2",
        "ensemble", "heatmap", "isolines", "best", "ref"), alpha, xlim,
        heat_bins, style, ref; "iso_levels" / "iso_smooth" (per-entry
        settings of "isolines") are read by femtic_viz.plot_boreholes().
        "per_decade" (int) and "z_first" (km, default 0.0001): log-spaced
        levels below z_top instead of the fixed ``dz`` (z_first .. z_bot,
        for the logarithmic depth axis, femtic_viz depth_scale = "log").
        "heatmap" and "isolines" show the same density (the per-depth
        histogram of the members); either one makes it be computed.
    mesh : BoreholeMesh
    struct : dict
        Region structure of the template block file
        (_read_resistivity_block_struct).
    ens : (n_members, n_free) ndarray
        log10(rho) of the ensemble.
    stat_map, value_keys : from ensemble_stat_map()
    best_i : int
        Row of ``ens`` drawn as "best".
    percentiles : sequence
        Percentile levels of the ensemble statistics.
    utm : (utm_e, utm_n, zone, north)
        Mesh-centre UTM origin (entries may be None without sites).
    cs : dict
        Colour-scale settings (heat_scale_init); its ``edges`` decide how
        the heat maps are binned if present.
    pert : (n_members, n_free) ndarray | None
        Perturbed models of the same members, sampled the same way.
    ref_el : (n_elem,) ndarray | None
        log10(rho) of the reference model per element
        (ReferenceModel.element_log10); None = no reference line.
    ref_default : bool
        Add the reference line to entries that do not list "ref" in "what"
        (unless they say ref=False).
    ocean_rho, zlim_km, display_coords
        MOD_OCEAN_RHO, MOD_ZLIM (default profile bottom), MOD_DISPLAY_COORDS.
    heat_bins : int | list
        Default number of heat-map bins, or log10(rho) edges
        (MOD_BH_HEAT_BINS); an entry's own ``heat_bins`` wins.
    xlim : [min, max] | None
        Resistivity range (Ohm.m) the heat-map bins span
        (borehole_global_xlim(MOD_BH_XLIM, MOD_CLIM)); an entry's own
        ``xlim`` wins; None = the range of the members.
    radius_km : float | None
        Radius (km) of a horizontal disc around every borehole for the
        statistics "rad_avg" / "rad_med" (MOD_BH_RADIUS); None or 0 = off.
        An entry's "radius" wins.
    radius_stat : str | sequence
        "avg", "med" or both (MOD_BH_RADIUS_STAT); an entry's "radius_stat"
        wins. "avg" = mean over the members of the per-member mean of
        log10(rho) over the disc; "med" = median over the members of the
        per-member median.
    radius_points : int
        Points sampling the disc (borehole_disc_points()).
    radius_min_frac : float
        A level is blank unless this fraction of the points is in the ground.

    Returns
    -------
    dict(profiles, npz, hdr, npz_pert, hdr_pert)
        ``profiles`` : list of profile dicts (name, pos_str, spec, depth,
        depth_top, order, lines, ens, heat, heat_edges, n_ens (members of the
        histogram), pert); ``npz`` / ``hdr`` : the
        arrays and header entries of the profile file; ``npz_pert`` /
        ``hdr_pert`` : the same for ``pert`` (empty without it).

    Raises ValueError when the template does not fit the ensemble or the mesh,
    or for unusable radius settings.
    """
    if not 0.0 <= float(radius_min_frac) <= 1.0:
        raise ValueError(
            f"borehole radius: min_frac must be in [0, 1], got {radius_min_frac!r}."
        )
    utm_e, utm_n, utm_zone, utm_north = utm
    er = np.asarray(struct["elem_region"], dtype=np.int64)
    nreg = int(struct["nreg"])
    free = np.asarray(struct["free_idx"], dtype=np.int64)
    if free.size != ens.shape[1]:
        raise ValueError(
            f"template has {free.size} free regions but the ensemble has "
            f"{ens.shape[1]}."
        )
    if er.size != mesh.n_elem:
        raise ValueError(
            f"block file has {er.size} elements but the mesh has "
            f"{mesh.n_elem}."
        )
    # log10(rho) of fixed regions: air = NaN (gap), ocean = ocean_rho, other
    # fixed regions keep the template value.
    fixed = np.log10(np.asarray(struct["region_rho"], dtype=float))
    fixed[0] = np.nan
    if nreg > 1 and struct["meta"]["ocean_present"]:
        fixed[1] = np.log10(ocean_rho)
    fpos = np.full(nreg, -1, dtype=np.int64)
    fpos[free] = np.arange(free.size)

    pert_mat = None
    if pert is not None:
        if pert.shape == ens.shape:
            pert_mat = pert
        else:
            print(
                f"  boreholes: the perturbed models have shape {pert.shape}, "
                f"the ensemble {ens.shape} - perturbed models not drawn."
            )

    profiles, npz, hdr, names = [], {}, [], set()
    npz_p, hdr_p = {}, []

    for spec in specs:
        nm = str(spec.get("name", f"BH{len(profiles) + 1}"))
        nm0, dup = nm, 1
        while nm in names:  # names key the .npz arrays: keep unique
            dup += 1
            nm = f"{nm0}_{dup}"
        if nm != nm0:
            print(f"  borehole name '{nm0}' already used - renamed '{nm}'.")
        names.add(nm)
        try:
            x_m, y_m, lat, lon = borehole_resolve_xy(
                spec, utm_e, utm_n, utm_zone, utm_north
            )
        except KeyError as exc:
            print(f"  borehole '{nm}': missing key {exc} - skipped.")
            continue
        except KmUnitError:
            raise                       # a metre value: stop, do not skip
        except ValueError as exc:
            print(f"  {exc} - skipped.")
            continue

        dz = km_to_m(spec.get("dz", 0.05), name=f"borehole '{nm}' dz")
        zb_km = spec.get("z_bot", zlim_km[1] if zlim_km is not None else 20.0)
        zb = km_to_m(zb_km, name=f"borehole '{nm}' z_bot")
        zt_raw = spec.get("z_top", "surface")
        if isinstance(zt_raw, str) and zt_raw.strip().lower() == "surface":
            zt = mesh.surface_m(x_m, y_m, dz, zb, er)
            if zt is None:
                print(
                    f"  borehole '{nm}': no non-air element above "
                    f"z_bot={zb_km} km at this position - skipped."
                )
                continue
            print(f"  {nm}: z_top='surface' -> {zt / 1000.0:.3f} km")
        else:
            zt = km_to_m(zt_raw, name=f"borehole '{nm}' z_top")
        if zb <= zt or dz <= 0.0:
            print(f"  borehole '{nm}': need z_bot > z_top and dz > 0 - skipped.")
            continue

        per_dec = spec.get("per_decade")
        if per_dec is None:
            depth = np.arange(zt, zb + 0.5 * dz, dz)
        else:
            # log-spaced levels below the top (for a logarithmic depth axis):
            # per_decade levels per decade from z_first (km, default 1e-4 =
            # 0.1 m) below z_top to z_bot; dz is then only the scan step of
            # z_top = "surface"
            try:
                n_dec = int(per_dec)
                z_first = km_to_m(spec.get("z_first", 1.0e-4),
                                  name=f"borehole '{nm}' z_first")
            except (TypeError, ValueError) as exc:
                if isinstance(exc, KmUnitError):
                    raise
                print(f"  borehole '{nm}': per_decade must be an int >= 1 "
                      f"({exc}) - skipped.")
                continue
            if n_dec < 1 or not z_first > 0.0 or zb - zt <= z_first:
                print(f"  borehole '{nm}': per_decade needs an int >= 1 and "
                      f"0 < z_first < z_bot - z_top - skipped.")
                continue
            n_lvl = int(np.ceil(np.log10((zb - zt) / z_first) * n_dec)) + 1
            depth = zt + np.geomspace(z_first, zb - zt, max(n_lvl, 2))
        elem = mesh.locate(x_m, y_m, depth)
        reg = np.where(elem >= 0, er[np.maximum(elem, 0)], -1)
        n_hit = int(np.sum(reg > 0))
        print(
            f"  {nm}: x={x_m / 1000.0:.3f} km, y={y_m / 1000.0:.3f} km, "
            f"{depth.size} levels, {n_hit} in non-air elements"
        )
        if n_hit == 0:
            print(f"  borehole '{nm}': profile is entirely air/outside - skipped.")
            continue

        order = borehole_expand_what(
            spec.get("what", ["avg", "percentiles"]), value_keys, percentiles
        )
        # reference line: listed explicitly in "what" (forces it on), or added
        # last when ref_default is on and the entry does not say ref=False
        if ref_el is None:
            order = [k for k in order if k != "ref"]
        elif "ref" not in order and ref_default and spec.get("ref", True):
            order.append("ref")
        radius_m, order = _borehole_radius_request(
            spec, order, radius_km, radius_stat, nm
        )
        lines = {}
        for k in order:
            if (k == "ensemble" or k in BOREHOLE_DENSITY_KEYS
                    or k in BOREHOLE_RADIUS_KEYS):
                continue
            if k == "ref":
                lines[k] = np.where(
                    elem >= 0, 10.0 ** ref_el[np.maximum(elem, 0)], np.nan
                )
                continue
            if k == "best":
                vec = ens[best_i]
            elif k in BOREHOLE_SIGMA_Q:
                vec = np.percentile(ens, BOREHOLE_SIGMA_Q[k], axis=0)
            else:
                vec = stat_map[k][0]
            lines[k] = borehole_values(vec, reg, fixed, fpos)
        # all members along the borehole: needed for the "ensemble" lines and
        # for the histogram of the density items ("heatmap", "isolines")
        want_dens = any(k in BOREHOLE_DENSITY_KEYS for k in order)
        need_all = "ensemble" in order or want_dens
        ens_all = borehole_values(ens, reg, fixed, fpos) if need_all else None
        pert_all = (
            borehole_values(pert_mat, reg, fixed, fpos)
            if (pert_mat is not None and need_all)
            else None
        )
        ens_lines = ens_all if "ensemble" in order else None
        heat = heat_edges = None
        if want_dens:
            try:
                # one set of bins for both ensembles (bin width changes the
                # fractions, so equal colours need equal bins)
                heat_edges = borehole_edges(
                    spec,
                    ens_all
                    if pert_all is None
                    else np.concatenate((ens_all.ravel(), pert_all.ravel())),
                    cs,
                    default_bins=heat_bins,
                    glob_xlim=xlim,
                )
                if heat_edges is None:
                    print(f"  borehole '{nm}': density - nothing to bin.")
            except ValueError as exc:
                print(f"  {exc} - density (heat map / isolines) skipped.")
            if heat_edges is None:
                order = [k for k in order if k not in BOREHOLE_DENSITY_KEYS]
            else:
                heat = borehole_heatmap(ens_all, heat_edges)
                _dk = [k for k in order if k in BOREHOLE_DENSITY_KEYS]
                print(
                    f"  {nm}: density ({' + '.join(_dk)}), "
                    f"{heat.shape[1]} bins, {cs['norm']} colour scale"
                )
        pert_prof = None
        if pert_mat is not None:
            pert_prof = borehole_second_source(
                pert_all, pert_mat, best_i, order, lines, reg, fixed, fpos,
                heat_edges, percentiles,
            )
        # statistics over a horizontal disc around the borehole: the element
        # search is done once, the values are reduced member by member and the
        # members then combined (mean of the means, median of the medians)
        disc_mem, disc_n = {}, None
        if radius_m is not None:
            stats = [k[4:] for k in order if k in BOREHOLE_RADIUS_KEYS]
            dx, dy = borehole_disc_points(radius_m, radius_points)
            el_d = mesh.locate_many(x_m + dx, y_m + dy, depth)
            reg_d = np.where(el_d >= 0, er[np.maximum(el_d, 0)], -1)

            def _disc_lines(mat, reg_d=reg_d, stats=stats):
                res, n_g = borehole_disc_stats(
                    mat, reg_d, fixed, fpos, stats=stats, min_frac=radius_min_frac
                )
                out = {
                    "rad_" + s: 10.0 ** (np.mean if s == "avg" else np.median)(
                        res[s], axis=0
                    )
                    for s in stats
                }
                return out, {"rad_" + s: 10.0 ** res[s] for s in stats}, n_g

            d_lines, disc_mem, disc_n = _disc_lines(ens)
            lines.update(d_lines)
            n_blank = int(np.sum(~np.isfinite(d_lines["rad_" + stats[0]])))
            print(
                f"  {nm}: radius {radius_m / 1000.0:g} km, {dx.size} points, "
                f"{int(disc_n.min())} to {int(disc_n.max())} in the ground per "
                f"level, {n_blank} of {depth.size} levels blank"
            )
            if pert_prof is not None:
                p_lines, p_mem, _ = _disc_lines(pert_mat)
                pert_prof["lines"].update(p_lines)

        profiles.append(
            dict(
                name=nm,
                radius_km=None if radius_m is None else radius_m / 1000.0,
                pos_str=borehole_pos_str(
                    x_m, y_m, lat, lon, utm_e, utm_n, display_coords
                ),
                spec=spec,
                depth=depth,
                depth_top=float(zt),
                order=order,
                lines=lines,
                ens=ens_lines,
                heat=heat,
                heat_edges=heat_edges,
                n_ens=None if ens_all is None else int(ens_all.shape[0]),
                pert=pert_prof,
            )
        )

        safe = nm.replace(" ", "_")
        npz[f"depth_{safe}"] = depth
        for k, v in lines.items():
            npz[f"{k}_{safe}"] = v
        if ens_lines is not None:
            npz[f"ensemble_{safe}"] = ens_lines
        if heat is not None:
            # fractions (n_levels, n_bins); edges in log10(Ohm.m)
            npz[f"heat_{safe}"] = heat
            npz[f"heat_edges_{safe}"] = heat_edges
        hdr0 = dict(
            name=nm,
            x_m=x_m,
            y_m=y_m,
            lat=None if lat is None else float(lat),
            lon=None if lon is None else float(lon),
            z_top_m=float(zt),
            z_bot_m=float(zb),
            dz_m=float(dz),
            n_levels=int(depth.size),
        )
        if radius_m is not None:
            hdr0.update(
                radius_km=radius_m / 1000.0,
                radius_n_points=int(radius_points),
                radius_min_frac=float(radius_min_frac),
            )
            npz[f"rad_n_{safe}"] = disc_n  # points in the ground per level
            if ens.shape[0] > 1:           # per-member disc statistics
                for k, v in disc_mem.items():
                    npz[f"ensemble_{k}_{safe}"] = v
        hdr.append(
            dict(
                hdr0,
                keys=list(lines)
                + (["ensemble"] if ens_lines is not None else [])
                + ([k for k in order if k in BOREHOLE_DENSITY_KEYS]
                   if heat is not None else []),
                heat_bins=None if heat is None else int(heat.shape[1]),
            )
        )
        if pert_prof is not None:
            borehole_npz_entry(
                npz_p, hdr_p, hdr0, safe, depth, pert_prof["lines"],
                pert_prof["ens"], pert_prof["heat"], pert_prof["heat_edges"],
                density_keys=[k for k in order if k in BOREHOLE_DENSITY_KEYS],
            )
            if radius_m is not None:
                npz_p[f"rad_n_{safe}"] = disc_n
                if pert_mat.shape[0] > 1:
                    for k, v in p_mem.items():
                        npz_p[f"ensemble_{k}_{safe}"] = v

    return dict(
        profiles=profiles, npz=npz, hdr=hdr, npz_pert=npz_p, hdr_pert=hdr_p
    )


#: Long forms of Line2D keywords -> the short forms used in the style dicts.
_LINE_ALIASES = {"c": "color", "linestyle": "ls", "linewidth": "lw"}


def model_style_keys(style):
    """A borehole style dict (MOD_BH_STYLE) with "model" as the draw key "best".

    ``style`` : {draw key: Line2D keywords} or None.  Returns a new dict in
    which the key "model" is renamed to "best" (the draw key of the single
    model in sample_boreholes() / femtic_viz.plot_boreholes()) and the long
    keywords c / linestyle / linewidth are written color / ls / lw, so that
    two style layers cannot give matplotlib both forms.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic); AI-generated -- review.
    """
    st = {
        key: {_LINE_ALIASES.get(k, k): v for k, v in dict(val).items()}
        for key, val in dict(style or {}).items()
    }
    if "model" in st:
        st["best"] = {**st.get("best", {}), **st.pop("model")}
    return st


def sample_model_boreholes(
    specs,
    *,
    mesh,
    struct,
    utm,
    ref_el=None,
    ref_default=True,
    ocean_rho=0.25,
    zlim_km=None,
    display_coords="model",
    out=True,
    radius_km=None,
    radius_stat=("avg", "med"),
    radius_points=500,
    radius_min_frac=0.25,
):
    """Sample ONE model (block file) along vertical boreholes.

    The single-model counterpart of sample_boreholes(), which does the work:
    the model is passed as an "ensemble" of one member.

    Parameters
    ----------
    specs : list of dict
        Borehole entries (MOD_BH) after expand_site_templates().  Keys:
        name, x / y (model-local km, (value, "utm") in km, or degrees tagged
        "latlon" / "lonlat": x = longitude, y = latitude),
        z_top (km or "surface"), z_bot (km), dz (km), xlim (Ohm.m), what
        (list of "model" and "ref"; the model is always drawn), ref (False =
        no reference line), style ({"model": ..., "ref": ...}); the Line2D
        keywords color, ls, lw, marker may also be given directly (model
        line).  Ensemble items of "what" are ignored with a note.
    mesh : BoreholeMesh
    struct : dict
        Region structure of the model (_read_resistivity_block_struct).
    utm : (utm_e, utm_n, zone, north)
        Mesh-centre UTM origin (entries may be None without sites).
    ref_el, ref_default, ocean_rho, zlim_km, display_coords, radius_km,
    radius_stat, radius_points, radius_min_frac
        As in sample_boreholes(); here "rad_avg" / "rad_med" are simply the
        mean (of log10 rho) and median of the model over the disc.

    Returns
    -------
    dict(profiles, npz, hdr)
        ``profiles`` : profile dicts for femtic_viz.plan_borehole_figures()
        (the model line has the draw key "best"); ``npz`` : arrays
        depth_<name> [m], model_<name> and ref_<name> [Ohm.m]; ``hdr`` : one
        dict per borehole (position, depth range, keys).

    Raises ValueError when the model does not fit the mesh.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic); AI-generated -- review.
    """
    prepared, dropped = [], []
    for spec in specs:
        sp = dict(spec)  # never change the caller's entry
        what = sp.get("what", ["model"])
        what = [what] if isinstance(what, str) else list(what)
        keys = ["best"]
        for item in what:
            if item == "ref":
                if "ref" not in keys:
                    keys.append("ref")
            elif item in BOREHOLE_RADIUS_KEYS:
                if item not in keys:
                    keys.append(item)
            elif item not in ("model", "best") and item not in dropped:
                dropped.append(item)
        sp["what"] = keys
        style = model_style_keys(sp.get("style"))
        direct = {
            _LINE_ALIASES.get(k, k): sp.pop(k)
            for k in ("color", "c", "ls", "linestyle", "lw", "linewidth",
                      "marker")
            if k in sp
        }
        if direct:
            style["best"] = {**direct, **style.get("best", {})}
        sp["style"] = style
        prepared.append(sp)
    if dropped:
        print(
            f"  MOD_BH 'what': {dropped} are ensemble items - ignored for a "
            f"single model."
        )

    free = np.asarray(struct["free_idx"], dtype=np.int64)
    vec = np.log10(np.asarray(struct["region_rho"], dtype=float)[free])
    res = sample_boreholes(
        prepared,
        mesh=mesh,
        struct=struct,
        ens=vec[None, :],
        stat_map={},
        value_keys=[],
        best_i=0,
        percentiles=[],
        utm=utm,
        cs=None,
        ref_el=ref_el,
        ref_default=ref_default,
        ocean_rho=ocean_rho,
        zlim_km=zlim_km,
        display_coords=display_coords,
        radius_km=radius_km,
        radius_stat=radius_stat,
        radius_points=radius_points,
        radius_min_frac=radius_min_frac,
    )
    npz = {
        ("model_" + k[len("best_"):] if k.startswith("best_") else k): v
        for k, v in res["npz"].items()
    }
    hdr = [
        dict(
            {k: v for k, v in h.items() if k != "heat_bins"},
            keys=["model" if k == "best" else k for k in h["keys"]],
        )
        for h in res["hdr"]
    ]
    if out:
        print(f"  {len(res['profiles'])} borehole profile(s)")
    return dict(profiles=res["profiles"], npz=npz, hdr=hdr)


# ---------------------------------------------------------------------------
# Directory scan report -- appended to the parameter summary (.md) of
# femtic_ens_post.py / femtic_ens_repair.py (these helpers used to be copied
# into both scripts "and kept in step by hand"; they were identical).
# ---------------------------------------------------------------------------

def _scan_reason_text(nrms_max):
    """Reason key -> one-line meaning, in report order."""
    return {
        "no_cnv_file":       "convergence file (CNV_FILE) not found in the directory",
        "cnv_unreadable":    "convergence file has no usable header row",
        "cnv_no_iterations": "convergence file has no iteration > 0",
        "rejected_nrms":     f"best nRMS (iterations > 0) above NRMS_MAX = {nrms_max}",
        "no_model_file":     "no resistivity_block_iter<N>.dat for the best "
                             "iteration and no usable fallback",
        "no_perturbed_file": "perturbed reference model (ENS_PERTURBED_FILE) "
                             "not found",
        "no_initial_file":   "initial model (ENS_INITIAL_FILE) not found",
    }



def _index_check(matches, ensemble_name, index_range):
    """Compare the numbers in the member names with the expected indices.

    A member directory is expected to be called ``<ensemble_name><index>``
    (optionally followed by more text, e.g. ``_restart``), with indices
    running over a contiguous range. Returns None if no name carries a
    number, else a dict with: lo, hi, n_expected, inferred (bool), no_match
    (expected indices with no name at all), only_files (matched only by
    something that is not a directory), dup (index -> names, if more than
    one name carries the index), outside (names whose index is outside the
    range), unnumbered (names without a number right after the prefix).
    """
    import re as _re
    by_idx = {}
    unnumbered = []
    for name, is_dir in matches:
        rest = name[len(ensemble_name):] if name.startswith(ensemble_name) else name
        m = _re.match(r"\d+", rest)
        if m:
            by_idx.setdefault(int(m.group()), []).append((name, is_dir))
        else:
            unnumbered.append(name)
    if index_range is not None:
        lo, hi = int(index_range[0]), int(index_range[1])
        inferred = False
    elif by_idx:
        lo, hi = min(by_idx), max(by_idx)
        inferred = True
    else:
        return None
    return dict(
        lo=lo, hi=hi, n_expected=max(hi - lo + 1, 0), inferred=inferred,
        no_match=[i for i in range(lo, hi + 1) if i not in by_idx],
        only_files=[i for i in range(lo, hi + 1)
                    if i in by_idx and not any(d for _, d in by_idx[i])],
        dup={i: [n for n, _ in v] for i, v in sorted(by_idx.items()) if len(v) > 1},
        outside=sorted(n for i, v in by_idx.items() if i < lo or i > hi
                       for n, _ in v),
        unnumbered=sorted(unnumbered),
    )



def build_scan_report(not_accepted, fallback, matches, n_scanned, n_accepted,
                      ensemble_dir, ensemble_name, nrms_max, index_range=None):
    """Markdown section explaining why directories are not in the ensemble.

    Parameters
    ----------
    not_accepted : list of dict(label, reason, detail)
        One entry per scanned directory that was not accepted.
    fallback : list of dict(label, best_iter, best_nrms, used_iter, used_nrms)
        Accepted members whose best iteration had no block file.
    matches : list of (name, is_dir)
        EVERY entry of ``ensemble_dir`` that matches ``ensemble_name + "*"``,
        directory or not (the non-directories are not scanned).
    n_scanned, n_accepted : int
        Directories scanned / accepted.
    index_range : (first, last) or None
        Expected member numbers (inclusive), e.g. (0, 255) for 256 members.
        None = the range found in the names (cannot see a missing first or
        last member).

    Returns plain-ASCII text (names with other characters get "?").
    """
    def esc(s):
        s = str(s).replace("|", "/").replace("\n", " ")
        return s.encode("ascii", "replace").decode("ascii")

    def idx_list(v, n=100):
        s = ", ".join(str(i) for i in v[:n])
        return s + (f", ... ({len(v)} in total)" if len(v) > n else "")

    texts = _scan_reason_text(nrms_max)
    ignored = [n for n, is_dir in matches if not is_dir]
    lines = ["", "## Directory scan report", "",
             f"- Searched for `{esc(ensemble_name)}*` in `{esc(ensemble_dir)}`",
             f"- Glob matches: {len(matches)}",
             f"- Directories scanned: {n_scanned}"
             + (f" ({len(ignored)} match(es) not scanned: not a directory)"
                if ignored else ""),
             f"- Accepted (in the ensemble): {n_accepted}"
             + (f", {len(fallback)} of them via ITER_FALLBACK" if fallback else ""),
             f"- Not accepted: {len(not_accepted)}"]
    unaccounted = n_scanned - n_accepted - len(not_accepted)
    if unaccounted:
        lines.append(f"- WARNING: {unaccounted} scanned directories are "
                     f"neither accepted nor listed below.")

    if not_accepted:
        order = list(texts) + sorted({r["reason"] for r in not_accepted}
                                     - set(texts))
        lines += ["", "### Not accepted: count per reason", "",
                  "| Reason | Count | Meaning |", "|---|---|---|"]
        for key in order:
            n = sum(1 for r in not_accepted if r["reason"] == key)
            if n:
                lines.append(f"| {key} | {n} | {esc(texts.get(key, ''))} |")
        lines += ["", "### Not accepted: directories", "",
                  "| Directory | Reason | Detail |", "|---|---|---|"]
        for key in order:
            for r in sorted((r for r in not_accepted if r["reason"] == key),
                            key=lambda r: r["label"]):
                lines.append(f"| {esc(r['label'])} | {key} | {esc(r['detail'])} |")
    else:
        lines += ["", "All scanned directories were accepted."]

    if fallback:
        lines += ["", "### Accepted via ITER_FALLBACK", "",
                  "The best-nRMS iteration has no block file; the best "
                  "iteration that has one is used instead.", "",
                  "| Directory | Best iter | nRMS | Used iter | nRMS |",
                  "|---|---|---|---|---|"]
        for r in sorted(fallback, key=lambda r: r["label"]):
            lines.append(f"| {esc(r['label'])} | {r['best_iter']} | "
                         f"{r['best_nrms']:.4f} | {r['used_iter']} | "
                         f"{r['used_nrms']:.4f} |")

    chk = _index_check(matches, ensemble_name, index_range)
    if chk:
        lines += ["", "### Directory numbering", "",
                  f"- Expected member numbers: {chk['lo']}..{chk['hi']} "
                  f"({chk['n_expected']} members), "
                  + ("inferred from the names found" if chk["inferred"]
                     else "from ENSEMBLE_INDEX_RANGE")]
        if chk["inferred"]:
            lines.append("- An inferred range cannot show a missing first or "
                         "last member: set ENSEMBLE_INDEX_RANGE = (first, last) "
                         "to check against a known range.")
        n_before = len(lines)
        if chk["no_match"]:
            lines.append(f"- Numbers with NO matching entry at all "
                         f"({len(chk['no_match'])}): {idx_list(chk['no_match'])}. "
                         f"Nothing in the search directory starts with "
                         f"`{esc(ensemble_name)}<number>`: never created, "
                         f"deleted, renamed, or in another directory.")
        if chk["only_files"]:
            lines.append(f"- Numbers matched only by something that is not a "
                         f"directory ({len(chk['only_files'])}): "
                         f"{idx_list(chk['only_files'])} (a file, or a broken "
                         f"symbolic link).")
        if chk["dup"]:
            items = [f"{i}: " + ", ".join(esc(n) for n in v)
                     for i, v in list(chk["dup"].items())[:20]]
            lines.append(f"- Numbers matched by more than one name "
                         f"({len(chk['dup'])}): " + "; ".join(items)
                         + (" ; ..." if len(chk["dup"]) > 20 else ""))
        if chk["outside"]:
            lines.append(f"- Names with a number outside the expected range "
                         f"({len(chk['outside'])}): "
                         + ", ".join(esc(n) for n in chk["outside"][:20])
                         + (", ..." if len(chk["outside"]) > 20 else ""))
        if chk["unnumbered"]:
            lines.append(f"- Names without a number right after the prefix "
                         f"({len(chk['unnumbered'])}): "
                         + ", ".join(esc(n) for n in chk["unnumbered"][:20])
                         + (", ..." if len(chk["unnumbered"]) > 20 else ""))
        if len(lines) == n_before:
            lines.append("- Every expected number has exactly one matching "
                         "directory.")

    if ignored:
        lines += ["", "### Glob matches that are not directories (not scanned)", ""]
        lines += [f"- {esc(n)}" for n in sorted(ignored)[:50]]
        if len(ignored) > 50:
            lines.append(f"- ... and {len(ignored) - 50} more")
    return "\n".join(lines) + "\n"



def append_scan_report(report_md, summary_path, script_file):
    """Append ``report_md`` to the parameter-summary file.

    ``summary_path`` is what ``utl.write_param_summary()`` returned. If it
    cannot be appended to, the report goes to ``<script>_scan_report.md`` in
    the same directory (or next to the script) instead. Never raises on I/O
    problems -- the report is a diagnostic, not a result.
    """
    if summary_path and os.path.isfile(summary_path):
        try:
            with open(summary_path, "a") as fh:
                fh.write(report_md)
            print(f"[scan report] appended to {summary_path}")
            return summary_path
        except OSError as exc:
            print(f"[scan report] cannot append to {summary_path} ({exc}).")
    stem = os.path.splitext(os.path.basename(script_file))[0]
    base = (os.path.dirname(summary_path) if summary_path
            else os.path.dirname(os.path.abspath(script_file)))
    target = os.path.join(base, stem + "_scan_report.md")
    try:
        with open(target, "w") as fh:
            fh.write(report_md)
        print(f"[scan report] summary file not available; written to {target}")
        return target
    except OSError as exc:
        print(f"[scan report] could not be written ({exc}).")
        return None


#: What the keys of the results .npz of femtic_ens_post.py hold, by name without
#: the prefix <P>_ (see results_key_doc for the keys with a variable part).
RESULTS_KEY_DOC = {
    "model_list": "block file, best iteration, nRMS of every member",
    "ens": "log10(rho) of the ensemble models (members x free parameters)",
    "avg": "mean over the members, log10(rho)",
    "var": "variance over the members, log10(rho)^2",
    "err": "standard deviation, sqrt(var)",
    "med": "median over the members, log10(rho)",
    "mad": "median absolute deviation",
    "prc": "percentiles (levels x free parameters), log10(rho)",
    "prc_levels": "the percentile levels of prc",
    "best": "model of the best-nRMS member, log10(rho)",
    "best_member": "directory name of the best member",
    "best_file": "block file of the best member",
    "best_iter": "iteration of the best member",
    "best_nrms": "nRMS of the best member",
    "model_source": "which models <P>_ens holds: converged, perturbed or initial",
    "model_file_name": "block file the models were read from",
    "ens_perturbed": "perturbed (iter0) models of the same members, log10(rho)",
    "perturbed_file_name": "name of the perturbed reference file",
    "ens_initial": "initial (starting) models of the same members, log10(rho)",
    "initial_file_name": "name of the initial model file",
    "reference": "the unperturbed reference model (one vector), log10(rho)",
    "reference_file_name": "block file the reference model was read from",
    "stored_models": "kinds of model the file holds: ens first, then perturbed, initial, reference",
    "qratio_info": "which models the ratio qratio_* is made of (text)",
    "diff_prior": "model(ens) - model(prior), signed, log10(rho)",
    "prior": "the prior model that was subtracted, log10(rho)",
    "diff_prior_info": "statistic, kind of prior and text of diff_prior",
    "var_boot": "bootstrap variance",
    "err_boot": "bootstrap standard deviation, sqrt(var_boot)",
    "var_boot_se": "bootstrap standard error of var_boot",
    "sensitivity_kinds": "sensitivity kinds held by the sens_* keys",
    "sensitivity_key_suffixes": "key suffix of every sensitivity kind",
    "sensitivity_native_range": "native [min, max] of the five sens statistics per kind",
    "sensitivity_range_stats": "the statistics of sensitivity_native_range",
    "cell_volume": "volume of every free block, m^3",
    "simrc_coef": "log10 of the summed |SimRC regression coefficient|",
    "simrc_corr": "log10 of the summed |SimRC correlation|",
    "cov": "empirical covariance (free parameters x free parameters)",
    "cov_eigval": "eigenvalues of the low-rank covariance",
    "cov_eigvec": "eigenvectors of the low-rank covariance",
    "subsample_idx": "rows of the accepted members that were drawn",
    "subsample_n_accepted": "number of accepted members before the draw",
    "subsample_seed": "seed of the draw (-1 = none)",
    "nrms_table": "member, best iteration, nRMS, status of every scanned directory",
    "nrms_max": "NRMS_MAX of the run",
}
_SENS_STAT_DOC = {
    "mean": "mean", "median": "median", "min": "minimum", "max": "maximum",
    "std": "standard deviation",
}


def results_key_doc(name):
    """Short description of the key ``name`` (without the prefix) of a results file.

    Knows the keys of femtic_ens_post.py, including the ones with a variable
    part (``qdiff_<lo>_<hi>``, ``qdiff0_<lo>_<hi>``, ``qratio_<lo>_<hi>``,
    ``sens_<stat>`` with the kind suffix ``_cum`` / ``_vn``); "" for a key it
    does not know.
    """
    if name in RESULTS_KEY_DOC:
        return RESULTS_KEY_DOC[name]
    lv = r"(\d+(?:_\d+)?)_(\d+(?:_\d+)?)$"
    for pre, text in (
        ("qdiff0", "|P_hi - P_lo| of the iter0 models, log10(rho)"),
        ("qdiff", "|P_hi - P_lo| of the converged models, log10(rho)"),
        ("qratio", "qdiff / qdiff0: spread at iterX over spread at iter0"),
    ):
        m = re.match(pre + "_" + lv, name)
        if m:
            return text + f" (levels {m.group(1).replace('_', '.')}, {m.group(2).replace('_', '.')})"
    m = re.match(r"sens_(mean|median|min|max|std|cv)(_cum|_vn)?$", name)
    if m:
        what = ("coefficient of variation std / mean (linear)" if m.group(1) == "cv"
                else f"log10 of the ensemble {_SENS_STAT_DOC[m.group(1)]} sensitivity / its own max")
        kind = {"_cum": ", raw sensitivity", "_vn": ", volume-normalised sensitivity"}.get(m.group(2) or "", "")
        return what + kind
    return ""


def npz_inventory(path):
    """List the arrays of an .npz: ``[(key, shape, dtype), ...]`` in file order.

    Shape and dtype are read from the .npy headers inside the archive, so no
    data is loaded or decompressed beyond them (a covariance matrix costs
    nothing). A member of an unusual .npy version is loaded instead. Raises
    OSError / ValueError for a file that is not a readable .npz.
    """
    import zipfile

    out = []
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".npy"):
                    continue
                key = info.filename[:-4]
                with zf.open(info) as fh:
                    version = np.lib.format.read_magic(fh)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(fh)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(fh)
                    else:
                        shape = dtype = None
                if shape is None:
                    with np.load(path, allow_pickle=False) as z:
                        arr = z[key]
                    shape, dtype = arr.shape, arr.dtype
                out.append((key, tuple(int(v) for v in shape), np.dtype(dtype)))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path} is not an .npz file ({exc})") from exc
    return out


def _results_rows(path, prefix=None):
    """(size [bytes], header lines, rows) of an .npz for results_contents_md / _text.

    rows = [(key, shape text, type text, meaning)] in file order. Raises
    OSError / ValueError for a file that cannot be read.
    """
    inv = npz_inventory(path)
    size = os.path.getsize(path)
    keys = {k for k, _, _ in inv}
    prefixes = sorted(
        k[: -len("_ens")] for k in keys
        if k.endswith("_ens") and f"{k[: -len('_ens')]}_avg" in keys
    )
    if prefix is not None:
        prefixes = [prefix]
    shapes = {k: sh for k, sh, _ in inv}
    head = [f"{len(inv)} arrays, {size / 1.0e6:.2f} MB"]
    for pk in prefixes:
        sh = shapes.get(f"{pk}_ens")
        if sh is not None and len(sh) == 2:
            head.append(f"ensemble '{pk}': {sh[0]} members, {sh[1]} free parameters")
    rows = []
    for key, shape, dtype in inv:
        meaning = ""
        for pk in sorted(prefixes, key=len, reverse=True):
            if key.startswith(pk + "_"):
                meaning = results_key_doc(key[len(pk) + 1:])
                break
        shp = "scalar" if shape == () else str(tuple(shape))
        typ = "str" if dtype.kind == "U" else dtype.name
        rows.append((key, shp, typ, meaning))
    return size, head, rows


def results_contents_md(path, prefix=None, *, heading="Contents of the results file"):
    """The contents of an .npz as a Markdown section (never raises).

    A header (file, size, number of arrays, members and free parameters of
    the ensemble if the file holds one) and a table with key, shape, type and
    meaning of every array, in file order. The meaning is known for the keys
    of femtic_ens_post.py (``<P>_ens``, ...; the prefix ``<P>`` is found from
    the keys, or given); other files get the table without it. A file that
    cannot be read gives one line saying so.

    Parameters
    ----------
    path : str
        The .npz.
    prefix : str | None
        Key prefix of the ensemble; None = every ``<P>`` with ``<P>_ens`` and
        ``<P>_avg`` in the file.
    heading : str
        Title of the section.
    """
    def esc(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    lines = ["", f"## {heading}", "", f"- File: `{esc(path)}`"]
    try:
        _, head, rows = _results_rows(path, prefix)
    except (OSError, ValueError) as exc:
        lines += [f"- Not listed: {esc(exc)}", ""]
        return "\n".join(lines)
    lines += [f"- {h[0].upper() + h[1:]}" for h in head]
    lines += ["", "| Key | Shape | Type | Meaning |", "|---|---|---|---|"]
    lines += [f"| `{esc(k)}` | {shp} | {typ} | {esc(m)} |" for k, shp, typ, m in rows]
    return "\n".join(lines) + "\n"


def results_contents_text(path, prefix=None):
    """The contents of an .npz as plain ASCII text with aligned columns (never raises).

    The same list as results_contents_md(): key, shape, type and meaning of
    every array, in file order, under a header line with the file, the
    number of arrays and the size.
    """
    try:
        _, head, rows = _results_rows(path, prefix)
    except (OSError, ValueError) as exc:
        return f"Contents of {path}: not listed ({exc})"
    cols = [("key", 0), ("shape", 1), ("type", 2), ("meaning", 3)]
    width = [max([len(c)] + [len(r[i]) for r in rows]) for c, i in cols]
    def fmt(vals):
        return "  ".join(str(v).ljust(w) for v, w in zip(vals, width)).rstrip()
    out = [f"Contents of {path}:"]
    out += [f"  {h}" for h in head]
    out += ["", "  " + fmt([c for c, _ in cols]),
            "  " + "  ".join("-" * w for w in width)]
    out += ["  " + fmt(r) for r in rows]
    return "\n".join(out)


def print_results_contents(path, prefix=None):
    """Print results_contents_text(path, prefix) (never raises)."""
    print("\n" + results_contents_text(path, prefix) + "\n")


def append_results_contents(npz_path, summary_path, script_file, prefix=None):
    """Append the contents of the results .npz to the parameter summary.

    ``summary_path`` is what ``utl.write_param_summary()`` returned. If it
    cannot be appended to, the list goes to ``<script>_results_contents.md``
    next to it (or the script). Never raises on I/O problems or an unreadable
    .npz -- the list is documentation, not a result. Returns the path written,
    or None.
    """
    md = results_contents_md(npz_path, prefix)
    if summary_path and os.path.isfile(summary_path):
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write(md)
            print(f"[results contents] listed in {summary_path}")
            return summary_path
        except OSError as exc:
            print(f"[results contents] cannot append to {summary_path} ({exc}).")
    stem = os.path.splitext(os.path.basename(script_file))[0]
    base = (os.path.dirname(summary_path) if summary_path
            else os.path.dirname(os.path.abspath(script_file)))
    target = os.path.join(base, stem + "_results_contents.md")
    try:
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"[results contents] summary file not available; written to {target}")
        return target
    except OSError as exc:
        print(f"[results contents] could not be written ({exc}).")
        return None


def resolve_model_files(
    spec,
    iteration="last",
    *,
    cnv_name=None,
    block_name="resistivity_block_iter{n}.dat",
    base_dir=None,
    out=True,
):
    """Resolve which resistivity-block files a single-model script plots.

    Used by ``femtic_mod_plot_slice.py``, ``femtic_mod_plot_bh.py`` and
    ``femtic_mod_plot_3d.py`` (one figure per returned model).  Every entry is
    a model of its own: the entries do not form an ensemble.

    Parameters
    ----------
    spec : str | Path | sequence of those
        Each entry is one of

        * a **block file** (``resistivity_block_iterN.dat``), used as given
          (``iteration`` does not apply to it);
        * a **results file** (``results_iterN.h5``): stands for the block file
          of the same iteration in the same directory (the HDF5 file itself is
          not read; ``iteration`` does not apply);
        * a **run directory**: the block file is chosen by ``iteration``
          (``femtic.cnv`` of that directory is read where it is needed);
        * a **glob pattern** (``*``, ``?``, ``[``), expanded and sorted;
          each hit is a file or a run directory as above.
    iteration : str | int | sequence
        Applies to run directories.  ``"last"`` = the iteration of the last
        row of ``femtic.cnv`` (what ``femtic_ens_post.py`` takes as the
        best-fit model of a converged member); ``"best"`` = the iteration of
        the row with the lowest nRMS; an integer ``N`` (or ``"iterN"``) =
        ``resistivity_block_iterN.dat``, ``0`` being the starting model (for
        an RTO member the perturbed prior).  A list gives one model per
        selector and run, grouped by run (e.g. ``[0, "last"]`` = prior and
        best-fit figure of each member).
    cnv_name : str | sequence of str | None
        Name(s) of the convergence file inside a run directory (candidates
        in order of preference, see :func:`find_cnv_file`); ``None`` =
        :data:`CNV_DEFAULT_NAMES`.
    block_name : str
        File name pattern of a block file; ``{n}`` is the iteration.
    base_dir : str | None
        Directory that relative entries (also relative globs) start from;
        None = the current directory.  ``~`` is expanded in either case.
    out : bool
        Print one line per model and a warning for every entry skipped.

    Returns
    -------
    list of dict
        Keys ``file`` (block file), ``dir`` (its directory), ``label`` (run
        directory name, made unique), ``tag`` (``"iter21"``), ``iter`` (int
        or None if it cannot be told), ``nrms`` and ``alpha`` (float or
        None, from ``femtic.cnv`` when that has a row of this iteration),
        ``selector``.  Entries without a block file are left out, and a block
        file reached twice (e.g. a run directory and its results file) is
        listed once.

    Raises
    ------
    ValueError
        for an unknown ``iteration`` selector.
    """
    import glob as _glob

    sels = []
    for s in (list(iteration) if isinstance(iteration, (list, tuple))
              else [iteration]):
        if isinstance(s, bool):
            raise ValueError(f"iteration: {s!r} is not a selector")
        if isinstance(s, (int, np.integer)):
            sels.append(int(s))
            continue
        t = str(s).strip().lower()
        if t in ("last", "best"):
            sels.append(t)
        elif re.fullmatch(r"(iter)?\d+", t):
            sels.append(int(re.sub(r"\D", "", t)))
        else:
            raise ValueError(
                f"iteration: {s!r} - use 'last', 'best', an integer or 'iterN'")
    if not sels:
        raise ValueError("iteration: empty selector list")

    entries = ([spec] if isinstance(spec, (str, os.PathLike))
               else list(spec or []))
    paths = []
    for e in entries:
        e = os.path.expanduser(str(e))
        is_glob = any(ch in e for ch in "*?[")
        if base_dir and not os.path.isabs(e):
            root = str(base_dir)
            # the base directory is taken literally, only the entry is a pattern
            e = os.path.join(_glob.escape(root) if is_glob else root, e)
        if is_glob:
            hits = sorted(_glob.glob(e))
            if not hits and out:
                print(f"resolve_model_files: no match for {e}")
            paths.extend(hits)
        else:
            paths.append(e)

    def _cnv_rows(d):
        try:
            p = str(resolve_cnv_path(d, cnv_name))
            if not os.path.isfile(p):
                return []
            return read_cnv(p)["rows"]
        except (ValueError, OSError):
            return []

    def _row_of(rows, n):
        hit = [r for r in rows if int(round(r["Iter"])) == n]
        return hit[-1] if hit else None

    models = []
    for p in paths:
        if os.path.isdir(p):
            d = os.path.normpath(p)
            rows = _cnv_rows(d)
            for sel in sels:
                if sel == "last":
                    if not rows:
                        if out:
                            print(f"resolve_model_files: {d}: no usable "
                                  "convergence file - 'last' skipped")
                        continue
                    n = int(round(rows[-1]["Iter"]))
                elif sel == "best":
                    ok = [r for r in rows if np.isfinite(r.get("RMS", np.nan))]
                    if not ok:
                        if out:
                            print(f"resolve_model_files: {d}: no usable "
                                  "convergence file - 'best' skipped")
                        continue
                    n = int(round(min(ok, key=lambda r: r["RMS"])["Iter"]))
                else:
                    n = sel
                f = os.path.join(d, block_name.format(n=n))
                if not os.path.isfile(f):
                    if out:
                        print(f"resolve_model_files: {f} not found - skipped")
                    continue
                r = _row_of(rows, n)
                models.append(dict(
                    file=f, dir=d, label=os.path.basename(os.path.abspath(d)),
                    tag=f"iter{n}", iter=n,
                    nrms=float(r["RMS"]) if r and "RMS" in r else None,
                    alpha=float(r["Alpha"]) if r and "Alpha" in r else None,
                    selector=sel))
        elif os.path.isfile(p):
            d = os.path.dirname(os.path.abspath(p))
            m = re.search(r"iter(\d+)", os.path.basename(p))
            n = int(m.group(1)) if m else None
            f = p
            if p.lower().endswith(".h5"):
                # a results file stands for the block file of its iteration
                if n is None:
                    if out:
                        print(f"resolve_model_files: {p}: no 'iterN' in the "
                              "name - skipped")
                    continue
                f = os.path.join(d, block_name.format(n=n))
                if not os.path.isfile(f):
                    if out:
                        print(f"resolve_model_files: {f} (model of "
                              f"{os.path.basename(p)}) not found - skipped")
                    continue
            r = _row_of(_cnv_rows(d), n) if n is not None else None
            models.append(dict(
                file=f, dir=d, label=os.path.basename(d),
                tag=f"iter{n}" if n is not None
                else os.path.splitext(os.path.basename(p))[0],
                iter=n,
                nrms=float(r["RMS"]) if r and "RMS" in r else None,
                alpha=float(r["Alpha"]) if r and "Alpha" in r else None,
                selector=None))
        elif out:
            print(f"resolve_model_files: {p} not found - skipped")

    unique, files_seen, names_used = [], set(), set()
    for m in models:
        real = os.path.realpath(m["file"])
        if real in files_seen:
            continue
        files_seen.add(real)
        base, k = m["label"], 1
        while (m["label"], m["tag"]) in names_used:
            k += 1
            m["label"] = f"{base}_{k}"
        names_used.add((m["label"], m["tag"]))
        unique.append(m)
    models = unique
    if out:
        for m in models:
            nr = "n/a" if m["nrms"] is None else f"{m['nrms']:.4f}"
            print(f"  model {m['label']} / {m['tag']}  nRMS={nr}  {m['file']}")
    return models


def anchor_path(path, base_dir=None):
    """Expand ``~`` in ``path`` and anchor a relative path at ``base_dir``.

    None (or "") gives None; an absolute path is returned as it is; without a
    ``base_dir`` a relative path stays relative to the current directory.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic).
    """
    if path is None or str(path) == "":
        return None
    p = os.path.expanduser(str(path))
    if base_dir and not os.path.isabs(p):
        p = os.path.join(str(base_dir), p)
    return p


def find_run_file(spec, run_dir, base_dir=None):
    """Path of a file that belongs to one model run (mesh, site list, ...).

    Parameters
    ----------
    spec : str | Path | None
        The setting of the calling script.  An absolute path (``~`` is
        expanded) is used as it is; a relative one is looked for in
        ``run_dir`` first and then in ``base_dir``, so a file kept with every
        run takes precedence over a common one.
    run_dir : str | None
        Directory of the model.
    base_dir : str | None
        Working directory of the script.

    Returns
    -------
    str | None
        The path of the existing file; None if ``spec`` is None / "" or no
        such file exists.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic).
    """
    if spec is None or str(spec) == "":
        return None
    p = os.path.expanduser(str(spec))
    if os.path.isabs(p):
        return p if os.path.isfile(p) else None
    for d in (run_dir, base_dir):
        if d:
            q = os.path.normpath(os.path.join(str(d), p))
            if os.path.isfile(q):
                return q
    return None


def model_output_stem(model, kind, *, out_dir=None, prefix=None,
                      prefix_dir=True, base_dir=None):
    """Output path, without extension, of one figure of one model.

    Parameters
    ----------
    model : dict
        An entry of :func:`resolve_model_files` (keys ``dir``, ``label``,
        ``tag``).
    kind : str
        Last part of the file name (``"slices"``, ``"boreholes"``, ``"3d"``).
    out_dir : str | None
        One directory for all figures (a relative one starts at
        ``base_dir``), used as given.  None = per model, see ``prefix``.
    prefix : str | None
        Put in front of every file name; with ``out_dir`` None it also names a
        sub-directory of the model directory (if ``prefix_dir``).
    prefix_dir : bool
        False = no sub-directory, write into the model directory itself.
    base_dir : str | None
        Working directory of the script.

    Returns
    -------
    str
        ``<directory>/[<prefix>_]<label>_<tag>_<kind>``.  The directory is not
        created here.

    Added 2026-11-26, Claude Sonnet 5.5 (Anthropic).
    """
    if out_dir:
        directory = anchor_path(out_dir, base_dir)
    elif prefix and prefix_dir:
        directory = os.path.join(model["dir"], str(prefix))
    else:
        directory = model["dir"]
    name = f"{model['label']}_{model['tag']}_{kind}"
    if prefix:
        name = f"{prefix}_{name}"
    return os.path.join(directory, name)


# ============================================================================
# SECTION 7: CLI wrapper for unified module
# ============================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    CLI entry point for femtic.py with subcommands:

    - femtic-to-npz
    - npz-to-vtk
    - npz-to-femtic
    - iso-to-aniso-block
    - edi-to-observe
    """
    import argparse

    ap = argparse.ArgumentParser(
        description="Unified FEMTIC utilities: ensembles, mesh↔NPZ↔VTK/FEMTIC."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # femtic-to-npz
    p_m2n = sub.add_parser(
        "femtic-to-npz",
        help="Build FEMTIC mesh + region + element NPZ from mesh.dat and block.",
    )
    p_m2n.add_argument("--mesh", required=True, help="Path to FEMTIC mesh.dat.")
    p_m2n.add_argument(
        "--rho-block",
        required=True,
        help="Path to resistivity_block_iterX.dat.",
    )
    p_m2n.add_argument("--out-npz", required=True, help="Output NPZ file.")

    # npz-to-vtk
    p_n2v = sub.add_parser(
        "npz-to-vtk",
        help="Export FEMTIC NPZ model to VTK/VTU unstructured grid.",
    )
    p_n2v.add_argument("--npz", required=True, help="Input NPZ file.")
    p_n2v.add_argument("--out-vtu", required=True, help="Output VTU file.")
    p_n2v.add_argument("--out-legacy", default=None, help="Optional legacy .vtk file.")
    p_n2v.add_argument(
        "--scalar",
        default="log10_resistivity",
        help="Cell scalar name for plotting (default 'log10_resistivity').",
    )

    # hdf5-to-npz
    p_h2n = sub.add_parser(
        "hdf5-to-npz",
        help="Convert FEMTIC-style HDF5 (written by npz-to-hdf5) back to NPZ.",
    )
    p_h2n.add_argument("--hdf5", required=True, help="Input HDF5 file.")
    p_h2n.add_argument("--out-npz", required=True, help="Output NPZ file.")
    p_h2n.add_argument(
        "--group",
        default="femtic_model",
        help="HDF5 group containing the FEMTIC datasets (default 'femtic_model').",
    )

    # netcdf-to-npz
    p_nc2n = sub.add_parser(
        "netcdf-to-npz",
        help="Convert FEMTIC-style NetCDF (written by npz-to-netcdf) back to NPZ.",
    )
    p_nc2n.add_argument("--netcdf", required=True, help="Input NetCDF file.")
    p_nc2n.add_argument("--out-npz", required=True, help="Output NPZ file.")

    # npz-to-femtic
    p_n2f = sub.add_parser(
        "npz-to-femtic",
        help="Recreate FEMTIC mesh.dat and resistivity_block from NPZ.",
    )
    p_n2f.add_argument("--npz", required=True, help="Input NPZ file.")
    p_n2f.add_argument("--mesh-out", required=True, help="Output mesh.dat.")
    p_n2f.add_argument(
        "--rho-block-out",
        required=True,
        help="Output resistivity_block_iterX.dat.",
    )
    p_n2f.add_argument(
        "--format",
        dest="fmt",
        default="{:.6g}",
        help='Float format for resistivity and bounds (default "{:.6g}").',
    )

    # npz-ellipsoid-fill
    p_ell = sub.add_parser(
        "npz-ellipsoid-fill",
        help="Create a new region and fill an ellipsoid (by element centroids) in an element NPZ model.",
    )
    p_ell.add_argument("npz_in", help="Input element NPZ (from mesh-and-block-to-npz).")
    p_ell.add_argument("npz_out", help="Output element NPZ.")
    p_ell.add_argument(
        "--center",
        nargs=3,
        type=float,
        required=True,
        metavar=("CX", "CY", "CZ"),
        help="Ellipsoid center (cx cy cz) in model coordinates.",
    )
    p_ell.add_argument(
        "--axes",
        nargs=3,
        type=float,
        required=True,
        metavar=("A", "B", "C"),
        help="Ellipsoid semi-axes (a b c), must be > 0.",
    )
    p_ell.add_argument(
        "--angles",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("A1", "A2", "A3"),
        help="Rotation angles in degrees. Interpretation depends on --angle-convention.",
    )

    p_ell.add_argument(
        "--angle-convention",
        choices=["zyx", "sds"],
        default="zyx",
        help=(
            "Angle convention for --angles: "
            "'zyx' = intrinsic Z-Y-X (yaw, pitch, roll); "
            "'sds' = strike/dip/slant (Rz(strike)@Rx(dip)@Rz(slant))."
        ),
    )
    p_ell.add_argument(
        "--fill",
        type=float,
        required=True,
        help="Fill value (interpretation depends on --fill-space).",
    )
    p_ell.add_argument(
        "--fill-space",
        choices=["log10", "rho"],
        default="log10",
        help="Interpretation of --fill: 'log10' (default) or 'rho' (Ohm m).",
    )
    p_ell.add_argument(
        "--fill-flag",
        type=int,
        default=0,
        choices=[0, 1],
        help="Flag for the new region: 0=free (default), 1=fixed.",
    )
    p_ell.add_argument(
        "--fill-bounds",
        nargs=2,
        type=float,
        default=None,
        metavar=("RHO_LO", "RHO_HI"),
        help="Optional bounds for the new region (rho_lower rho_upper) in Ohm m.",
    )
    p_ell.add_argument(
        "--fill-n",
        type=float,
        default=1.0,
        help="Optional 'n' value for the new region (default 1.0).",
    )
    p_ell.add_argument(
        "--no-respect-fixed",
        action="store_true",
        help="If set, also modify elements in fixed regions (NOT recommended).",
    )

    # iso-to-aniso-block
    p_i2a = sub.add_parser(
        "iso-to-aniso-block",
        help="Convert a v4 (isotropic) resistivity_block_iterX.dat to v5 (anisotropic) format.",
    )
    p_i2a.add_argument("--in", dest="block_in", required=True, help="Input v4 resistivity block.")
    p_i2a.add_argument("--out", dest="block_out", required=True, help="Output v5 resistivity block.")
    p_i2a.add_argument(
        "--aniso-regions",
        nargs="+",
        type=int,
        default=None,
        metavar="IREG",
        help="Region indices to mark anisotropic (default: none — format conversion only).",
    )
    p_i2a.add_argument(
        "--aniso-type",
        type=int,
        default=1,
        choices=[1, 2],
        help="1=transverse isotropy (default), 2=general anisotropy.",
    )
    p_i2a.add_argument("--rhoyy-ratio", type=float, default=1.0, help="rhoYY = rhoXX * ratio (default 1.0).")
    p_i2a.add_argument("--rhozz-ratio", type=float, default=1.0, help="rhoZZ = rhoXX * ratio (general anisotropy only).")
    p_i2a.add_argument("--strike", type=float, default=0.0, help="Strike angle in degrees (default 0.0).")
    p_i2a.add_argument("--dip", type=float, default=0.0, help="Dip angle in degrees (default 0.0).")
    p_i2a.add_argument("--slant", type=float, default=0.0, help="Slant angle in degrees (general anisotropy only).")
    p_i2a.add_argument("--free-strike", action="store_true", help="Leave strike free (default: fixed).")
    p_i2a.add_argument("--free-dip", action="store_true", help="Leave dip free (default: fixed).")
    p_i2a.add_argument("--free-slant", action="store_true", help="Leave slant free (default: fixed).")

    # edi-to-observe
    p_e2o = sub.add_parser(
        "edi-to-observe",
        help="Convert a set of EDI files to a FEMTIC observe.dat (MT only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Read one or more EDI files and write a FEMTIC-style observe.dat.\n\n"
            "Site positions must be supplied as model-frame (x, y) via the\n"
            "--xy-csv option (a CSV file with columns: station,x_m,y_m) or by\n"
            "embedding x_m / y_m keys in the EDI HEADER (not standard).\n\n"
            "Station lines are written as 'ID H-ID [owner] [E-type] X_km Y_km'\n"
            "(IDs 1..N, positions converted from m to km); the EDI station names\n"
            "can be saved with --id-map.  Use --dummy-vtf for the OWNER_ELEMENT -1\n"
            "layout with dummy VTF stations.  --header-layout legacy writes the\n"
            "old 'name x y z' station line (z_femtic = -elev_m).\n\n"
            "Z is converted from MT field units (mV/km/nT) to SI Ohm:\n"
            "  Z_SI = Z_MT * mu0 * 1e3"
        ),
    )
    p_e2o.add_argument(
        "edi_files",
        nargs="+",
        metavar="EDI",
        help="One or more EDI files to convert (glob patterns must be pre-expanded).",
    )
    p_e2o.add_argument(
        "--out",
        required=True,
        metavar="OBSERVE_DAT",
        help="Output observe.dat path.",
    )
    p_e2o.add_argument(
        "--xy-csv",
        default=None,
        metavar="CSV",
        help=(
            "CSV file with columns 'station,x_m,y_m' (no header assumed unless "
            "first row is non-numeric).  Matched against the EDI station name."
        ),
    )
    p_e2o.add_argument(
        "--x-key",
        default="x_m",
        metavar="KEY",
        help="Dict key for model-frame x (default: 'x_m').",
    )
    p_e2o.add_argument(
        "--y-key",
        default="y_m",
        metavar="KEY",
        help="Dict key for model-frame y (default: 'y_m').",
    )
    p_e2o.add_argument(
        "--manufacturer",
        default="metronix",
        choices=["metronix", "phoenix", "delta"],
        help="EDI FT convention (default: metronix).",
    )
    p_e2o.add_argument(
        "--err-kind",
        default="var",
        choices=["var", "std"],
        help="Error interpretation in EDI files (default: var).",
    )
    p_e2o.add_argument(
        "--freq-order",
        default="inc",
        choices=["inc", "dec", "keep"],
        help="Frequency ordering when loading EDI (default: inc).",
    )
    p_e2o.add_argument(
        "--preamble",
        default=None,
        metavar="TEXT",
        help="Optional comment text prepended to observe.dat (use \\n for newlines).",
    )
    p_e2o.add_argument(
        "--header-layout",
        default="femtic",
        choices=["femtic", "legacy"],
        help="Station-line layout: femtic = 'ID H-ID [owner] [E-type] X_km Y_km' "
             "(default), legacy = 'name x_m y_m z_m'.",
    )
    p_e2o.add_argument(
        "--dummy-vtf",
        action="store_true",
        help="Write the OWNER_ELEMENT -1 layout with a dummy VTF station at every "
             "MT station (manual slides 55-58); set OWNER_ELEMENT -1 in control.dat.",
    )
    p_e2o.add_argument(
        "--site-type",
        default="land",
        choices=["land", "seafloor"],
        help="Owner types for --dummy-vtf (default: land).",
    )
    p_e2o.add_argument(
        "--dummy-id-offset",
        type=int,
        default=1000,
        metavar="N",
        help="Dummy VTF ID = MT ID + N (default 1000; must be >= number of sites).",
    )
    p_e2o.add_argument(
        "--owner-type",
        type=int,
        default=None,
        choices=[0, 1],
        help="Owner-element column for all MT stations, without dummy stations "
             "(OWNER_ELEMENT -1).  Default: no column.",
    )
    p_e2o.add_argument(
        "--elec-type",
        type=int,
        default=None,
        choices=[0, 1],
        help="Electric-field-type column for all MT stations (ELEC_FIELD -1). "
             "Default: no column.",
    )
    p_e2o.add_argument(
        "--id-map",
        default=None,
        metavar="CSV",
        help="Write a CSV 'id,name,x_m,y_m,elev_m' linking station IDs to EDI names.",
    )

    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "femtic-to-npz":
        mesh_and_block_to_npz(args.mesh, args.rho_block, args.out_npz)
        print("Saved mesh + region + element NPZ:", args.out_npz)
        return 0

    if args.cmd == "npz-to-vtk":
        save_vtk_from_npz(
            npz_path=args.npz,
            out_vtu=args.out_vtu,
            out_legacy=args.out_legacy,
            scalar_name=args.scalar,
        )
        return 0

    if args.cmd == "hdf5-to-npz":
        hdf5_to_npz(
            hdf5_path=args.hdf5,
            npz_path=args.out_npz,
            group=args.group,
        )
        print("Wrote NPZ:", args.out_npz)
        return 0

    if args.cmd == "netcdf-to-npz":
        netcdf_to_npz(
            netcdf_path=args.netcdf,
            npz_path=args.out_npz,
        )
        print("Wrote NPZ:", args.out_npz)
        return 0

    if args.cmd == "npz-to-femtic":
        npz_to_femtic(
            npz_path=args.npz,
            mesh_out=args.mesh_out,
            rho_block_out=args.rho_block_out,
            fmt=args.fmt,
        )
        print("Wrote mesh to:", args.mesh_out)
        print("Wrote resistivity block to:", args.rho_block_out)
        return 0

    if args.cmd == "npz-ellipsoid-fill":
        ellipsoid_fill_element_npz(
            args.npz_in,
            args.npz_out,
            center=args.center,
            axes=args.axes,
            angles_deg=args.angles,
            angle_convention=args.angle_convention,
            fill_value=args.fill,
            fill_space=args.fill_space,
            fill_flag=args.fill_flag,
            fill_bounds=tuple(args.fill_bounds) if args.fill_bounds is not None else None,
            fill_n=args.fill_n,
            respect_fixed=not args.no_respect_fixed,
            out=True,
        )
        print("Wrote NPZ:", args.npz_out)
        return 0

    if args.cmd == "iso-to-aniso-block":
        convert_resistivity_block_to_anisotropic(
            args.block_in,
            args.block_out,
            aniso_regions=args.aniso_regions,
            aniso_type=args.aniso_type,
            rhoYY_ratio=args.rhoyy_ratio,
            rhoZZ_ratio=args.rhozz_ratio,
            strike=args.strike,
            dip=args.dip,
            slant=args.slant,
            fix_strike=not args.free_strike,
            fix_dip=not args.free_dip,
            fix_slant=not args.free_slant,
            out=True,
        )
        return 0

    if args.cmd == "edi-to-observe":
        import importlib
        try:
            dp = importlib.import_module("data_proc")
        except ImportError as exc:
            print(f"ERROR: could not import data_proc: {exc}", file=sys.stderr)
            return 1

        # Load XY table if provided
        xy_table: dict[str, tuple[float, float]] = {}
        if args.xy_csv is not None:
            import csv
            with open(args.xy_csv, newline="") as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if len(row) < 3:
                        continue
                    try:
                        xy_table[row[0].strip()] = (float(row[1]), float(row[2]))
                    except ValueError:
                        pass  # skip header or malformed rows

        edi_list: list[dict[str, Any]] = []
        for edi_path in args.edi_files:
            try:
                edi = dp.load_edi(
                    edi_path,
                    manufacturer=args.manufacturer,
                    err_kind=args.err_kind,
                    freq_order=args.freq_order,
                )
            except Exception as exc:
                print(f"WARNING: could not load {edi_path}: {exc}", file=sys.stderr)
                continue

            name = str(edi.get("station") or Path(edi_path).stem)
            edi["station"] = name

            if name in xy_table:
                edi[args.x_key] = xy_table[name][0]
                edi[args.y_key] = xy_table[name][1]

            edi_list.append(edi)

        if not edi_list:
            print("ERROR: no EDI files loaded successfully.", file=sys.stderr)
            return 1

        preamble = args.preamble.replace("\\n", "\n") if args.preamble else None

        try:
            written = edi_list_to_observe_dat(
                edi_list,
                args.out,
                x_key=args.x_key,
                y_key=args.y_key,
                preamble=preamble,
                header_layout=args.header_layout,
                dummy_vtf=args.dummy_vtf,
                site_type=args.site_type,
                dummy_id_offset=args.dummy_id_offset,
                owner_type=args.owner_type,
                elec_type=args.elec_type,
                id_map_file=args.id_map,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote {len(written)} site(s) to: {args.out}")
        if args.id_map:
            print(f"Station ID table: {args.id_map}")
        return 0

    ap.error(f"Unknown command {args.cmd!r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
