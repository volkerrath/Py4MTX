# py4mt Module Catalogue

**Python for Magnetotellurics** — module index generated from README files.

All modules are part of the `py4mt` / `py4mtx` package (DIAS / Volker Rath).
They are organised by functional group.

---

## Data I/O and processing

### `data_proc.py` — EDI / MT data processing

Core I/O and processing library for MT transfer functions.  All downstream
modules treat the dict returned by `load_edi` as the standard **site container**.

| Capability | Key functions |
|---|---|
| Read / write EDI (Phoenix/SPECTRA and table formats) | `load_edi`, `save_edi` |
| Derived quantities | `compute_rhophas`, `compute_pt`, `compute_zdet`, `compute_zssq` |
| D⁺ / rho-plus 1-D consistency test (Parker 1980) | `compute_rhoplus` |
| Multi-format export | `save_npz`, `save_hdf`, `save_ncd`, `save_mat` |
| DataFrame conversion (for plotting) | `dataframe_from_edi` |
| Experimental EMTF-XML support | `read_emtf_xml`, `write_emtf_xml`, `edi_to_emtf`, `emtf_to_edi` |
| Error setting / flooring | `set_errors` (`mode="fix"` or `"floor"`) |
| Error estimation from curve scatter | `estimate_errors` (spline-residual, smoothed, MAD) |
| Interpolation | `interpolate_data` |
| One preset frequency grid for all sites (each site gets the part its band covers) | `make_freq_grid`, `common_freq_grid`, `freq_grid_coverage` |
| Exactly N log-spaced frequencies between two limits (also as the survey grid: `common_freq_grid(n_freq=...)`) | `make_freq_grid_n` |
| FT sign-convention detection (exp(-iwt) / exp(+iwt)) | `detect_ft_convention`, `scan_edi_header_convention`, `load_edi(manufacturer="auto")` |
| Rotation | `rotate_data` |
| 1-D forward modelling | `mt1dfwd`, `wait1d` |

**FT sign-convention:** `load_edi` accepts `manufacturer="phoenix"` and
automatically conjugates Z and T to the standard e⁻ⁱωᵗ convention. With `manufacturer="auto"` the convention is detected from
the data (`detect_ft_convention`).

**Z units:** stored in mV/km/nT throughout; `ρ_a = |Z|² × 10⁶ / (μ₀ω)`.

---

### `data_edit.py` -- Editing data files

Delete sites, frequencies or periods, bands and data types from a FEMTIC
`observe.dat` or a ModEM data file; add or remove the dummy VTF stations of a
FEMTIC file. The input is never changed.

| Function | Description |
|----------|-------------|
| `filter_data_file` | One call for both formats (auto-detected) |
| `filter_femtic_observe`, `filter_modem_data` | Format-specific filters |
| `edit_femtic_dummy_vtf` | Add / remove dummy VTF stations |
| `format_report` | Plain-ASCII summary of what was removed |

---

### `dimens.py` -- Dimensionality of the impedance tensor

WAL rotational invariants (Python port of WALDIM 1.2), phase tensor, Swift and
Bahr skews. Used by `mt_dimensionality.py` and `femtic_plot_sitemap_dim.py`.

| Function | Description |
|----------|-------------|
| `classify_dimensionality` | Class, strike, twist, shear, phase tensor and skews per frequency, optionally per band |
| `summarise_band` | Summary of one site over a set of frequencies |
| `write_results`, `write_summary` | WALDIM-style and summary tables |
| `site_parameters` | All parameters of one site as a flat dict |

---

## Visualisation

### `data_viz.py` — Matplotlib helpers for MT transfer-function plots

Composable plotters working with tidy `pandas.DataFrame` from
`data_proc.dataframe_from_edi()` or directly with EDI-style dicts.

| Function | Plot type |
|----------|-----------|
| `add_rho` | Apparent resistivity (log–log) |
| `add_rhoplus` | D⁺/rho-plus test: ρ_a and upper bound with violation markers |
| `add_phase` | Impedance phase (semilog-x) |
| `add_tipper` | Tipper Re/Im (semilog-x) |
| `add_pt` | Phase tensor components (semilog-x) |
| `plot_gridx` / `plot_grid` | Generic subplot-grid helpers |

All plotters share `show_errors`, `comps`, `xlim`, `ylim`, `linestyle`,
`marker`, `legend` keyword arguments.  A shared `PLTARGS` dict is safe to
pass to every plotter without collision.  `add_phase` additionally takes
`wrap_mode`, `wrap_style` (dict of Line2D keywords; module default
`PHASE_WRAP_STYLE`) and `wrap_range`: where a phase curve leaves the +-180 deg
window the line is interrupted and the jump drawn as a (dotted) connection
(2026-11-20); pass these to `add_phase` only. `mark_phase_wraps(ax, line, ...)`
and `phase_wrap_index(x, y)` do the same for phase lines drawn by other code;
used by `femtic_misfit.py`, `femtic_viz.plot_data_ensemble`,
`viz.plot_rhophas` (opt-in) and the plotting scripts (`mt_plot_data.py`,
`mt_get_averages.py`, `mt_aniso1d_forward.py`, `modem_data_misfit.py`, ...).

---

### `viz.py` — Matplotlib visualisation (publication-ready)

Richer figures for MT data, inversion results, and model-space displays.
All plotters accept `**pltargs` keyword arguments.

| Function | Description |
|----------|-------------|
| `plot_impedance` | Z components (Re/Im) vs period with obs/cal comparison |
| `plot_rhophas` | ρ_a and phase with model comparison and error envelopes |
| `plot_phastens` | Phase tensor components vs period |
| `plot_vtf` | Tipper (Re/Im of Tx and Ty) |
| `plot_sparsity_pattern` | Sparsity pattern of a matrix (uses `ensembles.check_sparse_matrix`) |
| `plot_plane_cross` | Vertical cross-section planes for 3-D model display |
| `make_pdf_catalog` | Merge PDFs into a single catalog (PyMuPDF) |

> For simple transfer-function plots from DataFrames, prefer `data_viz.py`.

---

### `mcmc_viz.py` — Axes-based posterior plots for anisotropic 1-D inversion

Axes-based (not figure-based) plotting helpers for the simplified anisotropic
1-D MT posterior produced by `mcmc.py`.  All functions draw into a
caller-supplied `Axes`; the calling script manages figure layout.
Matplotlib is imported lazily — safe to import on headless nodes.

**Supported parameter sets** (`param_domain` × `param_set`):

| `param_domain` | `param_set` | Panels |
|---|---|---|
| `"rho"` | `"minmax"` | log₁₀(ρ_min), log₁₀(ρ_max), strike [deg] |
| `"rho"` | `"max_anifac"` | log₁₀(ρ_max), log₁₀(a_ρ), strike [deg] |
| `"sigma"` | `"minmax"` | log₁₀(σ_min), log₁₀(σ_max), strike [deg] |
| `"sigma"` | `"max_anifac"` | log₁₀(σ_max), log₁₀(a_σ), strike [deg] |

Conductivity variables and anisotropy factors are derived automatically from
stored resistivity min/max posterior samples when not present explicitly.

| Function | Description |
|----------|-------------|
| `open_idata(nc_path)` | Load ArviZ `InferenceData` from `.nc` |
| `load_summary_npz(path)` | Load `*_pmc_summary.npz` into a plain dict |
| `plot_paramset_threepanel(axs, *, summary, idata, param_domain, param_set, qpairs, ...)` | Three-panel step profiles with shaded quantile bands; draws from `idata` samples (supports multiple `qpairs`) or falls back to summary qlo/med/qhi arrays |
| `plot_vertical_profile(ax, *, h_m, values, ...)` | Single step profile |
| `plot_vertical_envelope(ax, *, h_m, qlo, med, qhi, ...)` | Median + shaded (qlo, qhi) band from pre-computed quantiles |
| `plot_vertical_bands_from_samples(ax, *, h_m, samples, qpairs, ...)` | Median + one or more shaded bands from posterior samples |
| `depth_edges_from_h(h_m, ...)` | Thickness array → depth-edge array for step plots |

---

## Forward models

### `aniso.py` — Anisotropic 1-D MT forward model

1-D layered MT forward model with horizontal electrical anisotropy (strike
angle per layer).  Returns impedance tensor Z(ω) and optional sensitivities.

Two parameterisations:

| API | Parameters | Users |
|-----|-----------|-------|
| `aniso1d_impedance_sens` | `rop` (principal resistivities) + Euler angles | Public / legacy |
| `aniso1d_impedance_sens_simple` | `(rho_min, rho_max, strike_deg)` per layer | `mcmc.py`, `inverse.py`, `transdim.py` |

Sensitivities include ∂Z/∂ρ, ∂Z/∂angles, and ∂Z/∂h for all parameters.

---

### `mt1d_aniso` — Compiled Fortran 1-D anisotropic kernel

`mt1d_aniso.cpython-311-x86_64-linux-gnu.so` — f2py-compiled extension
built from `aniso_f2py/mt1d_aniso.f90`.  Provides the low-level recursive
impedance kernel called by `aniso.py`.

Source, build script, and test results are in the `aniso_f2py/` subdirectory.

---

## Inversion

### `mcmc.py` — PyMC utilities for Bayesian anisotropic 1-D inversion

Core library for Bayesian inversion of MT data via a simplified anisotropic
1-D earth model.  Imported by `mt_aniso1d_sampler.py` and `mt_aniso1d_plot.py`.

| Capability | Functions |
|---|---|
| Model I/O and normalisation | `normalize_model`, `model_from_direct`, `save_model_npz`, `load_model_npz` |
| Site loading | `load_site`, `ensure_phase_tensor` |
| Prior construction | `build_gaussian_cov`, `build_pymc_model` (`prior_kind` = `"default"`, `"uniform"`, `"gaussian"`) |
| Correlation kernels | `exponential_corr`, `gaussian_corr`, `matern_corr`, `block_corr_matrix` |
| Sampling | `sample_pymc`, `ParamSpec` |
| Post-processing | `save_idata`, `build_summary_npz`, `save_summary_npz` |
| Data packing | `pack_Z_vector`, `pack_Z_sigma`, `pack_P_vector`, `pack_P_sigma` |

Two likelihood modes: **black-box** (`pytensor.wrap_py`, robust, DEMetropolisZ /
Metropolis) and **gradient-enabled** (custom `Op` with analytic VJPs, supports NUTS).

Matérn correlation kernels (ν = ½, 3⁄2, 5⁄2, ∞) for inter-layer covariance in
the Gaussian prior.

---

### `inverse.py` — Numerical inversion utilities + deterministic 1-D inversion

Merged module consolidating general numerical routines and 1-D MT inversion helpers.

**Part A — General numerical routines:**

| Function | Description |
|----------|-------------|
| `splitbreg` | Split Bregman / TV regularisation |
| `soft_thresh` | Soft-thresholding |
| `calc_covar_simple` | Empirical cross-covariance |
| `calc_covar_nice` | NICE shrinkage (Vishny et al. 2024) |
| `msqrt_sparse` | SPD matrix square root (Cholesky / EIGS / SPLU) |
| `rsvd` | Randomised SVD with subspace iteration |
| `make_spline`, `estimate_variance`, `bootstrap_confidence_band` | Spline utilities |

**Part B — Deterministic 1-D MT inversion:**

| Function | Description |
|----------|-------------|
| `load_site` | Load site from `.edi` or `.npz` |
| `normalize_model` | Validate and normalise a model dict |
| `ParamSpec` | Bounds and masks; `param_domain` ∈ {`rho`, `sigma`}, `param_set` ∈ {`minmax`, `max_anifac`} |
| `invert_site` | Gauss-Newton inversion with Tikhonov or TSVD |
| `ensure_phase_tensor` | Compute P = Re(Z)⁻¹ Im(Z) with optional bootstrap error |

---

### `transdim.py` — Transdimensional (rjMCMC) 1-D inversion

Core library for reversible-jump MCMC where the number of layers *k* is itself
a free parameter (Green 1995; Bodin & Sambridge 2009; Malinverno 2002).
**No matplotlib dependency** — safe for headless / HPC nodes.

| Class / function | Description |
|---|---|
| `LayeredModel` | 1-D earth: interfaces, log10(ρ), optional aniso_ratios and strikes |
| `Prior` | Uniform bounds on k, depth, log10(ρ), aniso ratio, strike |
| `RjMCMCConfig` | Sampler tuning: iterations, burn-in, thin, proposal weights and σ |
| `mt_forward_1d_isotropic` / `_anisotropic` | ρ_a-level forward models |
| `mt_forward_1d_isotropic_impedance` / `_anisotropic_impedance` | Full Z-tensor forward models |
| `compute_phase_tensor` | PT = Re(Z)⁻¹ Im(Z) per frequency |
| `log_likelihood` | Gaussian log-likelihood in log10(ρ_a) space |
| `propose_birth` / `propose_death` / `propose_move` / `propose_change` | RJMCMC proposals |
| `run_rjmcmc` | Single chain |
| `run_parallel_rjmcmc` | N chains via joblib; Gelman–Rubin R-hat |
| `compute_posterior_profile` / `_rhomin_profile` / `_aniso_profile` / `_histogram` | Posterior analysis |
| `compute_changepoint_frequency` | Interface-placement frequency vs depth |
| `save_results_npz` / `load_results_npz` | Posterior I/O |

---

### `transdim_viz.py` — rjMCMC results visualisation

All figure-generation routines for `transdim.py` posteriors.
Separated to keep the sampler matplotlib-free.

| Function | Description |
|----------|-------------|
| `plot_results` | Generic 4- or 5-panel diagnostic |
| `plot_qc` | QC summary: ρ_a/phase **or** Re/Im(Z) data fit, optional phase-tensor row, misfit trace, k histogram |
| `plot_posterior_model` | 2-D histograms (ρ_max, ρ_min, strike) + change-point frequency; linear or log depth scale |
| `plot_resistivity_profile` | Posterior ρ(z) with credible interval |
| `plot_dimension_histogram` | Posterior k histogram |
| `plot_data_fit` | Observed vs posterior-predicted ρ_a |
| `plot_chain_traces` | Per-chain log-likelihood traces |
| `plot_aniso_profile` | Posterior anisotropy ratio vs depth |
| `plot_strike_profile` | Posterior strike angle vs depth |

---

### `plotrjmcmc.py` — Legacy rjMCMC plotting (Geoscience Australia)

Python translation of Ross Brodie's original MATLAB plotting routines for
rjMCMC inversion results (Geoscience Australia), adapted by Volker Rath (2019).

> **Status: legacy.** For new work, prefer `transdim_viz.py`.
> `plotrjmcmc.py` is retained for reading GA-format rjMCMC output files.

Defines a `Results` class that reads a GA-format rjMCMC output directory and
generates multi-panel diagnostic figures.

```python
Results(path, outputFileName,
        plotSizeInches='11x8', maxDepth=2000,
        resLims=[1., 100000.], zLog=False, colormap='gray_r')
```

Plot flags on the instance: `_plotLowestMisfitModels`, `_plotMisfits`
(default `True`), `_plotSynthetic`.

---

## FEMTIC interface

### `femtic_misfit.py` -- Data-misfit diagnostics of FEMTIC results

Shared code of `femtic_mod_misfit.py` and `femtic_ens_misfit.py`: crossplots,
residual histograms (Baba 2023), Q-Q plots, response curves, nRMS histogram and
outlier sites from `results_iter<N>.h5`. Also provides the run reader, site
assignment and nRMS per site used by `sitemap.py`.

---

### `sitemap.py` -- Site maps

Shared code of the `femtic_plot_sitemap_{sites,fit,dist,dim,pt,strike}.py` scripts
(split from `femtic_plot_sitemap.py`, 2026-12-25).

| Group | Key functions |
|---|---|
| Settings | `settings`, `check_settings`, `DEFAULTS` |
| Pipeline | `guarded`, `load_runs`, `run_maps`, `run_sites`, `arg_parser` |
| Values per site | `compute_nrms`, `distortion_selection`, `dim_selections`, `pt_selections` |
| Overlays and basemap | `setup_overlays`, `setup_basemap`, `draw_overlays` |
| Figures and tables | `plot_page`, `plot_value_maps`, `draw_sites_map`, `write_site_tables` |

See `sitemap_readme.md`.

---

### `femtic.py` — FEMTIC-specific I/O, model conversion, and format utilities

FEMTIC file I/O, model read/write, mesh parsing, and format conversion.
Matrix/roughness tools, directory set-up and ensemble generation live **only**
in `ensembles.py` (they are no longer re-exported here: call `ens.get_roughness`,
`ens.make_prior_cov`, `ens.check_sparse_matrix`, `ens.generate_directories`, …).

| Capability | Key functions |
|---|---|
| Data I/O (`observe.dat`) | `read_observe_dat`, `write_observe_dat` (block header counts are written verbatim — update them when dropping sites), `modify_data` |
| EDI → observe.dat | `edi_list_to_observe_dat`, `observe_to_site_viz_list` |
| Resistivity block (free-region model) | `read_model` (returns the free-region log₁₀ρ vector only), `insert_model` (writes the block file, returns `None`), `read_resistivity_block`, `write_resistivity_block`, `_read_resistivity_block_struct` (element→region map, free indices, region ρ, `meta`), `build_region_geometry` (volume-weighted free-region centroids), `summarise_model_file` |
| Resistivity-block NPZ workflow | `read_model_to_npz`, `modify_model_npz`, `write_model_from_npz` |
| Distortion file I/O | `read_distortion_file`, `read_results_distortion` |
| Mesh I/O | `read_femtic_mesh(path, swap_xy=None)` → `(nodes, conn)`, the **only** mesh reader (`femtic_viz` calls it); `write_femtic_mesh`. `mesh.dat` is x = northing, y = easting, z positive down; `swap_xy=True` or the module default `MESH_SWAP_XY` swaps x/y for old conventions. |
| Results HDF5 (`results_iterN.h5`) | `read_results_hdf5`, `read_results_model`, `read_results_data` (structured rows with observed and calculated values), `read_results_distortion`; `read_h5_sensitivity`; `read_h5_block_volumes` (block volumes summed from the stored mesh) |
| Convergence file (a name or a list of candidate names, default `["femtic.cnv", "FEMTIC-DABIC.cnv"]`) | `read_cnv`, `read_cnv_last`, `get_nrms`, `find_cnv_file`, `resolve_cnv_path`, `cnv_names` |
| Sites and positions | `read_site_dat`, `read_site_position`, `utm_to_model`, `latlon_to_model`, `estimate_utm_origin`, `resolve_slice_positions` |
| Borehole sampling | `extract_borehole_log` |
| Ensemble results file (`femtic_ens_post.py` `.npz`) | `read_ensemble_results`, `select_ensemble_source` (setting `ENS_MODEL_SOURCE`: `auto` / `converged` / `perturbed` / `both`), `ensemble_stat_map` (also `diff_prior` / `abs_diff_prior`, the difference to the prior model), `resolve_sens_stat` (+ `normalise_sens_kind`, `strip_sens_suffix`), `resolve_results_template`, `write_nrms_table`, `read_nrms_table` |
| Ensemble plotting support | km/m helpers (`slices_km_to_m`, `plane_spec_km_to_m`, ...), alpha mask (`parse_alpha_source`, `parse_alpha_expression` (and / or), `alpha_from_condition`, `alpha_from_expression`, `write_alpha_block`), `resolve_origin_and_sites`, `ReferenceModel`, `roi_free_mask` |
| Ensemble borehole sampling | `BoreholeMesh`, `expand_site_templates`, `sample_boreholes`, `heat_scale_*` |
| Directory scan report | `build_scan_report`, `append_scan_report` |
| NPZ ↔ VTK / VTU | `unstructured_grid_from_femtic` (via PyVista) |
| NPZ ↔ NetCDF / HDF5 | CF-compliant and HDF5 export/import |
| CLI | `femtic-to-npz`, `npz-to-vtk`, `npz-to-femtic`, `edi-to-observe` |

**z-convention:** FEMTIC uses z positive-downward; `edi_list_to_observe_dat`
applies `z_femtic = -elev_m` and warns on positive site-header z values.

**Unit conversion:** Z is stored as SI Ω in `observe.dat`;
`Z_SI = Z_MT × μ₀ × 10³` applied automatically on EDI → observe conversion.

---

### `femtic_viz.py` — FEMTIC model visualisation

Visualisation for FEMTIC resistivity models operating directly on
`mesh.dat` + `resistivity_block_iterX.dat` (no intermediate NPZ required).

| Capability | Functions |
|---|---|
| PyVista grid / VTU export | `unstructured_grid_from_femtic`, CLI `export-vtu` |
| Map slices (Matplotlib) | `map_slice_from_cells`; modes: `tri`, `scatter`, `grid` |
| Curtain slices (Matplotlib) | `curtain_from_cells`; modes: `tri`, `scatter`, `grid` |
| IDW curtain on regular s–z grid | `curtain_grid_idw`, `plot_curtain_matplotlib` |
| PyVista surface sampling | `build_curtain_surface`, `build_map_surface`, `sample_grid_on_surface` |
| RTO/GST ensemble data plots | `plot_data_ensemble` |
| RTO/GST ensemble model plots | `plot_model_ensemble` |
| Model slice panels (map, curtains, oblique plane) | `plot_model_slices`; ensemble version `plot_ensemble_slices` |
| Polylines on slice panels; intersection line of two slices | `plot_model_slices(polylines=...)`, `slice_intersection_polyline`, `slice_intersection_polylines` |
| Point markers (epicentre, model centre, ...) on the maps and, with a depth and a `+-` depth bar, on the vertical sections | `plot_model_slices(map_markers=...)` (keys `depth`, `depth_err`, `kinds`, `max_dist`; `is_model_centre` entry), `femtic.markers_km_to_m` |
| Fault plane from two surface points on all slices (`overlay`, `panel=False`); the part between the two points as given, the rest fading out (`limit_km`, `alpha_outside`, `fade_km`) | slice spec `kind="profile"` of `plot_model_slices` / `plot_ensemble_slices`; `slice_overlay_polylines` |
| Titles and colour bar position of the plot scripts | `resolve_title`, `check_cbar_location`, `add_colorbar`; `figure_title` / `panel_titles` / `cbar_location` of `plot_ensemble_slices`, `plot_borehole_logs`, `BoreholeFigureOptions` |
| Borehole ρ(z) logs, one model | `femtic.sample_model_boreholes` + `plan_borehole_figures` / `draw_borehole_figures`; `plot_borehole_logs` (stand-alone function) |
| Single-model plot scripts, several runs | `femtic.resolve_model_files`, `find_run_file`, `model_output_stem`, `anchor_path` |
| Ensemble borehole figures (profiles, heat maps) | `plan_borehole_figures`, `draw_borehole_figures`, `plot_boreholes`, `BoreholeFigureOptions` |
| 3-D rendering | `plot_model_3d` |
| Convergence diagnostics | `plot_convergence_bar`, `plot_convergence_histogram`, `plot_nrms_histogram` (ensemble nRMS table) |

The mesh is read with `femtic.read_femtic_mesh` (via the internal `_load_mesh()`,
which wraps the result in `FemticMesh`); `femtic_viz` no longer has a reader of
its own, so the optional x/y swap is controlled in `femtic.py`.

`plot_data_ensemble` supports multi-panel layouts (`what` list), independent
error-style control per curve (`error_style_orig` / `error_style_pert`),
component markers (`comp_markers`), and per-panel component selection.

`plot_model_ensemble` supports map and curtain slices, global colour limits,
mesh-edge overlay, and axis limits per slice type.

Ocean cells rendered in flat light-grey by default; controlled via `ocean_color`.

---

### `ensembles.py` — Roughness / precision matrix tools and ensemble generation

Single source of truth for all matrix, roughness, and sampling utilities shared
across the FEMTIC ecosystem.  `femtic.py` no longer re-exports these; `ensembles.py` imports `femtic` lazily where it needs file I/O.

| Group | Key functions |
|---|---|
| Directory / ensemble setup | `generate_directories`, `generate_data_ensemble` |
| RTO model ensemble | `generate_rto_model_ensemble` (roughness-matrix prior draw) |
| GST model ensemble | `generate_gst_model_ensemble` (pilot-point Ordinary Kriging, gstools) |
| Roughness / precision matrix | `get_roughness`, `make_prior_cov`, `matrix_reduce`, `check_sparse_matrix` |
| ILU persistence | `save_spilu`, `load_spilu` |
| Precision solvers | `build_rtr_operator`, `make_rtr_preconditioner`, `make_precision_solver`, `make_sparse_cholesky_precision_solver` |
| Gaussian sampling | `sample_rtr_full_rank`, `sample_rtr_low_rank`, `sample_prior_from_roughness` |
| EOF / PCA | `compute_eofs`, `eof_reconstruct`, `eof_sample`, `fit_eof_model`, `sample_physical_ensemble` |
| Weighted KL decomposition | `compute_weighted_kl` |
| PCE surrogate | `fit_kl_pce_model`, `evaluate_kl_pce_surrogate`, `KLPCEModel` |

**Automatic λ selection:** diagonal shift `λ = α · median(diag(RᵀR))`
via `lam_mode="scaled_median_diag"` suppresses nullspace instability in `RᵀR`.

**Recommended defaults (FEMTIC):** `algo="low rank"`, `n_eig=128–256`,
`n_power_iter=3–4`, `lam_alpha=1e-4–1e-3`, `precond="ilu"`, `rtol=1e-2`.

---

## ModEM interface

### `modem.py` — ModEM I/O, processing, and model compression

File I/O, smoothing operators, and six model-compression methods for the
ModEM 3-D MT inversion package.

**File I/O:**

| Capability | Functions |
|---|---|
| Jacobian read (Fortran unformatted) | `read_jac`, `read_data_jac` |
| Jacobian export | `write_jac_ncd` |
| Data file read/write | `read_data`, `write_data`, `write_data_ncd` |
| Model read/write (`.rho`) | `read_mod`, `write_mod`, `write_mod_npz`, `write_mod_ncd` |
| UBC and RLM conversion | `write_ubc`, `read_ubc`, `write_rlm` |

**Model compression:**

| Method | `METHOD` | Best for |
|--------|----------|---------|
| 3-D DCT-II, radial truncation | `"dct"` | Smooth, stationary models |
| 3-D DCT-II, separable (box) truncation | `"dct_sep"` | Anisotropic compression needs |
| 3-D DWT (wavelet) | `"wavelet"` | Spatially localised anomalies |
| Legendre-z × DCT-xy | `"legdct"` | Models with strong depth gradients |
| B-spline-z × DCT-xy | `"bspdct"` | Real models with expanding cell size |
| Karhunen–Loève / PCA | `"kl"` | Ensemble-based uncertainty analysis |

Each method provides: forward transform, inverse transform, one-call
compress-and-reconstruct wrapper, and a truncation sweep for parameter selection.

---

### `jac_proc.py` — Jacobian / sensitivity post-processing

| Capability | Functions |
|---|---|
| Sensitivity maps | `calc_sensitivity` (types: `raw`, `cov`, `euc`, `cum`) |
| Transform and normalise | `transform_sensitivity`, `normalize_jac` |
| Sparsification | `sparsify_jac` |
| Streaming statistics | `update_avg` |
| Low-rank approximation | `rsvd` |

All functions assume Jacobian is pre-scaled as `J_scaled = C⁻¹/² J`.

---

## General utilities

### `util.py` — General-purpose utilities

| Section | Key functions |
|---|---|
| HDF5 workspace persistence | `save_workspace_hdf5`, `load_workspace_hdf5` |
| Module introspection | `list_module_callables`, `runtime_env`, `running_in_notebook` |
| Coordinate projections (pyproj) | WGS84 ↔ UTM / ITM / Gauss-Krüger; geoid correction |
| File and string utilities | `get_filelist`, `strreplace`, `symlink`, `filecopy`, `make_pdf_catalog` |
| Archive unpacking | `unpack_compressed` (zip, tar, gz, bz2, xz) |
| Archive packing | `pack_compressed` (zip, tar, tgz, tbz2, txz) |
| Script queue runner | `run_queue` (glob expansion, timestamped log, strict/lenient mode) |
| Grid generation | `gen_grid_latlon`, `gen_grid_utm`, `gen_searchgrid` |
| Geometry | `point_inside_polygon`, `choose_data_poly`, `proj_to_line` |
| Numerical | `KLD`, `calc_lc_corner`, `calc_rms`, `dctn`/`idctn`, `fractrans` |
| Rotation matrices | `rot_x`, `rot_y`, `rot_z`, `rot_full` |
| Plot title and colour bar settings | `resolve_title`, `check_cbar_location` |
| Petrophysical models | `brine_conductivity_sen_goode`, `archie`, `simandoux`, `dual_porosity`, `rgpz`, `kozeny_carman`, `hashin_shtrikman_two_phase`, `hashin_shtrikman_n_phase` |
| Digital elevation models (formerly `dem.py`) | `load_dem`, `shade_dem`, `dem_extent`, `dem_credit` (Copernicus GLO-30 / GLO-90, AWS Terrain Tiles, own tiles or files) |

---

### `topo.py` — SRTM DEM download, mosaicking, and conversion

Download SRTM elevation tiles (USGS SRTM v2.1, 3 arc-second ≈ 90 m),
mosaic them into a single GeoTIFF, rotate, and export to XYZ.

| Function | Description |
|----------|-------------|
| `tiles_for_bbox(lat_min, lat_max, lon_min, lon_max)` | Enumerate SRTM tile names for a bounding box |
| `download_srtm_tile(tile, continent, out_dir)` | Download and unzip a single SRTM `.hgt.zip` tile |
| `mosaic_hgt(hgt_paths, out_path)` | Mosaic `.hgt` files into a GeoTIFF (`rasterio.merge`) |
| `rotate_raster(in_path, out_path, angle_deg)` | Affine-transform rotation (note: not a full reprojection) |
| `geotiff_to_xyz(in_path, out_path, as_dataframe, step)` | Export GeoTIFF to XYZ array or DataFrame |
| `process_srtm(lat_min, lat_max, lon_min, lon_max, angle_deg, ...)` | One-call pipeline: enumerate → download → mosaic → rotate |

Dependencies: `numpy`, `pandas`, `rasterio`, `requests`.

---

### `cluster.py` — K-means clustering with missing values

#### `kmeans_missing(X, n_clusters=3, max_iter=10)`

K-means on data with NaN / non-finite values via EM-style imputation.

**Algorithm:** missing entries initialised to column means → fit K-means →
impute missing from cluster centroids → repeat until label stability or
`max_iter` reached.  Iteration 0 uses `KMeans` (parallel inits); subsequent
iterations use `MiniBatchKMeans` seeded from the previous centroids.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `X` | — | `(n_samples, n_features)` array; NaN / ±inf treated as missing |
| `n_clusters` | `3` | Number of clusters |
| `max_iter` | `10` | Maximum EM iterations |

Returns `(labels, centroids, X_hat)` — cluster assignments, centroids, and
X with missing values filled in.

---

### `misfit_measures.py` -- Measures of data fit

Fit measures of error-normalized residuals (`fit_measures`, `sample_moments`,
`qq_quartile_line`) and the choice of the measures shown by the misfit figures
(`box_items`, `box_text`, `hist_scale`, `site_measures`). Used by
`femtic_misfit.py` and `modem_data_misfit.py`; see
`misfit_measures_readme.md`. Added 2026-11-27.

---

### `version.py` — Package version string

`versionstrg()` — returns `(version_string, release_date)` for the Py4MTX
package.  Used by `print_title()` in `util.py` and imported by scripts for
header output.

---

## Module dependency graph

```
data_proc  ──────────────────────────────────────┐
aniso  ──────────────────────────────────────┐   │
                                             ▼   ▼
                                           mcmc   transdim ──► transdim_viz
                                             │
                                           inverse
                                             │
                                           mcmc_viz

femtic ◄──► ensembles   (lazy imports in both directions)
femtic_viz ──► femtic   (mesh, model and NPZ I/O)
viz ──► ensembles       (check_sparse_matrix in plot_sparsity_pattern)

data_proc ──► data_viz
data_proc ──► dimens ──► (mt_dimensionality, sitemap)
femtic ──► data_edit
femtic, misfit_measures ──► femtic_misfit ──► sitemap
modem ──► jac_proc (via modem scripts)

util  ◄── (imported by all scripts and most modules)
```

---

## Summary by count

| Group | Modules |
|---|---|
| Data I/O and processing | 3 |
| Visualisation | 3 |
| Forward models | 2 |
| Inversion | 5 |
| FEMTIC interface | 5 |
| ModEM interface | 2 |
| General utilities | 5 |
| **Total** | **25** |

---

*Generated 2026-06-26 from README files in `modules.zip`; missing READMEs synthesised from source. FEMTIC/ensembles/viz sections updated 2026-10-11. `dem.py` and `misfit_measures.py` added 2026-11-27 (Claude Sonnet 5.5, Anthropic). `dem.py` merged into `util.py` 2026-11-29 (Claude Sonnet 5.5, Anthropic; AI-generated, review before use). `data_edit`, `dimens`, `femtic_misfit`, `sitemap` added and `test_data_proc.py` removed 2026-12-25 (Claude Sonnet 5.6 (Anthropic); AI-generated, review before use).*
