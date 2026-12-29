# FEMTIC Scripts — Catalogue

**py4mt / py4mtx** — FEMTIC (3-D finite-element MT inversion, Yoshiya Usui)
workflow scripts.  All scripts live in `scripts/femtic/`.

---

## Script families: `ens` and `mod`

The **ens** scripts are the standard scripts for quality control and ensemble
summary plots (`femtic_ens_post.py`, `femtic_ens_plot_slices.py`,
`femtic_ens_plot_bh.py`, `femtic_ens_misfit.py`, `femtic_distort_stat.py`); the **mod** scripts plot
single models, possibly with more refined figures (`femtic_mod_plot_slice.py`,
`femtic_mod_plot_bh.py`, `femtic_mod_plot_3d.py`, `femtic_mod_misfit.py`; `femtic_mod_math.py` /
`femtic_mod_edit.py` for model arithmetic and editing). The three
`femtic_mod_plot_*.py` scripts take several runs (run directories, block or
results files, globs; command line with `-w`).

## Model visualisation

| Script | Purpose |
|--------|---------|
| `femtic_mod_plot_slice.py` | 2-D slice panels (map, N-S, E-W, strike/dip plane, two-point profile / fault) with site and point markers, polylines, reference contours, blanking and nRMS annotation. Settings as in `femtic_ens_plot_slices.py` (`MOD_*`, km), no ensemble statistics; several runs (`RUN_PATHS` / command line, `ITERATION`): one figure per model, optional catalog PDF. |
| `femtic_mod_plot_bh.py` | 1-D resistivity-depth borehole logs of single models. Settings as in `femtic_ens_plot_bh.py` (`MOD_BH`, km), reference line, annotations, shared panel; several runs (`RUN_PATHS` / command line, `ITERATION`): figure(s) and NPZ per model, optional catalog PDF. |
| `femtic_plot_nrms.py` | Map of per-site nRMS misfit as colour-coded glyphs, optionally over an SRTM hillshade. The best iteration comes from `femtic.cnv`; per-site residuals from `results_iter<N>.h5` via `fem.read_results_data`. |
| `femtic_plot_distort.py` | Map of the static galvanic distortion matrices as ellipses (optional Groom–Bailey decomposition panels, optional SRTM hillshade). |
| `femtic_mod_plot_3d.py` | PyVista 3-D rendering and VTK/VTU export; axis-aligned and oblique slice planes, iso-surfaces, spatial clipping (`MOD_*`, km); several runs (`RUN_PATHS` / command line, `ITERATION`). |

---

## Site maps

The shared code is in `modules/sitemap.py` (description: `modules/sitemap_readme.md`).

| Script | Purpose |
|--------|---------|
| `femtic_plot_sitemap_sites.py` | Site map: positions of the sites (FEMTIC runs, EDI files or a collection). |
| `femtic_plot_sitemap_fit.py` | Site map: nRMS and other data-fit measures per band and component. |
| `femtic_plot_sitemap_dist.py` | Site map: strength of the galvanic distortion, abs(C - I). |
| `femtic_plot_sitemap_dim.py` | Site map: dimensionality of the observed impedances. |
| `femtic_plot_sitemap_pt.py` | Site map: phase tensor ellipses. |
| `femtic_plot_sitemap_strike.py` | Geoelectric strike without mtpy (phase tensor, invariant, tipper): maps, rose diagrams, site catalogue. |
| `femtic_plot_sitemap.py` | **Superseded** (2026-12-25) by the five scripts above; can be deleted once they are verified on real data, with `femtic_plot_sitemap_OLD.py`. |

---

## Model manipulation

| Script | Purpose |
|--------|---------|
| `femtic_mod_edit.py` | Apply arithmetic operations to a FEMTIC resistivity block in log₁₀ space (null, fill, clip, shift, smooth, ellipsoid/brick insertion, mean, median, standardise). Air, ocean, and fixed cells are never modified. Optional slice figure output. |
| `femtic_mod_math.py` | Generate ensemble-derived synthetic members: element-wise log₁₀(ρ) mean and mesh-adaptive smoothed median. Accepts an nRMS filter and an optional subset list. |

---

## Diagnostics, L-curve and starting model

| Script | Purpose |
|--------|---------|
| `femtic_convergence_plot.py` | Read `femtic.cnv` from one or more inversion directories and plot misfit, nRMS, or roughness vs. iteration number. |
| `femtic_plot_conv.py` | Plot any `femtic.cnv` field(s) — by name, via `fem.read_cnv(columnar=True)` — vs. iteration/row index, overlaid across one or more run directories; no version/column-count switch. |
| `femtic_ens_misfit.py` | Data-misfit diagnostics of an ensemble from `results_iter<N>.h5`: crossplots, normalised-residual histograms (RMS1; RMS2 on request), Q-Q plots, optional response curves and outlier sites; nRMS histogram of all members from the results `.npz` (method `"nrms"`). |
| `femtic_mod_misfit.py` | The same diagnostics for single runs, one set of figures and tables per run (no RMS2, no `"nrms"`). |
| `femtic_lcurve_plot.py` | Harvest final-iteration α / roughness / nRMS from multiple directories and plot the L-curve; annotates each point with its α value. Column positions read from each `femtic.cnv`'s own header row via `fem.read_cnv()`. |
| `femtic_lcurve_prep.py` | Create one `lc_<alpha>/` run directory per trade-off parameter. |
| `femtic_lcurve_post.py` | Plot the L-curve of those runs and estimate its corner. |
| `femtic_dist_post.py` | nRMS, roughness and distortion term vs. distortion weight beta. |
| `femtic_initial_prep.py` | Create one `ini_<rho>/` run directory per homogeneous starting resistivity. |
| `femtic_initial_post.py` | Best nRMS of each of those runs vs. log10 starting resistivity. |

---

## Uncertainty quantification — Randomize-Then-Optimize (RTO)

| Script | Purpose |
|--------|---------|
| `femtic_rto_rough.py` | Read FEMTIC `roughening_matrix.out` (`ens.get_roughness`) and save the sparse roughness matrix R (or Q = RᵀR) as `.npz`. First step in the RTO pipeline. |
| `femtic_rto_prior.py` | Build a prior covariance proxy M ≈ α²(R + εI)⁻¹(R + εI)⁻ᵀ from the roughness matrix. Optionally sparsify and save as `.npz`. |
| `femtic_rto_prep.py` | Generate the full RTO ensemble: perturb `observe.dat` with Gaussian noise and draw prior model perturbations from N(0,(RᵀR)⁻¹) via randomized SVD. Creates one directory per member. |

**RTO workflow:**
```
femtic_rto_rough.py  →  R_coo.npz
femtic_rto_prior.py  →  invRTR_*.npz   (optional)
femtic_rto_prep.py   →  ensemble directories
                         (run FEMTIC on each member)
femtic_ens_post.py   →  ensemble statistics and results .npz (see below)
femtic_ens_plot_*.py →  slices, boreholes from that .npz
femtic_ens_misfit.py →  nRMS histogram from that .npz (method "nrms")
```

---

## Uncertainty quantification — Geostatistical (GST)

| Script | Purpose |
|--------|---------|
| `femtic_gst_prep.py` | Generate a geostatistical ensemble: perturb `observe.dat` and draw initial resistivity models via Ordinary Kriging from a sparse pilot-point cloud (gstools). Supports `"random"`, `"fixed"`, and `"mixed"` pilot-point strategies. |

---

## Uncertainty quantification — Ensemble analysis

| Script | Purpose |
|--------|---------|
| `femtic_ens_post.py` | Algorithm-agnostic postprocessing of a converged ensemble (calculation only, no figures): nRMS filter, log₁₀(ρ) statistics (mean, variance, median, MAD, percentiles, Q-differences, bootstrap), optional sensitivity / SimRC and empirical covariance, optional random subsample of N members (`ENS_SUBSAMPLE_N`), the signed difference to the prior model in log10 space (`COMPUTE_PRIOR_DIFF`: `<P>_diff_prior`); writes the results `.npz` (everything the plot scripts need, incl. the nRMS table), the nRMS CSV and the parameter summary with the directory scan report. Replaces the former `femtic_rto_post.py`. |
| `femtic_ens_plot_slices.py` | Slice figures from the results `.npz`: best-nRMS member and statistics panels (mean, median, error, MAD, percentiles, sensitivity, ...), reference-model lines, blanking by a statistic, the difference to the prior model (`diff_prior`, `abs_diff_prior`), point markers on maps and sections (`MOD_MAP_MARKERS`: Epagny 1996 epicentre as a yellow star with a depth bar, model centre as a black cross). |
| `femtic_ens_plot_slices_map.py` | Variant of `femtic_ens_plot_slices.py` (same code, other settings): horizontal map slices. |
| `femtic_ens_plot_slices_profile.py` | Variant of `femtic_ens_plot_slices.py` (same code, other settings): N-S / E-W sections and profiles. |
| `femtic_ens_plot_bh.py` | Borehole profiles from the results `.npz` (`MOD_BH`): ensemble statistics and/or all members at chosen or random positions or at all sites, density heat maps, converged and perturbed models side by side, reference model. |
| `femtic_ens_repair.py` | Convergence diagnostic (nRMS bar chart / histogram, per status) for every directory of an ensemble; for non-converged members writes a restart directory `<dir>_restart` whose starting model is the mean of two random converged members. |
| `femtic_ens_compare.py` | Compare up to four ensembles from their `femtic_ens_post.py` results `.npz`: slice figures (one column per ensemble, one colour scale) and a borehole figure. |
| `femtic_distort_stat.py` | Histograms and statistics of the galvanic-distortion matrices of an ensemble: reads `distortion_iter<N>.dat` of the best iteration of every accepted member (same selection as `femtic_ens_post.py`: best nRMS with iteration > 0, `NRMS_MAX`, `ITER_FALLBACK`), pools all members and sites and plots histograms of `C` elements (or `C'`), condition number, determinant and gain, optional per-site figures; writes a statistics CSV (pooled and per site) and a results `.npz`. Only distortion files of type matrix difference. |
| `femtic_ens_decomp.py` | Filter ensemble by nRMS threshold then perform PCA or ICA decomposition (scikit-learn); prints explained-variance ratios. |
| `femtic_ens_eof.py` | Compute EOFs via SVD on a demeaned ensemble matrix; reconstruct from truncated or individual EOF modes. |
| `femtic_ens_from_covar.py` | Draw new model samples from a posterior covariance via Cholesky decomposition: `m_new = m_ref + L·z`, z ~ N(0,I). |

---

## Uncertainty quantification — Jackknife

| Script | Purpose |
|--------|---------|
| `femtic_jcn_prep.py` | Create N member directories (`ens.generate_directories`) and write reduced `observe.dat` files into them (leave-one-site-out, or random site subsets) using `fem.read_observe_dat` / `fem.write_observe_dat`. |

---

## Nullspace shuttle

| Script | Purpose |
|--------|---------|
| `femtic_nss.py` | Read final model and data from an HDF5 inversion archive, compute the data-weighted Jacobian, decompose via randomised SVD, generate a model perturbation (geostatistical or random), and project it onto the null space of the scaled Jacobian so predicted data are unchanged. Writes a new FEMTIC resistivity block. |

---

## Utilities

| Script | Purpose |
|--------|---------|
| `femtic_archive_run.py` | Clean and optionally archive FEMTIC iteration directories: keep lowest / highest N iterations, protect specified files (by token or suffix), delete the rest (dry-run by default), compress to `.zip` or `.tgz`. |
| `femtic_clean.py` | Delete all files in a list of directories (names or globs) except a list of protected file patterns (`dirs='./fem*' files=['a.dat', 'b.h5', 'x*iter*.dat']`). Dry run by default, `--delete` to act; optional recursion; refuses an empty protect list, a protected pattern that matches nothing, and `/` or the home directory. Standard library only. |
| `femtic_add_dummy_vtf.py` | Rewrite `observe.dat` with dummy VTF stations, so that E and B of an MT site are interpolated in different elements (engine: `modules/data_edit.py`). |
| `femtic_distcorr.py` | Apply the galvanic-distortion result of a run to the observations: reads `observe.dat` and `distortion_iter<N>.dat` (N = best iteration from `femtic.cnv`, or last / a number), corrects the MT impedances of every site with `C^-1` (or applies `C`), propagates the errors to first order, and writes a new observations file plus a per-site report (condition number, determinant, status). VTF and PT blocks unchanged; the original file is never overwritten. Only distortion files of type matrix difference. |
| `femtic_summarize_model.py` | Print the problem size for one or more `resistivity_block_iterXX.dat` files (air, ocean, other-fixed and free regions, free distortion parameters, Jacobian columns) and the model size (x, y, z range of `mesh.dat`); tetrahedral and hexahedral (also deformed) meshes, cell type read from `mesh.dat`. Optional `CELL_STATS`: model volume and min / median / max cell volume (numpy). Optional LaTeX table. Parses the files itself, does not import `femtic.py`. Renamed from `femtic_summarize_model_cells.py`. |
| `femtic_summarize_observe_dat.py` | Print data content (sites, frequencies, data-vector size, observation types: MT/VTF/PT) for one or more `observe.dat` files. Falls back to a minimal parser if `femtic.py` is unavailable. |

---

## FEMTIC I/O conventions used by these scripts

| Task | Call | Notes |
|------|------|-------|
| Read mesh | `nodes, conn = fem.read_femtic_mesh(path)` | Only reader; lives in `femtic.py`. `mesh.dat` is x = northing, y = easting, z positive down. Optional `swap_xy=True` (or module default `fem.MESH_SWAP_XY`) swaps x/y for old conventions. `femtic_viz` wraps it in `FemticMesh`. |
| Read resistivity block | `fem.read_model(...)` | Returns the free-region log₁₀(ρ) vector only. |
| Write resistivity block | `fem.insert_model(template=..., model=..., model_file=..., out=...)` | Writes the file; returns nothing. |
| Region structure / centroids | `fem._read_resistivity_block_struct`, `fem.build_region_geometry` | |
| Read / write `observe.dat` | `fem.read_observe_dat`, `fem.write_observe_dat` | Block header counts must be updated when sites are dropped. |
| Read `results_iter<N>.h5` | `fem.read_results_data`, `read_results_model`, `read_results_hdf5` | Replaces the former `femtic_hdf5_readers`. |
| Directories, roughness, prior, data ensembles | `ens.generate_directories`, `ens.get_roughness`, `ens.make_prior_cov`, `ens.check_sparse_matrix`, `ens.generate_data_ensemble` | Live in `ensembles.py`, not `femtic.py`. |

---

## Summary

| Group | Scripts |
|-------|---------|
| Model visualisation | 5 |
| Site maps | 6 |
| Model manipulation | 2 |
| Diagnostics, L-curve and starting model | 10 |
| UQ: Randomize-Then-Optimize (RTO) | 3 |
| UQ: Geostatistical (GST) | 1 |
| UQ: Ensemble analysis | 11 |
| UQ: Jackknife | 1 |
| Nullspace shuttle | 1 |
| Utilities | 6 |
| **Total** | **46** |

(Superseded scripts are not counted.)

---

*Generated 2026-06-26 from README files in `scripts/femtic/`; updated 2026-10-11 (new scripts, FEMTIC I/O table, removed `femtic_rto_post.py`); 2026-10-28 (added `femtic_clean.py`); 2026-11-13 (added `femtic_distcorr.py`, `femtic_distort_stat.py`); 2026-11-26 (`femtic_mod_plot_*.py` rewritten for several runs, defaults from the `femtic_ens_plot_*.py` scripts; Claude Sonnet 5.5 (Anthropic)).; 2026-12-25 (site map split, misfit scripts, new scripts, removed entries; Claude Sonnet 5.6 (Anthropic); AI-generated, review before use).*
