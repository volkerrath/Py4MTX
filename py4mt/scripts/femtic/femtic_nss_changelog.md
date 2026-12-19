# femtic_nss -- changelog

Change history of `femtic_nss.py` and its readme `femtic_nss_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_nss_readme.md`)

### Provenance table (readme)

| Date | Author | Change |
|------|--------|--------|
| 2026-05-17 | vrath / Claude Sonnet 4.6 | Created, modelled on `femtic_mod_edit.py` |
| 2026-06-23 | vrath / Claude Sonnet 4.6 | Merged GST model generation from `femtic_gst_prep.py`. Added `PERTURB_MODE` switch; `"gst"` path calls `ens.generate_gst_model_ensemble` for a single realisation and returns `m_gst − m_ref` as perturbation delta. Full GST config block (`GST_PP_*`, `GST_VARIO_*`). `"random"` retains original Gaussian placeholder in `_make_perturbation_random`. Added `ensembles` import. |
| 2026-07-09 | vrath / Claude Sonnet 5 (Anthropic) | Added the shared `MOD_*` plotting config block, `femtic_viz` import, `_resolve_origin_and_sites()` / `_plot_slice()` helpers, and an optional QC slice plot of `MODEL_OUT` (`MOD_QC = True`). Config surface is identical in name and order to `femtic_ens_post.py` and `femtic_gst_prep.py`, so a block can now be copied between all three scripts with no renaming. Uses a single `MOD_DPI` knob, matching `femtic_gst_prep.py` and the now-simplified `femtic_ens_post.py`. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `RANDOM_SEED` for optional reproducible model perturbations (step 4). Fixed two reproducibility bugs: `_make_perturbation_gst` was constructing a fresh, unseeded `np.random.default_rng()` inline on every call; `_make_perturbation_random` was hardcoded to `np.random.default_rng(seed=0)` regardless of any seed elsewhere. Both now use the shared, module-level `rng`. Step 3's `inv.rsvd` randomness is explicitly *not* covered — see Reproducibility section. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_TICK_FONTSIZE` / `MOD_LABEL_FONTSIZE`, passed through to the `MOD_QC` plot. Axis tick labels, axis labels, panel title, and colourbar text were previously fixed at `plot_model_slices`' internal defaults with no way to override them from this script. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_IN_SPYDER` (default `True`): when running inside Spyder, the `MOD_QC` figure is also displayed inline via `plt.show()`, without changing what gets saved to disk. No effect outside Spyder. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_nss_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-10-11 | Claude Sonnet 5.5 (Anthropic) | Model I/O adapted to the current `femtic.py`: the start model is read with `fem.read_model(..., out=False)`, which returns the free-region log10(rho) vector directly (the former `read_model` + `extract_model` pair is gone), and the result is written with `fem.insert_model(template=..., model=..., model_file=..., out=...)`, which writes the file itself. |
| 2026-10-16 | Claude Sonnet 5.5 (Anthropic) | Steps 1-2 read FEMTIC's own HDF5 output: final model (log10 rho of the free blocks) from `results_iterX.h5` (`RESULTS_FILE`), Jacobian from `exchange.h5` (`JACOBIAN_FILE`; legacy `jacobian.h5` also accepted) instead of the ad-hoc `Inversion_results.h5` (`HDF5_FILE` removed). The exchange.h5 Jacobian is already SD-weighted, J = Cd^(-1/2) dF/dm, so `Js = J` (no second division by the errors; `JAC_WEIGHTED` overrides the file attribute). Jacobian rows follow the inversion's data ordering, not `/data/data`, so the step-2 RMS comes from the results file alone. Column count checked against the free blocks of the results file and `MODEL_TEMPLATE`; differing iteration numbers are reported; anisotropic (v5) results are rejected. Step 3 (rSVD with N = `RSVD_RANK` vectors) and the shuttle are unchanged. Verified with an in-memory h5py mock and a synthetic rank-15 Jacobian (`||Js dm_null||` about 3e-13); not run against a real FEMTIC file. AI-generated; review before production use. |
| 2026-10-16 | Claude Sonnet 5.5 (Anthropic) | Chunked ensemble statistics in step 5: `NSS_N_MODELS` shuttled models in chunks of `NSS_CHUNK_SIZE`, merged into streaming per-block mean / variance (`ensembles.chan_merge`, Chan, Golub and LeVeque 1983) and histogram quantiles at the +/-1 and +/-2 sigma probabilities (`ensembles.hist_update` / `hist_quantiles`); Gaussian bands for comparison. `_nullspace_shuttle` accepts a chunk. First model still goes to `MODEL_OUT`; mean and quantile models and `nss_stats.npz` are new outputs. Tested with a synthetic rank-15 Jacobian (mean and std agree with numpy to rounding, quantiles within one bin width of numpy's inverted-CDF quantiles, `||Js dm_null||` about 1e-12); the GST mode, `fem.insert_model` and a real FEMTIC run were not exercised. AI-generated; review before production use. |
| 2026-10-17 | Claude Sonnet 5.5 (Anthropic) | Optional export of the individual shuttled models for testing: `NSS_EXPORT_MODELS` (default `False`), `NSS_EXPORT_MAX` (100), `NSS_EXPORT_DIR`, `NSS_EXPORT_NPZ`. The first `min(NSS_N_MODELS, NSS_EXPORT_MAX)` models are written as resistivity blocks inside the chunk loop plus one `.npz` array; statistics and memory use are unchanged. Tested with the synthetic setup (230 models, limit 100; 60 models, limit 100; export off): file counts and `.npz` contents match the generated models; `fem.insert_model` was a stub. AI-generated; review before production use. |
| 2026-10-17 | Claude Sonnet 5.5 (Anthropic) | Higher moments: the streaming accumulator also carries M3 and M4 (`ensembles.batch_moments4` / `merge_moments4`, Pebay 2008; Terriberry 2007; Pebay et al. 2016). Per-block skewness and excess kurtosis (`NSS_MOMENTS_UNBIASED` selects the bias-corrected versions) and the Bowley quantile skewness for each sigma level are printed and written to `nss_stats.npz` (`skew`, `ex_kurt`, `m3`, `m4`, `bowley`, `bowley_sigma`). Needs the 2026-10-17 `ensembles.py`. Tested with the synthetic setup (230, 6, 3 and 2 models): skewness and kurtosis agree with `scipy.stats` to 1e-14, Bowley values agree with the quantile formula, models with fewer than 4 members give NaN; not run on real FEMTIC data. AI-generated; review before production use. |
| 2026-10-23 | Claude Sonnet 5.5 (Anthropic) | Configurable reset of the random pilot-point layout in the `"gst"` mode: new `GST_PP_N_RESET` (default `None` = N_e = `NSS_N_MODELS`; `1` = new layout per model; `n` = every `n` models), mirroring `MOD_PP_REGEN_EVERY` of `femtic_gst_prep.py` (which needed no change) but with a different default. Implemented through the new `pp_cache` / `pp_pos_offset` arguments of `ens.generate_gst_model_ensemble` (needs the 2026-10-23 `ensembles.py`), because the script calls it with `n_samples=1` once per model; `_draw_perturbations(k, i0)` and `_make_perturbation_gst(m_ref, idx)` carry the global model index. **Bug fixed:** `_make_perturbation_gst` never created `_nss_gst_tmp_0/` nor copied the template into it, so `generate_gst_model_ensemble` could not find its `insert_model` template; both are now done before the call. Tested with extracted helpers on a synthetic mesh and a stand-in for gstools (Kriging replaced by inverse-distance weighting, gstools could not be installed): layouts per block for `n_reset` = `None`, 1, 3 and > N_e, identical ensembles for chunk sizes 1, 2, 7 and 100, `"fixed"` and `"random"` modes, invalid values rejected, and the uploaded version failing for want of the template. The `"gst"` mode has **not** been run with real gstools, a real mesh or a FEMTIC file. AI-generated; review before production use. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_nss_summary.md` is now written to `WORK_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=WORK_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N`, `"utm"` positions and profiles of `MOD_SLICES` (before: metres). The local converter is replaced by `fem.slices_km_to_m`, which also converts a plane `point` and profile entries (before: left in km). Pilot-point box / coordinates, variogram range and plot limits were km already and are now checked too; their description in this readme (metres) was out of date. A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |

## From the module docstring (`femtic_nss.py`)

```text
Provenance
----------
    2026-05-17  vrath / Claude Sonnet 4.6   Created, modelled on
                femtic_mod_edit.py.  Uses ``inverse.rsvd`` for the randomised
                SVD and a local ``_nullspace_shuttle`` helper for step (5).
    2026-06-23  vrath / Claude Sonnet 4.6   Merged GST model-generation from
                femtic_gst_prep.py into step 4.  PERTURB_MODE = "gst" draws
                a geostatistically perturbed model via pilot-point Ordinary
                Kriging (ensembles.generate_gst_model_ensemble), computes the
                delta w.r.t. the reference model, and passes it to the null-
                space shuttle.  PERTURB_MODE = "random" retains the original
                uniform-Gaussian placeholder.  GST config block mirrors
                femtic_gst_prep.py exactly (pp_mode, variogram, etc.).
    2026-07-09  vrath / Claude Sonnet 5 (Anthropic)
                Added the shared MOD_* plotting config block (MOD_MESH,
                MOD_OCEAN/AIR_RHO/OCEAN_RHO, MOD_UTM_ORIGIN_*, MOD_ORIGIN_
                METHOD, MOD_DISPLAY_COORDS, MOD_SITE_*, MOD_SLICES,
                MOD_XLIM/YLIM/ZLIM, MOD_CMAP/CLIM, MOD_OCEAN_COLOR/
                AIR_COLOR/AIR_BGCOLOR, MOD_ALPHA_*, MOD_EQUAL_ASPECT/
                DEPTH_KM/HORIZ_KM/NROWS/NCOLS/PANEL_HEIGHT/PANEL_WIDTH/
                FIGSIZE) plus MOD_QC/MOD_QC_FILE/MOD_DPI, identical in
                name and order to femtic_ens_post.py and femtic_gst_prep.py.
                Added femtic_viz import, _resolve_origin_and_sites() and
                _plot_slice() helpers (mirroring femtic_ens_post.py), and an
                optional QC slice plot of MODEL_OUT at the end of the run.
                A plotting config block can now be copied between all three
                scripts with no renaming. Uses a single MOD_DPI knob (no
                per-plot-type split), matching femtic_gst_prep.py and the
                now-simplified femtic_ens_post.py.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added RANDOM_SEED (default None): when set to an integer,
                a shared rng = np.random.default_rng(RANDOM_SEED) drives
                Step 4's model perturbation instead of unseeded/hardcoded
                randomness. Two bugs fixed en route: (1) _make_perturbation_
                gst (PERTURB_MODE="gst") called
                ens.generate_gst_model_ensemble(rng=np.random.default_rng())
                -- a fresh, unseeded generator constructed inline every
                call -- now passes the shared rng instead. (2)
                _make_perturbation_random (PERTURB_MODE="random") used
                np.random.default_rng(seed=0) -- hardcoded, always the same
                draw regardless of any seed the user might set -- now uses
                the shared rng too, so it follows RANDOM_SEED like every
                other reproducibility-aware script in this project instead
                of being silently pinned to seed 0. NOTE: Step 3's
                randomised SVD (inv.rsvd) is NOT covered by RANDOM_SEED --
                inverse.py is a separate module and its internal
                range-finder randomness was not verified/wired through;
                see the RANDOM_SEED config comment for details.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_TICK_FONTSIZE / MOD_LABEL_FONTSIZE (defaults 7/8,
                matching fviz.plot_model_slices' own defaults), passed
                through to the MOD_QC call. Axis tick labels, axis labels,
                panel title, and colourbar text were previously fixed at
                plot_model_slices' internal defaults with no way to
                override them from this script.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added MOD_SHOW_IN_SPYDER (default True): when this script
                is running inside Spyder (detected once via
                utl.runtime_env() == "spyder"), the MOD_QC figure is also
                displayed inline via plt.show() (fviz.plot_model_slices'
                new show= parameter), without changing what gets saved to
                disk. No effect outside Spyder. Set MOD_SHOW_IN_SPYDER=
                False to disable even under Spyder.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Homogenized spatial config parameters to km: MOD_XLIM /
                MOD_YLIM / MOD_ZLIM and MOD_PROJECTION_DIST are now
                specified in km instead of metres (values and comments
                updated accordingly). femtic_viz.py itself is unchanged
                and still expects metres (matching mesh.dat); new
                module-level helpers _km_to_m() / _lim_km_to_m()
                convert these config values to metres at the
                fviz.plot_model_slices call site. MOD_UTM_ORIGIN_E/N
                left in metres (absolute UTM geodetic convention, not
                a model-local span).
    2026-07-27  Claude Sonnet 5 (Anthropic)
                MOD_PLOT_SITES_SLICES: default changed False -> True,
                so site markers (projected onto the plane, within
                MOD_PROJECTION_DIST) now also appear on the ns/ew/
                plane curtain panels by default, matching
                femtic_rto_prep.py / femtic_gst_prep.py. No
                femtic_viz.py change needed -- the sites_in_slices /
                site_marker_slices plumbing already existed; only
                this script's default was off.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the geostatistical
                (pilot-point/variogram) parameters, which were missed
                in the earlier pass: GST_PP_BBOX, GST_PP_ROI, and
                GST_PP_COORDS are now specified in km (model-local,
                same convention as MOD_XLIM/YLIM/ZLIM); GST_VARIO_RANGE
                (horizontal, vertical correlation lengths) likewise.
                New helpers _range_km_to_m() (scalar-or-tuple) and
                _coords_km_to_m() ((N,3) array) convert these to the
                metres expected by ensembles.py at the
                ens.generate_gst_model_ensemble call site, alongside
                the existing _lim_km_to_m() (reused for the bbox/ROI
                6-element lists). GST_PP_EXTREMA_K (a neighbour count)
                and GST_VARIO_SILL/NUGGET (variance units) are
                unaffected.
    2026-07-27  Claude Sonnet 5 (Anthropic)
                Extended the km homogenization to the MOD_SLICES
                slice-spec dicts, which were missed in the earlier
                passes: numeric x0/y0/z0 values (e.g. dict(kind="map",
                z0=5.0)) are now km instead of metres. New helper
                _slices_km_to_m() walks the list of dicts, scaling any
                plain-numeric x0/y0/z0 by 1000 and leaving (value,
                "latlon") tuples / other keys untouched; applied right
                before fem.resolve_slice_positions(MOD_SLICES, ...).
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_nss_summary.md output at end of run: writes
                user-set (UPPERCASE) parameters, script path, and run
                date/time via utl.write_param_summary().
    2026-10-16  Claude Sonnet 5.5 (Anthropic)
                Steps 1-2 now read FEMTIC's own HDF5 output instead of the
                ad-hoc Inversion_results.h5: the final model (log10 rho of
                the free blocks, ascending blockID order) comes from
                results_iterX.h5 (RESULTS_FILE) and the Jacobian from
                exchange.h5 (JACOBIAN_FILE; a legacy jacobian.h5 also
                works).  The exchange.h5 Jacobian is already SD-weighted,
                J = Cd^(-1/2) dF/dm, so it is used as Js directly instead of
                being divided by the errors a second time (JAC_WEIGHTED
                overrides the file attribute).  The Jacobian rows follow the
                inversion's data ordering, not the row order of
                /data/data, so the misfit printed in step 2 is computed
                from the results file alone.  The number of Jacobian columns
                is checked against the number of free blocks and against
                MODEL_TEMPLATE; a differing iteration number in the two files
                is reported.  Step 3 (randomised SVD with N = RSVD_RANK
                vectors) and the shuttle itself are unchanged.  Anisotropic
                (v5) results files are rejected (the model vector is not one
                value per free block there).  HDF5_FILE removed.
                AI-generated code -- review before production use.
    2026-10-16  Claude Sonnet 5.5 (Anthropic)
                Steps 4-5 generate NSS_N_MODELS shuttled models in chunks of
                NSS_CHUNK_SIZE and keep only streaming statistics of the
                log10(rho) of the free blocks: mean and variance (per-chunk
                moments combined with ensembles.chan_merge, Chan, Golub and
                LeVeque 1983) and quantiles at the normal-distribution
                probabilities of -2, -1, 0, +1, +2 sigma (per-block
                fixed-bin histograms, ensembles.hist_update /
                hist_quantiles; error at most one bin width).  Also
                written: Gaussian bands mean +/- k*std for comparison.
                _nullspace_shuttle() now accepts a (n_models, nm) array as
                well as one vector (same projection, one matrix product per
                chunk).  The first model is still written to MODEL_OUT and
                plotted by MOD_QC; the mean and quantile models go to
                MODEL_OUT with suffixes _mean, _q0228, _q1587, _q5000,
                _q8413, _q9772, and everything to NSS_STATS_FILE (.npz).
                New config: NSS_N_MODELS, NSS_CHUNK_SIZE, NSS_SIGMAS,
                NSS_HIST_NBINS, NSS_HIST_RANGE, NSS_WRITE_STAT_MODELS,
                NSS_STATS_FILE.  Needs the 2026-10-16 ensembles.py.
                AI-generated code -- review before production use.
    2026-10-17  Claude Sonnet 5.5 (Anthropic)
                Higher moments: the streaming accumulator now also carries the
                sums of the third and fourth powers of the deviations (M3, M4;
                ensembles.batch_moments4 / merge_moments4, Pebay 2008,
                Terriberry 2007, Pebay et al. 2016).  Skewness and excess
                kurtosis per block (ensembles.skew_kurtosis, biased or
                bias-corrected via NSS_MOMENTS_UNBIASED) and the Bowley
                quantile skewness at each sigma level
                (ensembles.quantile_skewness) are printed and stored in
                NSS_STATS_FILE (keys skew, ex_kurt, m3, m4, bowley,
                bowley_sigma).  Needs the 2026-10-17 ensembles.py.
                AI-generated code -- review before production use.
    2026-10-17  Claude Sonnet 5.5 (Anthropic)
                Optional direct export of the individual shuttled models for
                testing (NSS_EXPORT_MODELS, default False): the first
                NSS_EXPORT_MAX models (default 100) are written as FEMTIC
                resistivity blocks to NSS_EXPORT_DIR, one file per model,
                and as one array (n_models, nm) of log10(rho) to
                NSS_EXPORT_NPZ.  Done inside the chunk loop, so it does not
                change the statistics or the memory use for large runs.
                AI-generated code -- review before production use.
    2026-10-23  Claude Sonnet 5.5 (Anthropic)
                Configurable reset of the random pilot-point layout in the
                "gst" perturbation mode: new GST_PP_N_RESET (default None =
                N_e = NSS_N_MODELS, i.e. one layout for the whole run; 1 = a
                fresh layout for every model; n = a new layout every n
                models).  Pilot-point values are redrawn for every model in
                any case.  Mirrors MOD_PP_REGEN_EVERY of femtic_gst_prep.py,
                but note the different default (there None = redraw for
                every member).  Implemented with the new pp_cache /
                pp_pos_offset arguments of ens.generate_gst_model_ensemble,
                because this script calls it with n_samples=1 once per
                model; _draw_perturbations / _make_perturbation_gst now
                carry the global model index.  No effect for
                GST_PP_MODE = "fixed" or PERTURB_MODE = "random".
                Also fixed _make_perturbation_gst, which never created the
                temporary member directory nor copied the template
                (GST_REF_MOD -> referencemodel.dat) into it, so the call
                to ens.generate_gst_model_ensemble could not find its
                insert_model template; both are done before the call now.
                Needs the 2026-10-23 ensembles.py.  The "gst" mode has not
                been run against real FEMTIC files; only the new logic was
                tested on a synthetic mesh.
                AI-generated code -- review before production use.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_nss_summary.md is now written
                to the working directory set in this script (WORK_DIR)
                instead of next to the script:
                utl.write_param_summary(fname, out_dir=WORK_DIR). Needs
                the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.

2026-11-26 (km)  Claude Sonnet 5.5 (Anthropic)
              User settings are km throughout, UTM coordinates too (before:
              UTM and some per-entry values in metres). Personal settings in
              metres must be converted; values that look like metres stop
              with an error (fem.KmUnitError). Concerns MOD_UTM_ORIGIN_E /
              _N, MOD_SLICES and MOD_MAP_MARKERS. The local slice converter
              is replaced by fem.slices_km_to_m(), which also converts a
              plane 'point' and profile entries (before: left in km).
              Pilot-point box / coordinates, variogram range, plot limits
              and projection distance were km already and are now checked in
              the same way. Needs femtic.py of the same date. Tested on
              synthetic files only. AI-generated; review before production
              use.
```
