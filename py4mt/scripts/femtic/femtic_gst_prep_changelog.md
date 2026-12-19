# femtic_gst_prep -- changelog

Change history of `femtic_gst_prep.py` and its readme `femtic_gst_prep_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_gst_prep_readme.md`)

### Provenance table (readme)

| Date       | Author        | Change                                                        |
|------------|---------------|---------------------------------------------------------------|
| 2026-04-27 | vrath / Claude | Created, modelled on `femtic_rto_prep.py`. GST model          |
|            |               | perturbation replaces roughness-matrix prior draw with        |
|            |               | pilot-point Ordinary Kriging (gstools). Data perturbation     |
|            |               | block unchanged from RTO. `MOD_PP_MODE` supports `"random"`,  |
|            |               | `"fixed"`, and `"mixed"` pilot-point strategies.              |
|            |               | `MOD_OUTPUT_TARGET` controls which FEMTIC files are written.  |
| 2026-05-13 | Claude | Added `PLOT_SLICES_ENS` block: `ENS_SLICES` / `ENS_CMAP` / `ENS_CLIM` / `ENS_STAT_ROWS` config; calls `fviz.plot_ensemble_slices` for exact tet-plane intersection ensemble figure. Member file list uses `MOD_RESISTIVITY_FILE`. |
| 2026-05-27 | vrath / Claude Sonnet 4.6 (Anthropic) | Added `PLOT_SLICES_QC` block: `QC_SLICES` / `QC_CMAP` / `QC_CLIM` / `QC_*` config; calls `fviz.plot_model_slices` per selected member after model ensemble generation, saves `gst_qc*.pdf` in each member's subdirectory. |
| 2026-05-28 | Claude Sonnet 4.6 (Anthropic) | Added `RELATIVE_LINKS` config variable (default `True`); passed as `relative_links` to `ens.generate_directories`. Relative symlinks survive `tgz`/copy to another machine; set `False` for legacy absolute-path behaviour. |
| 2026-05-31 | vrath / Claude Sonnet 4.6 (Anthropic) | `QC_SLICES` / `ENS_SLICES`: documented optional `invert_x` key (bool, default `False`) for `ns`, `ew`, and `plane` slice panels — flips horizontal axis left-to-right for comparison with other software. |
| 2026-06-06 | Claude Sonnet 4.6 (Anthropic) | Added `"extrema"` pilot-point mode: new config variables `MOD_PP_ROI`, `MOD_PP_EXTREMA_K`, `MOD_PP_EXTREMA_WHICH`; all three passed to `ens.generate_gst_model_ensemble`. Pilot-point skeleton is seeded at local log₁₀(ρ) minima and/or maxima of the reference model within `MOD_PP_ROI`, plus `MOD_N_PP` random fill points. `scipy.spatial` added to dependencies. |
| 2026-07-05 | vrath / Claude Sonnet 5 (Anthropic) | Added `MOD_PP_VALUE_MODE` (`"uniform"` \| `"reference"`) and `MOD_PP_VALUE_DELTA` config variables, passed to `ens.generate_gst_model_ensemble` as `pp_value_mode` / `pp_value_delta`. `"uniform"` (default) preserves the original `Uniform(MOD_LOG_RHO_MIN, MOD_LOG_RHO_MAX)` pilot-point draw. `"reference"` instead draws `referencemodel(nearest free region) ± MOD_PP_VALUE_DELTA`, anchoring pilot-point values to the local reference model. |
| 2026-07-05 | vrath / Claude Sonnet 5 (Anthropic) | Raised default `MOD_PP_EXTREMA_K` from 9 to 30 (recommended range 7–15 → 20–40) — the local extremum test was flagging too many spurious minima/maxima at small k. Corrected stale "Model diagnostic figures" description: figures plot the **generated `MOD_RESISTIVITY_FILE`** (reference model after pilot-point Kriging), not a side-by-side reference-vs-Kriged comparison. |
| 2026-07-09 | vrath / Claude Sonnet 5 (Anthropic) | Moved `MOD_ORIGIN_METHOD` next to the `MOD_UTM_ORIGIN_*`/`MOD_UTM_ZONE_OVERRIDE` block; removed the duplicate later declaration next to the site-overlay settings. The shared plotting config block now has identical variable order and naming to `femtic_ens_post.py` and `femtic_nss.py` (single `MOD_DPI` knob in all three — `femtic_ens_post.py`'s earlier `MOD_QC_DPI`/`MOD_STATS_DPI` split was also removed). The `fviz.plot_model_slices()` call is byte-for-byte identical in every visual-affecting argument across all three scripts — only the models plotted differ. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `RANDOM_SEED` (default `None`) for optional reproducible ensembles — a shared, optionally seeded `rng` now also drives `ens.generate_data_ensemble` (new `rng` parameter, forwarded to `femtic.modify_data`). Added `MOD_SAVE_PILOT_POINTS` (default `True`) / `MOD_PILOT_POINTS_FILE`: writes every member's pilot-point coordinates and drawn log₁₀(ρ) values to a compressed `pilot_points.npz`, with `RANDOM_SEED` and pilot-point/variogram config recorded for a self-describing archive. See `ensembles_readme.md` for the underlying `generate_gst_model_ensemble` / `generate_data_ensemble` changes. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_TICK_FONTSIZE`/`MOD_LABEL_FONTSIZE` (QC/model slice plots) and `ENS_TICK_FONTSIZE`/`ENS_LABEL_FONTSIZE` (ensemble slice plot) — axis tick/label font sizes were previously fixed at `femtic_viz.py`'s internal defaults with no way to override them here. Also removed `depth_km=True`/`horiz_km=True` from the `plot_ensemble_slices` call — that function doesn't accept those parameters and the call would have raised `TypeError` the first time `PLOT_SLICES_ENS` was set `True` (dormant since it defaults to `False`). Corrected the "QC slice plot" table above, which still documented the old `QC_SLICES`/`QC_CMAP`/etc. variables removed by the 2026-06-07 update. |
| 2026-07-25 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_IN_SPYDER` (default `True`): when running inside Spyder, every saved figure (QC, model, ensemble) is also displayed inline via `plt.show()`, without changing what gets saved to disk. No effect outside Spyder. |
| 2026-09-06 | Claude Sonnet 5 (Anthropic) | Added `MOD_SHOW_MODEL_CENTRE` (default `True`): marks the model origin on `"map"` panels whenever `MOD_DISPLAY_COORDS` is `"utm"`/`"latlon"`, via `fviz.plot_model_slices`'s new `show_model_centre` parameter. Override style with a `MOD_MAP_MARKERS` entry carrying `"is_model_centre": True`. |
| 2026-09-09 | Claude Sonnet 5 (Anthropic) | Added `MOD_PP_REGEN_EVERY` (default `None` = unchanged behaviour): passed to `ens.generate_gst_model_ensemble`'s new `pp_regen_every` parameter, which redraws the *random* pilot-point component (whole point set for `MOD_PP_MODE="random"`; random-fill portion of `"mixed"`/`"extrema"`) only once every `MOD_PP_REGEN_EVERY` consecutive members instead of every member — pilot-point values are still redrawn every member regardless, so members sharing a block still differ. Separates "spread from pilot-point value randomness" from "spread from pilot-point location randomness". No effect for `MOD_PP_MODE = "fixed"`. See `ensembles_readme.md` for the full explanation and an example. Also fixed a pre-existing bug found while wiring this in: the `ens.generate_gst_model_ensemble` call passed `output_target=MOD_OUTPUFalseT_TARGET`, an undefined variable (the actual config variable is `MOD_OUTPUT_TARGET`), which raised `NameError` on every `PERTURB_MOD=True` run before Kriging could start; corrected to `MOD_OUTPUT_TARGET`. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_gst_prep_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-08-24 | Claude Sonnet 5 (Anthropic) | Added `PLOT_ONLY` mode: forces `PERTURB_MOD`/`PERTURB_DAT` off and skips `generate_directories()` entirely (which would otherwise overwrite already-Kriged member models via `COPY_LIST`), then re-plots existing member files from disk via `PLOT_DATA`/`PLOT_MODEL`/`PLOT_SLICES_QC`/`PLOT_SLICES_ENS`. Required making `MOD_MESH`/`MOD_RESISTIVITY_FILE`/`MOD_REFERENCE_FILE` unconditional (previously only defined inside `if PERTURB_MOD:`, a latent `NameError` risk) and decoupling the `PLOT_DATA` block from `if PERTURB_DAT:`. Missing per-member files are warned about and skipped, never a hard error. |
| 2026-09-19 | Claude Sonnet 5 (Anthropic) | Plot extent made consistent with `femtic_ens_post.py`: added `MOD_ROI_AUTO` / `MOD_ROI_PAD_XY` / `MOD_ROI_ZLIM` (same names, defaults and semantics). `MOD_XLIM`/`MOD_YLIM` now come from the site bounding box + padding and `MOD_ZLIM` from `MOD_ROI_ZLIM` whenever sites are available, for QC/model and ensemble slice plots alike (`ENS_*LIM` are re-linked to the result unless given a separate value). The origin/site-resolution block now also runs for `PLOT_SLICES_ENS`. `MOD_PP_ROI` (extrema-search region) is deliberately left untouched and independent of the plot extent. Also corrected stale metre-based unit wording for `MOD_XLIM`/`YLIM`/`ZLIM` and `ENS_*LIM` in this README (values are km). |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_gst_prep_summary.md` is now written to `ENSEMBLE_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | Titles and colour bars of the slice figures: new `MOD_TITLE` / `ENS_TITLE`, `MOD_PANEL_TITLES` / `ENS_PANEL_TITLES`, `MOD_CBAR_LOCATION` / `ENS_CBAR_LOCATION`, `MOD_CBAR_SHRINK` / `ENS_CBAR_SHRINK`, `MOD_CBAR_THICKNESS` / `ENS_CBAR_THICKNESS` (section *Titles and colour bars of the slice figures*). `_plot_member_slices()` got the arguments `kind` and `index` for the title placeholders. Defaults: figures unchanged. Needs the `femtic_viz.py` of the same date. Not run end to end (no site / mesh data here); the changed calls were compile-checked. |
| 2026-11-12 | Claude Sonnet 5.5 (Anthropic) | Fault trace in the slice figures. `ENS_SLICES` / `MOD_SLICES` may contain a fault from two surface points (`kind="profile"` with `p1`, `p2`, `dip`; `overlay=True`, optionally `panel=False` for the trace without a fault panel). `ENS_SLICES` are resolved with `fem.resolve_slice_positions()` for `plot_ensemble_slices` only when an entry is a `"profile"` or has `overlay` / `panel=False` (otherwise unchanged). Needs `femtic.py` / `femtic_viz.py` of the same date; see `femtic_viz_readme.md`, "Fault planes". Script not run here (syntax check and a synthetic-mesh test of the plot function). AI-generated; review before production use. |
| 2026-11-20 | Claude Sonnet 5.5 (Anthropic) | Phase curves of the data plots that leave the +-180 deg window are interrupted and the two points joined by a dotted line: new `DAT_PHASE_WRAP_MODE` / `DAT_PHASE_WRAP_STYLE`, passed to `fviz.plot_data_ensemble`. Needs `femtic_viz.py` / `data_viz.py` of the same date. AI-generated; review before use. |
| 2026-11-26 | Claude Sonnet 5.5 (Anthropic) | All user settings are km, UTM coordinates too: `MOD_UTM_ORIGIN_E / _N`, `"utm"` positions, profiles and per-panel limits of `MOD_SLICES` / `ENS_SLICES` (before: metres). The local converter is replaced by `fem.slices_km_to_m`, which also converts a plane `point` and profile entries (before: left in km). Pilot-point box / coordinates, variogram range and plot limits were km already and are now checked too. A value that looks like metres stops with an error (`fem.KmUnitError`); smaller values given in metres cannot be recognised and are read as km. Needs `femtic.py` of the same date. Tested on synthetic data only. AI-generated; review before production use. |
| 2026-12-01 | Claude Sonnet 5.5 (Anthropic) | New `MOD_ITER0_SHIFT` / `MOD_ITER0_SCALE` (defaults `0.0` / `1.0`): shift and scale of the initial model, see "Shift and scale of the initial model". Needs the `ensembles.py` of the same date, which also fixes member files that are symlinks (`referencemodel.dat` in `LINK_LIST`, target `"both"`) being written through to the template. Library tested on synthetic files with a stand-in for gstools; the script was not run end to end. AI-generated; review before production use. |
| 2026-12-12 | Claude Sonnet 5.5 (Anthropic) | Repair: a patch had been applied twice; removed the duplicated `DAT_LAYOUT` / `VIZ_SITE_*` settings block, docstring paragraph and site-selection block. No change in results. AI-generated; review before production use. |

### 2026-12-13 -- data-plot legend

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
The legend of the data figures lists every component as original and as
perturbed data, drawn like the curve (needs `femtic_viz.py` of the same date).

### 2026-12-13 -- compare switch, unperturbed data, template protection

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)

- `PLOT_SLICES_COMPARE` (default `False`): per selected member
  `gst_compare<PLOT_STR>.pdf` with the reference model, the Kriged prior
  (`<member>/referencemodel.dat`) and the initial model
  (`<member>/resistivity_block_iter0.dat`) side by side. Replaces `gst_qc` and
  `gst_model`. Equal models share a column, so the default configuration
  (`MOD_OUTPUT_TARGET = "both"`, shift 0, scale 1) gives two columns.
  Settings `COMPARE_*`; the IDDP1 section and marker are for Krafla.
- Data plots: if a member's `observe.dat` equals the template's (the usual
  case), no per-member figure is made; one figure with the original data only is
  written to `plots/gst_data<PLOT_STR>.pdf`. Perturbed members are plotted as
  before, original and perturbed.
- Bug fix (`ensembles.generate_data_ensemble`): with `PERTURB_DAT = True` the
  perturbed data were written through the member link into
  `templates/observe.dat`. The template was overwritten, all members showed the
  same file and the noise accumulated from member to member. If a GST member
  directory holds `observe_orig.dat`, check `templates/observe.dat` against its
  source.

#### 2026-12-13 -- memory of the slice figures

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
Each slice figure is freed before the next one is drawn (`gc.collect()`).

#### 2026-12-15 -- error floor and ceiling (`RESET_ERRORS`)

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
`ERR_FLOOR`, `ERR_CEIL` and `ERR_LIMIT_REF` in the `RESET_ERRORS` block, passed to `ens.generate_data_ensemble`:

- **Layout.** `[MT, VTF, PT]` like `errors`; each entry is `[]` (no limit), `[x]` (all components) or one value per column
  (8 for MT, 4 for VTF and PT; the Re and Im column of a pair get the same value). `None` for a column = no limit there.
  `sigma := min(max(sigma, floor), ceil)`.
- **Units.** MT: fraction of `sqrt(|Zxy| * |Zyx|)` of the same site and frequency, from the as-read data
  (`err_limit_ref = "offdiag"`, default; `[0.03]` = 3 % of that amplitude for every impedance component, the usual floor of
  MT inversion; it follows the frequency dependence of Z), or ohm (`err_limit_ref = "abs"`; observe.dat holds SI impedance,
  1 mV/km/nT = 4*pi*1e-4 ohm). VTF and PT: always absolute (dimensionless). A frequency without off-diagonal
  amplitude is left as it is.
- **Order.** The limits act on the errors after the reset from `errors` (or on the errors read from the file where `errors`
  is empty) and before the perturbation, so the written error column and the drawn noise both follow them. `scalfac`
  scales only the perturbation.
- **Unused data.** Errors that are not finite or <= 0 (FEMTIC does not use these components; also data that are exactly
  zero after the reset) are never changed, so a limit cannot bring them back.
- A floor above the ceiling of the same column, a negative or infinite limit, a wrong length and an unknown
  `err_limit_ref` raise `ValueError`. With `out=True` the number of errors raised / lowered is printed per block.

```python
RESET_ERRORS = True
ERR_FLOOR = ([0.03], [0.02], [0.02])   # MT: 3 % of sqrt(|Zxy*Zyx|); VTF, PT: absolute
ERR_CEIL  = ([0.50], [], [])           # MT: at most 50 % of it; none for VTF, PT
```

Defaults give the same member files as before. **Note:** the reset, and with it the limits, runs inside the data
perturbation. With the usual `PERTURB_DAT = False` the errors of the members are not reset at all, even with
`RESET_ERRORS = True` (as before this change); the script now prints a note in that case. Needs `femtic.py` and
`ensembles.py` of the same date. Tested on synthetic observe.dat files only.

## From the module docstring (`femtic_gst_prep.py`)

```text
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
```
