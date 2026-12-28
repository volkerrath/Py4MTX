# FEMTIC RTO ensembles: preparation and postprocessing

A short manual for the py4mt scripts in `scripts/femtic/`.
Written by Claude (Anthropic), 2026-12-28, from reading the code; the workflow
was not run. AI-generated: check against your own setup before production use.

## 1. The idea

Each ensemble member is one ordinary deterministic FEMTIC inversion with

- perturbed data:       d_i ~ N(d, Cd)
- perturbed reference:  m_i = m_ref + x_i,  x_i ~ N(0, (alpha R^T R)^-1)

R is FEMTIC's roughening matrix and alpha the regularisation weight of the
inversion. The spread of the converged models is the uncertainty estimate
(Bardsley et al. 2014; Blatter et al. 2022a, b).

## 2. Workflow at a glance

    step  script                        result
    ----  ----------------------------  ------------------------------------
    0     mt_make_sitelist.py           site.dat (required)
    1     (by hand)                     templates/ directory
    2     femtic_rto_rough.py           templates/R_coo.npz
    3     femtic_rto_prep.py            member directories <NAME>0, <NAME>1 ..
    4     FEMTIC (your run script)      femtic.cnv, model blocks, results h5
    5     femtic_ens_repair.py          convergence check, restarts
    6     femtic_ens_post.py            results/<PREFIX>_results.npz, _nrms.csv
    7     femtic_ens_misfit.py          data-fit diagnostics
          femtic_ens_plot_slices.py     slice figures
          femtic_ens_plot_bh.py         borehole figures
          femtic_ens_compare.py         up to 4 ensembles side by side

`femtic_rto_prior.py` is not needed: the preparation script uses R directly.

## 3. Before you start

Set two environment variables. `PY4MTX_ROOT` is the directory that contains
`py4mt/`.

    export PY4MTX_ROOT=/path/to/Py4MTX
    export PY4MTX_DATA=/path/to/data

All settings are UPPERCASE variables at the top of each script. Edit them,
then run `python <script>.py`. The paths in the scripts are examples from
earlier runs, so set them every time, in every script.

## 4. Preparation

### 4.0 Site list: site.dat (required)

`site.dat` must be in `templates/` before the members are generated; it is
linked into each of them. The plot scripts take site positions and the model
origin from it. Make it from the EDI files with
`scripts/general/mt_make_sitelist.py`:

    setting        value
    -------------  ------------------------------------------------------
    WORK_DIR       survey directory; EDI files are read from
                   WORK_DIR/edi_files/ (EDI_DIR)
    WHAT_FOR       "femtic_site"
    UTM_ZONE_MODE  "common" (one zone for all sites)

It writes `EDI_DIR/site.dat`. Copy that file to `<ENSEMBLE_DIR>/templates/`.
The format is comma-separated, `#` lines being comments:

    name, lat, lon, elev, sitenum, easting [m], northing [m]

Use the same set of sites as for the mesh: the plot origin is the middle of
their bounding box (`MOD_ORIGIN_METHOD = "box"`).

### 4.1 Templates

Make `<ENSEMBLE_DIR>/templates/` with:

    file                            in each member    note
    ------------------------------  ----------------  ------------------------
    observe.dat                     copy              perturbed per member
    referencemodel.dat              copy              perturbed per member
    resistivity_block_iter0.dat     copy              starting model
    control.dat                     link              same for all members
    mesh.dat                        link
    distortion_iter0.dat            link
    site.dat                        link              required, see 4.0
    run_femtic_dias.sh, _kraken.sh  link
    roughening_matrix.out           -                 input of step 2

Check that `control.dat` makes the inversion regularise against
`referencemodel.dat`, with one fixed trade-off value and no cooling or search
over it. FEMTIC must have written `roughening_matrix.out` for this mesh.

### 4.2 Roughness matrix

In `femtic_rto_rough.py` set `WORK_DIR` to the templates directory (keep the
trailing `/`) and `OUT_ROUGH = "r"`. It writes `R_coo.npz`.

### 4.3 Generate the members: femtic_rto_prep.py

The script currently has `PLOT_ONLY = True`, which generates nothing.

    setting                 set to
    ----------------------  -------------------------------------------------
    PLOT_ONLY               False
    ENSEMBLE_DIR            ensemble root, with trailing /
    ENSEMBLE_NAME           member prefix (member i = <NAME>i)
    N_SAMPLES               total number of members
    ENS_LIST                None (all), or the member numbers to (re)make
                            (now np.arange(50, 100), i.e. members 50-99)
    RANDOM_SEED             integer for a reproducible run, or None
    PERTURB_DAT             True
    RESET_ERRORS            True to replace data errors (ERRORS, ERR_FLOOR,
                            ERR_CEIL); False keeps those of observe.dat
    PERTURB_MOD             True
    MOD_ALPHA               the alpha of the inversions (now 0.5), or None
                            and give MOD_ALPHA_CNV = path to a femtic.cnv
    R_FILE                  TEMPLATES + "R_coo"  (no .npz)

The starting (initial) model is set separately, see 4.4.

Plots are optional (`PLOT_DATA`, `PLOT_MODEL`, `PLOT_SLICES_QC`,
`PLOT_SLICES_ENS`, `PLOT_SLICES_COMPARE`). Before running the inversions, look
at a few perturbed data sets and reference models. `PLOT_ONLY = True` redraws
the plots later without touching the member files.

**Cautions**

- Generating a member again overwrites its `observe.dat`,
  `referencemodel.dat` and starting model. Old FEMTIC output stays in the
  directory, so clear it before rerunning.
- If you generate in batches with `ENS_LIST`, do not reuse the same
  `RANDOM_SEED`: batches of equal size would get identical perturbations. Use
  a different seed per batch, or None.

### 4.4 Initial models

Two files per member matter:

- `referencemodel.dat`: the model the inversion regularises against. With
  `PERTURB_MOD = True` it is `templates/referencemodel.dat` plus the member's
  own random draw, in all cases below.
- `resistivity_block_iter0.dat`: the model the inversion starts from.

Three switches in `femtic_rto_prep.py` control the second file. They sit in the
`PERTURB_MOD` block; set at most one of them to True. All cases need
`PLOT_ONLY = False`, `PERTURB_MOD = True` and `MOD_ITER0_FILE =
"resistivity_block_iter0.dat"`. Only free regions are changed; air, ocean and
fixed regions are kept.

    case  initial model              START_FROM_  PERTURB_  ITER0_
                                     PERTURBED    ITER0     HOMOGENEOUS
    ----  -------------------------  -----------  --------  -----------
    a1    member's own reference     True         False     False
    a2    common, unperturbed        False        False     False
    b1    homogeneous, fixed value   False        False     True
    b2    homogeneous, random value  False        False     True
    c     perturbed independently    False        True      False

(Full names: `MOD_START_FROM_PERTURBED`, `MOD_PERTURB_ITER0`,
`MOD_ITER0_HOMOGENEOUS`.)

The script as shipped is case c, but with `MOD_REMOVE_MEAN = False`.

#### (a) Reference model as initial model

a1, start = the member's perturbed reference:

    MOD_START_FROM_PERTURBED = True
    MOD_PERTURB_ITER0        = False
    MOD_ITER0_HOMOGENEOUS    = False

a2, all members start from the same unperturbed model:

    MOD_START_FROM_PERTURBED = False
    MOD_PERTURB_ITER0        = False
    MOD_ITER0_HOMOGENEOUS    = False

In a2 the start is whatever `templates/resistivity_block_iter0.dat` holds. For
it to be the reference model, make it a copy of
`templates/referencemodel.dat`.

#### (b) Homogeneous initial model

The value is log10 of the resistivity in Ohm.m, set by `MOD_ITER0_RANGE`.

b1, the same fixed value for all members (here 100 Ohm.m):

    MOD_START_FROM_PERTURBED = False
    MOD_PERTURB_ITER0        = False
    MOD_ITER0_HOMOGENEOUS    = True
    MOD_ITER0_RANGE          = [2.0, 2.0]     # lo == hi: fixed

b2, one random value per member, uniform in log10 (here 10 to 1000 Ohm.m):

    MOD_START_FROM_PERTURBED = False
    MOD_PERTURB_ITER0        = False
    MOD_ITER0_HOMOGENEOUS    = True
    MOD_ITER0_RANGE          = [1.0, 3.0]

In both, only the starting model is homogeneous. The reference is still the
perturbed draw around `templates/referencemodel.dat`.

#### (c) Initial and reference model perturbed independently

    MOD_START_FROM_PERTURBED = False
    MOD_PERTURB_ITER0        = True
    MOD_ITER0_HOMOGENEOUS    = False
    MOD_REMOVE_MEAN          = True     # recommended in the script comments

Each member gets two separate draws with the same `MOD_ALPHA`: one added to the
reference template, one added to the iter0 template.

`MOD_REMOVE_MEAN` acts on both draws. It removes each draw's overall offset,
which the roughness term does not see but which would shift the whole starting
model.

#### Files and checks

In a1, b and c the member's `resistivity_block_iter0.dat` is rewritten; the
template is not changed. In b and c the unmodified version is kept as
`resistivity_block_iter0_orig.dat`. To store the initial models in step 6,
include "initial" in `ENS_MODEL_SOURCE` ("all" does).

### 4.5 Run the inversions

Start FEMTIC in every member directory with your run script. Members are
independent, so they can run in parallel. Run them all to convergence with
the same alpha. The sensitivity and SimRC options of step 6 need
`results_iter<N>.h5` (FEMTIC built with HDF5 output).

## 5. Postprocessing

### 5.1 Convergence and restarts: femtic_ens_repair.py

**Check the settings before the first run.** As shipped, `MOD_RESTART = True`
and `RESTART_DRY_RUN = False`, so it replaces `control.dat` in the run
directories (the old one is saved as `control.orig`).

For a check only:

    ENSEMBLE_DIR, ENSEMBLE_NAME, ENSEMBLE_PREFIX   your ensemble
    NRMS_MAX      same value as in step 6 (now 99.)
    MOD_CONV      True
    MOD_REPAIR    False
    MOD_RESTART   False

To continue runs: set `MOD_RESTART = True`, point `RESTART_TEMPLATE` to a
control file with the same alpha, and try `RESTART_DRY_RUN = True` first.

`MOD_REPAIR = True` makes `<dir>_restart` copies of failed members, started
from the mean of two converged ones. You still have to run them.

### 5.2 Statistics: femtic_ens_post.py

This script computes only; it draws nothing.

    setting            meaning                                     now
    -----------------  ------------------------------------------  ----------
    ENSEMBLE_DIR       ensemble root                               -
    ENSEMBLE_NAME      member prefix (matched as <NAME>*)          -
    ENSEMBLE_PREFIX    name of the output files and npz keys       -
    NRMS_MAX           accept members up to this nRMS              2.0
    ITER_FALLBACK      use another iteration if the best one has
                       no model file                               True
    ENS_MODEL_SOURCE   converged, perturbed, initial, reference    "all"
    ENS_SUBSAMPLE_N    None = all accepted members                 100
    COMPUTE_SENS       sensitivity (needs h5)                      True
    COMPUTE_SIMRC      ensemble sensitivity (needs h5)             True
    COMPUTE_COV        covariance                                  True
    COV_METHOD         "low_rank" or "full" (large memory)         "low_rank"

Set `ENS_SUBSAMPLE_N = None` for the full ensemble. With a number, a suffix is
added to the prefix (now `_sub100a`).

Output in `<ENSEMBLE_DIR>/results/`: `<PREFIX>_results.npz`,
`<PREFIX>_nrms.csv`. A summary `femtic_ens_post_summary.md` lists the settings
and the directory scan. Read it: check how many members were accepted.

The statistics are of log10(resistivity). The prior of a member is its own
`referencemodel.dat`, not the one in `templates/`; the template is the
unperturbed base of the draws ("reference").

### 5.3 Data fit: femtic_ens_misfit.py

    WORK_DIR       ensemble root
    RUN_PATHS      member pattern, e.g. ['<NAME>*/']
    ITERATION      "best"
    METHODS        any of "crossplot", "histogram", "qq", "curves",
                   "nrms", "outliers"
    NRMS_RESULTS   results/<PREFIX>_results.npz   (for "nrms")

All methods except "nrms" read `results_iter<N>.h5`. All matched members are
used, also those above `NRMS_MAX`. Note that the data were perturbed, so each
member fits its own data set. Single runs: `femtic_mod_misfit.py`.

### 5.4 Figures

In each plot script set `ENSEMBLE_DIR` and `ENSEMBLE_PREFIX` so that
`results/<PREFIX>_results.npz` is the file from step 6, **including any
subsample suffix**. Otherwise you get an error or, worse, an older result.

- `femtic_ens_plot_slices.py`: best member and statistics on map and section
  slices (`MOD_SLICES`, `MOD_STATS_WHAT`). Lengths in km, figure sizes in cm.
- `femtic_ens_plot_bh.py`: profiles and heat maps at boreholes (`MOD_BH`).
- `femtic_ens_compare.py`: 1 to 4 ensembles on one mesh.

A small spread alone does not show that the data constrain a cell. Compare it
with the sensitivity panels, or with `qratio` (needs "converged" and
"perturbed"): the spread of the converged models divided by the spread of the
perturbed references, i.e. posterior over prior. The keys say "iter0"
(`qdiff0`), but they use `referencemodel.dat`, not the starting model.

## 6. Checklist

    [ ] site.dat made and copied to templates/
    [ ] templates complete, R_coo.npz built from the same mesh
    [ ] initial model case (4.4) chosen; at most one switch True
    [ ] control.dat: fixed alpha, referencemodel.dat used
    [ ] MOD_ALPHA equals that alpha
    [ ] PLOT_ONLY = False for generation
    [ ] ENS_LIST, N_SAMPLES, RANDOM_SEED as intended
    [ ] perturbed data and models looked at
    [ ] repair script: restart switched off unless wanted
    [ ] number of accepted members checked
    [ ] same PREFIX in post and plot scripts

## References

- Bardsley, J. M.; Solonen, A.; Haario, H.; Laine, M. (2014).
  Randomize-Then-Optimize: A Method for Sampling from Posterior Distributions
  in Nonlinear Inverse Problems. SIAM Journal on Scientific Computing, 36(4),
  A1895-A1910. doi:10.1137/140964023
- (2022a) Blatter, D.; Morzfeld, M.; Key, K.; Constable, S. Uncertainty
  quantification for regularized inversion of electromagnetic geophysical
  data - Part I: motivation and theory. Geophysical Journal International,
  231(2), 1057-1074. doi:10.1093/gji/ggac241
- (2022b) Blatter, D.; Morzfeld, M.; Key, K.; Constable, S. Uncertainty
  quantification for regularized inversion of electromagnetic geophysical
  data - Part II: application in 1-D and 2-D problems. Geophysical Journal
  International, 231(2), 1075-1095. doi:10.1093/gji/ggac242
