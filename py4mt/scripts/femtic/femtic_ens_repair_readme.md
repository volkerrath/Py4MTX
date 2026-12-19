# femtic_ens_repair.py

Convergence diagnostic and repair for a FEMTIC ensemble.

Scans a FEMTIC ensemble directory tree (same `ENSEMBLE_DIR`/`ENSEMBLE_NAME`
convention as `femtic_ens_post.py`, `femtic_rto_prep.py`,
`femtic_gst_prep.py`) and, unlike `femtic_ens_post.py`, reports on
**every** scanned directory — not just converged ("accepted") members:

1. **Convergence diagnostic** — a bar chart or binned histogram of
   per-member nRMS (from `femtic.cnv`), colour-coded by status
   (`accepted` / `rejected_nrms` / `missing_cnv` / `missing_model`), via
   `fviz.plot_convergence_bar()` / `fviz.plot_convergence_histogram()`
   (see `femtic_viz_readme.md`).

2. **REPAIR procedure** — for every non-converged directory, draws 2
   distinct converged members at random, averages their log₁₀(ρ) models
   element-wise, and writes that mean as a fresh starting model into a
   **new sibling directory** (`<original>_restart` by default). The
   original non-converged directory is left completely untouched under
   its original name — REPAIR only ever creates, it never renames or
   deletes.

3. **RESTART** (optional, `MOD_RESTART`) - restarts the runs, usually with
   new parameter settings: for every run directory with a usable iteration,
   the old `control.dat` is saved as `control.orig`, and the `control.dat` of
   the templates (`RESTART_TEMPLATE`) is copied into the directory with the
   **initial iteration** set to the iteration found. See the RESTART section
   below.

This functionality was originally prototyped inside `femtic_ens_post.py`,
then split out into this standalone script once the design settled, so
`femtic_ens_post.py` stays focused on its own scope (summary statistics,
covariance, QC/statistics slice plots over converged members only).

---

## Workflow

```
Ensemble sub-directories  (rto_*, gst_*, member_*, ...)
          |
          v
  Scan ALL directories  (not just accepted)
          |
          +--> conv_list: label, dir, nrms, status
          |      status in {accepted, rejected_nrms,
          |                 missing_cnv, missing_model}
          |
          +-->  MOD_CONV = True
          |        -> nRMS bar chart / histogram, every scanned dir
          |
          +-->  MOD_REPAIR = True
          |        -> for each non-accepted dir:
          |            pick 2 random accepted members
          |            repaired = mean(log10(rho_1), log10(rho_2))
          |            copytree(<dir>, <dir>_restart, symlinks=True)
          |            overwrite <dir>_restart/resistivity_block_iter0.dat
          |            (original <dir> left untouched)
          |
          +-->  MOD_RESTART = True          (runs after REPAIR)
                   -> for each scanned dir (not *_restart):
                       N = last / best iteration (RESTART_FROM)
                       old control.dat (link or file) -> copy to control.orig
                       control.dat := RESTART_TEMPLATE, initial iteration = N
```

---

## Configuration parameters

### Ensemble input

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ENSEMBLE_DIR` | str | — | Root directory containing ensemble sub-directories. |
| `ENSEMBLE_NAME` | str | — | Glob matched against sub-directory names. Only actual directories among the matches are scanned (`os.path.isdir()` checked in step (1)); a stray file that happens to match the glob is skipped. |
| `ENSEMBLE_PREFIX` | str | — | Prefix for default file/figure names. |
| `ENSEMBLE_INDEX_RANGE` | tuple or None | `None` | Expected member numbers `(first, last)`, inclusive, e.g. `(0, 255)` for 256 members named `<ENSEMBLE_NAME>0` ... `<ENSEMBLE_NAME>255`. Used only by the "Directory numbering" part of the scan report in the parameter summary. `None` = the range found in the names (cannot show a missing first or last member). |
| `CNV_FILE` | str or list | `["femtic.cnv", "FEMTIC-DABIC.cnv"]` | Convergence file name in each member directory; a list gives candidate names (first existing wins). Directories without it are tagged `"missing_cnv"`. |
| `NRMS_MAX` | float | `1.5` | Members whose **best** nRMS (smallest over all iterations > 0, not the last iteration) exceeds this value are tagged `"rejected_nrms"`. |
| `ITER_FALLBACK` | bool | `True` | If the best-nRMS iteration `N` has no `resistivity_block_iter<N>.dat`, use the best iteration that does have one (usually `N-1`); `NRMS_MAX` is then applied to that iteration's nRMS. `False` = tag the member `"missing_model"` instead. Same meaning as in `femtic_ens_post.py` -- keep the two equal. |

nRMS and the iteration number are read from each member's `femtic.cnv` via `fem.read_cnv()`, which parses column positions from the file's own header row (case-insensitive substring match) — no FEMTIC-version setting needed.

**Member selection** (`select_member_iteration()`) follows `femtic_ens_post.py` exactly, so both scripts accept the same members:

1. Candidates are all `femtic.cnv` rows with `Iter > 0`; the one with the smallest nRMS wins (ties: lowest iteration). FEMTIC does not guarantee a monotonic nRMS decrease, so the last row is not necessarily the best.
2. Best nRMS > `NRMS_MAX` -> `"rejected_nrms"` (the nRMS shown in the diagnostic is that best value).
3. Block file of that iteration missing and `ITER_FALLBACK=True` -> fall back as described above; the member still counts as `"accepted"`.
4. No usable block file -> `"missing_model"`. No iteration > 0 in the cnv file -> `"missing_cnv"`.

The one difference left: `femtic_ens_post.py` with `ENS_MODEL_SOURCE = "perturbed"` or `"both"` additionally skips members lacking `ENS_PERTURBED_FILE` (`referencemodel.dat`). That is not a convergence criterion, so this script does not check it; it can therefore count a few more converged members than `femtic_ens_post.py`.

### Ocean / air handling (REPAIR only)

Must match the values used by the FEMTIC inversion that produced the
ensemble; passed straight through to `fem.insert_model` when writing each
repaired starting model.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_OCEAN` | bool / None | `None` | `None` = auto-infer; `True`/`False` forces ocean-present/absent. |
| `MOD_AIR_RHO` | float | `1.0e9` | Ω·m sentinel for air cells (region 0). |
| `MOD_OCEAN_RHO` | float | `0.25` | Ω·m sentinel for ocean cells (region 1). |

### Convergence diagnostic

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_CONV` | bool | `True` | Enable the convergence diagnostic. |
| `MOD_CONV_FILE` | str | `<ENSEMBLE_DIR><prefix>_convergence` | Extension-less output base path; one file per `MOD_PLOT_FORMAT` entry. |
| `MOD_CONV_PER_MEMBER` | bool | `False` | `True` → one-bar-per-member chart (`fviz.plot_convergence_bar`); `False` (default) → binned histogram (`fviz.plot_convergence_histogram`). |
| `MOD_CONV_BINS` | int / `"auto"` | `"auto"` | Histogram mode only. Number of equal-width nRMS bins spanning the *accepted* members' range only, or `"auto"` to use `MOD_CONV_NBINS_AUTO`. |
| `MOD_CONV_NBINS_AUTO` | int | `15` | Bin count used when `MOD_CONV_BINS="auto"`. |
| `MOD_CONV_SHOW_MISSING` | bool | `False` | Histogram mode only. Show the aggregate "missing" bar for members with no usable nRMS. `False` (default) omits it — those members are still counted in the console log and figure title, just not drawn. |
| `MOD_CONV_HORIZONTAL` | bool | `True` | Per-member mode only. Horizontal vs. vertical bars. |
| `MOD_CONV_LOG` | bool | `False` | Log-scale the count axis (histogram mode) or the nRMS axis (per-member mode). |

Both rendering modes always: sort/bin by nRMS, draw a dashed line at
`NRMS_MAX`, and lump rejected members into one aggregate `"rejected"` bar
(histogram mode) rather than letting a single badly-diverged run stretch
the axis. See `femtic_viz_readme.md` for the full parameter reference of
both underlying functions.

### REPAIR

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_REPAIR` | bool | `False` | Enable the REPAIR procedure. Off by default — an explicit opt-in, since it writes new directories/files to disk. |
| `MOD_REPAIR_SUFFIX` | str | `"_restart"` | Appended to the directory's basename to form the new sibling directory, e.g. `rto_017` → `rto_017_restart`. The original `rto_017` directory is left exactly as it was found. |
| `MOD_REPAIR_MODEL_NAME` | str | `"resistivity_block_iter0.dat"` | Filename inside the copied `_restart` directory that gets overwritten with the repaired starting model. `"iter0"` matches FEMTIC's own starting-model naming convention, and the GST/RTO prep scripts' own `COPY_LIST` entry of the same name — so this file already exists as a real, physically-copied file right after the directory copy, and REPAIR simply replaces its contents. |
| `MOD_REPAIR_SEED` | int / None | `None` | RNG seed for the random member-pair draws. `None` = fresh entropy each run; int = reproducible. |
| `MOD_REPAIR_MIN_MEMBERS` | int | `2` | Minimum converged members required to draw a distinct pair from. REPAIR is skipped entirely (with a console warning) if fewer are available. |

**What REPAIR does, precisely, for each non-converged directory `<dir>`
(`status != "accepted"`):**

1. If `<dir>_restart` already exists, skip it (idempotent — safe to
   re-run; `<dir>` is left untouched either way).
2. If fewer than `MOD_REPAIR_MIN_MEMBERS` converged members exist across
   the whole ensemble, skip REPAIR entirely.
3. Draw 2 distinct converged members at random (uniform, without
   replacement, independently per non-converged directory — different
   `<dir>`s can draw overlapping or disjoint pairs).
4. Compute the element-wise mean of their **log₁₀(ρ)** models — the same
   space used throughout this codebase (RTO perturbations,
   `femtic_ens_post.py`'s mean/var/median/MAD).
5. `shutil.copytree(<dir>, <dir>_restart, symlinks=True)` — copies the
   **entire** original directory. `symlinks=True` preserves symlinked
   entries (the `LINK_LIST` files: `control.dat`, `mesh.dat`,
   `referencemodel.dat`, `distortion_iter0.dat`, `site.dat`, run
   scripts, …) as symlinks to their original shared targets, rather than
   following and duplicating them; `COPY_LIST` entries (`observe.dat`,
   `resistivity_block_iter0.dat`, …) come along as real, independent
   files, exactly as they were in the source.
6. Overwrite `MOD_REPAIR_MODEL_NAME` inside the **copy** with the
   averaged model, using the lowest-nRMS converged member's file as the
   format template (preserves header, bounds, and flag columns — same
   convention as the slice settings of `femtic_ens_plot_slices.py`, formerly the `MOD_QC`/`MOD_STATS` blocks of `femtic_ens_post.py`). A
   defensive check unlinks the target first if it's unexpectedly a
   symlink, so the write can never land on a shared template file.
7. `<dir>` itself is only ever *read* (by `shutil.copytree`) — never
   modified, renamed, or deleted.

Because the whole directory is copied first, `<dir>_restart` ends up
containing everything `<dir>` had — `femtic.cnv`, whatever partial
results existed, logs, plus all the `LINK_LIST`/`COPY_LIST` run
machinery — with only the starting model swapped out. It is a
ready-to-run restart directory, not just a bare model file.

### RESTART

Restart every run from one of its iterations, with the parameter settings of a
template control file. Every run gets the **same** settings: whatever its old
`control.dat` held of its own is replaced (and saved, see below).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_RESTART` | bool | `False` | Enable the RESTART step. Off by default, since it rewrites `control.dat` in every run directory. |
| `RESTART_TEMPLATE` | str | `<ENSEMBLE_DIR>templates/control.dat` | The control file with the settings of the restarted runs; only read. May be a file of its own, e.g. `<ENSEMBLE_DIR>templates/control_restart.dat` (see "Where to put the new settings"). |
| `RESTART_FROM` | `"last"` / `"best"` | `"last"` | `"last"` = highest usable iteration (continue where the run stopped); `"best"` = the usable iteration with the lowest nRMS (ties: lowest iteration). |
| `RESTART_UNCONDITIONAL` | bool | `False` | `True` = take the iteration from the convergence file alone (its last iteration > 0, or with `RESTART_FROM = "best"` the lowest nRMS), **without** checking that the model files exist and without falling back to an earlier iteration. Missing files only give a warning in the report. See below. |
| `RESTART_CONTROL_FILE` | str | `"control.dat"` | Name of the control file written in each run directory. |
| `RESTART_ORIG_NAME` | str | `"control.orig"` | Name under which the old control file is saved. |
| `RESTART_KEY` | str | `"ITERATION"` | Keyword of the control file that holds the initial iteration number. |
| `RESTART_VALUE_INDEX` | int | `0` | Which value token after `RESTART_KEY` is the initial iteration (`0` = the first, the `0` in `ITERATION 0 30`). |
| `RESTART_MAXITER_INDEX` | int / None | `1` | Which value token is the maximum iteration (the `30`); only used to warn when it is `<=` the start iteration, since such a run would not iterate. `None` = no check. |
| `RESTART_DRY_RUN` | bool | `False` | `True` = print and report what would be changed in every directory, write nothing. |

**Which iteration.** Only iterations `> 0` listed in the convergence file
count, and only those with a complete model: `resistivity_block_iter<N>.dat`,
plus `distortion_iter<N>.dat` if the directory has a `distortion_iter0.dat`.
If the last iteration of the convergence file lacks its files, the highest
iteration that has them is used, and the report says so. This is **not** the
`NRMS_MAX` / best-nRMS rule of the scan: a run that is not "accepted" is
restarted as well (that is usually the one that needs it).

**Unconditional (`RESTART_UNCONDITIONAL = True`).** The checks on the model files
are dropped: the iteration is the last one listed in the convergence file
(`"last"`), or the one with the lowest nRMS (`"best"`), whatever its nRMS and
whether or not its files exist. A directory is then never skipped or moved to an
earlier iteration because of missing files; if the files of the chosen iteration
are missing, the note says `WARNING unconditional: <file> not found` and
`control.dat` is written anyway (FEMTIC will fail on a missing
`resistivity_block_iter<N>.dat`, so look at those warnings before submitting).
Still left alone: directories without any iteration `> 0` in the convergence file
(there is nothing to restart from) and `*_restart` directories of REPAIR.

**What is written, per directory.**

1. The new content is that of `RESTART_TEMPLATE` with one value token
   (`RESTART_KEY`, value `RESTART_VALUE_INDEX`) set to the iteration found.
   Everything else is the template's, byte for byte (line endings, comments,
   and the maximum number of iterations).
2. The old `control.dat` (a symbolic link is followed) is copied to
   `control.orig`. An existing `control.orig` is never overwritten. If it
   exists and the old file holds settings that are neither saved yet nor those
   of the new file (the initial iteration does not count), it is saved as
   `control.orig.1`, `control.orig.2`, ... (first free number).
3. The new content is written as a **regular file** `control.dat`, through a
   temporary file renamed over it; if `control.dat` was a link, the rename
   replaces the link only, so **no template is ever written**. The file has the
   permissions of the template plus owner-write.
4. Nothing else in the directory is touched. If `control.dat` already has
   exactly the new content, nothing is written (`unchanged`). The same
   iteration with other settings is written.

A missing `control.dat` (or a broken link) does not stop the restart: the file is
written, and the note says `no readable old control.dat`.

**Where to put the new settings.** `femtic_rto_prep.py`, `femtic_gst_prep.py` and
`femtic_initial_prep.py` by default *link* `control.dat` of the runs to
`templates/control.dat`. If you edit that file in place, the "old" file of a linked
run changes with it, and `control.orig` receives the new settings: the previous
ones are then not saved by this script. The note then says
`control.dat was a link to the template (old = its present content)`. To keep them,
leave `templates/control.dat` as it is, write the new settings to a second file and
set `RESTART_TEMPLATE` to it (or copy the old template aside before editing).

Control file rules (as in `femtic_lcurve_prep.py`): whitespace-separated tokens,
a value may follow its keyword on the same or a later line, a comment is a whole
line starting with `#`, reading stops at `END`, a keyword may appear once. If the
template is missing, lacks the keyword or has a non-integer value, every directory
is reported as `FAILED` and left untouched.

**Directories that are skipped:** no usable convergence rows or no iteration with a
complete model; and every directory whose name ends with `MOD_REPAIR_SUFFIX`
(`*_restart`, made by REPAIR), which is meant to start afresh from its new
iteration-0 model.

**Together with REPAIR.** RESTART runs after REPAIR, so a `_restart` copy made in the
same run still has the original `control.dat`. If REPAIR copies a directory that
went through RESTART in an earlier run, it puts the original control file back in
the copy (from `control.orig`, as a regular file) and does not carry
`control.orig` along.

**Check the keyword before the first real run.** The keyword and value position
(`ITERATION`, first value) are the defaults of this script; they could not be
checked against FEMTIC's own `control.dat` parser while it was written. Run once with
`RESTART_DRY_RUN = True` and compare the `old -> new` column with a real `control.dat`
of yours; change `RESTART_KEY` / `RESTART_VALUE_INDEX` if your FEMTIC version spells it
differently. To go back to the first old file, copy `control.orig` to `control.dat`.

### Directory scan report (in the summary file)

The section appended to `femtic_ens_repair_summary.md` accounts for every
scanned directory (scanned = accepted + not accepted; a warning line appears if
that does not add up) and gives a **reason** and a **detail** text for each one
that is not in the ensemble:

| Reason | Status in the convergence plot | Meaning |
|---|---|---|
| `no_cnv_file` | `missing_cnv` | none of the `CNV_FILE` names exists in the directory |
| `cnv_unreadable` | `missing_cnv` | the convergence file has no usable header row |
| `cnv_no_iterations` | `missing_cnv` | the convergence file has no data rows or no iteration > 0 |
| `rejected_nrms` | `rejected_nrms` | best nRMS (iterations > 0) above `NRMS_MAX` |
| `no_model_file` | `missing_model` | no `resistivity_block_iter<N>.dat` for the best iteration and no usable fallback (the detail names the iteration and why no fallback was possible) |

Further tables list the counts per reason, the members accepted via
`ITER_FALLBACK` (best iteration -> iteration used) and glob matches that are not
directories. This also explains differences to `femtic_ens_post.py`, whose own
section additionally has `no_perturbed_file` (a member that converged but lacks
`ENS_PERTURBED_FILE`; not a convergence criterion, so not checked here). If the
summary file cannot be appended to, the report goes to
`femtic_ens_repair_scan_report.md` instead. Plain ASCII only.

**Directory numbering.** The report always gives the number of glob matches next
to the number of directories scanned (they differ when a match is a file or a
broken symbolic link). It then reads the number that follows `ENSEMBLE_NAME` in
every matching name and compares it with the expected range
(`ENSEMBLE_INDEX_RANGE`, default: the range found in the names). It lists, if
present:

- numbers with **no entry at all** (nothing starts with `<ENSEMBLE_NAME><number>`: never created, deleted, renamed, or elsewhere) -- this is how a "255 scanned, 256 expected" difference is traced to a number;
- numbers matched **only by a non-directory** (file, broken symbolic link);
- numbers matched by **more than one name** (e.g. `X` and `X_restart`);
- names with a number outside the expected range, and names without a number.

Zero-padded numbers are fine (`007` = 7). With the default (inferred) range a
missing first or last member cannot be seen; set `ENSEMBLE_INDEX_RANGE = (0, 255)`
for a known ensemble size.

### Plot output

| Parameter | Type | Default | Description |
|---|---|---|---|
| `MOD_PLOT_FORMAT` | str / list of str | `["pdf", "jpg"]` | One or more save formats; see `femtic_ens_plot_slices.py`'s `MOD_PLOT_FORMAT` comment for the full supported list. |
| `MOD_DPI` | int | `200` | Figure DPI (raster formats only). |
| `MOD_TICK_FONTSIZE` / `MOD_LABEL_FONTSIZE` | int | `8` / `9` | Axis tick / axis-label & title font sizes. |
| `MOD_SHOW_IN_SPYDER` | bool | `True` | When running inside Spyder, also display every saved figure inline via `plt.show()`. No effect outside Spyder. |

### Verbose output

| Parameter | Type | Default | Description |
|---|---|---|---|
| `OUT` | bool | `True` | Print progress messages throughout. |

---

## Output files

- `<MOD_CONV_FILE>.<fmt>` — one convergence figure per `MOD_PLOT_FORMAT` entry (e.g. `..._convergence.pdf`, `..._convergence.jpg`).
- `femtic_ens_repair_summary.md` (in `ENSEMBLE_DIR`) - the UPPERCASE settings, script path and run date/time, followed by a **"Directory scan report"** section: why each scanned directory that is not in the ensemble was left out (see below).
- `<dir>_restart/` — one complete copy of `<dir>` per repaired non-converged directory, when `MOD_REPAIR=True`, with `MOD_REPAIR_MODEL_NAME` overwritten by the repaired starting model.
- `<dir>/control.dat` (new), `<dir>/control.orig` (old; later `control.orig.1`, ...) - in every restarted run directory, when `MOD_RESTART=True` (and `RESTART_DRY_RUN=False`).
- A **"RESTART report"** section at the end of `femtic_ens_repair_summary.md`: one row per scanned directory (result, iteration, old -> new value, note). If the summary file cannot be appended to, it goes to `femtic_ens_repair_restart_report.md` in `ENSEMBLE_DIR`.

This script does **not** write a `.npz` results file — that remains
`femtic_ens_post.py`'s job, over converged members only.

---

## Quick start

```python
# Edit ENSEMBLE_DIR, ENSEMBLE_NAME, ENSEMBLE_PREFIX, NRMS_MAX
# in the USER SECTION, then:
python femtic_ens_repair.py
```

Convergence diagnostic only (default `MOD_REPAIR=False`): just review
`<MOD_CONV_FILE>.pdf` to see which directories converged, which were
rejected on nRMS, and which are missing files entirely.

To also repair non-converged directories, set `MOD_REPAIR = True` and
re-run. Each repaired directory comes out ready to restart FEMTIC in
directly (`mesh.dat`/`control.dat`/etc. symlinks and `observe.dat` all
present via the copy, only the starting model swapped). Re-running again
is safe — already-repaired `_restart` directories are detected and
skipped.

To restart the runs with other parameter settings, put these into a control file
(e.g. `templates/control_restart.dat`), set `RESTART_TEMPLATE` to it and
`MOD_RESTART = True`, and run first with `RESTART_DRY_RUN = True` to see the
`old -> new` iterations. Every run directory then gets a `control.dat` made from
that file, starting at its chosen iteration, and its old file as `control.orig`.
Re-running is safe: a directory that already has the new content is reported
`unchanged`, and no saved old file is ever overwritten.

---

## Relationship to other scripts

- **`femtic_ens_post.py`** — converged-members-only postprocessing
  (statistics, covariance, `.npz`, QC/statistics slice plots). Does not
  see or report on non-converged directories at all.
- **`femtic_viz.py`** — supplies `plot_convergence_bar()` and
  `plot_convergence_histogram()`, used by this script's convergence
  diagnostic.
- **`femtic_rto_prep.py`** / **`femtic_gst_prep.py`** — the ensemble
  *generation* scripts; REPAIR's `shutil.copytree(symlinks=True)` step
  relies on their `LINK_LIST`/`COPY_LIST` convention having already set
  each source directory up correctly (symlinked shared files vs. real
  per-member files) — REPAIR just carries that same split through into
  the `_restart` copy, it doesn't reconstruct it from scratch.

---

## Provenance

Change history: [femtic_ens_repair_changelog.md](femtic_ens_repair_changelog.md)
