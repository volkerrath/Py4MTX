# femtic_ens_repair -- changelog

Change history of `femtic_ens_repair.py` and its readme `femtic_ens_repair_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_ens_repair_readme.md`)

### Changelog

| Date | Author | Change |
|---|---|---|
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | Created. Split out of `femtic_ens_post.py`, where a convergence diagnostic and a REPAIR procedure had been prototyped across several iterations earlier the same day (see `femtic_ens_post_readme.md`'s changelog for that history). Step (1)'s directory scan reuses `femtic_ens_post.py`'s scan loop, including its `os.path.isdir(d)` guard against non-directory glob matches. Step (2) (convergence diagnostic) defaults to the binned histogram with the aggregate `"missing"` bar turned **off** (`MOD_CONV_SHOW_MISSING=False`) at the user's request. Step (3) (REPAIR) creates a **new sibling** `_restart` directory per non-converged member rather than renaming the original in place, at the user's explicit request, so the original failed-run directory is preserved unmodified under its original name; REPAIR is skipped (with a console warning) if a target `_restart` directory already exists, or if fewer than `MOD_REPAIR_MIN_MEMBERS` converged members are available. The repaired model is the element-wise mean of 2 distinct converged members' **log₁₀(ρ)** models, matching this codebase's existing log10-space averaging convention. |
| 2026-08-12 | Claude Sonnet 5 (Anthropic) | REPAIR now `shutil.copytree()`'s the **entire** original directory to the `_restart` copy (`symlinks=True`, so `LINK_LIST` entries — `control.dat`, `mesh.dat`, `referencemodel.dat`, `distortion_iter0.dat`, `site.dat`, run scripts — stay symlinks to the shared template rather than being followed/duplicated) before overwriting `MOD_REPAIR_MODEL_NAME` with the repaired model, instead of creating a bare directory with just that one file. `resistivity_block_iter0.dat` is itself a `COPY_LIST` entry, so it already exists as a real file (not a symlink) in the fresh copy; REPAIR simply replaces its contents. Added a defensive `os.path.islink()` guard before the overwrite regardless, mirroring `femtic.py`'s own `insert_model` symlink-hazard guard. `_restart` directories produced by REPAIR are now ready to restart FEMTIC in directly. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_ens_repair_summary.md` output at end of run: writes user-set (UPPERCASE) parameters, script path, and run date/time. |
| 2026-09-07 | Claude Sonnet 5 (Anthropic) | Removed the `FEMTIC` config variable and its `"4.3"`/`"5."` version-string switch on the nRMS column index (6 vs 8): that switch only matched one specific column layout, and silently misread nRMS (e.g. reading the Distortion or Misfit column instead) for any run whose actual column count didn't match the assumed FEMTIC-version pairing. Now uses `fem.read_cnv()`, matching `femtic_ens_post.py`'s `get_nrms()`-based fix of 2026-09-02 — column positions are read from `femtic.cnv`'s own header row every time, independent of version or Beta/Distortion presence. |
| 2026-10-08 | Claude Sonnet 5.5 (Anthropic) | New config `CNV_FILE` (default `"femtic.cnv"`, single name or candidate list) replaces the hard-coded `femtic.cnv` in step (1)'s scan loop; uses `fem.resolve_cnv_path()`. AI-generated; review before production use. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | The parameter summary `femtic_ens_repair_summary.md` is now written to `ENSEMBLE_DIR` (the working directory set in the script) instead of next to the script: `utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR)`. Needs the `util.py` of the same date. AI-generated; review before production use. |
| 2026-11-06 | Claude Sonnet 5.5 (Anthropic) | **Fix: far too many members were reported as non-converged** (78 of 256 in one ensemble where `femtic_ens_post.py` correctly accepted 253 of 256). Step (1) judged each member by the **last** row of its `.cnv` file; `femtic_ens_post.py` uses the **best-nRMS iteration (iter > 0)** and falls back to the best iteration that has a block file when the best one has none (`ITER_FALLBACK`). A run whose last iteration drifted above `NRMS_MAX`, or whose last iteration wrote no block file, was wrongly tagged `"rejected_nrms"` / `"missing_model"` and, with `MOD_REPAIR=True`, would have received a spurious `_restart` copy. New function `select_member_iteration()` implements the `femtic_ens_post.py` rule; new config `ITER_FALLBACK` (default `True`). A member accepted via the fallback keeps status `"accepted"`; for `"rejected_nrms"` members the diagnostic now shows the best nRMS, not the last. Tested on a synthetic 21-directory ensemble (last-iteration drift, missing last block file, truly rejected, no cnv, no block files, fallback above `NRMS_MAX`, alternative cnv name, stray file): old logic 11 accepted, new logic 17, identical to a verbatim port of `femtic_ens_post.py`'s selection for every member; REPAIR created exactly the 4 expected `_restart` directories and left the originals bit-identical. Not tested on the real ensemble. AI-generated; review before production use. |
| 2026-11-06b | Claude Sonnet 5.5 (Anthropic) | **Directory scan report** appended to `femtic_ens_repair_summary.md`: reason (`no_cnv_file`, `cnv_unreadable`, `cnv_no_iterations`, `rejected_nrms`, `no_model_file`) and detail for every scanned directory that is not in the ensemble, counts per reason, members accepted via `ITER_FALLBACK`, ignored non-directory glob matches. The `conv_list` entries gain `reason` / `detail` keys (the plot functions only receive the label / nRMS / status lists, so they are unaffected). Uses the path returned by `utl.write_param_summary()`; falls back to `femtic_ens_repair_scan_report.md`. Same helpers as in `femtic_ens_post.py`. Tested on a synthetic 25-directory ensemble with the real `write_param_summary`. AI-generated; review before production use. |
| 2026-11-06c | Claude Sonnet 5.5 (Anthropic) | Scan report: the number of glob matches is always shown next to the directories scanned (they differ for a file or broken symbolic link), and a new **"Directory numbering"** part reads the number after `ENSEMBLE_NAME` in each name and lists numbers with no entry at all, numbers matched only by a non-directory, numbers matched by several names (e.g. `X` and `X_restart`) and unnumbered names (prompted by a report of 255 directories scanned for an ensemble numbered 0..255). New optional `ENSEMBLE_INDEX_RANGE = (first, last)`, default `None` = inferred from the names. Same helpers as in `femtic_ens_post.py`. Tested on a synthetic ensemble with a missing number, a broken symbolic link, an `_restart` duplicate and a stray file. AI-generated; review before production use. |

| 2026-11-08 | Claude Sonnet 5.5 (Anthropic) | The scan-report helpers (`_scan_reason_text`, `_index_check`, building and appending the "Directory scan report") were copies of the ones in `femtic_ens_post.py`; both scripts now use the shared `femtic.build_scan_report` / `femtic.append_scan_report` (script shortened by about 200 lines). No change in the report or the settings. `femtic_ens_post.py` itself no longer draws figures (see `femtic_ens_plot_slices.py`, `femtic_ens_plot_bh.py`, `femtic_data_misfit.py`). |
| 2026-11-11 | Claude Sonnet 5.5 (Anthropic) | The member directories are searched for the convergence file with `fem.find_cnv_file()` (names of `CNV_FILE` tried in order, then ignoring case); the scan report is unchanged. Needs the `femtic.py` of the same date. AI-generated; review before production use. |
| 2026-11-24 | Claude Sonnet 5.5 (Anthropic) | **New optional step (4), `MOD_RESTART`**: points `control.dat` of every run directory at its last completed iteration, so FEMTIC continues there instead of from iteration 0. The content of the original `control.dat` (a link is followed) is copied to `control.orig`, which is never overwritten; `control.dat` is then replaced by a regular file in which only the initial-iteration value (`RESTART_KEY`, `RESTART_VALUE_INDEX`) is changed, so a shared template is never written. New settings `RESTART_FROM` (`"last"` / `"best"`), `RESTART_CONTROL_FILE`, `RESTART_ORIG_NAME`, `RESTART_KEY`, `RESTART_VALUE_INDEX`, `RESTART_MAXITER_INDEX`, `RESTART_DRY_RUN`. The iteration needs a `resistivity_block_iter<N>.dat` (and a `distortion_iter<N>.dat` when the directory has a `distortion_iter0.dat`); not the `NRMS_MAX` rule. Directories ending in `MOD_REPAIR_SUFFIX` are skipped; REPAIR restores the original control file in a `_restart` copy of a directory that was restarted before. A RESTART report is appended to `femtic_ens_repair_summary.md`. Tested on a synthetic 13-directory ensemble (link and regular `control.dat`, CRLF, read-only file and template, drifted last iteration, missing last block / distortion file, broken link, missing keyword, low maximum iteration, multi-line value, REPAIR before and after RESTART, repeated runs, dry run): the template and all other files are bit-identical afterwards, with RESTART off the script behaves as before. **Not tested against FEMTIC itself; the keyword `ITERATION` and the position of the initial-iteration value are the defaults of this script and were not checked against FEMTIC's `control.dat` parser** -- run once with `RESTART_DRY_RUN = True` first. AI-generated; review before production use. |
| 2026-11-24b | Claude Sonnet 5.5 (Anthropic) | New **`RESTART_UNCONDITIONAL`** (default `False`): the restart iteration is taken from the convergence file alone (last iteration > 0, or lowest nRMS with `RESTART_FROM = "best"`), with no check for `resistivity_block_iter<N>.dat` / `distortion_iter<N>.dat` and no fallback to an earlier iteration; missing files give a `WARNING unconditional` note and the directory is still written. `select_restart_iteration()` gets the argument `check_files`. Default behaviour unchanged: previous and new version give identical directory trees and console output on a synthetic 13-directory ensemble (REPAIR + RESTART on). Unconditional mode tested on the same ensemble (last iteration without block file, without distortion file, directory with no block file at all, dry run writes nothing, template and all other files bit-identical). AI-generated; review before production use. |
| 2026-11-28 | Claude Sonnet 5.5 (Anthropic) | **RESTART starts from the templates' control file** (new `RESTART_TEMPLATE`, default `<ENSEMBLE_DIR>templates/control.dat`), to restart runs with different parameter settings. The old `control.dat` is saved as `control.orig` (never overwritten; later unsaved settings as `control.orig.1`, ...), then the template is written as `control.dat` with the initial iteration set. Before, only that value was changed in the run's own file. A file is rewritten whenever its content differs, also at an unchanged iteration; a missing or broken old file no longer gives `FAILED`; the report says whether the settings differ. `apply_restart()` needs the argument `template`. Tested on synthetic ensembles (17 checks: links and regular files, repeated restarts, CRLF, read-only and hard-linked files, dry run, bad template, REPAIR after RESTART, whole script): templates unchanged. **Not tested with FEMTIC or on a real ensemble.** AI-generated; review before production use. |

Author: Volker Rath (DIAS)

## From the module docstring (`femtic_ens_repair.py`)

```text
Provenance:
    2026-08-12  Claude Sonnet 5 (Anthropic)
                Created. Split out of femtic_ens_post.py, where a
                convergence diagnostic and a REPAIR procedure had been
                prototyped across several iterations earlier the same
                day (see femtic_ens_post_readme.md changelog for that
                history). Step (1)'s directory scan reuses
                femtic_ens_post.py's scan loop verbatim, including its
                os.path.isdir(d) guard against non-directory glob
                matches. Step (2) (convergence diagnostic) defaults to
                the binned histogram (fviz.plot_convergence_histogram)
                with the aggregate "missing" bar turned OFF
                (MOD_CONV_SHOW_MISSING=False) at the user's request --
                unusable directories (missing femtic.cnv/model file)
                are still counted in the console scan log and the
                figure title, just not drawn as a bar. Step (3)
                (REPAIR) creates a NEW sibling "_restart" directory
                per non-converged member rather than renaming the
                original in place, at the user's explicit request, so
                the original failed-run directory is preserved
                unmodified under its original name; REPAIR is skipped
                entirely (with a console warning) if a target
                "_restart" directory already exists, or if fewer than
                MOD_REPAIR_MIN_MEMBERS converged members are available
                to draw a pair from. The repaired model is the
                element-wise mean of 2 distinct converged members' log10
                (rho) models, matching this codebase's existing
                log10-space averaging convention (RTO perturbations,
                ensemble mean/var/median/MAD in femtic_ens_post.py all
                operate in log10(rho) space).
    2026-08-12  Claude Sonnet 5 (Anthropic)
                REPAIR now shutil.copytree()'s the ENTIRE original
                directory to the "_restart" copy (symlinks=True, so
                LINK_LIST entries stay symlinks to the shared template
                rather than being followed/duplicated) before
                overwriting MOD_REPAIR_MODEL_NAME with the repaired
                model, instead of creating a bare directory containing
                only that one file. Matches the user-supplied GST
                COPY_LIST (observe.dat, resistivity_block_iter0.dat --
                real files) / LINK_LIST (control.dat, mesh.dat,
                referencemodel.dat, distortion_iter0.dat, site.dat, run
                scripts -- symlinks) convention: resistivity_block_
                iter0.dat is itself a COPY_LIST entry, so it already
                exists as a real, physically-copied file (not a
                symlink) in the fresh copy, and REPAIR simply replaces
                its contents. Added a defensive os.path.islink() guard
                before the overwrite anyway (unlink first if somehow a
                symlink), mirroring femtic.py's own insert_model
                symlink-hazard guard, in case a differently-configured
                ensemble ever puts the starting model in LINK_LIST
                instead. The "_restart" directory is consequently now a
                ready-to-run restart directory (mesh/control/site/run
                scripts all present via the copy), not just a bare
                starting model as in the first version of this script.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_ens_repair_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-09-07  Claude Sonnet 5 (Anthropic)
                Removed the FEMTIC config variable and its "4.3"/"5."
                version-string switch on the nRMS column index (6 vs 8):
                that switch only matched one specific column layout, and
                silently misread nRMS (e.g. reading the Distortion or
                Misfit column instead) for any run whose actual column
                count didn't match the assumed FEMTIC-version pairing.
                Now uses fem.read_cnv(), matching femtic_ens_post.py's
                get_nrms()-based fix of 2026-09-02 -- column positions
                are read from femtic.cnv's own header row every time,
                independent of version or Beta/Distortion presence.
    2026-10-08  Claude Sonnet 5.5 (Anthropic)
                Convergence file name is now configurable: new CNV_FILE
                (default "femtic.cnv"; a list of candidate names is
                allowed, first existing wins), resolved per directory via
                fem.resolve_cnv_path(). Requires the femtic.py of the same
                date. AI-generated; review before production use.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_ens_repair_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
    2026-11-06  Claude Sonnet 5.5 (Anthropic)
                Fixed: this script classified far too many members as
                non-converged (78 of 256 in one ensemble, where
                femtic_ens_post.py correctly accepted 253 of 256). Cause:
                step (1) judged each member by the LAST row of its .cnv
                file only, whereas femtic_ens_post.py uses the BEST-nRMS
                iteration (iter > 0) and, if that iteration has no
                resistivity_block_iter<N>.dat, the best iteration that does
                (ITER_FALLBACK). A run whose last iteration drifted above
                NRMS_MAX, or whose last iteration wrote no block file, was
                wrongly tagged "rejected_nrms" / "missing_model" (and
                would have received a spurious "_restart" copy with
                MOD_REPAIR=True). The selection now lives in
                select_member_iteration() and follows femtic_ens_post.py
                exactly. New config ITER_FALLBACK (default True, same
                meaning as in femtic_ens_post.py). A member accepted via
                the fallback keeps status "accepted" in conv_list. For
                "rejected_nrms" members, the nRMS shown in the convergence
                diagnostic is now the member's best nRMS, not its last.
                Also new: a "Directory scan report" section is appended to
                femtic_ens_repair_summary.md (the file written by
                utl.write_param_summary, whose return value gives the
                path). It lists every scanned directory that is not in the
                ensemble with a reason key (no_cnv_file, cnv_unreadable,
                cnv_no_iterations, rejected_nrms, no_model_file) and a
                detail text, counts per reason, the members accepted via
                ITER_FALLBACK, and any glob matches that are not
                directories. If the summary file cannot be appended to, the
                report goes to femtic_ens_repair_scan_report.md instead.
                Follow-up the same day: the report said "255 directories
                scanned" for an ensemble numbered 0..255 without saying which
                one was missing. It now always shows the number of glob
                matches (directories scanned + matches that are not
                directories, e.g. a broken symbolic link) and has a
                "Directory numbering" part: it reads the number after
                ENSEMBLE_NAME in every matching name and lists numbers in the
                expected range with no entry at all, numbers matched only by
                a non-directory, numbers matched by several names (e.g. X and
                X_restart) and names without a number. New optional
                ENSEMBLE_INDEX_RANGE = (first, last), default None = the
                range found in the names (which cannot show a missing first
                or last member).
    2026-11-08  Claude Sonnet 5.5 (Anthropic)
                The directory scan report helpers (_scan_reason_text,
                _index_check, build_scan_report, append_scan_report), which
                were kept in step with femtic_ens_post.py by hand, now live
                once in femtic.py (fem.build_scan_report /
                fem.append_scan_report); the local copies are removed, the
                report is unchanged.
                AI-generated; review before production use.
    2026-11-11b Claude Sonnet 5.5 (Anthropic)
                The member directories are searched for the convergence file
                with fem.find_cnv_file() (names of CNV_FILE tried in order,
                then ignoring case); the scan report is unchanged. Needs the
                femtic.py of the same date. AI-generated; review before
                production use.
    2026-11-24  Claude Sonnet 5.5 (Anthropic)
                Date generated: 2026-11-24. Author: Claude, Anthropic.
                New optional step (4), MOD_RESTART: for every run directory
                the last completed iteration (RESTART_FROM = "last", or
                "best") is determined from the convergence file; it must
                have a resistivity_block_iter<N>.dat (and a
                distortion_iter<N>.dat when the run has a
                distortion_iter0.dat). The content of control.dat (a link
                is followed) is copied to control.orig, which is never
                overwritten, and control.dat is rewritten as a regular file
                with the initial-iteration value (RESTART_KEY,
                RESTART_VALUE_INDEX) set to N; all other bytes are kept.
                A symbolic control.dat is replaced, not written through.
                Directories ending in MOD_REPAIR_SUFFIX are skipped, and
                REPAIR restores the original control.dat in a _restart copy
                of a directory that had been restarted before. RESTART_DRY_RUN
                lists the changes without writing. A RESTART report is
                appended to femtic_ens_repair_summary.md.
                The FEMTIC keyword and value position (ITERATION, first
                value token) could NOT be checked against FEMTIC's own
                control.dat parser while writing this; check one
                directory with RESTART_DRY_RUN = True first.
                AI-generated code; review before production use.
    2026-11-24b Claude Sonnet 5.5 (Anthropic)
                Date generated: 2026-11-24. Author: Claude, Anthropic.
                New RESTART_UNCONDITIONAL (default False). True: the
                restart iteration is taken from the convergence file alone
                (last iteration > 0, or lowest nRMS with RESTART_FROM =
                "best"), with no check for resistivity_block_iter<N>.dat /
                distortion_iter<N>.dat and no fallback to an earlier
                iteration; missing files give a warning in the note, the
                directory is still written. select_restart_iteration() gets
                the argument check_files (True = previous behaviour, which
                is unchanged for the default). AI-generated code; review
                before production use.
    2026-11-28  Claude Sonnet 5.5 (Anthropic), AI-generated, review before
                use: RESTART now starts from the control file of the
                templates (new RESTART_TEMPLATE, default
                <ENSEMBLE_DIR>templates/control.dat), so that runs can be
                restarted with different parameter settings. The old
                control.dat of the run directory is saved to control.orig
                (later, unsaved settings to control.orig.1, .2, ...), then
                the template is written as control.dat with the initial
                iteration set; before, only that value was changed in the
                run's own file. A file is rewritten whenever its content
                differs, also at an unchanged iteration. A missing or broken
                old control.dat no longer stops a restart. apply_restart()
                has the new required argument template; its result has the
                keys saved, missing, changed, linked_template (orig_made is
                gone). Tested on synthetic ensembles only, not with FEMTIC.
```
