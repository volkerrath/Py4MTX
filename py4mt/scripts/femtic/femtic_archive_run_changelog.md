# femtic_archive_run -- changelog

Change history of `femtic_archive_run.py` and its readme `femtic_archive_run_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_archive_run_readme.md`)

### Provenance table (readme)

| Date | Author | Change |
|---|---|---|
| 2026-04-07 | vrath / ChatGPT (GPT-5 Thinking) | Created. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_archive_run_summary.md` output after CLI argument parsing: writes the resolved parameters (`directory`, `keep_n_low`, `keep_n_high`, `recursive`, `delete`, `compress`, `no_root`), script path, and run date/time via a self-contained, stdlib-only helper. |
| 2026-09-11 | Claude Sonnet 5 (Anthropic) | HDF5 support: removed the blanket `.h5` suffix protection and replaced it with exact-filename protection for `mesh.h5`, `rough.h5`, `jac.h5`; `iterX.h5` is now matched by the iteration regex like `iterX.dat`. Fixed iteration keep-selection to be grouped per containing directory instead of pooled globally, so `--recursive` gives correct results when run above an ensemble of run subdirectories with differing iteration counts. |
| 2026-09-11 | Claude Sonnet 5 (Anthropic) | Added `--exclude-dirs` (default: `plots`) to prune whole subdirectories from the `--recursive` walk (not scanned, not deleted, not archived), and `--always-include-dirs` (default: `templates python`) to always fully protect and include whole subdirectories in the archive. Added a printed warning when `--compress` targets a `.zip` file, since `zipfile` dereferences symlinks (duplicating target content) and fails outright on broken symlinks, whereas `.tgz`/`.tar.gz` (`tarfile`) preserves symlinks -- including broken ones -- as real symlink entries; zip writing now also skips an unstorable file with a message instead of aborting the whole archive. |
| 2026-09-11 | Claude Sonnet 5 (Anthropic) | Corrected `--always-include-dirs`: these directories are now never scanned at all (like `--exclude-dirs`), rather than scanned file-by-file and marked protected; each is located as a whole and added to the archive untouched via a recursive directory add. |
| 2026-09-15 | Claude Sonnet 5 (Anthropic) | Iteration matching was already extension-agnostic (any `_iterN` file, `.dat`, `.h5`, or otherwise, is treated the same) -- no code change needed there. Changed the default protected filenames from `mesh.h5`, `rough.h5`, `jac.h5` to `mesh.h5`, `jacobian.h5`, `rough.h5` (`jac.h5` is no longer protected by default). Dry runs (i.e. whenever `--delete` is not given) now print an explicit "Files that will be kept" list, independent of whether `--compress` is also given. |
| 2026-09-15 | Claude Sonnet 5 (Anthropic) (same-day follow-up) | Added support for running directly on top of individual ensemble run directories via wildcards (e.g. `ensemble/run_*`), instead of only via `--recursive` from a shared parent. `directory` now accepts one or more paths/patterns; unmatched or non-directory patterns are skipped with a warning rather than aborting. Each matched directory keeps its own keep-lowest/keep-highest selection, and archive paths are computed relative to the matched directories' common parent, matching `--recursive`'s output structure. |
| 2026-09-15 | Claude Sonnet 5 (Anthropic) (third same-day follow-up) | Decoupled `--compress` from `--delete`. Previously, `--compress` without `--delete` only printed a "WOULD ADD" preview and never wrote a real archive file. `--compress` now always writes a real, on-disk archive containing the kept-file selection regardless of `--delete` -- so `--compress` alone gives a genuine, already-smaller archive with every source file left untouched. `--delete` continues to control only whether the unwanted iteration files are removed from the source directories. |
| 2026-09-15 | Claude Sonnet 5 (Anthropic) (fourth same-day follow-up) | `--always-include-dirs` names are now also looked for as immediate children of the archive's base directory (the common parent when several directories/wildcards are given, or the directory itself otherwise), via an always-on, non-recursive check -- not just when `--recursive` is set. Matches the usual ensemble layout (`run_1`, `run_2`, ..., `templates/`, `python/` as siblings under one ensemble folder): targeting the run directories directly via a wildcard, e.g. `ensemble_x/run_*`, now still picks up `ensemble_x/templates` and `ensemble_x/python` with no `--recursive` needed. `--recursive` is still required for always-include directories nested deeper than one level, or spread under more than one distinct parent. |
| 2026-09-15 | Claude Sonnet 5 (Anthropic) (fifth same-day follow-up) | `--keep-n-low` may now be `0` ("keep none of the matched iteration files from the low end"), instead of rejecting anything below `1`. `--keep-n-high` still must be `>= 1` -- you always keep at least the highest iteration -- so this is an asymmetric relaxation. `iter0` is unaffected either way: it's kept via its own `iter0` protected-token match, independent of `--keep-n-low`/`--keep-n-high`. Also fixed a latent slicing bug this change would otherwise have exposed: Python's `list[-0:]` is the *whole* list (since `-0 == 0`), not an empty one, so a `keep_n_high == 0` could never have correctly meant "keep none from the high end" without an explicit guard -- added defensively even though the CLI no longer allows `keep_n_high == 0` to reach it. |
| 2026-11-04 | Claude Sonnet 5.5 (Anthropic) | Added `--compress-level` (0-9, default 3) and the matching `compress_level` argument of `mt_archive_run()`. It is passed to `tarfile` (`.tgz`/`.tar.gz`) and `zipfile` (`.zip`) as `compresslevel`, validated before any file is deleted, printed with the compression target, and recorded in the parameter summary. Previously `.tgz` implicitly used level 9 (tarfile's default) and `.zip` level 6 (zlib's default). |
| 2026-11-04 | Claude Sonnet 5.5 (Anthropic) (same-day follow-up) | Parallel compression: `.tgz`/`.tar.gz` output is now piped into `pigz` (`pigz -p N -LEVEL -c`, fed by `tarfile` in stream mode) when `pigz` is on `PATH`. Added `--threads N` (0 = auto: `SLURM_CPUS_PER_TASK`, else the CPUs the process may use) and `--no-pigz`, and the matching `threads` / `use_pigz` arguments of `mt_archive_run()`. Fallback to the previous in-process gzip, with a printed warning, if `pigz` is missing, cannot be started, closes the pipe early or exits non-zero; errors unrelated to pigz still propagate. `.zip` is unchanged. Both writers share one helper, so the archive contents are identical. Tested with a stand-in for `pigz` (no real binary was available); verify with your real `pigz`. |

## From the module docstring (`femtic_archive_run.py`)

```text
    2026-04-07  vrath / ChatGPT (GPT-5 Thinking)  Created.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_archive_run_summary.md output after CLI
                argument parsing: writes the resolved argparse parameters,
                script path, and run date/time via a self-contained
                _write_param_summary() helper (stdlib only, no external
                py4mt dependency).
    2026-09-11  Claude Sonnet 5 (Anthropic)
                HDF5 support: removed the previous blanket ".h5" suffix
                protection (which silently protected ALL .h5 files,
                including iterX.h5) and replaced it with an explicit
                protected_filenames set (mesh.h5, rough.h5, jac.h5,
                exact-name, case-insensitive). iterX.h5 files are now
                matched by the iteration regex exactly like iterX.dat
                files. Also fixed iteration selection to be grouped per
                containing directory (instead of pooled globally across
                all recursively found files), so the script gives
                correct results when run with --recursive from above an
                ensemble of run subdirectories that do not all share the
                same iteration count.
    2026-09-11  Claude Sonnet 5 (Anthropic)  (same-day follow-up)
                Added --exclude-dirs (default: plots) to prune whole
                subdirectories from the --recursive walk entirely (not
                scanned, not deleted, not archived), and
                --always-include-dirs (default: templates, python) to
                treat whole subdirectories as always protected and
                always fully included in the compressed archive,
                regardless of iteration matching. Added a printed
                warning when --compress targets a .zip file: Python's
                zipfile dereferences symlinks (duplicating target
                content) and raises an error outright on a broken
                symlink, whereas .tgz/.tar.gz (tarfile) preserves
                symlinks -- including broken ones -- as real symlink
                entries. Recommended in the warning and in the README.
    2026-09-11  Claude Sonnet 5 (Anthropic)  (second same-day follow-up)
                Corrected always_include_dirs semantics: these
                directories (default: templates, python) are now
                pruned from the per-file scan exactly like
                exclude_dirs -- never walked for iteration matching or
                protection checks -- but are located as whole
                directories and added to the archive untouched via a
                recursive directory add, instead of being scanned
                file-by-file and marked individually protected.
    2026-09-15  Claude Sonnet 5 (Anthropic)
                Confirmed/kept the existing extension-agnostic iteration
                matching (pattern is matched against the filename only,
                so model_iterN.dat, model_iterN.h5, and any other
                extension are all treated identically as iteration
                files -- no code change was needed here, this was
                already the behavior). Updated the default
                protected_filenames set from ("mesh.h5", "rough.h5",
                "jac.h5") to ("mesh.h5", "jacobian.h5", "rough.h5") per
                request -- jac.h5 is no longer protected by default; if
                your runs still use that name, pass it explicitly via
                protected_filenames (no CLI flag exposes this yet).
                Added an explicit "Files that will be kept" listing,
                printed during a dry run (i.e. whenever --delete is not
                given) regardless of whether --compress is also given,
                so a plain dry run now shows the full kept-file list
                and not just the per-directory "Kept iterations" line.
    2026-09-15  Claude Sonnet 5 (Anthropic)  (same-day follow-up)
                Added support for running directly on top of several
                individual ensemble run directories via shell wildcards
                (e.g. ``ensemble/run_*``), instead of only via
                --recursive from a shared parent. The ``directory``
                positional argument now accepts one or more paths
                and/or glob patterns; patterns are expanded internally
                with the stdlib ``glob`` module too, so a quoted
                pattern (e.g. ``"ensemble/run_*"``, needed if you don't
                want your shell to expand it first, or on Windows)
                works the same as shell-expanded arguments. Each
                matched directory keeps its own independent
                keep-lowest/keep-highest iteration selection (same
                per-containing-directory grouping already used by
                --recursive), and the archive's relative paths are
                computed from the matched directories' common parent,
                so an archive built from ``run_001 run_002`` looks the
                same as one built with --recursive over their shared
                parent.
    2026-09-15  Claude Sonnet 5 (Anthropic)  (second same-day follow-up)
                Decoupled --compress from --delete: previously,
                --compress without --delete only printed a "WOULD ADD"
                preview and never wrote an actual archive file, so a
                real, on-disk .tgz/.zip required also deleting the
                source files via --delete. --compress now always
                writes a real archive containing the kept-file
                selection, regardless of --delete -- so --compress
                alone gives a genuine, already-smaller archive while
                leaving every source file untouched. --delete
                continues to control only whether the unwanted
                iteration files are removed from the source
                directories, entirely independent of archiving.
    2026-09-15  Claude Sonnet 5 (Anthropic)  (third same-day follow-up)
                always_include_dirs (default: templates, python) are
                now also located as immediate children of the
                archive's base directory -- the common parent when
                several directories/wildcards are given, or the
                directory itself otherwise -- via a single
                non-recursive listing that runs unconditionally, not
                just when --recursive is set. This matches the usual
                ensemble layout (run_1, run_2, ..., templates/,
                python/ all as siblings under one ensemble folder):
                targeting the run directories directly, e.g. via
                ``ensemble_x/run_*``, now still picks up
                ``ensemble_x/templates`` and ``ensemble_x/python`` and
                adds them to the archive untouched, with no
                --recursive needed. --recursive is still required to
                find always_include_dirs at deeper nesting, or under
                more than one distinct parent. Deduplicated so this
                doesn't double-report/double-add a directory already
                found via a recursive walk.
    2026-09-15  Claude Sonnet 5 (Anthropic)  (fourth same-day follow-up)
                keep_n_low may now be 0 ("keep none of the matched
                iteration files from the low end"), rather than
                rejecting any value below 1 outright -- e.g.
                keep_n_low=0, keep_n_high=1 keeps only the single
                highest iteration and discards everything else matched
                (iter0 remains kept regardless, via its separate
                iter0-token protection). keep_n_high still must be >=
                1 -- there is always at least the highest iteration
                worth keeping -- so this is an asymmetric relaxation,
                not a blanket one. Also fixed a latent bug this change
                would otherwise have exposed in
                _select_kept_iterations: Python's list[-0:] evaluates
                to list[0:] (the whole list, since -0 == 0), not an
                empty slice, so keep_n_high == 0 could never have been
                sliced directly to mean "keep none from the high end"
                -- now handled with an explicit guard instead (kept
                even though keep_n_high == 0 no longer reaches this
                function via the CLI/mt_archive_run validation, as a
                defensive correctness fix).
    2026-11-04  Claude Sonnet 5.5 (Anthropic)
                Added a user-settable compression level: new
                --compress-level CLI option (0-9, default
                DEFAULT_COMPRESS_LEVEL = 3) and matching
                compress_level argument of mt_archive_run(). It is
                passed to tarfile (.tgz/.tar.gz, as compresslevel) and
                zipfile (.zip, as compresslevel; deflate). Level 3 is a
                speed/size trade-off; previously .tgz implicitly used 9
                (tarfile's default) and .zip used 6 (zlib's default).
                In a quick test on a synthetic
                37 MB two-run ensemble (half random bytes, half
                random-digit text) level 3 was about 2.5x faster than
                level 9 for a ~2% larger archive; real gains depend on
                the data and the filesystem. 0 stores without
                compression, 9 is smallest/slowest. The value is
                validated up front (before any file is deleted) and
                printed with the compression target.
    2026-11-04  Claude Sonnet 5.5 (Anthropic)  (same-day follow-up)
                Parallel compression: for .tgz/.tar.gz the tar stream is
                now piped into pigz (subprocess, tarfile stream mode
                "w|", pigz -p N -LEVEL -c writing the file) when pigz is
                on PATH. New --threads N (0 = auto: SLURM_CPUS_PER_TASK,
                else the CPUs this process may use) and --no-pigz
                options, and matching threads / use_pigz arguments of
                mt_archive_run(). Fallback: if pigz is not installed,
                cannot be started, closes the pipe early or exits
                non-zero, a warning is printed and the archive is
                rewritten with in-process gzip (the previous
                behaviour), so the run never depends on pigz.
                Errors that are not pigz's fault (e.g. an unreadable
                source file) are not swallowed: pigz is killed and the
                exception propagates, as before. .zip is unchanged
                (pigz cannot write zip). Archive entries are produced
                by one shared helper (_add_to_tar), so both paths
                write the same content. threads is validated before any
                file is deleted. Tested with a stand-in for pigz (same
                command-line interface) because no real pigz was
                available where this was written -- verify with the real
                binary on your cluster.
```
