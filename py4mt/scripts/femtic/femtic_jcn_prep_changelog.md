# femtic_jcn_prep -- changelog

Change history of `femtic_jcn_prep.py` and its readme `femtic_jcn_prep_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the module docstring (`femtic_jcn_prep.py`)

```text
Provenance:
    2026-03-03  Claude          Renamed user-set parameters to UPPERCASE;
                                 generated README.
    2026-07-25  Claude Sonnet 5 (Anthropic)
                Added RANDOM_SEED (default None) for optional reproducible
                runs, matching the pattern used in femtic_rto_prep.py /
                femtic_gst_prep.py / femtic_nss.py: rng =
                np.random.default_rng(RANDOM_SEED), resolved seed echoed
                to the console. rng is threaded into the generate_data_fcn
                call for when random "subset" mode is used.
                Flagged (did not fix) a pre-existing, unrelated issue:
                fem.generate_directories() and fem.generate_data_fcn() do
                not exist in the current femtic.py / ensembles.py — this
                script predates the consolidation of directory/data-
                ensemble generation into ensembles.py and will raise
                AttributeError as written. See the KNOWN ISSUE comment
                block near RANDOM_SEED.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_jcn_prep_summary.md output at end of run:
                writes user-set (UPPERCASE) parameters, script path, and
                run date/time via utl.write_param_summary().
    2026-10-11  Claude Sonnet 5.5 (Anthropic)
                Migrated to the current module layout; the script no longer
                raises AttributeError.
                * fem.generate_directories -> ens.generate_directories
                  (ensembles.py; keywords copy_list/link_list/n_samples).
                  observe.dat is *copied* into each member (it is rewritten
                  below); control.dat, mesh.dat and the starting model /
                  distortion files are symlinked, as in femtic_rto_prep.py.
                * fem.generate_data_fcn did not exist anywhere. Replaced by
                  the local function make_jackknife_data(), built on
                  fem.read_observe_dat / fem.write_observe_dat:
                  "site"   -> member i drops the i-th unique site name from
                              every data block (leave-one-site-out);
                  "subset" -> member i keeps SUBSET_SIZE randomly drawn
                              sites (uses rng / RANDOM_SEED).
                  Block header counts are updated; the untouched file is
                  kept as observe_orig.dat in each member directory.
                * N_SAMPLES in "site" mode is now taken from observe.dat
                  (number of unique sites) instead of line 1 of control.dat;
                  a difference to control.dat is reported, not fatal.
                * Fixed dir_base mismatch (directories were created as
                  "jcn_<i>" but the data call used "ens_<i>").
                * distortion_iter0.dat is NOT trimmed when sites are
                  dropped (see NOTE in the configuration block).
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                The parameter summary femtic_jcn_prep_summary.md is now
                written to the working directory set in this script
                (ENSEMBLE_DIR) instead of next to the script:
                utl.write_param_summary(fname, out_dir=ENSEMBLE_DIR).
                Needs the util.py of the same date (new out_dir argument).
                AI-generated; review before production use.
```
