# femtic_clean -- changelog

Change history of `femtic_clean.py` and its readme `femtic_clean_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_clean_readme.md`)

### Tested

On a mock tree (three run directories with iteration files, subdirectories,
symlinks to a file, to a directory and a broken one, plus a non-matching
sibling directory):

- dry run and `--delete` with the `dirs=... files=[...]` form typed in bash,
  the `--dirs` / `--files` form, and comma / bracket / quote variants;
- `--recursive` with name and path patterns, nested listed directories;
- refusals (no protect list, typo pattern with `--delete`, `/`, home, no
  matching directory) and `--force`;
- symlinks (file link removed and target kept, directory link kept, broken
  link removed), the script protected when it sits in the cleaned directory;
- summary written to `--work-dir` (not next to the script), fallback when
  `WORK_DIR` is not writable, unlink errors giving exit code 1, `USER
  SECTION` only (no command line).

Not tested: a real FEMTIC run directory, very large directories, or
non-POSIX file systems.

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | Created. Dry run by default; `--delete` to act; protected patterns by file name or relative path; optional recursion; `key=value` command-line form; stdlib-only summary writer that puts `femtic_clean_summary.md` into `WORK_DIR`. AI-generated; review before production use (the script deletes files). |

## From the module docstring (`femtic_clean.py`)

```text
Provenance
----------
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                Created. Dry run by default; --delete to act; protected
                patterns by file name or relative path; optional recursion;
                key=value command-line form; self-contained summary writer
                (stdlib only) that puts femtic_clean_summary.md into
                WORK_DIR.
```
