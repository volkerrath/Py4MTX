# femtic_summarize_model -- changelog

Change history of `femtic_summarize_model.py` and its readme `femtic_summarize_model_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the readme (`femtic_summarize_model_readme.md`)

### Tests

Run on synthetic meshes only (4 x 4 x 3 cells, 48 hexahedra or 288
tetrahedra, plus one of 500,000 hexahedra for timing), with stub `version` /
`util` modules (the real `util.py` needs h5py, which was not available), not
on a real FEMTIC run. Checked:

- TETRA output identical to the previous script (apart from the file names
  that follow the rename); the volume of the tetrahedra equals the box volume.
- Regular hexahedra: volume equals the box volume, no cell classified as
  deformed.
- Deformed hexahedra: a pure shear keeps the volume; an affine map gives
  |det A| times the box volume; a nonlinear warp (non-planar faces) agrees
  cell by cell with an independent calculation (parametric subdivision into
  tetrahedra, max relative difference 7e-8); a single twisted cell gives the
  analytic value 1.15 of its mean height.
- Vertex order: a tensor-ordered file is read correctly with
  `HEX_NODE_ORDER = "tensor"` and reported as a failed check with `"vtk"`
  (and the other way round); a mirrored mesh (opposite handedness) gives the
  same volumes; 1-based node ids work.
- Error paths: element count mismatch, no mesh, no type line, a layout that
  is not a node block, a truncated element block, a vertex id out of range,
  a wrong `HEX_NODE_ORDER` value, and the LaTeX and parameter summary files.
- `OUT_FILE`: the default (`Ubinas_`), an empty string and `None` (no prefix),
  a prefix on a `LATEX_FILE` with a directory part, `LATEX_FILE = None`
  (no .tex, the .md is still written), and a `/` or `\` in the prefix (exit
  code 2, nothing written). 49 checks in all, 40 of them for the hexahedral
  generalisation above.

### Provenance table (readme)

| Date | Author | Note |
|---|---|---|
| 2026-06-08 | Claude Sonnet 4.6 (Anthropic) | Created (standalone). |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Added `femtic_summarize_model_cells_summary.md` output after CLI argument parsing: writes the resolved `paths` argument, script path, and run date/time via a self-contained, stdlib-only helper. |
| 2026-08-13 | Claude Sonnet 5 (Anthropic) | Rewrote this README to match the script's actual implementation: documented the real `sys.argv`-based CLI, the real `parse_resistivity_block()` / `parse_distortion()` return dicts, and the real fixed-width `print_summary()` output. |
| 2026-10-24 | Claude Sonnet 5.5 (Anthropic) | Added the physical model size (x, y, z range from `mesh.dat`, km by default) to the per-iteration summary via `parse_mesh_extent()`, `get_mesh_extent()` and `size_lines()`. Added a USER SECTION (`PATHS`, `MESH_FILE`, `SIZE_UNIT`, `SIZE_DECIMALS`, `OCEAN`); the ocean override is now reachable from there. The parameter summary file records all of them. README rewritten in plain ASCII. Tested on synthetic meshes only (TETRA, header-less, HEXA header, missing, truncated; km and m). |
| 2026-10-24 | Claude Sonnet 5.5 (Anthropic) | Added the usual Py4MTX header (`PY4MTX_DATA` / `PY4MTX_ROOT` from the environment, `py4mt/modules` and `py4mt/scripts` on `sys.path`, `version` / `util` title line). Parsing code unchanged. Tested with stub `version` / `util` modules, not the real ones. |
| 2026-10-24 | Claude Sonnet 5.5 (Anthropic) | Added the optional LaTeX table: user parameters `LATEX_FILE`, `LATEX_CAPTION`, `LATEX_LABEL`, `LATEX_STANDALONE` and the builder `latex_table()`; one row per iteration, with the x / y / z range columns when a mesh was read. Compiled with pdflatex (standalone and `\input` use); printed output unchanged. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | Renamed from `femtic_summarize_model_cells.py` to `summarize_model.py` (and this readme from `femtic_summarize_model_cells_readme.md`); the parameter summary file and the default `LATEX_FILE` name follow the script name. Generalised to hexahedral meshes, which may be deformed: element label from the type line of `mesh.dat` (`tetrahedra` / `hexahedra` / `cell type unknown`); `parse_mesh_extent()` returns `cell_type` and `nelem` and requires integer node ids; element count of `mesh.dat` compared with the resistivity block; new optional `CELL_STATS` / `HEX_NODE_ORDER` and `parse_mesh_cells()` (model volume, min / median / max cell volume, exact for deformed hexahedra, and the regular/deformed classification) with checks that report instead of printing wrong numbers. The hexahedral file layouts and the vertex order are ASSUMED and not verified against real FEMTIC files. README: default of `SIZE_DECIMALS` corrected to 0 and of `LATEX_FILE` to the value in the script (both differed from the script), new sections "Cell type", "Cell statistics" and "Tests". Tested on synthetic meshes only. |
| 2026-10-28 | Claude Sonnet 5.5 (Anthropic) | Renamed `summarize_model.py` to `femtic_summarize_model.py` (and this readme to `femtic_summarize_model_readme.md`), the `femtic_` prefix of the other scripts in the directory. New user parameter `OUT_FILE`: prefix for the names of the parameter summary `.md` and the LaTeX `.tex` file (a path separator is refused); the default `LATEX_FILE` is now the script name + `.tex` without the hard-coded `Ubinas_`, which moved into `OUT_FILE`, so the `.tex` name keeps it and the `.md` file gets it as well. `OUT_FILE` is recorded in the parameter summary. Tested on synthetic data only. |

## From the module docstring (`femtic_summarize_model.py`)

```text
Provenance:
    2026-06-12  Claude, Anthropic  Created.
    2026-08-13  Claude Sonnet 5 (Anthropic)
                Added femtic_summarize_model_cells_summary.md output after
                CLI argument parsing: writes the resolved parameters,
                script path, and run date/time via a self-contained
                _write_param_summary() helper (stdlib only).
    2026-10-24  Claude Sonnet 5.5 (Anthropic)
                Added the physical model size (x, y, z range of the mesh
                nodes, in km by default) to the per-iteration summary,
                read from mesh.dat by the new parse_mesh_extent() (stdlib
                only, one read per directory). Added a USER SECTION with
                all user parameters in capitals (PATHS, MESH_FILE,
                SIZE_UNIT, SIZE_DECIMALS, OCEAN); the ocean override that
                was only a function keyword is now reachable from there.
                The parameter summary file now records all of them.
    2026-10-24  Claude Sonnet 5.5 (Anthropic)
                Added the usual Py4MTX header: PY4MTX_DATA / PY4MTX_ROOT
                from the environment, py4mt/modules and py4mt/scripts put
                on sys.path, version/util title line. The parsing code
                itself is unchanged and still uses the standard library
                only; femtic.py is not imported.
    2026-10-24  Claude Sonnet 5.5 (Anthropic)
                Added the optional LaTeX table (LATEX_FILE, LATEX_CAPTION,
                LATEX_LABEL, LATEX_STANDALONE in the USER SECTION; builder
                latex_table()). The printed summary is unchanged.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                Renamed from femtic_summarize_model_cells.py to
                summarize_model.py (the parameter summary and the default
                LATEX_FILE name follow the script name).
                Generalised from tetrahedral to hexahedral meshes, which
                may be deformed. The element label is no longer fixed to
                "tetrahedra": it comes from the type line of mesh.dat
                (TETRA -> tetrahedra, any type containing HEX -> hexahedra,
                otherwise "cell type unknown"). parse_mesh_extent() now also
                returns cell_type and the element count of the mesh, and
                requires integer node ids, so that a mesh.dat that does not
                have an "id x y z" node block gives an n/a message instead
                of a wrong size. A different element count in mesh.dat and
                resistivity_block is reported as a warning. New optional
                CELL_STATS / HEX_NODE_ORDER: parse_mesh_cells() reads the
                element block and gives total and min/median/max cell
                volume (tetrahedra and hexahedra, exact for deformed
                hexahedra) and the regular/deformed classification of
                hexahedra; failed checks (node ids out of range, repeated
                vertices, volumes of mixed sign or zero) are reported
                instead of printing numbers. The TETRA layout follows
                read_femtic_mesh() in femtic.py; the hexahedral layouts are
                ASSUMED (same node block; vertex ids are the last 8 tokens
                of an element line, as for TETRA) and are NOT verified
                against real FEMTIC files. Regular (axis-aligned) and
                deformed hexahedra and the TETRA output were tested on
                synthetic meshes only. Cosmetic: removed a stray "3" from
                a banner line.
    2026-10-28  Claude Sonnet 5.5 (Anthropic)
                Renamed from summarize_model.py to femtic_summarize_model.py
                (the femtic_ prefix of the other scripts in this directory).
                New user parameter OUT_FILE: a prefix for the names of the
                parameter summary .md file and of the LaTeX .tex file (a
                path separator in it is refused). It replaces the hard-coded
                "Ubinas_" in the default LATEX_FILE, which is now the script
                name + ".tex"; OUT_FILE is set to "Ubinas_" so that the
                .tex name keeps its prefix, and the .md file gets it too.
                The parameter summary records OUT_FILE.
```
