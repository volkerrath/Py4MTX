# femtic_mod_plot_3d.py - README

PyVista 3-D rendering and VTK/VTU export of single FEMTIC resistivity models.

Settings are named as in the other plot scripts (`MOD_*`, lengths in km), and
several runs can be given, as in `femtic_mod_misfit.py`: every entry is a model
of its own and gets its own scene and grid file. The scene itself is built by
`femtic_viz.plot_model_3d()`.

Sister scripts:
[`femtic_mod_plot_slice.py`](femtic_mod_plot_slice_readme.md),
[`femtic_mod_plot_bh.py`](femtic_mod_plot_bh_readme.md).

Requires [PyVista](https://docs.pyvista.org/)
(`conda install -c conda-forge pyvista`).

Paths, colours and region of interest default to the values of
`femtic_ens_plot_slices.py`.

AI-generated documentation (Claude Sonnet 5.5, Anthropic, 2026-11-26); review
before use. The 2026-11-26 version was run with a stand-in for PyVista only; no
scene has been rendered with it.

---

## Usage

```
python femtic_mod_plot_3d.py                          # RUN_PATHS
python femtic_mod_plot_3d.py kra_rto_0 kra_rto_1      # two run directories
python femtic_mod_plot_3d.py "kra*/"                  # quote globs
python femtic_mod_plot_3d.py -w /data/ann ann_rto_orig-err_0/resistivity_block_iter10.dat
```

## Runs

| Setting | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `.../krafla2026/krafla_fine/krafla_ens_fine/` | base of relative paths; `None` / `""` = current directory |
| `RUN_PATHS` | `["kra*/"]` | run directories, block files, `results_iterN.h5` files or globs |
| `ITERATION` | `"best"` | for run directories: `"best"`, `"last"`, `N`, or a list |
| `CNV_FILE` | `["femtic.cnv", "FEMTIC-DABIC.cnv"]` | convergence file; first name that exists |
| `MOD_MESH` | `"templates/mesh.dat"` | per run: run directory first, then `WORK_DIR` |
| `MOD_MESH_SWAP_XY` | `True` | x = easting, y = northing |
| `MOD_OCEAN` | `None` | `None` = infer from the block file |
| `MOD_OCEAN_RHO`, `MOD_AIR_RHO` | `0.25`, `1e9` | region 1 gets `MOD_OCEAN_RHO` only if it is the ocean |

Return code: `0` all models found were done; `1` one failed, none was found,
PyVista is missing, or no output is selected; `2` `WORK_DIR` missing.

## Output

| Setting | Default | Meaning |
|---|---|---|
| `MOD_PLOT_FORMAT` | `["png"]` | `"png"`, `"jpg"`, `"tif"`, `"bmp"`, `"html"` (needs `trame_vtk`, else png); `None` = interactive window per model; `[]` = no rendering |
| `MOD_3D_VTU` | `"vtu"` | grid file: `"vtu"`, `"vtk"`, `None` |
| `OUT_DIR`, `OUT_PREFIX`, `OUT_PREFIX_DIR` | `None`, `None`, `True` | as in the slice script |
| `MOD_3D_FILE` | `None` | explicit path without extension (one model only) |

Files are `<dir>/[<OUT_PREFIX>_]<label>_<tag>_3d.<ext>`. Every image format
builds and renders the scene again. The parameter summary
`femtic_mod_plot_3d_summary.md` is written to `WORK_DIR`.

## Scene

Coordinates are model-local **km**; z is positive down.

| Setting | Default | Meaning |
|---|---|---|
| `MOD_XLIM`, `MOD_YLIM`, `MOD_ZLIM` | `None` | clip box (grid file and scene); `None` = none |
| `MOD_ROI_AUTO`, `MOD_ROI_PAD_XY`, `MOD_ROI_ZLIM` | `True`, `2.0`, `[-1, 6]` | clip box from the sites of each run (x / y: site box + padding; z as given); without sites the limits above |
| `MOD_SITE_DAT` | `"templates/site.dat"` | site list, used by `MOD_ROI_AUTO` only |
| `MOD_ORIGIN_METHOD`, `MOD_UTM_ORIGIN_LAT/LON/E/N` (E / N in UTM km), `MOD_UTM_ZONE_OVERRIDE` | `"box"`, `None`, `None` | origin of the mesh centre, as in the slice script |
| `MOD_3D_SCALAR` | `"log10_resistivity"` | or `"resistivity"` |
| `MOD_CLIM` | `[0, 4]` | log10(Ohm.m), also for `"resistivity"`; `None` = auto |
| `MOD_CMAP` | `"jet_r"` | colormap |
| `MOD_3D_SLICE_X` | `[0.0]` | N-S sections at these eastings |
| `MOD_3D_SLICE_Y` | `[0.0]` | E-W sections at these northings |
| `MOD_3D_SLICE_Z` | `[1.0, 3.0]` | maps at these depths |
| `MOD_3D_SLICE_PLANES` | `[]` | `dict(origin=[x, y, z], normal=[nx, ny, nz])` |
| `MOD_3D_ISOVALUES` | `[1, 2, 3]` | log10(Ohm.m) |
| `MOD_3D_ISO_OPACITY` | `0.35` | |
| `MOD_3D_WINDOW_SIZE` | `[1600, 900]` | pixels |
| `MOD_3D_SCREENSHOT_SCALE` | `2` | screenshot size = window size x scale |

## Dependencies

`femtic.py`, `femtic_viz.py`, `util.py` (Py4MTX), `numpy`, `pyvista`;
`trame_vtk` for HTML.

---

## Provenance

Created 2026-05-13 (vrath / Claude Sonnet 4.6). AI-generated; review before use.
Change history: [femtic_mod_plot_3d_changelog.md](femtic_mod_plot_3d_changelog.md)
