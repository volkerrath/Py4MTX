# README\_femtic.md

Module `femtic.py` — FEMTIC-specific I/O, model conversion, and format utilities.

---

## Module boundaries

| Module | Responsibility |
|---|---|
| **`femtic.py`** (this file) | FEMTIC file I/O, model read/write, mesh parsing, NPZ/VTK/NetCDF conversion |
| **`ensembles.py`** | Roughness/precision matrix tools, Gaussian sampling, ensemble generation, EOF/PCE |

`femtic.py` imports the shared matrix/roughness tools (`get_roughness`,
`make_prior_cov`, `matrix_reduce`, `check_sparse_matrix`, `save_spilu`,
`load_spilu`, and sparse pruning helpers) directly from `ensembles.py` so
they remain available as `femtic.<name>()` for backward compatibility.
Ensemble generation (`generate_directories`, `generate_model_ensemble`, etc.)
and all sampling helpers live exclusively in `ensembles.py`.

---

## Overview

`femtic.py` provides:

- **Data I/O** — read and modify `observe.dat` files (impedance, VTF, phase
  tensor), including Gaussian perturbation of data for RTO ensembles.
- **Distortion I/O** — read FEMTIC distortion files and decompose into C and
  C′ matrices.
- **Resistivity-block model workflow** — a clean 3-step read → NPZ → modify →
  write pipeline for `resistivity_block_iterX.dat`.
- **Isotropic → anisotropic block conversion** — convert a v4 (isotropic-only)
  `resistivity_block_iterX.dat` to v5 (anisotropic) format, optionally
  marking selected regions transverse-isotropic or generally anisotropic
  (`convert_resistivity_block_to_anisotropic`).
- **Mesh I/O** — parse FEMTIC `mesh.dat` tetrahedral meshes.
- **NPZ ↔ VTK / VTU** — convert NPZ model files for ParaView / PyVista.
- **NPZ ↔ NetCDF / HDF5** — CF-compliant and HDF5 export/import.
- **Model-local coordinate helpers** — UTM ↔ model-local conversions,
  CRS-tagged position resolution for slice specifications.
- **Site-list and mesh-centre helpers** — read `mt_make_sitelist.py` CSV and
  `observe.dat` site positions; estimate the mesh-centre UTM origin from
  calibration sites or a bounding-box midpoint.
- **Borehole sampling** — point-in-tetrahedron search for 1-D ρ(z) extraction
  along vertical boreholes (`_point_in_tet`, `extract_borehole_log`).
- **Model cell summary** — count air / ocean / other-fixed / free-parameter
  elements in a `resistivity_block_iterXX.dat` (`summarise_model_file`).
- **Data summary** — report sites, frequencies, data-vector size per
  observation type from an `observe.dat` (`summarise_observe_dat`).
- **CLI interface** — subcommand-style command-line usage for batch conversion.

---

## Resistivity-block model workflow (NPZ-based)

### Fixed regions and sampling compatibility

The NPZ stores:

| Field         | Description                                          |
|---------------|------------------------------------------------------|
| `fixed_mask`  | Boolean per region — `True` if the region is frozen. |
| `free_idx`    | Indices of regions that may change during sampling.  |
| `model_free`  | Free-vector in `model_trans` space (default log₁₀ρ). |

Fixed regions are defined as: region 0 (air) always fixed; any region with
`flag == 1` fixed; region 1 treated as ocean-fixed when `ocean_present` is true.

### 1) Read model → NPZ

```python
from femtic import read_model_to_npz

read_model_to_npz(
    model_file="resistivity_block_iter0.dat",
    npz_file="model_iter0.npz",
    model_trans="log10",
)
```

### 2a) Modify by adding Gaussian noise (log₁₀-space)

```python
from femtic import modify_model_npz

modify_model_npz(
    npz_in="model_iter0.npz",
    npz_out="model_iter0_noisy.npz",
    method="add_noise",
    add_sigma=0.05,
)
```

### 2b) Modify by precision-matrix sampling

```python
modify_model_npz(
    npz_in="model_iter0.npz",
    npz_out="model_iter0_prior_draw.npz",
    method="precision_sample",
    roughness="roughening_matrix.out",
    lam_mode="scaled_median_diag",
    lam_alpha=1e-5,
    solver_method="cg",
    scale=1.0,
    add_to_current=True,
)
```

### 2c) Precision sampling with preconditioning (recommended)

`solver_method="cg"` uses iterative solves of `Qx=b`.  Preconditioning options:

| `precond`    | Notes                                                     |
|--------------|-----------------------------------------------------------|
| `"jacobi"`   | Does **not** form `Q` explicitly; safest default.         |
| `"ilu"`      | Requires sparse `R`; builds `Q = R^T R` as sparse.       |
| `"amg"`      | Requires `pyamg`; builds sparse `Q`.                      |
| `"identity"` | No-op; useful for debugging.                              |
| `None`       | Unpreconditioned CG.                                      |

```python
modify_model_npz(
    npz_in="model_iter0.npz",
    npz_out="model_iter0_prior_draw_pcg.npz",
    method="precision_sample",
    roughness="roughening_matrix.out",
    lam_mode="scaled_median_diag",
    lam_alpha=1e-5,
    solver_method="cg",
    precond="jacobi",
    scale=1.0,
)
```

### 3) Write FEMTIC model from NPZ

```python
from femtic import write_model_from_npz

write_model_from_npz(
    npz_file="model_iter0_prior_draw.npz",
    model_file="resistivity_block_iter0_new.dat",
    also_write_npz="resistivity_block_iter0_new.npz",
)
```

---

## Command-line interface

```bash
python femtic.py femtic-to-npz \
    --mesh mesh.dat \
    --rho-block resistivity_block_iter0.dat \
    --out-npz femtic_model.npz

python femtic.py npz-to-vtk \
    --npz femtic_model.npz \
    --out-vtu model.vtu \
    --out-legacy model.vtk

python femtic.py npz-to-femtic \
    --npz femtic_model.npz \
    --mesh-out mesh_reconstructed.dat \
    --rho-block-out resistivity_block_iter0_reconstructed.dat

# Pure v4 -> v5 format conversion (all regions stay isotropic)
python femtic.py iso-to-aniso-block \
    --in resistivity_block_iter0.dat \
    --out resistivity_block_iter0_aniso.dat

# Also mark selected regions transverse-isotropic (rhoXX = rhoYY, angles fixed at 0)
python femtic.py iso-to-aniso-block \
    --in resistivity_block_iter0.dat \
    --out resistivity_block_iter0_aniso.dat \
    --aniso-regions 257 258 259 \
    --aniso-type 1

python femtic.py edi-to-observe SITE01.edi SITE02.edi \
    --xy-csv positions.csv \
    --out observe.dat
```

---

## Key data-handling functions

| Function              | Purpose                                                  |
|-----------------------|----------------------------------------------------------|
| `read_observe_dat()`  | Parse FEMTIC `observe.dat` into a nested dict (blocks → sites). |
| `summarise_observe_dat()` | Report sites / frequencies / data-vector size per obs-type block. |
| `summarise_model_file()` | Count air / ocean / other-fixed / free-parameter elements in a resistivity block. |
| `sites_as_dict_list()` | Flatten parsed observe.dat into a list of per-site dicts.      |
| `write_observe_dat()` | Write a parsed (and possibly modified) structure back to disk.  |
| `edi_list_to_observe_dat()` | Convert a list of `data_proc.load_edi` dicts to `observe.dat`. |
| `observe_to_site_viz_list()` | Read observe.dat and return per-site dicts with Z, rhoa, phase. |
| `modify_data()`       | Add Gaussian perturbations to observation data; reset errors from relative errors, with optional error floor / ceiling (`err_floor`, `err_ceil`). |
| `insert_model()`      | Write sampled log₁₀ρ into a resistivity block file.     |
| `convert_resistivity_block_to_anisotropic()` | Convert a v4 (isotropic) resistivity block to v5 (anisotropic) format; optionally mark regions TI/GA. |
| `read_distortion_file()` | Read FEMTIC galvanic distortion file.                |
| `read_resistivity_block()` | Parse resistivity block file → dict of arrays.     |
| `tet_volumes()` | Vectorised tetrahedral volume via scalar triple product (nelem,). |
| `build_region_geometry()` | Volume-weighted centroid and total volume for each free region. |
| `read_h5_block_volumes()` | Volume of every resistivity block, summed from the mesh stored in `results_iterX.h5` (index space of `/model/sensitivity/*`); checks it against `raw / volume_normalised`. |
| `ellipsoid_mask()` | Boolean mask for points inside a rotated ellipsoid (ZYX or SDS convention). |
| `brick_mask()` | Boolean mask for points inside a rotated rectangular prism. |
| `read_site_position()` | Return (x_m, y_m) model-local position for a site from observe.dat (4-6 token station lines). |
| `read_site_dat()`     | Parse a `mt_make_sitelist.py` CSV (name, lat, lon, elev, sitenum, easting, northing). |
| `estimate_utm_origin()` | Estimate mesh-centre UTM coordinates from calibration sites or bounding-box midpoint. |
| `extract_borehole_log()` | Sample ρ along a vertical borehole by point-in-element search. |

---

## observe.dat station-line layouts (OWNER_ELEMENT -1, dummy VTF)

Since 2026-10-22 the observe.dat reader accepts the station lines FEMTIC
uses when `control.dat` has `OWNER_ELEMENT -1` and/or `ELEC_FIELD -1`
(manual v4.3, slides 36-45), including the dummy-VTF layout written by
`femtic_add_dummy_vtf.py` (manual slides 55-58):

```
MT, PT :  ID  H-ID  [owner]  [E-type]  X_km  Y_km
VTF    :  ID  H-ID  [owner]            X_km  Y_km
```

`owner`: 0 = downward, 1 = upward element. `E-type`: 0 = horizontal,
1 = tangential electric field (not for VTF). A dummy VTF station has
`nfreq = 0` and no data rows.

| Tokens | Read as                                   |
|--------|-------------------------------------------|
| 4      | `ID H-ID X Y` (as before)                 |
| 5      | `ID H-ID owner X Y`                       |
| 6      | `ID H-ID owner E-type X Y` (MT, PT only)  |
| 4, `H-ID` not an integer | legacy `name x_m y_m z_m` (written by `edi_list_to_observe_dat`) |

A 5-token MT/PT line could also be `ID H-ID E-type X Y` (only
`ELEC_FIELD -1`). It is read as owner, unless the first VTF station of the
file has 4 tokens (then there is no owner column), or the caller says so.

```python
d = fem.read_observe_dat("observe.dat")                      # automatic
d = fem.read_observe_dat("observe.dat", elec_column=True,    # 5 tokens = E-type only,
                         owner_column=False)                 # no VTF block to tell
site = d["blocks"][0]["sites"][0]
site["header"]    # {'layout': 'femtic', 'name': '1', 'hid': 1001, 'owner': 0,
                  #  'elec': None, 'x_km': -2.671, 'y_km': 19.713, ...}
```

- The keywords `site_header_layout` (`"auto"`, `"femtic"`, `"legacy"`),
  `owner_column` and `elec_column` (`True`, `False`, `None` = detect) are
  accepted by `read_observe_dat`, `modify_data`, `convert_observe_dat`,
  `summarise_observe_dat` and `observe_to_site_viz_list`
  (`read_site_position` takes the last two).
- Station lines and `nfreq` lines are written back verbatim, so
  `modify_data` (and therefore `ensembles.generate_data_ensemble`) keeps the
  owner / E-type columns and the dummy stations.
- `observe_to_site_viz_list` skips stations with 0 frequencies
  (`skip_empty=True`, default) and adds `hid`, `owner`, `elec_type`, `x_km`,
  `y_km` to every entry.
- `summarise_observe_dat` reports `n_sites_empty` per block.
- Not supported: the block keywords `APP_RES_AND_PHS` and `HTF`; the reader
  stops with a message naming the block.
- `modify_data_fcn` (legacy, single block type) only recognises 5- and
  6-token station lines; use `modify_data` for files with a VTF block.

Tests: `python -I femtic_observe_io_test.py` (22 cases).

---

## EDI → observe.dat conversion

### Programmatic usage

```python
import data_proc as dp
import femtic as fem

# 1. Load EDI files
edi_files = ["SITE01.edi", "SITE02.edi", "SITE03.edi"]
edis = [dp.load_edi(f, manufacturer="metronix", err_kind="var") for f in edi_files]

# 2. Attach model-frame XY (metres, from your projection step)
positions = {"SITE01": (1000.0, 2000.0), "SITE02": (3000.0, 4000.0), "SITE03": (5000.0, 6000.0)}
for edi in edis:
    x, y = positions[edi["station"]]
    edi["x_m"] = x
    edi["y_m"] = y

# 3. Write observe.dat — z handled automatically (elev_m negated)
fem.edi_list_to_observe_dat(edis, "observe.dat", preamble="# generated by edi_list_to_observe_dat\n")
```

**Unit conversion** applied internally:

```
Z_SI [Ω] = Z_MT [mV km⁻¹ nT⁻¹] × μ₀ × 10³     (μ₀ = 4π × 10⁻⁷ H m⁻¹)
```

**z-convention** applied automatically:

```
z_femtic = -elev_m        # EDI z-up (positive = above datum) → FEMTIC z-down
```

Sites with `elev_m = None` are placed at `z = 0.0` with a `UserWarning`.
Sites without any usable frequency are skipped with a `UserWarning`.

### Invalid data (`invalid="drop"` / `"mark"`)

FEMTIC has **no marker value** for invalid data.  It uses a datum (each of the 8
real numbers Re/Im Zxx..Zyy of a frequency; likewise for VTF, PT, ...) only if its
error is `> 0`; the manual says "If SE is negative, the corresponding component is
not used in the inversion" (slides of the data formats).  The value itself is not
tested, and C++ stream input does not read `nan`/`inf` text, so non-finite numbers
must never be written.  (Checked in the public FEMTIC source, `src/ObservedDataStationMT.cpp`,
commit d858036 of 2026-10-08: residual, data ID and sensitivity row exist only for
`SD > 0`; check this in your own tree.)

`edi_list_to_observe_dat(..., invalid=..., invalid_se=-1.0, invalid_sentinel=1e30)`
offers two strategies:

| `invalid` | What is written |
|-----------|-----------------|
| `"drop"` (default; as before) | A frequency in which a value or an error of any component is not finite is **left out**.  Errors that are exactly 0 (a component that was invalid at all frequencies and zeroed by `load_edi`) are written as 0, which FEMTIC does not use either. |
| `"mark"` | The frequency **stays**.  A component with a non-finite value or error is written as value `0.0` with error `invalid_se`; a component with an error `<= 0` keeps its value and gets `invalid_se`.  The valid components of that frequency are kept. |

A frequency in which nothing is usable is left out in both cases, and a site without
any usable frequency is skipped.  Z or Z_err above `invalid_sentinel` (the 1e32 marker
of `save_edi`, kept as a finite number by `load_edi(drop_invalid_periods=False)`) count
as non-finite.  The returned dicts have `n_dropped` and `n_marked`.

With `load_edi(drop_invalid_periods=True)` (default) invalid periods are removed when
the EDI is read, so the strategies only matter for data that still contain invalid
values at this stage, or for zeroed components.

`mark` keeps more data; `drop` gives the smaller, simpler file.  The readers accept
negative errors: `read_observe_dat` / `observe_to_site_viz_list` do not perturb a
component with error `<= 0` in their bootstrap / Monte Carlo (numpy raises for a
negative scale; fixed 2026-11-20), `modify_data` leaves such a component alone, and
`summarise_observe_dat` reports `n_data_used` (errors `> 0`).

### CLI usage

```bash
# Minimal: positions from CSV (columns: station,x_m,y_m — no header)
python femtic.py edi-to-observe SITE01.edi SITE02.edi \
    --xy-csv positions.csv \
    --out observe.dat

# Phoenix instruments (FT sign-convention correction applied automatically)
python femtic.py edi-to-observe *.edi \
    --xy-csv positions.csv \
    --manufacturer phoenix \
    --out observe.dat

# All options
python femtic.py edi-to-observe SITE*.edi \
    --xy-csv positions.csv \
    --manufacturer metronix \
    --err-kind var \
    --freq-order inc \
    --preamble "# MT survey — converted from EDI\n# Project: Example" \
    --out observe.dat
```

**`positions.csv`** format (no header line required; non-numeric rows skipped):

```
SITE01,1000.0,2000.0
SITE02,3000.0,4000.0
SITE03,5000.0,6000.0
```

---

## Site-list, observe.dat, and mesh-centre helpers

These functions (Section 6b) were moved from `femtic_mod_plot.py` to make
them reusable across scripts without copying code.

### `read_site_position(observe_file, site_number)`

Scans `observe.dat` for a station line whose ID matches *site_number* and
returns `(x_m, y_m)` in model-local metres (converted from the km stored in
the file). Station lines may have an owner and/or E-type column
(see "observe.dat station-line layouts"); the first match wins, so for an
MT station and a dummy VTF station at the same place the MT line is used.
Before 2026-10-22 a station line with an owner column returned the owner
type as x.

### `read_site_dat(path, site_names=None)`

Parses the comma-separated sitelist produced by `mt_make_sitelist.py`
(`WHAT_FOR="femtic_site"`).  Column order (no header, `#` = comment):

```
name, lat, lon, elev, sitenum, easting, northing
```

Returns a list of dicts with keys `name`, `lat`, `lon`, `elev`, `sitenum`,
`easting`, `northing`.  Pass `site_names` (str or list of str) to filter by
name; `None` = return all rows.

### `estimate_utm_origin(calibration_sites, observe_file, zone, northern, *, site_dat=None, out=True)`

Two methods, selected automatically:

**Bounding-box centre** (default when `calibration_sites` is empty): reads
all UTM coordinates from `site_dat` and returns the midpoint of the bounding
box — identical to the femticPY convention.  No `observe.dat` required.

**Calibration-site pairs** (when `calibration_sites` is non-empty): each
entry supplies a site number, its CRS (`"latlon"` = `[lat, lon]`, `"lonlat"`
= `[lon, lat]`, or `"utm"` = `[E, N]` in metres), and its
coordinates.  Model-local positions are read from `observe.dat`
(or from inline `x_km`/`y_km` keys).  Returns the least-squares mean of the
implied origins; per-site residuals are printed when `out=True`.

```python
import femtic as fem

# Bounding-box from sitelist
origin_E, origin_N = fem.estimate_utm_origin(
    [], "observe.dat", zone=19, northern=False,
    site_dat="site.dat",
)

# Calibration-site pairs
origin_E, origin_N = fem.estimate_utm_origin(
    [
        dict(site=1,  crs="lonlat", coords=[-71.500, -16.380]),
        dict(site=10, crs="utm",    coords=[224500., 8179300.]),
    ],
    "observe.dat", zone=19, northern=False,
)
```

### `_point_in_tet(p, verts)` / `extract_borehole_log(...)`

`_point_in_tet` tests point containment in a tetrahedron via barycentric
coordinates (tolerance 10⁻¹⁰ on each test).

`extract_borehole_log` samples element resistivity along a vertical borehole:

```python
depths, rho = fem.extract_borehole_log(
    nodes, conn, rho_elem,
    x_m=0.0, y_m=0.0,
    z_top=0.0, z_bot=20000.0, dz=200.0,
)
```

A lateral bounding-box pre-filter reduces the per-depth element test to a
small candidate set; exact barycentric containment is checked only for those
candidates.  Levels outside the mesh are returned as NaN.

---

## Mesh geometry helpers

These functions operate on the raw `(nodes, conn)` arrays returned by
`read_femtic_mesh()` and are used internally by `femtic_mod_edit.py` and
`ensembles.py`.

### `read_femtic_mesh(mesh_path, swap_xy=None)`

The package's only mesh reader (`femtic_viz.py` wraps it). Returns
`(nodes, conn)`: node coordinates `[x, y, z]` (z positive down) exactly as
stored in `mesh.dat`, and 0-based tetra connectivity. `swap_xy=True` swaps
the first two columns after reading, for meshes stored as x = northing,
y = easting (so that `nodes[:, 0]` is the easting); `None` (default) uses
the module-level `MESH_SWAP_XY` (`False`), which a script can set once to
change the behaviour of every reader and plotter in the run. Element lines
need at least 5 columns (id + 4 node ids).

### `tet_volumes(nodes, conn)`

Vectorised tetrahedral volume computation using the scalar triple product:

```
V_i = |det([b-a, c-a, d-a])_i| / 6
```

Returns a `(nelem,)` array of absolute volumes in metres³ (assuming node
coordinates are in metres).

### `build_region_geometry(nodes, conn, elem_region, free_idx)`

For each free region (identified by `free_idx`), computes:

- the **volume-weighted centroid** `[x, y, z]`
- the **total volume** (sum of element volumes assigned to that region)

Returns `(region_ctr, region_vol)` arrays of shape `(n_free, 3)` and
`(n_free,)`.  Regions with no assigned elements receive centroid `[0, 0, 0]`
and volume `0`.  Used by `femtic_mod_edit.py` to set up the smooth and wmean
operations.

### `ellipsoid_mask(centroids, *, center, axes, angles_deg, convention)`

Returns a boolean `(n,)` mask for points inside a rotated ellipsoid.

```python
mask = fem.ellipsoid_mask(
    centroids,
    center=[0., 0., 5000.],
    axes=[10000., 10000., 5000.],
    angles_deg=[0., 0., 0.],
    convention="zyx",   # or "sds"
)
```

### `brick_mask(centroids, *, center, axes, angles_deg, convention)`

Boolean `(n,)` mask for points inside a rotated rectangular prism.
`axes = [a, b, c]` are half-extents; the containment test in the local frame
is `|x'| ≤ a AND |y'| ≤ b AND |z'| ≤ c`.  Same signature and `convention`
parameter as `ellipsoid_mask()`.

```python
mask = fem.brick_mask(
    centroids,
    center=[0., 0., 5000.],
    axes=[10000., 8000., 4000.],
    angles_deg=[30., 0., 0.],
    convention="zyx",
)
```

---

## Ensemble results, reference model and borehole sampling (Section 6c)

Added 2026-11-08 when `femtic_ens_post.py` was split into a calculation script
and the plot scripts `femtic_ens_plot_slices.py` and `femtic_ens_plot_bh.py`
(the nRMS histogram is the method `"nrms"` of `femtic_data_misfit.py`). These
are the pieces the scripts share. Nothing
here draws (drawing is in `femtic_viz.py`) and nothing needs the ensemble
member directories except where a block file is named.

### Reading the results file and the nRMS table

| Function | Purpose |
|---|---|
| `read_ensemble_results(path, prefix=None, *, percentiles=None, out=True)` | Read the results `.npz` of `femtic_ens_post.py` into a dict: `ens`, `pert` (perturbed models of the same members or `None`), `model_source`, `avg`/`var`/`err`/`med`/`mad`, `prc`/`prc_levels`, `qdiff`, `var_boot`/`err_boot`/`var_boot_se`, `sens` (`{suffix: vector}`), `sens_kinds`/`sens_suffixes` (the kinds the `sens` keys hold and their key suffixes, or `None` for files from before 2026-11-15), `sens_ranges` (`{kind: {stat: (min, max)}}`, the native range of each stored statistic, or `None` for files from before 2026-11-15 (c)), `simrc_coef`/`simrc_corr`, `qiter0`/`qiter0_info` (`{key: vector}` of the iter0 spreads `qdiff0_*` and the ratios `qratio_*` = iterX / iter0 of 2026-11-22, `{}` / `None` for older files), `initial` / `reference` / `stored_models` / `initial_file` / `reference_file` (the initial models of the members, the unperturbed reference model and what the file holds, written with `ENS_MODEL_SOURCE` as a list of 2026-12-04; `None` / `[model_source]` for older files), `diff_prior`/`prior`/`diff_prior_info` (the signed log10 difference model(ens) - model(prior), the prior itself and `[stat, source kind, text]`, or `None` for files from before 2026-11-15 (d) or when no prior could be used), `model_list`, `best_index`/`best_member`/`best_file`/`best_iter`/`best_nrms`, `nrms_table`, `nrms_max`, `perturbed_file`, `subsample` (`idx`, `n_accepted`, `seed`, or `None`). `prefix=None` detects the file's only ensemble. Statistics missing from the file are derived from the stored members. |
| `ensemble_stat_map(res)` | `(stat_map, value_keys)`: every plottable statistic `key -> (vector, description)` (avg, var, err, med, mad, `p<level>`, `qdiff_*`, `qdiff0_*` / `qratio_*` (iter0 spread and the ratio iterX / iter0), bootstrap, `sens_*`, `simrc_*`, `diff_prior` = signed difference to the prior model and `abs_diff_prior` = its absolute value, made here) and the keys on the resistivity scale (usable as borehole lines). |
| `resolve_sens_stat(name, available, *, stored_kinds=None, stored_suffixes=None, kind="auto")` | `(key, note)`: the stored key that a `sens_*` panel / blanking name stands for, for the wanted sensitivity kind (`"auto"`, `"raw"`, `"volume_normalised"`; see `normalise_sens_kind`, `strip_sens_suffix`). `key` is `None` if nothing fits or the file holds only the other kind. Maps the dropped names `sens_<stat>_an` / `_na` too (see the 2026-11-15 (c) changelog). |
| `resolve_results_template(res, template=None, *, ocean=None)` | Block file supplying header / region structure for the panels: the best member's own file, or `template`. Returns `(path, from_vector)`; `from_vector` is `True` when the "best" panel must be rebuilt from the stored best vector. |
| `write_nrms_table(path, rows)` / `read_nrms_table(path)` | CSV of the per-member best nRMS (member, iteration, nRMS, status), sorted by nRMS. |

### Units, slices and the alpha mask

| Function | Purpose |
|---|---|
| `km_to_m`, `lim_km_to_m`, `slices_km_to_m`, `plane_spec_km_to_m`, `plane_point_km_to_m`, `polylines_km_to_m`, `markers_km_to_m` | Script settings are in km, UTM coordinates too; the library (`femtic_viz`, model code) works in metres; these convert scalars, limit pairs, `MOD_SLICES` lists and `kind="plane"` entries. The plane `point` may be model-local km (plain list or `([x, y, z], "model")`), `([E, N, z], "utm")` (E / N in UTM km), `([lat, lon, z], "latlon")` or `([lon, lat, z], "lonlat")` (degrees, in the order the tag names; 2026-11-29); `z` is always km, depth positive down. The tagged UTM / geographic forms need the keyword arguments `zone`, `northern`, `origin_E`, `origin_N` of `plane_spec_km_to_m`. `polylines_km_to_m(polylines)` converts the `MOD_POLYLINES` dict `{name: entry}` of `femtic_ens_plot_slices.py` for `fviz.plot_model_slices(polylines=...)`: `points` (model-local km, `z` = depth in km) are multiplied by 1000 (`x`, `y`, `z`), for `(pts, "utm")` E / N in UTM km -> m as well as `z` and for `(pts, "latlon")` (latitude first) / `(pts, "lonlat")` (longitude first) only `z` (degrees stay); `max_dist` and `z_range` are km; `style` / `label` / `kinds` pass through; the input is not modified; `None` / `{}` -> `None`; `ValueError` / `TypeError` for malformed entries. `markers_km_to_m(markers)` converts the `MOD_MAP_MARKERS` list of `femtic_ens_plot_slices.py` for `fviz.plot_model_slices(map_markers=...)`: `depth`, `depth_err` and `max_dist` of an entry are km (-> m); `latlon` / `lonlat`, `marker`, `color`, `ms`, `name`, `kinds`, `is_model_centre` and all other keys pass through; the input is not modified; `None` / `[]` -> `[]`; `TypeError` for a non-list or a non-dict entry. `slices_km_to_m` converts `x0` / `y0` (also `(value, "utm")`), `z0`, `z_top`, `z_bot`, `point`, `p1`, `p2` and per-panel `xlim` / `ylim` / `zlim`; `limit_km` / `fade_km` stay. |
| `check_km`, `utm_km_to_m`, `pos_km_to_m`, `KM_LIMIT`, `KM_LIMIT_RANGE`, `UTM_KM_LIMITS`, `KmUnitError` | Guard against settings still given in metres: `check_km(value, name=, limit=)` raises `KmUnitError` (a `ValueError`) above the limit (lengths 1000 km, axis limits and coordinates 5000 km, UTM easting / northing 2000 / 20000 km); `utm_km_to_m(easting, northing)` -> metres; `pos_km_to_m(raw)` converts a plain or CRS-tagged position. Smaller values given in metres cannot be recognised. |
| `parse_alpha_source(expr)` | `"sens_median > -3."` -> `(name, op, value)`; regex, never `eval`. |
| `parse_alpha_expression(expr)` | `"sens_median > -3. and err < 0.2"` -> tree: `("cmp", name, op, value)`, `("and", (t, ...))` or `("or", (t, ...))`. Comparisons combined with `and` / `or` (`and` binds tighter, parentheses, `&` `&&` `\|` `\|\|` accepted); tokenizer + recursive descent, never `eval`; `ValueError` with the position. A single comparison is the old syntax. |
| `alpha_expression_names(tree)`, `format_alpha_expression(tree, rename=None)` | The names in an expression (once each, in order) / its text, with the names mapped by `rename` (printed summary). |
| `alpha_from_expression(tree, arrays, mode, width)` | Alpha of a tree from `{name: values}`: every comparison by `alpha_from_condition`, `and` = smaller alpha, `or` = larger. `width`: a number or `{name: width, "default": width}`. For one comparison identical to `alpha_from_condition`. |
| `alpha_from_condition(arr, op, thr, mode, width)` | Per-free-parameter alpha in [0, 1] (`"blank"` hard cut, `"fade"` linear over `width`). |
| `write_alpha_block(alpha, template, path, ocean=None, out=True)` | Block file whose raw values are the alpha values (read by `plot_model_slices(alpha_mode="direct")`). |
| `STATS_AIR_RHO`, `STATS_AIR_LOG10_THRESH`, `STATS_OCEAN_RHO` | Sentinels (`1e30`, `29.0`, `1e-30`) written for air / ocean in statistics block files, so that a statistic near the ordinary air / ocean values is not painted as air / ocean. |
| `DEFAULT_PERCENTILES` | `(2.3, 15.9, 50.0, 84.1, 97.7)`, used when a file stores no levels. |

### Origin, sites, reference model, region of interest

| Function / class | Purpose |
|---|---|
| `resolve_origin_and_sites(*, site_dat, site_names, site_number, observe_file, origin_*, zone_override, origin_method, plot_sites)` | UTM origin of the model and the site list in model-local coordinates (arguments and results in **metres**: scripts convert `MOD_UTM_ORIGIN_E` / `_N` with `utm_km_to_m`); same logic as `femtic_gst_prep.py` / `femtic_rto_prep.py` (incl. the `observe.dat` fallback). Returns `utm_e, utm_n, utm_lat, utm_lon, utm_zone, utm_northern, site_xys, obs_coords_only`. |
| `ReferenceModel(path, ocean=None, ocean_rho=...)` | Optional reference model on the ensemble's mesh. `active()`, `disable(why)`, `levels(clim, levels)`, `slice_kwargs(block_file, ...)` (iso-resistivity lines for `plot_model_slices`), `element_log10(n_elem)` (values per element for borehole lines). A missing file or another element count switches it off with a message. |
| `roi_free_mask(block_file, n_free, mesh_file, *, xlim_km, ylim_km, zlim_km, ocean=None)` | Mask of free parameters whose centroid lies in the ROI box (for the sensitivity ROI diagnostic / normalisation). `None` with a warning if the geometry cannot be read. |

### Borehole sampling

`sample_boreholes()` is the numerical half of the borehole figures; the
drawing is `femtic_viz.plan_borehole_figures()` / `draw_borehole_figures()`.

| Function / class | Purpose |
|---|---|
| `BoreholeMesh(...)` | Mesh arrays for the point search, read once. `column(x, y)`, `locate(x, y, depths, cand=None)` (barycentric point-in-tet search, once per borehole), `surface_m(...)`. |
| `expand_site_templates(specs, site_dat, utm_e, *, out=True)` | Expand `MOD_BH` entries with `sites=` (all / named / `n_random` with `seed`) to one entry per site; the new positions are `(value, "utm")` in UTM km. |
| `sample_boreholes(specs, *, mesh, struct, ens, stat_map, value_keys, best_i, percentiles, utm, cs, pert=None, ref_el=None, ...)` | Profiles of all statistics, members, best member, reference and heat maps along the boreholes (and of `pert` the same way). Returns `dict(profiles, npz, hdr, npz_pert, hdr_pert)`. |
| `borehole_resolve_xy`, `borehole_pos_str`, `borehole_expand_what`, `borehole_values`, `borehole_global_xlim`, `borehole_edges`, `borehole_heatmap`, `borehole_stat_vec`, `borehole_second_source`, `borehole_npz_entry`, `BOREHOLE_SIGMA_Q`, `BOREHOLE_DENSITY_KEYS` (`"heatmap"`, `"isolines"`) | Building blocks of `sample_boreholes()`. `borehole_resolve_xy` takes `(value, "utm")` in UTM km and returns metres. |
| `heat_scale_defaults`, `heat_scale_check`, `heat_scale_read`, `heat_scale_write`, `heat_scale_init` | Heat-map colour-scale settings, and saving / reusing them as a JSON file across runs (same format as `femtic_ens_plot.py`). |

### Models of a single-model script

| Function | Purpose |
|---|---|
| `resolve_model_files(spec, iteration="last", *, cnv_name=None, block_name="resistivity_block_iter{n}.dat", base_dir=None, out=True)` | `spec` = a block file, a `results_iterN.h5` file (= the block file of that iteration in the same directory), a run directory, a glob, or a list of them; relative entries start at `base_dir`; for run directories `iteration` is `"last"` (last row of the convergence file), `"best"` (lowest nRMS), an integer / `"iterN"` (0 = starting model), or a list of those. Returns one dict per model: `file`, `dir`, `label` (unique), `tag` (`"iter21"`), `iter`, `nrms`, `alpha` (from the `.cnv` row of that iteration, or `None`), `selector`. Entries without a block file are skipped with a message. A block file reached twice is listed once. Used by `femtic_mod_plot_slice.py`, `femtic_mod_plot_bh.py` and `femtic_mod_plot_3d.py`. |
| `anchor_path(path, base_dir=None)` | Expand `~` and make a relative path start at `base_dir`; `None` / `""` gives `None`. |
| `find_run_file(spec, run_dir, base_dir=None)` | A file belonging to a run (mesh, site list, ...): absolute `spec` as given, else `run_dir/spec`, else `base_dir/spec`; `None` if not found. |
| `model_output_stem(model, kind, *, out_dir=None, prefix=None, prefix_dir=True, base_dir=None)` | Output path without extension, `<dir>/[<prefix>_]<label>_<tag>_<kind>`; `<dir>` = `out_dir`, else `<run dir>/<prefix>` (if `prefix_dir`), else the run directory. |
| `sample_model_boreholes(specs, *, mesh, struct, utm, ref_el=None, ref_default=True, ocean_rho=0.25, zlim_km=None, display_coords="model", out=True)` | One model along the `MOD_BH` boreholes (through `sample_boreholes()`, the model as a one-member ensemble). `what` is reduced to `"model"` (+ `"ref"`). Returns `dict(profiles, npz, hdr)`; the model line has the draw key `"best"`; NPZ arrays `depth_<name>`, `model_<name>`, `ref_<name>`. |
| `model_style_keys(style)` | `MOD_BH_STYLE` of one model (`"model"`, `"ref"`) in the draw keys of `plot_boreholes` (`"model"` -> `"best"`; `c`, `linestyle`, `linewidth` -> `color`, `ls`, `lw`). |

### Directory scan report

| Function | Purpose |
|---|---|
| `build_scan_report(not_accepted, fallback, matches, n_scanned, n_accepted, ensemble_dir, ensemble_name, nrms_max, index_range=None)` | Markdown section accounting for every scanned directory and the reason each non-accepted one was left out, plus the directory-numbering check. |
| `append_scan_report(report_md, summary_path, script_file)` | Append it to the parameter-summary file (fallback: `<script>_scan_report.md`). Used by `femtic_ens_post.py` and `femtic_ens_repair.py` (which had its own copy of these helpers before 2026-11-08). |

### Contents of a results file

The list of the arrays in a results `.npz` (key, shape, type, meaning), for the parameter
summary and for the console. Shape and type are read from the `.npy` headers inside the
archive, so no array is loaded (a covariance matrix costs nothing); the meaning is known for
the keys of `femtic_ens_post.py`. None of these functions raises for an unreadable file or
an unwritable summary: the list is documentation, not a result.

| Function / name | Purpose |
|---|---|
| `RESULTS_KEY_DOC` | Dict: key name without the prefix `<P>_` -> one-line description, for every key `femtic_ens_post.py` writes (a test compares it with the script). |
| `results_key_doc(name)` | Description of one key, including the ones with a variable part (`qdiff_<lo>_<hi>`, `qdiff0_...`, `qratio_...`, `sens_<stat>[_cum\|_vn]`); `""` if unknown. |
| `npz_inventory(path)` | `[(key, shape, dtype), ...]` in file order; `ValueError` for a file that is no `.npz`. |
| `results_contents_md(path, prefix=None, *, heading=...)` | Markdown section: file, size, number of arrays, members and free parameters of each ensemble found (`<P>_ens` with `<P>_avg`; `prefix` selects one) and the table. |
| `results_contents_text(path, prefix=None)` | The same as plain ASCII text with aligned columns. |
| `print_results_contents(path, prefix=None)` | Print that text. Used by `femtic_ens_post.py`, `femtic_ens_plot_slices.py` and `femtic_ens_plot_bh.py` (if `OUT`). |
| `append_results_contents(npz_path, summary_path, script_file, prefix=None)` | Append the Markdown section to the parameter summary (fallback: `<script>_results_contents.md` next to it). Used by the scripts that write or read a results `.npz`: `femtic_ens_post.py`, `femtic_ens_plot_slices.py`, `femtic_ens_plot_bh.py`, `femtic_ens_from_covar.py`, `femtic_ens_decomp.py`, `femtic_ens_misfit.py`. |

---

## z-convention (z positive downward)

FEMTIC uses a right-handed coordinate system with **z increasing downward** (depth),
consistent with `mesh.dat` node coordinates.  All observe.dat site headers store
`(name, x, y, z)` in this frame: surface stations have **negative** z.

| Quantity | Convention | Sign at surface |
|---|---|---|
| EDI `ELEV=` field | geodetic (z-up) | positive |
| `observe.dat` site header z | FEMTIC (z-down) | **negative** |
| `xyz[2]` from `_site_header_to_meta` | FEMTIC (z-down) | **negative** |
| `elev_m` from `_site_header_to_meta` | geodetic (z-up) | positive |

`observe_to_site_viz_list` returns both `xyz` (FEMTIC z-down) and `elev_m`
(geodetic, positive-up) in every site dict for convenience.

`write_observe_dat` emits a `UserWarning` if any site header has a positive z
value, which almost certainly indicates a missing negation upstream.

---

## Dependencies

| Package             | Role                                          |
|---------------------|-----------------------------------------------|
| `numpy`             | Core array operations.                        |
| `scipy`             | Sparse matrices, solvers.                     |
| `joblib` (optional) | Kept for backward compatibility.              |

Optional for visualisation and export:

| Package    | Role                         |
|------------|------------------------------|
| `pyvista`  | VTK/VTU mesh export.         |
| `netCDF4`  | NetCDF export.               |
| `xarray`   | Higher-level NetCDF support. |

---

## Related modules and scripts

| File                  | Purpose                                                              |
|-----------------------|----------------------------------------------------------------------|
| **`ensembles.py`**    | Roughness/precision tools, sampling, ensemble generation, EOF / PCE. |
| `femtic_viz.py`       | Matplotlib and PyVista visualisation.                                |
| `femtic_ens_post.py`  | Ensemble statistics, sensitivity, covariance; writes the results `.npz` read by `read_ensemble_results()`. |
| `femtic_ens_plot_slices.py`, `femtic_ens_plot_bh.py`, `femtic_data_misfit.py` (method `"nrms"`) | Slice, borehole and nRMS-histogram figures from that `.npz`; use Section 6c and the new `femtic_viz.py` functions. |
| `femtic_mod_plot_slice.py`, `femtic_mod_plot_bh.py`, `femtic_mod_plot_3d.py` | Single-model figures (slices, borehole logs, 3-D); one per run or model (`resolve_model_files()`). |
| `femtic_mod_plot.py`  | Read and plot slice panels of a FEMTIC model; calls `fem.*` helpers. |
| `snippets.py`         | Optional code blocks for `femtic_mod_plot.py` (e.g. ensemble plot).  |
| `util.py`             | General-purpose helpers.                                             |
| `femtic_rto_rough.py` | Extract roughness matrix from FEMTIC.                               |
| `femtic_rto_prior.py` | Build prior covariance proxy.                                       |
| `femtic_rto_prep.py`  | Generate RTO ensemble.                                              |
| `femtic_summarize_model.py` | CLI: problem-size and model-size summary for `resistivity_block_iterXX.dat` (tetrahedral and hexahedral meshes). Parses the files itself; does not import `femtic.py`. Renamed from `femtic_summarize_model_cells.py`. |
| `femtic_summarize_observe_dat.py` | CLI: data-content summary for `observe.dat`. Delegates to `summarise_observe_dat()`; self-contained fallback when `femtic.py` is not on the path. |

---

## Radius statistics around a borehole

- `BoreholeMesh.locate_many(x_m, y_m, depths_m)`: `locate()` for many positions
  at once, same elements, returns `(n_points, n_levels)`.
- `borehole_disc_points(radius_m, n_points=500)`: offsets spread evenly by area.
- `borehole_disc_stats(mat, reg, fixed_log10, free_pos, stats=..., min_frac=0.25)`:
  mean / median of log10 rho over the disc for every member.
- `sample_boreholes()` / `sample_model_boreholes()`: new `radius_km` (default
  `None` = off), `radius_stat`, `radius_points`, `radius_min_frac`; per-entry
  `radius` / `radius_stat`. Ensemble: statistic per member first, then mean
  (`rad_avg`) or median (`rad_med`) over the members. Unchanged without a
  radius. Needs `femtic_viz.py` of the same date.
- Tested on synthetic data only. AI-generated (Claude Sonnet 5.5, Anthropic,
  2026-12-12); review before production use.


## Error floor and ceiling in `modify_data`

(Claude Sonnet 5.5, Anthropic; AI-generated, review before production use.)
New keywords `err_floor`, `err_ceil` (default: no limits) and `err_limit_ref` (`"offdiag"` / `"abs"`, MT only):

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
fem.modify_data("observe.dat", errors=ERRORS,
                err_floor=([0.03], [0.02], [0.02]),    # MT 3 % of sqrt|Zxy*Zyx|, VTF 0.02, PT 0.02
                err_ceil=([0.50], [], []))             # MT at most 50 % of it
```

Without the keywords the written files are identical to those of the previous version (compared byte for byte on a sample
file, with and without `errors`). New helpers `_spec_slot`, `_err_limit_array`, `_pair_limits`. Tested on synthetic
observe.dat files only. Needs `ensembles.py` of the same date for `generate_data_ensemble`.

---

## Version / provenance

Updated: 2026-12-19

Change history: [femtic_changelog.md](femtic_changelog.md)

## Depth reference (2027-01-02, Claude Sonnet 5.6 (Anthropic))

New column_surface_m() (exact ground surface of a vertical line).
sample_boreholes() profiles carry surface_m, the .npz header z_surface_m.
AI-generated; review before use.
