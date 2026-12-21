# data_proc -- changelog

Change history of `data_proc.py` and its readme `data_proc_readme.md`.
Older entries were moved here unchanged from the module docstring and the readme on 2026-12-19;
both now keep only algorithm, usage and provenance.

## 2026-12-21 (later)  Claude Sonnet 5.5 (Anthropic)

FT convention of the derived quantities.  `correct_ft_convention` converted only `Z` and `T`, and its docstring said the phase tensor was
convention-invariant.  It is not: `P = inv(Re Z) Im Z` changes sign when Z is conjugated (e-iwt data give a negative phase tensor
for ordinary data), and `phi`, `Zdet`, `Zavg` and the `*_orig` copies change as well.  Now, if present: `Z`, `T`, `Zdet`, `Zavg`,
`Z_orig`, `T_orig` are conjugated, `P`, `P_orig`, `phi` change sign (object arrays holding None are skipped); `rho`, `Zssq`, errors are
untouched.  No change for the call in `mt_data_processor.py` right after loading (the derived keys are not there yet) or for dicts that
only have Z and T.  New: `stored_ft_convention(data_dict)` (convention of the arrays from the label; `"e+iwt_corrected"` = e-iwt) and
`convert_ft_convention(data_dict, to_convention)` (converted shallow copy, input unchanged, label set), used by `mt_data_processor.py` for
its `OUTPUT_CONVENTION`.  Tested on a synthetic dict with all keys: consistent with `compute_pt`, `compute_zdet`, `compute_zavg`,
`compute_rhophas` of the converted Z, round trip, commutes with `rotate_data`.  Readme: new section on the three functions, note at `compute_pt`.
AI-generated; review before use.

## 2026-12-21  Claude Sonnet 5.5 (Anthropic)

`rotate_data`: error arrays corrected.  `Z_err`, `P_err` were rotated like tensors (`R E R^T`) and `T_err` as `E R^T`.  That is
not error propagation: the signs of R enter, so the result is wrong at every angle and can be negative (at 90 degrees the xy
error became minus the yx error; in a random test with errors of size 1 the minimum was -1.0).  Now first-order propagation of
independent components, `var'_ij = sum_kl (R_ik R_jl)^2 var_kl` (tipper `var'_j = sum_l R_jl^2 var_l`), by the new private helper
`_rotate_err`, in the convention of `data_dict["err_kind"]` (`"var"` if missing, or `"std"`).  `Z`, `T`, `P`, `rot` are unchanged
(identical to the previous version at 6 test angles).  Multiples of 90 degrees now permute the errors; the errors are never
negative.  Checked against a Monte Carlo simulation (4e5 samples of independent components; `Z_err`, `T_err`, `P_err` agree
within 0.3 %, the sampling noise), `err_kind` "var" and "std" consistent, input not modified.  Limitation, documented in the docstring and the readme: the
components are taken as uncorrelated, so two rotations in a row do not give the errors of one rotation by the total angle
(rotate once).  Docstring of `rotate_data` written; readme section "Rotation" added.  Data rotated with an earlier version have
wrong errors (Z, T, P are right).  AI-generated; review before use.

## 2026-12-19  Claude Sonnet 5.5 (Anthropic)

Change history split out of the readme and the module docstring into this file. They now keep only algorithm,
usage and provenance; the entries below were moved unchanged. No code change.
AI-generated; review before use.

## From the module docstring (`data_proc.py`)

```text
Modified: 2026-03-16 — freq_order parameter (load_edi, save_edi), compute_rhoplus (D+/rho+ test), PTXX/PTXY phase tensor blocks, RHOXY/PHASEXY rho-phase blocks in save_edi, MT unit fix (mV/km/nT) for rho_a; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-03-17 — unconditional all-sentinel tipper suppression in load_edi; full set_errors implementation (fix/floor, Z_rel ij/ij*ii, T/PT absolute); Z_units key; interpolate_data keyword-only signature (newfreqs, freq_per_dec, interp_method); fix ZT_from_S unit scaling; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-03-25 — manufacturer parameter in load_edi (phoenix/metronix/delta); FT-convention correction (e+iwt→e-iwt conjugation of Z and T for Phoenix); manufacturer and ft_convention keys in data_dict; cleanup and section headers; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-04-27 — estimate_errors rewritten: spline-residual and MAD methods replacing incorrect std-over-axis approach; freq/Z unchanged, only error arrays updated; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-05-23 — added read_sitelist(): parse FEMTIC sitelist CSV (name,lat,lon,elev,sitenum,easting,northing) with optional name filter; raw values only, no CRS conversion; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-06-12 — absorbed correct_ft_convention() from mt_ft_convention.py into processing helpers; no public API change; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-06-13 — added compute_zavg(): off-diagonal geometric-mean invariant sqrt(Zxy*Zyx); same signature/error-propagation pattern as compute_zdet/compute_zssq; Claude Sonnet 4.6 (Anthropic)
Modified: 2026-09-07 — added make_collection(): build a station-dict collection directly from a directory of EDI files (load_edi + optional FT correction + Zdet/Zssq/Zavg invariants), returned in-memory and optionally saved via save_list_of_dicts_npz() as the COLL_FILE consumed by mt_get_averages.py; Claude Sonnet 5 (Anthropic)
Modified: 2026-11-20 -- (1) common frequency grids: new make_freq_grid() and common_freq_grid(); interpolate_data(freq_per_dec=...) now builds a grid anchored on absolute decades (f = anchor * 10**(k/freq_per_dec), k integer) instead of a linspace between the site's own min and max, so every site gets frequencies from the same grid; new keywords anchor, rtol, allow_extrapolation (target frequencies outside the data band now raise ValueError unless allowed); output order follows freq_order and the freq_order tag is updated (it was left at "dec" with an ascending array); derived per-frequency keys (Zdet, Zssq, Zavg, rho, phi, ..., dplus) are removed because they refer to the old grid; the error arrays (Z_err, T_err, P_err) are interpolated linearly in log-frequency instead of with the smoothing spline, which produced negative variances (down to -10 in a noisy test case). (2) FT-convention detection: new detect_ft_convention() (sign of the phase quadrant of Zdet, Zxy, Zyx; optional explicit exp(+-iwt) tag in the header via scan_edi_header_convention()); load_edi(manufacturer="auto") uses it per station, keywords auto_fallback and ft_detect_pars; new keys ft_detected, ft_detect_fraction, ft_detect_nvotes, ft_detect_source. (3) save_edi writes an >INFO line with the FT convention of the stored data and the invalid-value marker (write_convention=True) so that the file is self-describing. Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
Modified: 2026-11-20 (b) -- grids per site from one preset survey grid: common_freq_grid() default freq_range="survey" (band of the whole survey; "common" = intersection as before; or (fmin, fmax)) with a report of the sites that get only part of the grid; new freq_grid_coverage(); interpolate_data() keeps the target frequencies that the site's band covers and leaves out the others (outside="clip", or "raise"), new keyword extrap_decades (1/x decade) keeps and extrapolates target frequencies just outside the band (straight line in log f from the spline value and slope at the band edge; errors keep the edge value), new boolean key "extrapolated"; keyword allow_extrapolation removed (it was introduced the same day). Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
Modified: 2026-11-20 (c) -- read_sitelist(): docstring only; the easting/northing of a list written by mt_make_sitelist.py are in ONE UTM zone for all sites (UTM_ZONE_MODE 'common', also across zone boundaries), named in the '# utm_zone=...' comment line at the top of the list, which the reader skips; Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-11-20 (d) -- new make_freq_grid_n(n_freq, fmin, fmax): exactly n_freq log-spaced frequencies including both limits; common_freq_grid(n_freq=...) builds the one survey grid this way (freq_range "survey" / "common" / (fmin, fmax) as before; exactly one of freq_per_dec and n_freq must be given, freq_per_dec is now optional); Claude Sonnet 5.5 (Anthropic); AI-generated, review before production use
Modified: 2026-12-13 -- interpolate_data: interp_method is used now: "gcvspline" (default, as before), "pchip" (interpolation through the data) or "gcv_full" (GCV minimum searched over 1e-7 ... 1e6; SciPy searches [0, n] only); new INTERP_METHODS and check_interp_method(); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
Modified: 2026-12-15 -- new smooth_data(): GCV smoothing spline (Z divided by a smooth envelope sqrt|Zxy*Zyx| first; lambda searched over 1e-7 ... 1e6 for every real part; gcv_alpha for modified GCV) or Savitzky-Golay (equally spaced log f); new decimate_data(freqs=, step=); SMOOTH_METHODS, check_smooth_method(); _gcv_full_fitter(alpha=); Claude Sonnet 5.5 (Anthropic), AI-generated, review before use
```
