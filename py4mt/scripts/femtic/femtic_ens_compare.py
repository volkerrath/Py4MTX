#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
femtic_ens_compare.py -- compare up to four FEMTIC ensembles

Reads the results .npz files written by femtic_ens_post.py and draws

  - slice figures: one figure per entry of SLICE_WHAT ("med", "err", ...),
    one row per slice of SLICES, one COLUMN PER ENSEMBLE, one colour scale;
  - a borehole figure: one row per borehole of BOREHOLES, one column per
    ensemble, one depth axis, resistivity range and heat-map scale.

No member directory is read and no statistic is recomputed. All ensembles
must be on the same mesh (MESH) and in the same model frame; their free
regions may differ (each uses its own template block file).

Needed per ensemble: the results .npz and one resistivity block file for the
region structure (default: the best member's file recorded in the .npz; set
"template" if the member directories are not available).

Provenance
----------
Author    : Claude (Claude Sonnet 5.6, Anthropic)
Generated : 2026-12-24
AI-generated code -- review before production use.

@author: vrath
@project: py4mt
@created: 2026-12-24
@modified: 2026-12-24, Claude Sonnet 5.6 (Anthropic): created.

Changelog: femtic_ens_compare_changelog.md
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PY4MTX_ROOT = os.environ["PY4MTX_ROOT"]

for _base in [PY4MTX_ROOT + "/py4mt/modules/"]:
    for _p in [Path(_base), *Path(_base).rglob("*")]:
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import femtic as fem
import femtic_viz as fviz
import util as utl
from version import versionstrg

# ===========================================================================
# USER SECTION -- lengths in km, figure sizes in cm
# ===========================================================================
WORK_DIR = r"/media/vrath/LargeBack/Ensembles/annecy2026/RTO/"

# --- the ensembles (1 to 4), left to right ----------------------------------
# "label"    column title
# "file"     results .npz of femtic_ens_post.py
# "template" optional block file for the region structure
# "prefix"   optional key prefix inside the .npz (None = detect)
ENSEMBLES: List[Dict[str, Any]] = [
    dict(label="N=64",
         file=WORK_DIR + "ann_rto_orig-err/results/annecy_rto_orig-err_sub64_results.npz"),
    dict(label="N=128",
         file=WORK_DIR + "ann_rto_orig-err/results/annecy_rto_orig-err_sub128_results.npz"),
    dict(label="N=256",
         file=WORK_DIR + "ann_rto_orig-err/results/annecy_rto_orig-err_sub256_results.npz"),
    # dict(label="dual",
    #      file=WORK_DIR + "ann_rto_dual/results/ann_rto_dual_results.npz"),
]

# --- common input ------------------------------------------------------------
MESH = WORK_DIR + "/ann_rto_orig-err/templates/mesh.dat"
MESH_SWAP_XY = True          # mesh.dat holds x = northing, y = easting
SITE_DAT: Optional[str] = WORK_DIR + "ann_rto_orig-err/templates/site.dat"
OCEAN = None                 # None = infer, True / False
OCEAN_RHO = 0.25             # [Ohm.m]
UTM_ZONE_OVERRIDE = None
ORIGIN_METHOD = "box"        # midpoint of the sites of SITE_DAT

# --- output ------------------------------------------------------------------
OUT_DIR = WORK_DIR + "/ann_rto_orig-err/results/compare_size/"
OUT_NAME = "ann_compare"
PLOT_FORMATS = ["pdf",]
DPI = 300
TICK_FONTSIZE = 12
LABEL_FONTSIZE = 14

# --- slices ------------------------------------------------------------------
PLOT_SLICES = True
# statistics, one figure each: "best", "avg", "med", "err", "mad",
# "p15_9", "qdiff_15_9_84_1", "sens_median", ... (keys of femtic_ens_post.py).
# A key that one ensemble lacks is skipped for all.
SLICE_WHAT = ["med", "qdiff_15_9_84_1"]
SLICES: List[Dict[str, Any]] = [
    dict(kind="map", z0=0.),
    dict(kind="map", z0=1.0),
    dict(kind="map", z0=2.0),
    dict(kind="map", z0=3.0),
    # dict(kind="ns", x0=0.0),
    # dict(kind="ew", y0=0.0),
]
ROI_AUTO = True              # limits from the sites
ROI_PAD_XY = 1.0             # [km]
ROI_ZLIM = [-1.0, 10.0]      # [km]
XLIM = None                  # [km], used if ROI_AUTO is False
YLIM = None
ZLIM = None
CMAP = "jet_r"
CLIM = [-0.5, 3.5]           # log10(Ohm.m), resistivity panels
# colour map and limits of the other keys; clim None = 1st..99th percentile
# of all ensembles together
STYLE: Dict[str, Dict[str, Any]] = {
    "err": dict(cmap="viridis", clim=[0.0, 1.0], label="std log10(rho)"),
    "mad": dict(cmap="viridis", clim=[0.0, 1.0], label="MAD log10(rho)"),
}
# blanking, e.g. "sens_median > -4." or "err < 0.5"; each ensemble is blanked
# by its own values (not the sens_* / simrc_* panels). None = off
ALPHA_SOURCE: Optional[str] = None
DISPLAY_COORDS = "utm"       # "model" | "utm" | "latlon"
PANEL_HEIGHT = 10.0          # [cm]
PLOT_SITES = True
SITE_MARKER = dict(marker="v", color="black", ms=5, zorder=10, label=None)

# --- boreholes ---------------------------------------------------------------
PLOT_BOREHOLES = True
# entries as MOD_BH of femtic_ens_plot_bh.py: name, x, y, z_top, z_bot, dz,
# what ("med", "avg", "sigma1", "sigma2", "heatmap", "ensemble", "best")
BOREHOLES: List[Dict[str, Any]] = [
    dict(name="SV 108", x=(6.053423, "latlon"), y=(45.92574, "latlon"),
         z_bot=2.0, dz=0.05, what=[ "med", "sigma1"], xlim=[1., 10000.],),
    dict(name="SV 109", x=(6.05340119, "latlon"), y=(45.940467, "latlon"),
         z_bot=2.0, dz=0.05, what=[ "med", "sigma1"], xlim=[1., 10000.],),
    dict(name="Epagny1996",
         x=(6.0883, "latlon"), y=(45.9383, "latlon"),
         # z_top="surface", 
         z_bot=3.0,
         dz=0.05,   # km: regular depth sampling (linear depth axis)
         what=[ "med", "sigma1"],   # add "sigma2" for the 2-sigma pair
         #alpha=0.4, 
         xlim=[1., 10000.],),
         #alpha=0.4, xlim=[10., 10000.],),
]
BH_XLIM = [1.0, 1.0e4]       # [Ohm.m], common to all ensembles
BH_PANEL_SIZE = [10.0, 14.0]  # width, height [cm]
BH_HEAT_BINS = 50
BH_HEAT_CMAP =  "plasma_r"
BH_HEAT_NORM = "fraction"    # comparable between ensembles of different size

# ===========================================================================
# end of user section
# ===========================================================================
_TAG = "femtic_ens_compare.py:"


def load_ensembles() -> List[Dict[str, Any]]:
    """Read every entry of ENSEMBLES: results dict, template, statistics."""
    if not 1 <= len(ENSEMBLES) <= 4:
        sys.exit(f"{_TAG} ENSEMBLES needs 1 to 4 entries, got {len(ENSEMBLES)}.")
    labels = [e["label"] for e in ENSEMBLES]
    if len(set(labels)) != len(labels):
        sys.exit(f"{_TAG} the labels of ENSEMBLES must differ: {labels}")
    out = []
    for entry in ENSEMBLES:
        try:
            res = fem.read_ensemble_results(
                entry["file"], entry.get("prefix"), out=False)
            tpl, _ = fem.resolve_results_template(
                res, entry.get("template"), ocean=OCEAN)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            sys.exit(f"{_TAG} {entry['label']}: {exc}")
        stat_map, value_keys = fem.ensemble_stat_map(res)
        print(f"{entry['label']}: {res['ens'].shape[0]} members, "
              f"{res['ens'].shape[1]} free regions")
        out.append(dict(label=entry["label"], res=res, tpl=tpl,
                        stat=stat_map, value_keys=value_keys))
    return out


def stat_key(ens: Dict[str, Any], name: str) -> Optional[str]:
    """Stored key of `name` in one ensemble (sens_* kinds resolved), or None."""
    res = ens["res"]
    if name == "best":
        return name
    key, _ = fem.resolve_sens_stat(
        name, ens["stat"], stored_kinds=res["sens_kinds"],
        stored_suffixes=res["sens_suffixes"], kind="auto")
    return key


def stat_vector(ens: Dict[str, Any], key: str) -> np.ndarray:
    """Values of one statistic over the free regions of one ensemble."""
    if key == "best":
        return np.asarray(ens["res"]["ens"][ens["res"]["best_index"]], float)
    return np.asarray(ens["stat"][key][0], float)


def blank_mask(ens: Dict[str, Any]) -> Optional[np.ndarray]:
    """True = shown, from ALPHA_SOURCE applied to this ensemble."""
    if not ALPHA_SOURCE:
        return None
    name, op, thr = fem.parse_alpha_source(ALPHA_SOURCE)
    key = stat_key(ens, name)
    if key is None:
        sys.exit(f"{_TAG} ALPHA_SOURCE: {name!r} is not in {ens['label']}.")
    alpha = fem.alpha_from_condition(
        stat_vector(ens, key), op, thr, "blank", 1.0)
    return alpha > 0.0


def common_style(name: str, vectors: List[np.ndarray],
                 is_value: bool) -> Dict[str, Any]:
    """Colour map, limits and label shared by all columns of one figure."""
    if is_value:
        style = dict(cmap=CMAP, clim=CLIM, label="log10(rho / Ohm.m)")
    else:
        style = dict(cmap="viridis", clim=None, label=name)
    style.update(STYLE.get(name, {}))
    if style["clim"] is None:
        allv = np.concatenate(vectors)
        allv = allv[np.isfinite(allv)]
        if not allv.size:
            sys.exit(f"{_TAG} {name}: no finite value.")
        lo, hi = np.percentile(allv, [1.0, 99.0])
        style["clim"] = [float(lo), float(hi if hi > lo else lo + 1.0)]
    return style


def plot_slices(ensembles, utm, site_xys, obs_only) -> None:
    """One figure per SLICE_WHAT entry: rows = slices, columns = ensembles."""
    utm_e, utm_n, utm_lat, utm_lon, zone, north = utm
    xlim, ylim, zlim = XLIM, YLIM, ZLIM
    if ROI_AUTO and site_xys:
        sx = np.array([s[1] for s in site_xys]) / 1000.0
        sy = np.array([s[2] for s in site_xys]) / 1000.0
        xlim = [sx.min() - ROI_PAD_XY, sx.max() + ROI_PAD_XY]
        ylim = [sy.min() - ROI_PAD_XY, sy.max() + ROI_PAD_XY]
        zlim = list(ROI_ZLIM)

    others = [s for s in SLICES if s.get("kind") != "plane"]
    others_res = iter(fem.resolve_slice_positions(
        fem.slices_km_to_m(others), zone, north, utm_e, utm_n,
        utm_lat, utm_lon, verbose=False) if others else [])
    slices = [
        fem.plane_spec_km_to_m(s, xlim, ylim, zone=zone, northern=north,
                               origin_E=utm_e, origin_N=utm_n)
        if s.get("kind") == "plane" else next(others_res)
        for s in SLICES]

    for name in SLICE_WHAT:
        keys = [stat_key(e, name) for e in ensembles]
        lacking = [e["label"] for e, k in zip(ensembles, keys) if k is None]
        if lacking:
            print(f"SLICES: {name!r} skipped, not in: {', '.join(lacking)}")
            continue
        vectors = [stat_vector(e, k) for e, k in zip(ensembles, keys)]
        if not name.startswith(("sens_", "simrc_")):
            for i, e in enumerate(ensembles):
                mask = blank_mask(e)
                if mask is not None:
                    vectors[i] = np.where(mask, vectors[i], np.nan)
        is_value = name == "best" or keys[0] in ensembles[0]["value_keys"]
        style = common_style(name, vectors, is_value)

        files = []
        for i, (e, vec) in enumerate(zip(ensembles, vectors)):
            path = os.path.join(
                OUT_DIR, f"resistivity_block_{OUT_NAME}_{name}_{i}.dat")
            # insert_model writes 10**v; NaN -> 0 -> cell not drawn
            fem.insert_model(
                template=e["tpl"],
                model=np.where(np.isfinite(vec), vec, -np.inf),
                model_file=path, ocean=OCEAN,
                air_rho=fem.STATS_AIR_RHO, ocean_rho=fem.STATS_OCEAN_RHO,
                out=False)
            files.append(path)

        panels, nrows, ncols = fviz.compare_panel_slices(
            slices, files, [e["label"] for e in ensembles])
        for fmt in PLOT_FORMATS:
            plot_file = os.path.join(OUT_DIR, f"{OUT_NAME}_{name}.{fmt}")
            fviz.plot_model_slices(
                model_file=files[0], mesh_file=MESH, slices=panels,
                nrows=nrows, ncols=ncols,
                cmap=style["cmap"], clim=style["clim"],
                cbar_label=style["label"], cbar_location="bottom",
                xlim=fem.lim_km_to_m(xlim, name="XLIM"),
                ylim=fem.lim_km_to_m(ylim, name="YLIM"),
                zlim=fem.lim_km_to_m(zlim, name="ZLIM"),
                ocean_value=fem.STATS_OCEAN_RHO,
                air_log10_thresh=fem.STATS_AIR_LOG10_THRESH,
                site_xys=site_xys if PLOT_SITES else None,
                obs_coords_only=obs_only, site_marker=SITE_MARKER,
                display_coords=DISPLAY_COORDS,
                utm_origin_e=utm_e, utm_origin_n=utm_n,
                utm_zone=zone, utm_northern=north,
                utm_to_latlon_fn=utl.utm_to_latlon_zn,
                latlon_to_model_fn=fem.latlon_to_model,
                depth_km=True, horiz_km=True,
                panel_height=PANEL_HEIGHT / 2.54,
                tick_fontsize=TICK_FONTSIZE, label_fontsize=LABEL_FONTSIZE,
                figure_title=name, plot_file=plot_file, dpi=DPI, out=False)
            print(f"  saved -> {plot_file}")


def plot_boreholes(ensembles, utm) -> None:
    """One figure: rows = boreholes, columns = ensembles."""
    utm_e, utm_n, _, _, zone, north = utm
    mesh = fem.BoreholeMesh(MESH)
    cs = fem.heat_scale_defaults(norm=BH_HEAT_NORM, cmap=BH_HEAT_CMAP)
    specs = fem.expand_site_templates(BOREHOLES, SITE_DAT, utm_e, out=True)

    groups = []
    for i, e in enumerate(ensembles):
        print(f"BOREHOLES: {e['label']}")
        res = e["res"]
        struct = fem._read_resistivity_block_struct(
            e["tpl"], ocean=OCEAN, out=False)
        sampled = fem.sample_boreholes(
            copy.deepcopy(specs), mesh=mesh, struct=struct, ens=res["ens"],
            stat_map=e["stat"], value_keys=e["value_keys"],
            best_i=res["best_index"], percentiles=res["prc_levels"],
            utm=(utm_e, utm_n, zone, north), cs=cs, ref_default=False,
            ocean_rho=OCEAN_RHO, display_coords=DISPLAY_COORDS,
            heat_bins=BH_HEAT_BINS, xlim=list(BH_XLIM))
        if not sampled["profiles"]:
            sys.exit(f"{_TAG} {e['label']}: no usable borehole.")
        groups.append((f"ens{i}", sampled["profiles"]))
        path = os.path.join(OUT_DIR, f"{OUT_NAME}_boreholes_{i}.npz")
        np.savez_compressed(path, label=e["label"], **sampled["npz"])
        print(f"  profiles saved -> {path}")

    # one heat-map colour scale for all columns
    heats = [fviz.heat_display(p["heat"], cs, p["heat_edges"], p.get("n_ens"))
             for _, profiles in groups for p in profiles
             if p.get("heat") is not None]
    norm, extend = fviz.heat_norm(heats, cs) if heats else (None, "neither")

    opts = fviz.BoreholeFigureOptions(
        xlim=list(BH_XLIM), ncols=1, panel_size=BH_PANEL_SIZE,
        share_depth=True, heat_cbar_location="bottom",
        depth_km=True, tick_fontsize=TICK_FONTSIZE,
        label_fontsize=LABEL_FONTSIZE, title_fontsize=LABEL_FONTSIZE + 2,
        dpi=DPI, formats=PLOT_FORMATS, suptitle=None, tag_sources=True,
        source_labels={f"ens{i}": e["label"] for i, e in enumerate(ensembles)})
    fviz.plot_boreholes(
        groups, os.path.join(OUT_DIR, f"{OUT_NAME}_boreholes"),
        cs, norm, extend, opts)


def main() -> None:
    version, _ = versionstrg()
    print(utl.print_title(version=version, fname=__file__, out=False) + "\n")
    fem.MESH_SWAP_XY = bool(MESH_SWAP_XY)
    ensembles = load_ensembles()
    os.makedirs(OUT_DIR, exist_ok=True)

    (utm_e, utm_n, utm_lat, utm_lon, zone, north, site_xys,
     obs_only) = fem.resolve_origin_and_sites(
        site_dat=SITE_DAT, zone_override=UTM_ZONE_OVERRIDE,
        origin_method=ORIGIN_METHOD, plot_sites=True)
    utm = (utm_e, utm_n, utm_lat, utm_lon, zone, north)

    if PLOT_SLICES:
        plot_slices(ensembles, utm, site_xys, obs_only)
    if PLOT_BOREHOLES:
        plot_boreholes(ensembles, utm)
    utl.write_param_summary(__file__, out_dir=OUT_DIR)


if __name__ == "__main__":
    main()
