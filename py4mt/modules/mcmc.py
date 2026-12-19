#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mcmc.py
================

PyMC driver utilities for simplified anisotropic 1-D MT inversion.

This module is designed to be imported by script-style drivers such as
``mt_aniso1d_sampler.py`` and ``mt_aniso1d_plot.py``.

Compared to older prototypes that inverted full principal resistivities +
Euler angles, this version uses the *simplified* per-layer parameterization
implemented in :func:`aniso.aniso1d_impedance_sens_simple`:

- ``h_m``          (nl,) layer thicknesses in meters (last entry is basement; ignored)
- ``rho_max`` (nl,) maximum horizontal resistivity [Ohm·m]
- ``rho_min`` (nl,) minimum horizontal resistivity [Ohm·m]
- ``strike_deg``   (nl,) anisotropy strike in degrees

Per-layer flags (optional):

- ``is_iso`` (nl,) boolean: if True, enforce ``rho_max == rho_min`` (strike is irrelevant)
- ``is_fix`` (nl,) boolean: if True, keep this layer fixed at the starting model

Important modelling note
------------------------

Two likelihood implementations are available:

- **Robust black-box** (default): wraps the NumPy forward model with
  PyTensor ``wrap_py``. This is very stable, but **not differentiable**.
  Use ``DEMetropolisZ``/``Metropolis``.

- **Gradient-enabled** (optional): uses a custom PyTensor ``Op`` whose
  vector–Jacobian products are computed from the analytic impedance
  sensitivities returned by the forward model. This enables NUTS/HMC for
  **impedance** likelihoods and optionally **phase tensor** components (``use_pt=True``).

The deterministic inversion driver (``inverse.py``) always uses the analytic
sensitivities from the forward model.

Author: Volker Rath (DIAS)
Created with the help of ChatGPT (GPT-5 Thinking) on 2026-02-13 (UTC)
Gaussian prior option added with the help of Claude (Opus 4.6, Anthropic) on 2026-03-01 (UTC)
Matérn covariance kernels added with the help of Claude (Opus 4.6, Anthropic) on 2026-03-01 (UTC)

Changelog: mcmc_changelog.md
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Any, Mapping

import numpy as np


# -----------------------------------------------------------------------------
# Component label mapping
# -----------------------------------------------------------------------------
# Z and phase-tensor components are addressed by short labels (xx, xy, yx, yy).
# Keep this mapping at module scope so helpers like `_parse_comps` can be used
# throughout the module (packers, gradients, plotting utilities, ...).
_COMP_TO_IJ: Dict[str, Tuple[int, int]] = {
    "xx": (0, 0),
    "xy": (0, 1),
    "yx": (1, 0),
    "yy": (1, 1),
    # Common aliases (optional but handy)
    "zxx": (0, 0),
    "zxy": (0, 1),
    "zyx": (1, 0),
    "zyy": (1, 1),
    "pxx": (0, 0),
    "pxy": (0, 1),
    "pyx": (1, 0),
    "pyy": (1, 1),
}

"""
Author: Volker Rath (DIAS)
Copilot (version) and date
Gaussian prior option added with the help of Claude (Opus 4.6, Anthropic) on 2026-03-01 (UTC)
Matérn covariance kernels added with the help of Claude (Opus 4.6, Anthropic) on 2026-03-01 (UTC)
"""

def generate_mcmc_seed(n_bits: int = 64) -> int:
    """
    Generate a high‑entropy random seed suitable for MCMC initialisation.

    Parameters
    ----------
    n_bits : int
        Number of random bits. 64 is a good balance for reproducibility
        and entropy.

    Returns
    -------
    int
        A random integer seed.


    seed = generate_mcmc_seed()
    print(seed)
    """
    import secrets
    return secrets.randbits(n_bits)



# -----------------------------------------------------------------------------
# Site container helpers (flat vs. wrapped 'data_dict')
# -----------------------------------------------------------------------------

def _coerce_object_dict(obj, *, name: str = "data_dict") -> Dict:
    """Coerce *obj* to a plain Python dict.

    When loading NPZ files with ``allow_pickle=True``, nested dictionaries are
    often stored as 0-d object arrays / scalars. This helper unwraps those.
    """
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "item"):
        try:
            v = obj.item()
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    raise TypeError(
        f"{name} must be a dict (or a 0-d object container holding a dict). Got {type(obj)!r}."
    )


def _extract_site_data(site: Dict) -> Tuple[Dict, bool]:
    """Return ``(data, wrapped)`` from a site container.

    Supported site container styles
    -------------------------------
    1) **Flat**: the site dict directly contains keys like ``freq``, ``Z``, ...
    2) **Wrapped**: the site dict contains a nested dict under ``site['data_dict']``
       that holds those keys, alongside metadata keys like ``station``.

    The boolean return value indicates whether the data were wrapped.
    """
    if "data_dict" in site:
        dd = _coerce_object_dict(site["data_dict"], name="site['data_dict']")
        # Legacy wrapper style: drop wrapper and treat nested dict as the site.
        return dd, False
    return site, False

# Optional runtime dependencies (only needed when actually sampling / plotting)
try:  # pragma: no cover
    import arviz as az
except Exception:  # pragma: no cover
    az = None

try:  # pragma: no cover
    import pymc as pm
    import pytensor.tensor as pt
    from pytensor.compile.ops import wrap_py
    from pytensor.graph.op import Op
except Exception:  # pragma: no cover
    pm = None
    pt = None
    wrap_py = None
    Op = None


# Local forward model
from aniso import aniso1d_impedance_sens_simple


# -----------------------------------------------------------------------------
# Small filesystem helpers
# -----------------------------------------------------------------------------

def ensure_dir(path: str | os.PathLike) -> str:
    """Ensure a directory exists and return its string path."""
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p.as_posix()


def glob_inputs(pattern: str) -> List[str]:
    """Expand a glob pattern into a sorted list of matching files."""
    from glob import glob

    out = sorted(glob(pattern))
    return out


# -----------------------------------------------------------------------------
# Model I/O and normalization
# -----------------------------------------------------------------------------

def _as_1d(x: np.ndarray, name: str) -> np.ndarray:
    """Convert input to 1-D float array."""
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {x.shape}.")
    return x.astype(float, copy=False)


def model_from_direct(model: Dict) -> Dict[str, np.ndarray]:
    """Create a model dict from an in-script template.

    This is a shallow normalization step: arrays are copied to NumPy ndarrays.
    Use :func:`normalize_model` afterwards.

    Parameters
    ----------
    model : dict
        Model dict (possibly with Python lists).

    Returns
    -------
    dict
        New dict with NumPy arrays.
    """
    out: Dict[str, np.ndarray] = {}
    for k, v in model.items():
        if isinstance(v, (list, tuple)):
            out[k] = np.asarray(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            # keep scalars/strings
            out[k] = v
    return out


def normalize_model(model: Dict) -> Dict[str, np.ndarray]:
    """Normalize a model dict to the **strict** simplified parameterization.

    Accepted parameter domains (per layer)
    -------------------------------------
    - Resistivity domain: ``rho_min``, ``rho_max`` (Ohm·m), ``strike_deg``.
    - Conductivity domain: ``sigma_min``, ``sigma_max`` (S/m), ``strike_deg``.

    The returned dict always contains **both** rho and sigma fields so that
    sampling, deterministic inversion, and plotting can work independent of
    the chosen parametrization.

    Strictness
    ----------
    - Unit-suffixed keys are rejected (e.g. use ``rho_min`` not ``rho_min_<unit>``).
    - Legacy parameterizations (e.g. ``rop`` / Euler angles) are rejected.

    Returns
    -------
    dict
        A *new* dict with consistent numpy arrays.
    """
    if "h_m" not in model:
        raise KeyError("Model must contain 'h_m'.")

    # Reject unit-suffixed keys early (prevents silent mixed conventions).
    for k in model.keys():
        kl = str(k).lower()
        if ("_ohmm" in kl) or ("_spm" in kl):
            raise KeyError(
                f"Unit-suffixed key '{k}' is not supported. "
                "Drop units from keys (e.g., use 'rho_min' not 'rho_min_<unit>')."
            )

    # Reject legacy parameterizations early.
    for k in ("rop", "ustr_deg", "udip_deg", "usla_deg"):
        if k in model:
            raise KeyError(
                f"Legacy parameterization key '{k}' is not supported. "
                "Use (rho_min,rho_max,strike_deg) or (sigma_min,sigma_max,strike_deg)."
            )

    h_m = np.asarray(model["h_m"], dtype=float).ravel()
    nl = int(h_m.size)

    out: Dict[str, np.ndarray] = {"h_m": h_m}

    # Flags (optional)
    is_iso = np.asarray(model.get("is_iso", np.zeros(nl, dtype=bool)), dtype=bool).ravel()
    is_fix = np.asarray(model.get("is_fix", np.zeros(nl, dtype=bool)), dtype=bool).ravel()
    if is_iso.size != nl or is_fix.size != nl:
        raise ValueError("is_iso and is_fix must have the same length as h_m.")
    out["is_iso"] = is_iso
    out["is_fix"] = is_fix

    tiny = np.finfo(float).tiny

    def _as_1d_len(x, *, name: str) -> np.ndarray:
        a = np.asarray(x)
        if a.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {a.shape}.")
        if a.size != nl:
            raise ValueError(f"{name} must have length nl={nl}, got {a.size}.")
        return a.astype(float, copy=False)

    def _pick(keys: Sequence[str]) -> Optional[str]:
        for kk in keys:
            if kk in model:
                return kk
        return None

    if ("rho_min" in model) and ("rho_max" in model):
        rho_min = _as_1d_len(model["rho_min"], name="rho_min")
        rho_max = _as_1d_len(model["rho_max"], name="rho_max")
        strike = _as_1d_len(model.get("strike_deg", np.zeros(nl)), name="strike_deg")

        rho_min = np.maximum(rho_min, tiny)
        rho_max = np.maximum(rho_max, tiny)

        # enforce ordering
        rlo = np.minimum(rho_min, rho_max)
        rhi = np.maximum(rho_min, rho_max)
        rho_min, rho_max = rlo, rhi

        # isotropic layers: rho_max == rho_min
        rho_max = np.where(is_iso, rho_min, rho_max)

        sigma_min = 1.0 / rho_max
        sigma_max = 1.0 / rho_min

    elif (_pick(("sigma_min", "sig_min")) is not None) and (_pick(("sigma_max", "sig_max")) is not None):
        kmin = _pick(("sigma_min", "sig_min"))
        kmax = _pick(("sigma_max", "sig_max"))
        assert kmin is not None and kmax is not None

        sigma_min = _as_1d_len(model[kmin], name=str(kmin))
        sigma_max = _as_1d_len(model[kmax], name=str(kmax))
        strike = _as_1d_len(model.get("strike_deg", np.zeros(nl)), name="strike_deg")

        sigma_min = np.maximum(sigma_min, tiny)
        sigma_max = np.maximum(sigma_max, tiny)

        # enforce ordering
        slo = np.minimum(sigma_min, sigma_max)
        shi = np.maximum(sigma_min, sigma_max)
        sigma_min, sigma_max = slo, shi

        # isotropic layers: sigma_min == sigma_max
        sigma_min = np.where(is_iso, sigma_max, sigma_min)

        # Map to resistivities used by the forward model:
        # rho_min corresponds to max conductivity; rho_max to min conductivity.
        rho_min = 1.0 / sigma_max
        rho_max = 1.0 / sigma_min

    else:
        raise KeyError(
            "Model must contain either (rho_min,rho_max) or (sigma_min,sigma_max). "
            "Optional: strike_deg, is_iso, is_fix."
        )

    out["rho_min"] = np.asarray(rho_min, dtype=float)
    out["rho_max"] = np.asarray(rho_max, dtype=float)
    out["sigma_min"] = np.asarray(sigma_min, dtype=float)
    out["sigma_max"] = np.asarray(sigma_max, dtype=float)
    out["strike_deg"] = np.asarray(strike, dtype=float)

    if "prior_name" in model:
        out["prior_name"] = np.asarray(model["prior_name"])  # type: ignore

    return out
def save_model_npz(model: Dict, path: str | os.PathLike) -> None:
    """Save a model dict to an NPZ file."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    m = normalize_model(model)

    np.savez(
        p.as_posix(),
        h_m=m["h_m"],
        rho_min=m["rho_min"],
        rho_max=m["rho_max"],
        sigma_min=m["sigma_min"],
        sigma_max=m["sigma_max"],
        strike_deg=m["strike_deg"],
        is_iso=m["is_iso"],
        is_fix=m["is_fix"],
        prior_name=str(m.get("prior_name", "")),
    )


def load_model_npz(path: str | os.PathLike) -> Dict[str, np.ndarray]:
    """Load a model dict from an NPZ file."""
    p = Path(path).expanduser().resolve()
    with np.load(p.as_posix(), allow_pickle=True) as npz:
        model = {k: npz[k] for k in npz.files}
    return normalize_model(model)


# -----------------------------------------------------------------------------
# Site I/O
# -----------------------------------------------------------------------------

def load_site(path: str | os.PathLike) -> Dict:
    """Load one MT site from an ``.edi`` or ``.npz`` file.

    The exact file format is delegated to the user's `data_proc` module when
    reading EDI.

    The returned dict is expected to contain at least:

    - ``station`` (str)
    - ``freq`` (n,) in Hz
    - ``Z`` (n,2,2) complex
    - optionally ``Z_err`` (n,2,2)
    - optionally ``P`` and ``P_err`` for phase tensor

    Parameters
    ----------
    path : str or PathLike
        Input file.

    Returns
    -------
    dict
        Site dictionary.
    """
    p = Path(path).expanduser().resolve()
    ext = p.suffix.lower()

    if ext == ".npz":
        with np.load(p.as_posix(), allow_pickle=True) as npz:
            site = {k: npz[k] for k in npz.files}
        # Prefer nested data_dict if present; drop any outer wrapper keys.
        if 'data_dict' in site:
            site = _coerce_object_dict(site['data_dict'], name="npz['data_dict']")
        if 'station' not in site:
            site['station'] = p.stem
        return site

    if ext == ".edi":
        import data_proc  # provided by the user's code base

        site = data_proc.load_edi(p.as_posix())
        if "station" not in site:
            site["station"] = p.stem
        return site

    raise ValueError(f"Unsupported site format: {p}")


def _call_compute_pt(Z: np.ndarray, Z_err: Optional[np.ndarray], nsim: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute phase tensor via the user's `data_proc.compute_pt` if possible."""
    import data_proc

    fn = getattr(data_proc, "compute_pt", None)
    if fn is None:
        raise ImportError("data_proc.compute_pt not found.")

    # Try a few common calling conventions.
    try:
        P, P_err = fn(Z, Z_err, nsim=nsim)
        return P, P_err
    except TypeError:
        pass
    try:
        P, P_err = fn(Z, nsim=nsim)
        return P, P_err
    except TypeError:
        pass
    P, P_err = fn(Z)
    return P, P_err


def _store_site_data(site: Dict, data: Dict, wrapped: bool) -> Dict:
    """Return the updated site dict.

    Wrapper-style containers are no longer used. This helper always returns the
    plain site data dict.
    """
    return data


def _bootstrap_P_err_from_Z_err(
    Z: np.ndarray,
    Z_err: np.ndarray,
    *,
    nsim: int = 200,
    random_state: int | None = 0,
) -> np.ndarray:
    """Approximate P_err by Monte Carlo propagation from Z_err.

    Assumes independent Gaussian errors for Re/Im parts of each Z entry.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    Z_err = np.asarray(Z_err, dtype=float)
    if Z_err.shape != Z.shape:
        raise ValueError("Z_err must have the same shape as Z.")

    rng = np.random.default_rng(None if random_state is None else int(random_state))
    nsim = int(nsim)
    Ps = np.empty((nsim, *Z.shape), dtype=float)
    for k in range(nsim):
        nre = rng.standard_normal(Z.shape)
        nim = rng.standard_normal(Z.shape)
        Zs = Z + (nre + 1j * nim) * Z_err
        Ps[k] = phase_tensor_from_Z(Zs, reg=0.0)
    return Ps.std(axis=0, ddof=1)


def ensure_phase_tensor(site: Dict, nsim: int = 200, *, overwrite: bool = True) -> Dict:
    """Ensure that a site contains phase tensor ``P`` (and optionally ``P_err``).

    Accepts both flat site dicts and wrapped dicts with a nested ``data_dict``.

    This function **always recomputes** ``P`` from the observed impedance using

        ``P = inv(Re(Z)) @ Im(Z)``

    If ``P_err`` is missing and ``Z_err`` is present, an approximate ``P_err``
    is computed by Monte-Carlo propagation.

    Parameters
    ----------
    site : dict
        Site container (flat or wrapped).
    nsim : int
        Monte-Carlo sample count used for the optional ``P_err`` estimate.
    overwrite : bool
        If True, overwrite existing ``P`` (and ``P_err`` when estimated).

    Returns
    -------
    dict
        Updated site container (same style as input).
    """
    data, wrapped = _extract_site_data(site)
    if "Z" not in data:
        raise KeyError("site must contain 'Z' (in the flat dict or in site['data_dict']) to compute 'P'.")

    data2 = dict(data)
    Z = np.asarray(data2["Z"], dtype=np.complex128)

    if overwrite or ("P" not in data2):
        data2["P"] = phase_tensor_from_Z(Z, reg=0.0)

    if ("Z_err" in data2) and (overwrite or ("P_err" not in data2)):
        try:
            data2["P_err"] = _bootstrap_P_err_from_Z_err(Z, np.asarray(data2["Z_err"]), nsim=int(nsim))
        except Exception:
            # best-effort; keep going without P_err
            pass

    return _store_site_data(site, data2, wrapped)


def _parse_comps(comps: Sequence[str]) -> List[Tuple[int, int]]:
    """Parse component labels into (i,j) indices."""
    out: List[Tuple[int, int]] = []
    for c in comps:
        cc = str(c).strip().lower()
        if cc not in _COMP_TO_IJ:
            raise ValueError(f"Unknown component label: {c}")
        out.append(_COMP_TO_IJ[cc])
    return out


def pack_Z_vector(
    Z: np.ndarray,
    comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
) -> np.ndarray:
    """Pack complex impedance tensor Z into a real-valued data vector.

    The packed vector is ordered by period/frequency, then by component,
    and stores **Re** and **Im** parts consecutively.

    Parameters
    ----------
    Z : ndarray, shape (n,2,2)
        Complex impedance tensor.
    comps : sequence of str
        Component labels among {xx,xy,yx,yy}.

    Returns
    -------
    ndarray, shape (n * ncomp * 2,)
        Real-valued data vector.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.ndim != 3 or Z.shape[1:] != (2, 2):
        raise ValueError("Z must have shape (n,2,2).")

    ij = _parse_comps(comps)
    n = Z.shape[0]
    ncomp = len(ij)

    out = np.empty(n * ncomp * 2, dtype=float)
    k = 0
    for ip in range(n):
        for (i, j) in ij:
            out[k] = float(np.real(Z[ip, i, j])); k += 1
            out[k] = float(np.imag(Z[ip, i, j])); k += 1
    return out


def pack_Z_sigma(
    Z_err: np.ndarray,
    comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
    *,
    sigma_floor: float = 0.0,
) -> np.ndarray:
    """Pack impedance uncertainties into a sigma vector matching :func:`pack_Z_vector`.

    Parameters
    ----------
    Z_err : ndarray, shape (n,2,2)
        Error estimate per Z entry. May be real or complex; magnitudes are used.
    comps : sequence of str
        Component labels.
    sigma_floor : float
        Minimum sigma added in quadrature.

    Returns
    -------
    ndarray
        Sigma vector.
    """
    Z_err = np.asarray(Z_err)
    if Z_err.ndim != 3 or Z_err.shape[1:] != (2, 2):
        raise ValueError("Z_err must have shape (n,2,2).")

    ij = _parse_comps(comps)
    n = Z_err.shape[0]
    ncomp = len(ij)

    out = np.empty(n * ncomp * 2, dtype=float)
    k = 0
    for ip in range(n):
        for (i, j) in ij:
            s = float(np.abs(Z_err[ip, i, j]))
            s = float(np.sqrt(s * s + sigma_floor * sigma_floor))
            out[k] = s; k += 1
            out[k] = s; k += 1
    return out


def pack_P_vector(
    P: np.ndarray,
    comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
) -> np.ndarray:
    """Pack phase tensor components into a real-valued data vector."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 3 or P.shape[1:] != (2, 2):
        raise ValueError("P must have shape (n,2,2).")

    ij = _parse_comps(comps)
    n = P.shape[0]
    out = np.empty(n * len(ij), dtype=float)
    k = 0
    for ip in range(n):
        for (i, j) in ij:
            out[k] = float(P[ip, i, j]); k += 1
    return out


def pack_P_sigma(
    P_err: np.ndarray,
    comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
    *,
    sigma_floor: float = 0.0,
) -> np.ndarray:
    """Pack phase tensor uncertainties into a sigma vector."""
    P_err = np.asarray(P_err, dtype=float)
    if P_err.ndim != 3 or P_err.shape[1:] != (2, 2):
        raise ValueError("P_err must have shape (n,2,2).")

    ij = _parse_comps(comps)
    n = P_err.shape[0]
    out = np.empty(n * len(ij), dtype=float)
    k = 0
    for ip in range(n):
        for (i, j) in ij:
            s = float(abs(P_err[ip, i, j]))
            out[k] = float(np.sqrt(s * s + sigma_floor * sigma_floor)); k += 1
    return out




# -----------------------------------------------------------------------------
# Gradient-enabled forward operator (for NUTS/HMC)
# -----------------------------------------------------------------------------

def _pack_Z_derivs_by_layer(dZ: np.ndarray, comps: Sequence[str]) -> np.ndarray:
    """Pack per-layer impedance derivatives into a matrix.

    Parameters
    ----------
    dZ : ndarray, shape (nper, nl, 2, 2)
        Complex impedance derivatives w.r.t. one per-layer parameter.
    comps : sequence of str
        Components among {xx,xy,yx,yy}.

    Returns
    -------
    ndarray, shape (nl, nper * ncomp * 2)
        Matrix whose row ``l`` is the packed derivative vector for layer ``l``,
        in the same ordering as :func:`pack_Z_vector`.
    """
    dZ = np.asarray(dZ, dtype=np.complex128)
    if dZ.ndim != 4 or dZ.shape[2:] != (2, 2):
        raise ValueError("dZ must have shape (nper,nl,2,2).")
    ij = _parse_comps(comps)
    nper, nl = dZ.shape[0], dZ.shape[1]
    ncomp = len(ij)

    out = np.empty((nl, nper * ncomp * 2), dtype=float)
    k = 0
    for ip in range(nper):
        for (i, j) in ij:
            out[:, k] = np.real(dZ[ip, :, i, j]); k += 1
            out[:, k] = np.imag(dZ[ip, :, i, j]); k += 1
    return out




def _pack_P_derivs_by_layer(dP: np.ndarray, comps: Sequence[str]) -> np.ndarray:
    """Pack per-layer phase tensor derivatives into a matrix.

    Parameters
    ----------
    dP : ndarray, shape (nper, nl, 2, 2)
        Phase tensor derivatives w.r.t. one per-layer parameter.
    comps : sequence of str
        Components among {xx,xy,yx,yy}.

    Returns
    -------
    ndarray, shape (nl, nper * ncomp)
        Matrix whose row ``l`` is the packed derivative vector for layer ``l``,
        in the same ordering as :func:`pack_P_vector`.
    """
    dP = np.asarray(dP, dtype=float)
    if dP.ndim != 4 or dP.shape[2:] != (2, 2):
        raise ValueError("dP must have shape (nper,nl,2,2).")
    ij = _parse_comps(comps)
    nper, nl = dP.shape[0], dP.shape[1]
    out = np.empty((nl, nper * len(ij)), dtype=float)
    k = 0
    for ip in range(nper):
        for (i, j) in ij:
            out[:, k] = dP[ip, :, i, j]; k += 1
    return out


def _pt_solve_reg(A: np.ndarray, B: np.ndarray, reg: float) -> np.ndarray:
    """Solve A X = B with optional small diagonal regularization.

    The regularization uses a scale based on the infinity-norm of A:

        A_reg = A + (reg * max(1, ||A||_inf)) * I

    Parameters
    ----------
    A : ndarray, shape (2,2)
        System matrix.
    B : ndarray, shape (2,2)
        Right-hand side.
    reg : float
        Relative regularization level.

    Returns
    -------
    ndarray, shape (2,2)
        Solution X.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if reg > 0.0:
        scale = float(max(1.0, np.linalg.norm(A, ord=np.inf)))
        A = A + (reg * scale) * np.eye(2, dtype=float)
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        return np.linalg.lstsq(A, B, rcond=None)[0]


def phase_tensor_from_Z(
    Z: np.ndarray,
    *,
    reg: float = 0.0,
) -> np.ndarray:
    """Compute phase tensor **P = inv(Re(Z)) @ Im(Z)**.

    This project now uses a single, fixed convention:

        X = Re(Z),  Y = Im(Z),   P = X^{-1} Y

    Parameters
    ----------
    Z : ndarray, shape (n,2,2)
        Complex impedance tensor.
    reg : float
        Relative diagonal regularization for the inversion (useful for NUTS/HMC
        stability when Re(Z) becomes ill-conditioned).

    Returns
    -------
    ndarray, shape (n,2,2)
        Real phase tensor.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.ndim != 3 or Z.shape[1:] != (2, 2):
        raise ValueError("Z must have shape (n,2,2).")

    n = Z.shape[0]
    P = np.empty((n, 2, 2), dtype=float)
    for k in range(n):
        X = Z[k].real
        Y = Z[k].imag
        P[k] = _pt_solve_reg(X, Y, reg)
    return P


def phase_tensor_dP_from_dZ(
    Z: np.ndarray,
    dZ: np.ndarray,
    *,
    reg: float = 0.0,
    P: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute phase tensor derivatives dP from impedance derivatives dZ.

    For the fixed convention **P = X^{-1} Y** with X=Re(Z), Y=Im(Z):

        dP = X^{-1} ( dY - dX P )

    Parameters
    ----------
    Z : ndarray, shape (nper,2,2)
        Impedance tensor.
    dZ : ndarray, shape (nper,nl,2,2)
        Impedance derivatives for one per-layer parameter.
    reg : float
        Relative diagonal regularization for the inversion.
    P : ndarray, optional
        If provided, uses this phase tensor instead of recomputing it.

    Returns
    -------
    ndarray, shape (nper,nl,2,2)
        Phase tensor derivatives.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    dZ = np.asarray(dZ, dtype=np.complex128)
    if Z.ndim != 3 or Z.shape[1:] != (2, 2):
        raise ValueError("Z must have shape (nper,2,2).")
    if dZ.ndim != 4 or dZ.shape[0] != Z.shape[0] or dZ.shape[2:] != (2, 2):
        raise ValueError("dZ must have shape (nper,nl,2,2) matching Z.")

    nper, nl = dZ.shape[0], dZ.shape[1]
    if P is None:
        P = phase_tensor_from_Z(Z, reg=reg)
    else:
        P = np.asarray(P, dtype=float)

    dP = np.empty((nper, nl, 2, 2), dtype=float)
    for ip in range(nper):
        X = Z[ip].real
        for l in range(nl):
            dX = dZ[ip, l].real
            dY = dZ[ip, l].imag
            rhs = dY - dX @ P[ip]
            dP[ip, l] = _pt_solve_reg(X, rhs, reg)
    return dP


class _ForwardPackedOp(Op):  # pragma: no cover (depends on pytensor runtime)
    """PyTensor Op: forward prediction y_pred = f(h, rho_max, rho_min, strike).

    This Op is differentiable because its :meth:`grad` returns a companion Op
    that computes vector–Jacobian products using the analytic impedance
    sensitivities from :func:`aniso.aniso1d_impedance_sens_simple`.

    The Op returns a *real* vector:

    - impedance contributions are stacked as Re/Im pairs (see :func:`pack_Z_vector`)
    - if ``use_pt=True`` an additional block contains phase tensor components
      (see :func:`pack_P_vector`)

    Phase tensor convention
    -----------------------
    This code always uses **P = inv(Re(Z)) @ Im(Z)**. The phase tensor is
    recomputed from Z for every likelihood evaluation to keep conventions and
    gradients consistent.

    Notes
    -----
    PT gradients can become numerically unstable if the inverted matrix
    (Re(Z) or Im(Z), depending on definition) approaches singularity. A small
    diagonal regularization ``pt_reg`` can help NUTS/HMC explore the posterior
    more robustly.
    """

    itypes = None  # set in __init__
    otypes = None  # set in __init__

    def __init__(
        self,
        *,
        periods_s: np.ndarray,
        z_comps: Sequence[str],
        use_pt: bool,
        pt_comps: Sequence[str],
        pt_reg: float,
        dh_rel: float,
    ):
        if pt is None or Op is None:
            raise ImportError("PyTensor not available.")
        self.periods_s = np.asarray(periods_s, dtype=float).ravel()
        self.z_comps = tuple(z_comps)
        self.use_pt = bool(use_pt)
        self.pt_comps = tuple(pt_comps)
        self.pt_reg = float(pt_reg)
        self.dh_rel = float(dh_rel)

        # Types: four dvector inputs, one dvector output
        self.itypes = [pt.dvector, pt.dvector, pt.dvector, pt.dvector]
        self.otypes = [pt.dvector]

        # Shared cache for forward + vjp
        self._cache = {"x": None, "y": None, "sens": None}

        self._vjp_op = _ForwardPackedVJPOp(
            periods_s=self.periods_s,
            z_comps=self.z_comps,
            use_pt=self.use_pt,
            pt_comps=self.pt_comps,
            pt_reg=self.pt_reg,
            dh_rel=self.dh_rel,
            cache=self._cache,
        )

    def perform(self, node, inputs, outputs):
        h_m_v, rho_max_v, rho_min_v, strike_v = inputs
        fres = aniso1d_impedance_sens_simple(
            periods_s=self.periods_s,
            h_m=np.asarray(h_m_v, dtype=float),
            rho_max=np.asarray(rho_max_v, dtype=float),
            rho_min=np.asarray(rho_min_v, dtype=float),
            strike_deg=np.asarray(strike_v, dtype=float),
            compute_sens=False,
            dh_rel=self.dh_rel,
        )
        Zp = np.asarray(fres["Z"], dtype=np.complex128)
        y_parts = [pack_Z_vector(Zp, comps=self.z_comps).astype(float)]

        if self.use_pt:
            Pp = phase_tensor_from_Z(Zp, reg=self.pt_reg)
            y_parts.append(pack_P_vector(Pp, comps=self.pt_comps).astype(float))

        ypred = np.concatenate(y_parts).astype(float)
        outputs[0][0] = ypred

        # Update cache (no sensitivities here)
        self._cache["x"] = (
            np.asarray(h_m_v, dtype=float).copy(),
            np.asarray(rho_max_v, dtype=float).copy(),
            np.asarray(rho_min_v, dtype=float).copy(),
            np.asarray(strike_v, dtype=float).copy(),
        )
        self._cache["y"] = ypred
        self._cache["sens"] = None

    def grad(self, inputs, g_outputs):
        (g_y,) = g_outputs
        gh, grmax, grmin, gstrike = self._vjp_op(*inputs, g_y)
        return [gh, grmax, grmin, gstrike]


class _ForwardPackedVJPOp(Op):  # pragma: no cover (depends on pytensor runtime)
    """Companion Op computing vector–Jacobian products for _ForwardPackedOp."""

    itypes = None
    otypes = None

    def __init__(
        self,
        *,
        periods_s: np.ndarray,
        z_comps: Sequence[str],
        use_pt: bool,
        pt_comps: Sequence[str],
        pt_reg: float,
        dh_rel: float,
        cache: Optional[Dict] = None,
    ):
        if pt is None or Op is None:
            raise ImportError("PyTensor not available.")
        self.periods_s = np.asarray(periods_s, dtype=float).ravel()
        self.z_comps = tuple(z_comps)
        self.use_pt = bool(use_pt)
        self.pt_comps = tuple(pt_comps)
        self.pt_reg = float(pt_reg)
        self.dh_rel = float(dh_rel)
        self.cache = cache

        # inputs: h, rho_max, rho_min, strike, g_y
        self.itypes = [pt.dvector, pt.dvector, pt.dvector, pt.dvector, pt.dvector]
        # outputs: gradients for each of the 4 vector inputs
        self.otypes = [pt.dvector, pt.dvector, pt.dvector, pt.dvector]

    def perform(self, node, inputs, outputs):
        h_m_v, rho_max_v, rho_min_v, strike_v, g_y = inputs
        g_y = np.asarray(g_y, dtype=float).ravel()

        # Reuse sensitivities if cached and inputs match exactly
        fres = None
        if self.cache is not None and self.cache.get("sens", None) is not None and self.cache.get("x", None) is not None:
            x0 = self.cache["x"]
            if (
                np.array_equal(x0[0], h_m_v)
                and np.array_equal(x0[1], rho_max_v)
                and np.array_equal(x0[2], rho_min_v)
                and np.array_equal(x0[3], strike_v)
            ):
                fres = self.cache["sens"]

        if fres is None:
            fres = aniso1d_impedance_sens_simple(
                periods_s=self.periods_s,
                h_m=np.asarray(h_m_v, dtype=float),
                rho_max=np.asarray(rho_max_v, dtype=float),
                rho_min=np.asarray(rho_min_v, dtype=float),
                strike_deg=np.asarray(strike_v, dtype=float),
                compute_sens=True,
                dh_rel=self.dh_rel,
            )
            if self.cache is not None:
                self.cache["sens"] = fres
                self.cache["x"] = (
                    np.asarray(h_m_v, dtype=float).copy(),
                    np.asarray(rho_max_v, dtype=float).copy(),
                    np.asarray(rho_min_v, dtype=float).copy(),
                    np.asarray(strike_v, dtype=float).copy(),
                )

        Z = np.asarray(fres["Z"], dtype=np.complex128)
        dZ_dh = np.asarray(fres["dZ_dh_m"], dtype=np.complex128)           # (nper,nl,2,2)
        dZ_drmax = np.asarray(fres["dZ_drho_max"], dtype=np.complex128)    # (nper,nl,2,2)
        dZ_drmin = np.asarray(fres["dZ_drho_min"], dtype=np.complex128)    # (nper,nl,2,2)
        dZ_dstr = np.asarray(fres["dZ_dstrike_deg"], dtype=np.complex128)  # (nper,nl,2,2)

        A_h = _pack_Z_derivs_by_layer(dZ_dh, comps=self.z_comps)
        A_rmax = _pack_Z_derivs_by_layer(dZ_drmax, comps=self.z_comps)
        A_rmin = _pack_Z_derivs_by_layer(dZ_drmin, comps=self.z_comps)
        A_str = _pack_Z_derivs_by_layer(dZ_dstr, comps=self.z_comps)

        # Split upstream gradient into Z / PT blocks
        nper = int(self.periods_s.size)
        nZ = nper * len(_parse_comps(self.z_comps)) * 2
        gZ = g_y[:nZ]

        gh = A_h @ gZ
        grmax = A_rmax @ gZ
        grmin = A_rmin @ gZ
        gstr = A_str @ gZ

        if self.use_pt:
            gP = g_y[nZ:]
            # Compute P and dP/dparam from Z and dZ/dparam
            P = phase_tensor_from_Z(Z, reg=self.pt_reg)

            dP_dh = phase_tensor_dP_from_dZ(Z, dZ_dh, reg=self.pt_reg, P=P)
            dP_drmax = phase_tensor_dP_from_dZ(Z, dZ_drmax, reg=self.pt_reg, P=P)
            dP_drmin = phase_tensor_dP_from_dZ(Z, dZ_drmin, reg=self.pt_reg, P=P)
            dP_dstr = phase_tensor_dP_from_dZ(Z, dZ_dstr, reg=self.pt_reg, P=P)

            B_h = _pack_P_derivs_by_layer(dP_dh, comps=self.pt_comps)
            B_rmax = _pack_P_derivs_by_layer(dP_drmax, comps=self.pt_comps)
            B_rmin = _pack_P_derivs_by_layer(dP_drmin, comps=self.pt_comps)
            B_str = _pack_P_derivs_by_layer(dP_dstr, comps=self.pt_comps)

            gh = gh + (B_h @ gP)
            grmax = grmax + (B_rmax @ gP)
            grmin = grmin + (B_rmin @ gP)
            gstr = gstr + (B_str @ gP)

        outputs[0][0] = np.asarray(gh, dtype=float)
        outputs[1][0] = np.asarray(grmax, dtype=float)
        outputs[2][0] = np.asarray(grmin, dtype=float)
        outputs[3][0] = np.asarray(gstr, dtype=float)

# -----------------------------------------------------------------------------
# Gaussian prior helpers
# -----------------------------------------------------------------------------

def _index_distance_matrix(nl: int) -> np.ndarray:
    """Return the (nl, nl) matrix of absolute index differences |i - j|.

    This is used as the "distance" between layers when building
    geostatistically motivated correlation structures for the Gaussian
    prior.  Layer indices run 0 … nl-1, so the maximum distance is nl-1.

    Parameters
    ----------
    nl : int
        Number of layers.

    Returns
    -------
    ndarray, shape (nl, nl)
        ``D[i, j] = |i - j|``.
    """
    idx = np.arange(nl, dtype=float)
    return np.abs(idx[:, None] - idx[None, :])


def exponential_corr(nl: int, corr_length: float) -> np.ndarray:
    """Exponential (Matérn-½) correlation matrix based on layer-index distance.

    .. math::

        R_{ij} = \\exp\\!\\bigl(-|i-j| \\,/\\, L\\bigr)

    Parameters
    ----------
    nl : int
        Number of layers.
    corr_length : float
        Correlation length *in layer-index units*.  A value of 1.0 means that
        adjacent layers have correlation exp(-1) ≈ 0.37.  Larger values yield
        smoother (more correlated) models; in the limit L → ∞ the matrix
        approaches the all-ones matrix (perfect correlation).

    Returns
    -------
    ndarray, shape (nl, nl)
        Symmetric positive-definite correlation matrix with unit diagonal.

    Raises
    ------
    ValueError
        If ``corr_length <= 0``.
    """
    if corr_length <= 0.0:
        raise ValueError(f"corr_length must be > 0, got {corr_length}.")
    D = _index_distance_matrix(nl)
    return np.exp(-D / float(corr_length))


def gaussian_corr(nl: int, corr_length: float) -> np.ndarray:
    """Gaussian (squared-exponential) correlation matrix based on layer-index distance.

    .. math::

        R_{ij} = \\exp\\!\\bigl(-|i-j|^2 \\,/\\, (2\\,L^2)\\bigr)

    This is the infinitely smooth limit (ν → ∞) of the Matérn family.

    Parameters
    ----------
    nl : int
        Number of layers.
    corr_length : float
        Correlation length *in layer-index units*.  A value of 1.0 means that
        adjacent layers have correlation exp(-0.5) ≈ 0.61.  Larger values
        yield smoother models.

    Returns
    -------
    ndarray, shape (nl, nl)
        Symmetric positive-definite correlation matrix with unit diagonal.

    Raises
    ------
    ValueError
        If ``corr_length <= 0``.
    """
    if corr_length <= 0.0:
        raise ValueError(f"corr_length must be > 0, got {corr_length}.")
    D = _index_distance_matrix(nl)
    return np.exp(-D**2 / (2.0 * float(corr_length)**2))


def matern_corr(
    nl: int,
    corr_length: float,
    nu: float = 1.5,
) -> np.ndarray:
    """Matérn correlation matrix based on layer-index distance.

    .. math::

        R_{ij} = \\frac{2^{1-\\nu}}{\\Gamma(\\nu)}
                 \\Bigl(\\sqrt{2\\nu}\\,\\frac{|i-j|}{L}\\Bigr)^{\\nu}
                 K_{\\nu}\\!\\Bigl(\\sqrt{2\\nu}\\,\\frac{|i-j|}{L}\\Bigr)

    where *K*\\ :sub:`ν` is the modified Bessel function of the second kind.

    Closed-form expressions are used for the three most common half-integer
    orders, avoiding potential numerical issues with the general Bessel
    evaluation:

    - **ν = ½** (exponential):
      ``R = exp(−d/L)``
    - **ν = 3⁄2**:
      ``R = (1 + √3 d/L) exp(−√3 d/L)``
    - **ν = 5⁄2**:
      ``R = (1 + √5 d/L + 5 d²/(3 L²)) exp(−√5 d/L)``

    For arbitrary ν the general formula is evaluated via
    :func:`scipy.special.kv` and :func:`scipy.special.gamma`.

    Parameters
    ----------
    nl : int
        Number of layers.
    corr_length : float
        Correlation length *in layer-index units*.
    nu : float
        Smoothness parameter (ν > 0).  Controls the differentiability of
        the resulting random field:

        - ν = 0.5 – continuous but not differentiable (exponential)
        - ν = 1.5 – once differentiable (default; good general-purpose choice)
        - ν = 2.5 – twice differentiable (very smooth)
        - ν → ∞ – infinitely differentiable (squared-exponential / Gaussian)

    Returns
    -------
    ndarray, shape (nl, nl)
        Symmetric positive-definite correlation matrix with unit diagonal.

    Raises
    ------
    ValueError
        If ``corr_length <= 0`` or ``nu <= 0``.
    """
    if corr_length <= 0.0:
        raise ValueError(f"corr_length must be > 0, got {corr_length}.")
    if nu <= 0.0:
        raise ValueError(f"nu must be > 0, got {nu}.")

    L = float(corr_length)
    D = _index_distance_matrix(nl)

    # ---- Closed-form half-integer orders ------------------------------------
    if np.isclose(nu, 0.5):
        return np.exp(-D / L)

    if np.isclose(nu, 1.5):
        s3 = np.sqrt(3.0) * D / L
        return (1.0 + s3) * np.exp(-s3)

    if np.isclose(nu, 2.5):
        s5 = np.sqrt(5.0) * D / L
        return (1.0 + s5 + s5**2 / 3.0) * np.exp(-s5)

    # ---- General case (requires scipy) --------------------------------------
    try:
        from scipy.special import kv as bessel_kv, gamma as gamma_fn
    except ImportError as exc:
        raise ImportError(
            "scipy is required for Matérn kernels with arbitrary ν. "
            "Use nu=0.5, 1.5, or 2.5 for closed-form evaluation without scipy."
        ) from exc

    arg = np.sqrt(2.0 * nu) * D / L
    # Handle d = 0 separately (correlation = 1 by definition)
    R = np.ones_like(D, dtype=float)
    mask = D > 0.0
    a = arg[mask]
    prefactor = 2.0 ** (1.0 - nu) / gamma_fn(nu)
    R[mask] = prefactor * (a ** nu) * bessel_kv(nu, a)

    # Enforce exact unit diagonal and symmetry (may drift due to float ops)
    np.fill_diagonal(R, 1.0)
    R = 0.5 * (R + R.T)
    return R


def block_corr_matrix(
    nl: int,
    corr_within: np.ndarray | str = "identity",
    *,
    corr_length: float = 1.0,
    nu: float = 1.5,
    cross_corr: float = 0.0,
) -> np.ndarray:
    """Assemble a (3*nl, 3*nl) block-structured correlation matrix.

    The three parameter blocks are
    ``[log10_rho_min, log10_rho_max, strike_deg]``, each of size ``nl``.

    Within each block the layers are correlated according to
    ``corr_within``; between blocks an optional uniform cross-correlation
    ``cross_corr`` is applied.

    Parameters
    ----------
    nl : int
        Number of layers.
    corr_within : ndarray (nl, nl) or str
        Intra-block correlation structure.  Accepted strings:

        - ``"identity"`` – no inter-layer correlation (default).
        - ``"exponential"`` – :func:`exponential_corr` with ``corr_length``
          (equivalent to Matérn ν = ½).
        - ``"gaussian"`` – :func:`gaussian_corr` with ``corr_length``
          (equivalent to Matérn ν → ∞).
        - ``"matern"`` – :func:`matern_corr` with ``corr_length`` and ``nu``.
        - ``"matern32"`` – Matérn ν = 3⁄2 shorthand.
        - ``"matern52"`` – Matérn ν = 5⁄2 shorthand.

        Alternatively, pass a pre-computed (nl, nl) correlation matrix.
    corr_length : float
        Correlation length in layer-index units (only used when
        ``corr_within`` is a string other than ``"identity"``).
    nu : float
        Matérn smoothness parameter (only used when ``corr_within="matern"``).
        Default 1.5.
    cross_corr : float
        Uniform inter-block cross-correlation coefficient applied between
        every pair of parameter blocks.  Must satisfy ``|cross_corr| < 1``.
        Default 0 (blocks are independent).

    Returns
    -------
    ndarray, shape (3*nl, 3*nl)
        Full correlation matrix suitable for passing as the ``corr``
        argument of :func:`build_gaussian_cov`.

    Notes
    -----
    When ``cross_corr != 0`` the off-diagonal blocks are

        ``R_off = cross_corr * sqrt(R_block_a) @ sqrt(R_block_b)``

    using the matrix square root, but since all three blocks share the same
    ``corr_within`` matrix this simplifies to ``cross_corr * R_within``.
    """
    if isinstance(corr_within, str):
        name = corr_within.lower().strip()
        if name == "identity":
            Rw = np.eye(nl, dtype=float)
        elif name == "exponential":
            Rw = exponential_corr(nl, corr_length)
        elif name == "gaussian":
            Rw = gaussian_corr(nl, corr_length)
        elif name == "matern":
            Rw = matern_corr(nl, corr_length, nu=float(nu))
        elif name == "matern32":
            Rw = matern_corr(nl, corr_length, nu=1.5)
        elif name == "matern52":
            Rw = matern_corr(nl, corr_length, nu=2.5)
        else:
            raise ValueError(
                f"Unknown corr_within model: {corr_within!r}. "
                "Use 'identity', 'exponential', 'gaussian', 'matern', "
                "'matern32', 'matern52', or pass an (nl, nl) array."
            )
    else:
        Rw = np.asarray(corr_within, dtype=float)
        if Rw.shape != (nl, nl):
            raise ValueError(f"corr_within must have shape ({nl},{nl}), got {Rw.shape}.")

    cc = float(cross_corr)
    if abs(cc) >= 1.0:
        raise ValueError(f"|cross_corr| must be < 1, got {cc}.")

    n = 3 * nl
    R = np.zeros((n, n), dtype=float)

    # Diagonal blocks
    for b in range(3):
        s = b * nl
        R[s:s+nl, s:s+nl] = Rw

    # Off-diagonal blocks
    if cc != 0.0:
        Roff = cc * Rw
        for b1 in range(3):
            for b2 in range(3):
                if b1 != b2:
                    s1, s2 = b1 * nl, b2 * nl
                    R[s1:s1+nl, s2:s2+nl] = Roff

    return R


def build_gaussian_cov(
    nl: int,
    *,
    std_log10_rho_min: float | np.ndarray = 1.0,
    std_log10_rho_max: float | np.ndarray = 1.0,
    std_strike_deg: float | np.ndarray = 45.0,
    corr: Optional[np.ndarray] = None,
    corr_model: Optional[str] = None,
    corr_length: float = 1.0,
    nu: float = 1.5,
    cross_corr: float = 0.0,
) -> np.ndarray:
    """Build a (3*nl, 3*nl) covariance matrix for the Gaussian prior.

    This is a convenience function for the common case where you prescribe
    per-parameter standard deviations and an optional correlation matrix.

    The stacked parameter vector follows the convention
    ``[log10_rho_min(0..nl-1), log10_rho_max(0..nl-1), strike_deg(0..nl-1)]``.

    Parameters
    ----------
    nl : int
        Number of layers.
    std_log10_rho_min : float or (nl,)
        Standard deviation(s) for log10(rho_min).
    std_log10_rho_max : float or (nl,)
        Standard deviation(s) for log10(rho_max).
    std_strike_deg : float or (nl,)
        Standard deviation(s) for strike (degrees).
    corr : ndarray, shape (3*nl, 3*nl), optional
        Explicit correlation matrix.  If provided, ``corr_model`` is ignored.
        If ``None`` *and* ``corr_model`` is ``None``, the identity is used
        (fully independent parameters).
    corr_model : str, optional
        Shorthand for building a block-diagonal correlation matrix via
        :func:`block_corr_matrix`.  Accepted values:

        - ``"exponential"`` – exponential (Matérn ν = ½) kernel
        - ``"gaussian"`` – squared-exponential (Matérn ν → ∞) kernel
        - ``"matern"`` – general Matérn kernel with smoothness ``nu``
        - ``"matern32"`` – Matérn ν = 3⁄2
        - ``"matern52"`` – Matérn ν = 5⁄2

        Uses ``corr_length``, ``nu`` and ``cross_corr`` (see below).
        Ignored when ``corr`` is provided explicitly.
    corr_length : float
        Correlation length in layer-index units (only used with
        ``corr_model``).  Default 1.0.
    nu : float
        Matérn smoothness parameter (only used when
        ``corr_model="matern"``).  Default 1.5.
    cross_corr : float
        Uniform cross-correlation between parameter blocks (only used with
        ``corr_model``).  Default 0.0 (blocks independent).

    Returns
    -------
    ndarray, shape (3*nl, 3*nl)
        Covariance matrix ``C = diag(std) @ R @ diag(std)``.

    Examples
    --------
    Diagonal (independent) covariance:

    >>> C = build_gaussian_cov(8, std_log10_rho_min=0.5)

    Exponential inter-layer correlation with length 2:

    >>> C = build_gaussian_cov(8, corr_model="exponential", corr_length=2.0)

    Matérn-3/2 inter-layer correlation:

    >>> C = build_gaussian_cov(8, corr_model="matern32", corr_length=2.0)

    General Matérn with ν = 2.0:

    >>> C = build_gaussian_cov(8, corr_model="matern", corr_length=2.0, nu=2.0)

    Gaussian inter-layer correlation, with mild cross-parameter coupling:

    >>> C = build_gaussian_cov(8, corr_model="gaussian", corr_length=3.0,
    ...                        cross_corr=0.2)
    """
    n = 3 * nl
    s_rmin = np.broadcast_to(np.asarray(std_log10_rho_min, dtype=float), (nl,)).copy()
    s_rmax = np.broadcast_to(np.asarray(std_log10_rho_max, dtype=float), (nl,)).copy()
    s_str = np.broadcast_to(np.asarray(std_strike_deg, dtype=float), (nl,)).copy()
    std_vec = np.concatenate([s_rmin, s_rmax, s_str])

    if corr is not None:
        R = np.asarray(corr, dtype=float)
        if R.shape != (n, n):
            raise ValueError(f"corr must have shape ({n},{n}), got {R.shape}.")
    elif corr_model is not None:
        R = block_corr_matrix(
            nl,
            corr_within=str(corr_model),
            corr_length=float(corr_length),
            nu=float(nu),
            cross_corr=float(cross_corr),
        )
    else:
        R = np.eye(n, dtype=float)

    D = np.diag(std_vec)
    return D @ R @ D


# -----------------------------------------------------------------------------
# Parameter specification
# -----------------------------------------------------------------------------


class ParamSpec:
    """Container describing the inversion parameterization and bounds.

    Notes
    -----
    This is intentionally *not* a dataclass (user preference).

    Parameters
    ----------
    nl : int
        Number of layers.
    fix_h : bool
        If True, per-layer thicknesses ``h_m`` are not sampled.
    sample_H_m : bool
        If True, sample a **single global thickness scale** ``H_m`` (total
        thickness of all layers except the basement placeholder), while keeping
        the *relative* thickness profile fixed to the starting model.

        This is useful when you trust the relative layering but want to
        calibrate overall depth to a conductive/resistive transition.

        Constraint: ``sample_H_m`` requires ``fix_h=True`` (you either sample
        per-layer ``h_m`` or the single scale ``H_m``).
    sample_last_thickness : bool
        If True and ``fix_h=False``, also sample the last entry of ``h_m``
        (usually the basement thickness placeholder). Most workflows keep it
        fixed at 0.
    log10_h_bounds : tuple(float,float)
        Bounds for log10(per-layer thicknesses) in meters (only used when
        ``fix_h=False``).
    log10_H_bounds : tuple(float,float)
        Bounds for log10(global thickness scale) in meters (only used when
        ``sample_H_m=True``).
    log10_rho_bounds : tuple(float,float)
        Bounds for log10 resistivities.
    strike_bounds_deg : tuple(float,float)
        Bounds for strike in degrees.
    """

    def __init__(
        self,
        *,
        nl: int,
        fix_h: bool = True,
        sample_H_m: bool = False,
        sample_last_thickness: bool = False,
        log10_h_bounds: Tuple[float, float] = (0.0, 5.0),
        log10_H_bounds: Tuple[float, float] = (0.0, 5.0),
        log10_rho_bounds: Tuple[float, float] = (0.0, 5.0),
        strike_bounds_deg: Tuple[float, float] = (-180.0, 180.0),
    ) -> None:
        self.nl = int(nl)
        self.fix_h = bool(fix_h)
        self.sample_H_m = bool(sample_H_m)
        self.sample_last_thickness = bool(sample_last_thickness)
        self.log10_h_bounds = tuple(float(x) for x in log10_h_bounds)
        self.log10_H_bounds = tuple(float(x) for x in log10_H_bounds)
        self.log10_rho_bounds = tuple(float(x) for x in log10_rho_bounds)
        self.strike_bounds_deg = tuple(float(x) for x in strike_bounds_deg)

        if self.sample_H_m and (not self.fix_h):
            raise ValueError("ParamSpec: sample_H_m=True requires fix_h=True.")

        if self.sample_last_thickness and self.fix_h:
            # harmless, but signal to the user it won't do anything
            pass


# -----------------------------------------------------------------------------
# PyMC model build + sampling
# -----------------------------------------------------------------------------


def build_pymc_model(
    site: Dict,
    *,
    spec: ParamSpec,
    model0: Optional[Dict] = None,
    h_m0: Optional[np.ndarray] = None,
    rho_min0: Optional[np.ndarray] = None,
    rho_max0: Optional[np.ndarray] = None,
    strike_deg0: Optional[np.ndarray] = None,
    is_iso: Optional[np.ndarray] = None,
    is_fix: Optional[np.ndarray] = None,
    use_pt: bool = False,
    z_comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
    pt_comps: Sequence[str] = ("xx", "xy", "yx", "yy"),
    pt_reg: float = 1e-12,
    sigma_floor_Z: float = 0.0,
    sigma_floor_P: float = 0.0,
    enable_grad: bool = False,
    prior_kind: str = "default",
    param_domain: str = "rho",
    prior_std: Optional[Dict[str, np.ndarray]] = None,
    prior_cov: Optional[np.ndarray] = None,
    dh_rel: float = 1e-6,
) -> Tuple["pm.Model", Dict]:
    """Build a PyMC model for one site using the simplified forward model.

    Parameters
    ----------
    site : dict
        Site dict containing ``freq``, ``Z`` and (optionally) errors.
    spec : ParamSpec
        Parameter specification.
    model0 : dict, optional
        Starting model. If provided, used as defaults for missing arrays.
    h_m0, rho_min0, rho_max0, strike_deg0 : ndarray, optional
        Starting arrays (override `model0`).
    is_iso, is_fix : ndarray, optional
        Per-layer flags (override `model0`).
    use_pt : bool
        If True, include phase tensor components in the likelihood.
    sigma_floor_Z, sigma_floor_P : float
        Error floors added in quadrature.
    enable_grad : bool
        If True, build a gradient-enabled likelihood (supports NUTS/HMC) by
        using a custom PyTensor Op whose gradients are computed from the
        analytic impedance sensitivities.

        Notes:
        - Impedance + optional phase tensor likelihoods are supported.
        - For best stability with NUTS, consider ``spec.fix_h=True`` to avoid
          finite-difference thickness sensitivities.

        - If you want to avoid sampling all per-layer thicknesses but still allow
          the overall depth scale to adjust, set ``spec.fix_h=True`` and
          ``spec.sample_H_m=True`` to sample a single scalar ``H_m``.
    prior_kind : str
        One of ``{"default","uniform","gaussian"}``.

        ``"default"`` uses smooth bounded transforms and an explicit anisotropy
        ratio parameter to encourage near-isotropy while enforcing
        ``rho_max >= rho_min``.

        ``"uniform"`` reproduces the older broad uniform sampling behaviour.

        ``"gaussian"`` uses a multivariate or independent Normal prior centred
        on the starting model. The covariance is specified via ``prior_std``
        (per-parameter standard deviations → diagonal covariance) or
        ``prior_cov`` (full covariance matrix on the stacked parameter vector
        ``[log10_rho_min, log10_rho_max, strike_deg]``, length 3*nl, or
        ``[log10_rho_min, log10_rho_max, strike_deg, log10_h]``, length 4*nl
        when sampling thicknesses).
        The ordering convention (rho_min, rho_max) is always given in
        resistivity units regardless of ``param_domain`` (the conversion is
        handled internally).
    param_domain : str
        One of ``{"rho","sigma"}``.

        - ``"rho"`` samples resistivities (Ohm·m).
        - ``"sigma"`` samples conductivities (S/m) and converts to resistivities
          for the forward model.
    prior_std : dict, optional
        Per-parameter standard deviations for the ``"gaussian"`` prior.
        Recognised keys (all optional; missing keys get a sensible default):

        - ``"log10_rho"``  : float or (nl,) – std for log10(rho_min) **and**
          log10(rho_max). Scalar is broadcast.
        - ``"log10_rho_min"`` : float or (nl,) – std for log10(rho_min) only.
        - ``"log10_rho_max"`` : float or (nl,) – std for log10(rho_max) only.
        - ``"strike_deg"`` : float or (nl,) – std for strike [degrees].
        - ``"log10_h"``    : float or (nl,) – std for log10(h_m) (only when
          thicknesses are sampled).
        - ``"log10_H"``    : float – std for log10(H_m) (only when
          ``sample_H_m=True``).

        If both ``prior_std`` and ``prior_cov`` are given, ``prior_cov`` takes
        precedence for the joint block; ``prior_std`` entries for parameters
        outside the covariance block still apply (e.g. ``log10_H``).

    prior_cov : ndarray, optional
        Full covariance matrix for the ``"gaussian"`` prior on the stacked
        parameter vector.  Shape must be ``(3*nl, 3*nl)`` when thicknesses are
        fixed or ``(4*nl, 4*nl)`` when thicknesses are sampled.  Parameter
        ordering is
        ``[log10_rho_min(0..nl-1), log10_rho_max(0..nl-1),
          strike_deg(0..nl-1), log10_h(0..nl-1)]``
        (the last block is present only when ``fix_h=False``).
    dh_rel : float
        Relative perturbation used for the thickness derivative inside the
        forward sensitivities (only relevant when sampling/inverting ``h_m``).

    Returns
    -------
    pm.Model
        The PyMC model.
    dict
        Info dict (contains packed observation vectors and component metadata).
    """
    if pm is None or pt is None:
        raise ImportError("PyMC / PyTensor not available in this environment.")
    if enable_grad:
        if Op is None:
            raise ImportError("PyTensor Op not available (needed for enable_grad=True).")
    else:
        if wrap_py is None:
            raise ImportError("pytensor.wrap_py not available (needed for enable_grad=False).")

    # Starting model resolution
    if model0 is not None:
        m0 = normalize_model(model0)
    else:
        m0 = None

    data, _wrapped = _extract_site_data(site)

    freq = np.asarray(data.get("freq", None), dtype=float).ravel()
    if freq.size == 0:
        raise ValueError("site must contain non-empty 'freq'.")
    periods_s = 1.0 / freq

    Z_obs = np.asarray(data.get("Z", None))
    if Z_obs is None:
        raise KeyError("site must contain 'Z'.")
    Z_obs = np.asarray(Z_obs, dtype=np.complex128)

    if use_pt:
        site = ensure_phase_tensor(dict(site), nsim=200, overwrite=True)
        data, _wrapped = _extract_site_data(site)

    # Observations
    yZ = pack_Z_vector(Z_obs, comps=z_comps)
    if "Z_err" in data:
        sigmaZ = pack_Z_sigma(data["Z_err"], comps=z_comps, sigma_floor=float(sigma_floor_Z))
    else:
        sigmaZ = np.ones_like(yZ) * max(float(sigma_floor_Z), 1.0)

    y_list = [yZ]
    s_list = [sigmaZ]

    if use_pt:
        P_obs = np.asarray(data.get("P", None), dtype=float)
        yP = pack_P_vector(P_obs, comps=pt_comps)
        if "P_err" in data:
            sigmaP = pack_P_sigma(data["P_err"], comps=pt_comps, sigma_floor=float(sigma_floor_P))
        else:
            sigmaP = np.ones_like(yP) * max(float(sigma_floor_P), 1.0)
        y_list.append(yP)
        s_list.append(sigmaP)

    y_obs = np.concatenate(y_list).astype(float)
    sigma = np.concatenate(s_list).astype(float)

    nl = int(spec.nl)
    if m0 is not None:
        h0 = np.asarray(m0["h_m"], dtype=float)
        rmin0 = np.asarray(m0["rho_min"], dtype=float)
        rmax0 = np.asarray(m0["rho_max"], dtype=float)
        str0 = np.asarray(m0["strike_deg"], dtype=float)
        iso0 = np.asarray(m0["is_iso"], dtype=bool)
        fix0 = np.asarray(m0["is_fix"], dtype=bool)
    else:
        # must be provided
        if h_m0 is None or rho_min0 is None or rho_max0 is None or strike_deg0 is None:
            raise ValueError("Provide model0 or explicit *_0 arrays.")
        h0 = np.asarray(h_m0, dtype=float)
        rmin0 = np.asarray(rho_min0, dtype=float)
        rmax0 = np.asarray(rho_max0, dtype=float)
        str0 = np.asarray(strike_deg0, dtype=float)
        iso0 = np.zeros(nl, dtype=bool) if is_iso is None else np.asarray(is_iso, dtype=bool)
        fix0 = np.zeros(nl, dtype=bool) if is_fix is None else np.asarray(is_fix, dtype=bool)

    if not (h0.size == rmin0.size == rmax0.size == str0.size == iso0.size == fix0.size == nl):
        raise ValueError("Starting model arrays must all have length nl.")

    # Bounds
    lo_r, hi_r = spec.log10_rho_bounds
    lo_s, hi_s = spec.strike_bounds_deg
    lo_h, hi_h = spec.log10_h_bounds

    with pm.Model() as model:
        is_iso_data = pm.Data("is_iso", iso0.astype(bool))
        is_fix_data = pm.Data("is_fix", fix0.astype(bool))


        # ------------------------------------------------------------------
        # Resistivity / conductivity parameterization (ordered pair + soft priors)
        # ------------------------------------------------------------------
        prior_kind_ = str(prior_kind).lower().strip()
        domain_ = str(param_domain).lower().strip()
        if domain_ not in ("rho", "sigma"):
            raise ValueError("param_domain must be 'rho' or 'sigma'.")

        # Bounds are specified in terms of log10(rho) in ParamSpec.
        # For conductivity we use the implied bounds log10(sigma) = -log10(rho).
        if domain_ == "rho":
            lo_a, hi_a = float(lo_r), float(hi_r)  # log10(rho)
        else:
            lo_a, hi_a = float(-hi_r), float(-lo_r)  # log10(sigma)

        max_delta = float(hi_a - lo_a)

        if prior_kind_ == "uniform":
            # Sample two unconstrained log10 fields and then take min/max.
            # This guarantees an ordered pair without hard constraints.
            log10_a1 = pm.Uniform("log10_a1", lower=lo_a, upper=hi_a, shape=(nl,))
            log10_a2 = pm.Uniform("log10_a2", lower=lo_a, upper=hi_a, shape=(nl,))
            log10_low_free = pt.minimum(log10_a1, log10_a2)
            log10_high_free = pt.maximum(log10_a1, log10_a2)

        elif prior_kind_ in ("default", "soft"):
            # NUTS-friendly default priors:
            # - bounded via sigmoid (no hard walls)
            # - anisotropy ratio biased toward 1 (delta near 0)
            low_un = pm.Normal("log10_low_un", mu=0.0, sigma=1.0, shape=(nl,))
            log10_low_free = lo_a + (hi_a - lo_a) * pm.math.sigmoid(low_un)

            # delta in [0, max_delta], with most mass near 0 (prefers isotropy)
            delta_un = pm.Normal("log10_delta_un", mu=-1.0, sigma=1.0, shape=(nl,))
            log10_delta_free = max_delta * pm.math.sigmoid(delta_un)
            log10_high_free = log10_low_free + log10_delta_free

            # Expose delta for diagnostics/plots
            pm.Deterministic("log10_delta", log10_delta_free)

        elif prior_kind_ == "gaussian":
            # ---------------------------------------------------------------
            # Gaussian prior: N(mu=starting_model, Sigma=prescribed_cov)
            # ---------------------------------------------------------------
            # Compute means from the starting model in the chosen domain
            if domain_ == "rho":
                mu_low = np.log10(np.maximum(rmin0, tiny))   # log10(rho_min)
                mu_high = np.log10(np.maximum(rmax0, tiny))  # log10(rho_max)
            else:
                mu_low = np.log10(np.maximum(1.0 / np.maximum(rmax0, tiny), tiny))   # log10(sigma_min)
                mu_high = np.log10(np.maximum(1.0 / np.maximum(rmin0, tiny), tiny))  # log10(sigma_max)

            # Resolve per-parameter standard deviations
            _pstd = dict(prior_std) if prior_std is not None else {}

            def _broadcast_std(key, alt_key=None, default=1.0):
                """Look up a std value from prior_std, broadcast to (nl,)."""
                val = _pstd.get(key, None)
                if val is None and alt_key is not None:
                    val = _pstd.get(alt_key, None)
                if val is None:
                    val = default
                arr = np.broadcast_to(np.asarray(val, dtype=float), (nl,)).copy()
                return arr

            if prior_cov is not None:
                # Full covariance on stacked vector [log10_low, log10_high, strike]
                # The caller provides the covariance in *resistivity* convention.
                # If domain is sigma, the means are already converted; the
                # covariance structure is the caller's responsibility.
                Cov = np.asarray(prior_cov, dtype=float)
                expected_dim = 3 * nl
                if Cov.shape != (expected_dim, expected_dim):
                    raise ValueError(
                        f"prior_cov must have shape ({expected_dim},{expected_dim}) "
                        f"for 3*nl resistivity-block parameters (got {Cov.shape})."
                    )
                mu_vec = np.concatenate([mu_low, mu_high, str0])
                theta_gauss = pm.MvNormal(
                    "theta_gauss", mu=mu_vec, cov=Cov, shape=(expected_dim,)
                )
                log10_low_free = theta_gauss[:nl]
                log10_high_free = theta_gauss[nl:2*nl]
                # Strike is handled below (extracted from theta_gauss)
                _gauss_strike_from_cov = theta_gauss[2*nl:3*nl]
            else:
                # Independent Normal priors (diagonal covariance)
                std_low = _broadcast_std("log10_rho_min", alt_key="log10_rho", default=1.0)
                std_high = _broadcast_std("log10_rho_max", alt_key="log10_rho", default=1.0)

                log10_low_free = pm.Normal(
                    "log10_low_gauss", mu=mu_low, sigma=std_low, shape=(nl,)
                )
                log10_high_free = pm.Normal(
                    "log10_high_gauss", mu=mu_high, sigma=std_high, shape=(nl,)
                )
                _gauss_strike_from_cov = None  # strike handled below independently

            # Enforce ordering: log10_low <= log10_high
            log10_low_sorted = pt.minimum(log10_low_free, log10_high_free)
            log10_high_sorted = pt.maximum(log10_low_free, log10_high_free)
            log10_low_free = log10_low_sorted
            log10_high_free = log10_high_sorted

        else:
            raise ValueError(f"Unknown prior_kind: {prior_kind!r} (use 'default', 'uniform', or 'gaussian').")

        # Apply isotropy: low == high
        log10_high_free = pt.switch(is_iso_data, log10_low_free, log10_high_free)

        # Apply per-layer fixed flags (in the chosen domain)
        tiny = np.finfo(float).tiny
        if domain_ == "rho":
            log10_low0 = np.log10(np.maximum(rmin0, tiny))
            log10_high0 = np.log10(np.maximum(rmax0, tiny))
        else:
            # sigma_max = 1/rho_min, sigma_min = 1/rho_max
            log10_low0 = np.log10(np.maximum(1.0 / np.maximum(rmax0, tiny), tiny))   # log10(sigma_min)
            log10_high0 = np.log10(np.maximum(1.0 / np.maximum(rmin0, tiny), tiny))  # log10(sigma_max)

        log10_low = pt.switch(is_fix_data, log10_low0, log10_low_free)
        log10_high = pt.switch(is_fix_data, log10_high0, log10_high_free)

        # Map to physical resistivities
        if domain_ == "rho":
            log10_rmin = log10_low
            log10_rmax = log10_high
            rho_min = pm.Deterministic("rho_min", 10.0 ** log10_rmin)
            rho_max = pm.Deterministic("rho_max", 10.0 ** log10_rmax)

            # Also expose the equivalent conductivities (useful for plotting even
            # when sampling in resistivity space)
            sigma_min = pm.Deterministic("sigma_min", 1.0 / rho_max)
            sigma_max = pm.Deterministic("sigma_max", 1.0 / rho_min)
        else:
            # In sigma-domain, keep ordered (sigma_min <= sigma_max) and convert.
            sigma_min = pm.Deterministic("sigma_min", 10.0 ** log10_low)
            sigma_max = pm.Deterministic("sigma_max", 10.0 ** log10_high)

            rho_min = pm.Deterministic("rho_min", 1.0 / sigma_max)
            rho_max = pm.Deterministic("rho_max", 1.0 / sigma_min)

            log10_rmin = -log10_high  # rho_min = 1/sigma_max
            log10_rmax = -log10_low   # rho_max = 1/sigma_min

        # Expose the ordered log10 resistivities explicitly for convenience
        pm.Deterministic("log10_rho_min", log10_rmin)
        pm.Deterministic("log10_rho_max", log10_rmax)


# Strike
        if prior_kind_ == "gaussian" and prior_cov is not None:
            # Strike was already sampled jointly with rho via MvNormal
            strike_free = _gauss_strike_from_cov
        elif prior_kind_ == "gaussian":
            # Independent Gaussian strike prior
            std_strike = _broadcast_std("strike_deg", default=45.0)
            strike_free = pm.Normal(
                "strike_deg_gauss", mu=str0, sigma=std_strike, shape=(nl,)
            )
        elif prior_kind_ in ("default", "soft"):
            strike_un = pm.Normal("strike_deg_un", mu=0.0, sigma=1.0, shape=(nl,))
            strike_free = lo_s + (hi_s - lo_s) * pm.math.sigmoid(strike_un)
        else:
            strike_free = pm.Uniform("strike_deg_free", lower=lo_s, upper=hi_s, shape=(nl,))
        strike = pt.switch(is_fix_data, str0, strike_free)
        strike = pt.switch(is_iso_data, str0, strike)  # strike irrelevant for isotropic layers
        strike = pm.Deterministic("strike_deg", strike)

        # Thickness / global depth scale
        #
        # Supported modes:
        #   (1) spec.fix_h=True and spec.sample_H_m=False: fully fixed h_m (constant)
        #   (2) spec.fix_h=True and spec.sample_H_m=True : sample a single H_m and scale
        #       the *relative* thickness profile from the starting model
        #   (3) spec.fix_h=False                      : sample per-layer h_m (optionally
        #       keeping the last placeholder thickness fixed)
        if spec.fix_h and (not getattr(spec, "sample_H_m", False)):
            # Fixed thickness profile (convert NumPy array -> PyTensor constant)
            h_m = pm.Deterministic("h_m", pt.as_tensor_variable(h0.astype(float)))
            # Convenience: expose total thickness (excluding the basement placeholder)
            H_m = pm.Deterministic("H_m", pt.sum(h_m[:-1]))

        elif getattr(spec, "sample_H_m", False):
            # Sample global thickness scale H_m, keep relative thickness profile fixed
            H0 = float(np.sum(np.maximum(h0[:-1], 0.0)))
            H0 = float(max(H0, np.finfo(float).tiny))

            # Relative profile (last entry usually 0 and remains 0 under scaling)
            h_rel = h0.astype(float).copy()
            h_rel[:-1] = h_rel[:-1] / H0

            lo_H, hi_H = spec.log10_H_bounds
            if prior_kind_ == "gaussian":
                log10_H0 = float(np.log10(max(H0, np.finfo(float).tiny)))
                _pstd_H = dict(prior_std) if prior_std is not None else {}
                std_H = float(_pstd_H.get("log10_H", 0.5))
                log10_H = pm.Normal("log10_H_gauss", mu=log10_H0, sigma=std_H)
            elif prior_kind_ in ("default", "soft"):
                log10_H_un = pm.Normal("log10_H_un", mu=0.0, sigma=1.0)
                log10_H = lo_H + (hi_H - lo_H) * pm.math.sigmoid(log10_H_un)
            else:
                log10_H = pm.Uniform("log10_H", lower=lo_H, upper=hi_H)

            H_m = pm.Deterministic("H_m", 10.0 ** log10_H)
            h_m = pm.Deterministic("h_m", pt.as_tensor_variable(h_rel) * H_m)

        else:
            # Sample per-layer thicknesses
            if prior_kind_ == "gaussian":
                # Gaussian prior on log10(h), centred on starting model
                log10_h0 = np.log10(np.maximum(h0, np.finfo(float).tiny))
                _pstd_h = dict(prior_std) if prior_std is not None else {}
                std_h_val = _pstd_h.get("log10_h", 0.5)
                std_h = np.broadcast_to(np.asarray(std_h_val, dtype=float), (nl,)).copy()
                log10_h_free = pm.Normal(
                    "log10_h_gauss", mu=log10_h0, sigma=std_h, shape=(nl,)
                )
            elif prior_kind_ in ("default", "soft"):
                log10_h_un = pm.Normal("log10_h_un", mu=0.0, sigma=1.0, shape=(nl,))
                log10_h_free = lo_h + (hi_h - lo_h) * pm.math.sigmoid(log10_h_un)
            else:
                log10_h_free = pm.Uniform("log10_h_free", lower=lo_h, upper=hi_h, shape=(nl,))

            if not spec.sample_last_thickness:
                # Keep the last entry fixed at its starting value (usually 0.0)
                log10_h_free = pt.set_subtensor(
                    log10_h_free[-1],
                    np.log10(max(h0[-1], np.finfo(float).tiny)),
                )

            log10_h0 = np.log10(np.maximum(h0, np.finfo(float).tiny))
            log10_h = pt.switch(is_fix_data, log10_h0, log10_h_free)

            # Convert back to linear thickness, then (optionally) force the last
            # placeholder thickness to remain exactly the starting value (often 0.0).
            h_m_lin = 10.0 ** log10_h
            if not spec.sample_last_thickness:
                h_m_lin = pt.set_subtensor(h_m_lin[-1], float(h0[-1]))

            h_m = pm.Deterministic("h_m", h_m_lin)
            H_m = pm.Deterministic("H_m", pt.sum(h_m[:-1]))

        # Forward model: return packed observation vector
        z_comps_ = tuple(z_comps)
        pt_comps_ = tuple(pt_comps)
        use_pt_ = bool(use_pt)

        if enable_grad:
            # Differentiable forward for NUTS/HMC (impedance + optional PT)
            if Op is None:
                raise ImportError("PyTensor Op class not available.")
            fop = _ForwardPackedOp(
                periods_s=periods_s,
                z_comps=z_comps_,
                use_pt=use_pt_,
                pt_comps=pt_comps_,
                                pt_reg=float(pt_reg),
                dh_rel=dh_rel,
            )
            y_pred = fop(h_m, rho_max, rho_min, strike)
        else:
            # Robust black-box forward (supports optional PT)
            if wrap_py is None:
                raise ImportError("pytensor.wrap_py not available")

            @wrap_py(itypes=[pt.dvector, pt.dvector, pt.dvector, pt.dvector], otypes=[pt.dvector])
            def forward_packed(h_m_v, rho_max_v, rho_min_v, strike_v):
                fres = aniso1d_impedance_sens_simple(
                    periods_s=periods_s,
                    h_m=np.asarray(h_m_v, dtype=float),
                    rho_max=np.asarray(rho_max_v, dtype=float),
                    rho_min=np.asarray(rho_min_v, dtype=float),
                    strike_deg=np.asarray(strike_v, dtype=float),
                    compute_sens=False,
                    dh_rel=dh_rel,
                )
                Zp = fres["Z"]
                ypZ = pack_Z_vector(Zp, comps=z_comps_)
                y_parts = [ypZ]

                if use_pt_:
                    Pp = phase_tensor_from_Z(Zp, reg=float(pt_reg))
                    ypP = pack_P_vector(Pp, comps=pt_comps_)
                    y_parts.append(ypP)

                return np.concatenate(y_parts).astype(float)

            y_pred = forward_packed(h_m, rho_max, rho_min, strike)

        # Packed parameter vector (handy for plotting)
        theta = pm.Deterministic(
            "theta",
            pt.concatenate(
                [
                    log10_rmin,
                    log10_rmax,
                    strike,
                    pt.log(pt.maximum(h_m, np.finfo(float).tiny)) / np.log(10.0),
                ]
            ),
        )

        pm.Normal("y", mu=y_pred, sigma=sigma, observed=y_obs)

    info = {
        "periods_s": periods_s,
        "z_comps": tuple(z_comps),
        "pt_comps": tuple(pt_comps),
        "use_pt": bool(use_pt),
        "pt_reg": float(pt_reg),
        "y_obs": y_obs,
        "sigma": sigma,
    }

    return model, info


def sample_pymc(
    model: "pm.Model",
    *,
    pmc_dict: Optional[Mapping[str, Any]] = None,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    cores: int = 4,
    step_method: str = "demetropolis",
    target_accept: float = 0.85,
    random_seed: Optional[int] = None,
    progressbar: bool = True,
    **pm_sample_kwargs: Any,
):
    """Run PyMC sampling.

    This wrapper supports two ways to specify PyMC sampling settings:

    1) Explicit keyword arguments (``draws``, ``tune``, ...)
    2) A dict-like container (``pmc_dict``) that is merged into the sampling
       keyword arguments and forwarded to :func:`pymc.sample` via ``**pmc_dict``.

    Any keys present in ``pmc_dict`` override the explicit keyword arguments.

    Notes
    -----
    The keys ``step_method`` and ``target_accept`` may be provided inside
    ``pmc_dict``. They are consumed by this wrapper to configure the step
    method (e.g. NUTS target acceptance) and are not forwarded to
    :func:`pymc.sample`.

    Parameters
    ----------
    model : pm.Model
        Built model.
    pmc_dict : Mapping[str, Any], optional
        Dictionary of sampling parameters, to be forwarded to
        :func:`pymc.sample`. Typical entries include ``draws``, ``tune``,
        ``chains``, ``cores``, ``random_seed`` and ``progressbar`` and may
        include any additional keyword arguments supported by
        :func:`pymc.sample`.

        The special keys ``step_method`` and ``target_accept`` are interpreted
        by this wrapper.
    draws, tune, chains, cores : int
        Standard PyMC sampling controls (used if not overridden by
        ``pmc_dict``).
    step_method : str
        One of {"demetropolis", "metropolis", "nuts", "hmc"}.
    target_accept : float
        Target acceptance probability for NUTS (used when
        ``step_method='nuts'``).
    random_seed : int, optional
        Seed for deterministic sampling.
    progressbar : bool
        Show sampling progress.
    **pm_sample_kwargs : Any
        Additional keyword arguments forwarded to :func:`pymc.sample`.

    Returns
    -------
    arviz.InferenceData
        Sampling results.
    """
    if pm is None:
        raise ImportError("PyMC not available.")

    # Start with explicit defaults, then merge additional kwargs, then pmc_dict.
    pmc_kwargs: Dict[str, Any] = dict(
        draws=int(draws),
        tune=int(tune),
        chains=int(chains),
        cores=int(cores),
        random_seed=random_seed,
        progressbar=bool(progressbar),
        return_inferencedata=True,
    )
    pmc_kwargs.update(pm_sample_kwargs)

    if pmc_dict is not None:
        # Copy to avoid side effects on caller dict.
        pmc_kwargs.update(dict(pmc_dict))

    # Pull wrapper-specific keys if present
    if "step_method" in pmc_kwargs:
        step_method = str(pmc_kwargs.pop("step_method"))
    if "target_accept" in pmc_kwargs:
        target_accept = float(pmc_kwargs.pop("target_accept"))

    # Ensure InferenceData unless explicitly disabled by caller.
    pmc_kwargs.setdefault("return_inferencedata", True)

    step_method = str(step_method).lower().strip()

    with model:
        if step_method in ("demetropolis", "demetropolisz"):
            step = pm.DEMetropolisZ()
        elif step_method == "metropolis":
            step = pm.Metropolis()
        elif step_method == "nuts":
            step = pm.NUTS(target_accept=float(target_accept))
        elif step_method in ("hmc", "hamiltonian"):
            step = pm.HamiltonianMC()
        else:
            raise ValueError(f"Unknown step_method: {step_method}")

        # Do not allow overriding the step via pmc_kwargs.
        pmc_kwargs.pop("step", None)

        idata = pm.sample(step=step, **pmc_kwargs)

    return idata


def save_idata(idata, path: str | os.PathLike) -> None:
    """Save an ArviZ InferenceData to NetCDF."""
    if az is None:
        raise ImportError("arviz not available.")
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(p.as_posix())


# -----------------------------------------------------------------------------
# Summary NPZ for plotting
# -----------------------------------------------------------------------------

def _stack_samples(var) -> np.ndarray:
    """Stack chain/draw dimensions into a single sample axis."""
    if hasattr(var, "stack"):
        v = var.stack(sample=("chain", "draw")).values
        return np.asarray(v)
    # fall back
    return np.asarray(var)


def _quantiles(x: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Compute quantiles along axis 0."""
    return np.quantile(x, np.asarray(qs, dtype=float), axis=0)

def _normalize_qpairs(qpairs: Sequence[Tuple[float, float]]) -> Tuple[Tuple[float, float], ...]:
    """Normalize quantile/percentile pairs.

    Accepts either quantiles in [0, 1] or percentiles in [0, 100].
    If any entry is > 1, the whole pair-list is interpreted as percentiles.

    Returns
    -------
    tuple
        Quantile pairs in [0, 1].
    """
    pairs = [(float(a), float(b)) for a, b in qpairs]
    use_percentiles = any((a > 1.0 or b > 1.0) for a, b in pairs)
    if use_percentiles:
        pairs = [(a / 100.0, b / 100.0) for a, b in pairs]

    out = []
    for a, b in pairs:
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
            raise ValueError(f"Quantiles must be within [0,1] (got {a},{b}).")
        if a >= b:
            raise ValueError(f"Each quantile pair must satisfy a < b (got {a},{b}).")
        out.append((a, b))
    return tuple(out)



def build_summary_npz(
    *,
    station: str,
    site: Dict,
    idata,
    spec: ParamSpec,
    model0: Dict,
    info: Dict,
    qpairs: Sequence[Tuple[float, float]] = ((0.1, 0.9), (0.25, 0.75)),
) -> Dict[str, np.ndarray]:
    """Build a compact NPZ summary for plotting.

    The resulting dict contains per-layer envelopes (quantile pairs) for
    ``rho_min``, ``rho_max``, ``sigma_min``, ``sigma_max`` and ``strike_deg``, plus a depth axis.

    Parameters
    ----------
    station : str
        Station name.
    site : dict
        Site dict.
    idata : arviz.InferenceData
        Sampling output.
    spec : ParamSpec
        Parameter spec.
    model0 : dict
        Starting model.
    info : dict
        Info returned by :func:`build_pymc_model`.
    qpairs : sequence of (float,float)
        Quantile pairs.

    Returns
    -------
    dict
        Serializable summary dict.
    """
    if az is None:
        raise ImportError("arviz not available.")

    m0 = normalize_model(model0)
    h0 = np.asarray(m0["h_m"], dtype=float)
    z = np.r_[0.0, np.cumsum(np.maximum(h0[:-1], 0.0))]

    # Extract posterior samples
    post = idata.posterior

    rmin_s = _stack_samples(post["rho_min"])  # (ns, nl)
    rmax_s = _stack_samples(post["rho_max"])  # (ns, nl)
    str_s = _stack_samples(post["strike_deg"])     # (ns, nl)
    theta_s = _stack_samples(post["theta"])        # (ns, ntheta)

    # Conductivities (available regardless of sampling domain)
    sigmin_s = _stack_samples(post["sigma_min"])  # (ns, nl)
    sigmax_s = _stack_samples(post["sigma_max"])  # (ns, nl)

    # Optional: global thickness scale H_m (if present)
    try:
        H_s = _stack_samples(post["H_m"]).reshape(-1)
    except Exception:
        H_s = None

    # Quantile pairs
    qpairs = _normalize_qpairs(qpairs)
    q_all = sorted(set([q for pair in qpairs for q in pair] + [0.5]))
    # Depth axis: if thickness is sampled (per-layer or via H_m scaling), use the
    # posterior median thickness profile as the reference depth axis.
    z_q = None
    try:
        h_s = _stack_samples(post["h_m"])  # (ns, nl)
        h_ref = np.median(h_s, axis=0)
        z = np.r_[0.0, np.cumsum(np.maximum(np.asarray(h_ref, dtype=float)[:-1], 0.0))]

        # Optional depth quantiles (uncertainty of interfaces)
        z_s = np.concatenate(
            [np.zeros((h_s.shape[0], 1)), np.cumsum(np.maximum(h_s[:, :-1], 0.0), axis=1)],
            axis=1,
        )
        z_q = _quantiles(z_s, q_all)  # (nq, nl)
    except Exception:
        pass



    # Optional: H_m quantiles on the same q-grid
    if H_s is not None:
        try:
            H_q = np.quantile(H_s, np.asarray(q_all, dtype=float))
        except Exception:
            H_q = np.empty((0,), dtype=float)
    else:
        H_q = np.empty((0,), dtype=float)

    rmin_q = _quantiles(rmin_s, q_all)  # (nq, nl)
    rmax_q = _quantiles(rmax_s, q_all)
    str_q = _quantiles(str_s, q_all)

    sigmin_q = _quantiles(sigmin_s, q_all)
    sigmax_q = _quantiles(sigmax_s, q_all)

    # Theta qpairs for density plots
    theta_qpairs = np.array([[np.quantile(theta_s[:, i], [a, b]) for (a, b) in qpairs] for i in range(theta_s.shape[1])])

    out: Dict[str, np.ndarray] = {
        "station": np.array(str(station)),
        "periods_s": np.asarray(info.get("periods_s"), dtype=float),
        "h_m0": h0,
        "rho_min0": np.asarray(m0["rho_min"], dtype=float),
        "rho_max0": np.asarray(m0["rho_max"], dtype=float),
        "strike0": np.asarray(m0["strike_deg"], dtype=float),
        "H_m_q": np.asarray(H_q, dtype=float),
        "z_m": z,
        "z_m_q": (np.asarray(z_q, dtype=float) if z_q is not None else np.empty((0, 0))),
        "q": np.asarray(q_all, dtype=float),
        "rho_min_q": np.asarray(rmin_q, dtype=float),
        "rho_max_q": np.asarray(rmax_q, dtype=float),
        "sigma_min0": (1.0 / np.maximum(np.asarray(m0["rho_max"], dtype=float), np.finfo(float).tiny)),
        "sigma_max0": (1.0 / np.maximum(np.asarray(m0["rho_min"], dtype=float), np.finfo(float).tiny)),
        "sigma_min_q": np.asarray(sigmin_q, dtype=float),
        "sigma_max_q": np.asarray(sigmax_q, dtype=float),
        "strike_q": np.asarray(str_q, dtype=float),
        "qpairs": np.asarray(qpairs, dtype=float),
        "theta_qpairs": np.asarray(theta_qpairs, dtype=float),
    }

    return out


def save_summary_npz(summary: Dict, path: str | os.PathLike) -> None:
    """Save summary dict to NPZ."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    # NPZ does not like plain Python strings unless object dtype.
    out = {}
    for k, v in summary.items():
        if isinstance(v, str):
            out[k] = np.array(v)
        else:
            out[k] = v

    np.savez(p.as_posix(), **out)
