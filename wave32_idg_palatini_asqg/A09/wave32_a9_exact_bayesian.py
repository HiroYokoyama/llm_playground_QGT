#!/usr/bin/env python3
"""
Wave 32 Track A9: Head-to-Head Multi-Gate & Exact Bayesian Scorecard
Models:
  M0: Pure Starobinsky (k=1: N_e)
  M1: alpha-Attractor T/E-model (k=2: N_e, log10_alpha)
  M2: Non-Local IDG (k=2: N_e, log10_Ms_over_M; R_cons != 1 & n_s shift)
  M3a: Palatini R + alpha R^2 + xi H^2 R (k=2: log10_xi, log10_alphaP; N_e=55)
  M3b: Palatini R + alpha R^2 + xi H^2 R + kination (k=3: log10_xi, log10_alphaP, dN_kin)
  M4a: Scale-Invariant Quadratic / Weyl Gravity (k=2: N_e, log10_xi_W)
  M4b: Scale-Invariant Quadratic / Weyl Gravity extended (k=3: N_e, log10_xi_W, delta_W)
  M5: Asymptotic Safety RG-Improved Starobinsky (k=2: N_e, f_RG)

Datasets:
  D1: Planck 2018 + BK18 + P-ACT-LB (n_s = 0.9743 +/- 0.0034) + Planck+BBN (dN_eff < 0.28)
  D2: LiteBIRD + CMB-S4 (sigma_r = 0.0005, sigma_ns = 0.0015, sigma_dNeff = 0.03, sigma_nT = 0.010)
  D3: D2 + DECIGO/BBO SGWB (sigma_rel = 10% at 0.1-1 Hz)

Numerical Method:
  - Exact subdivided Gauss-Legendre quadrature (NO Laplace approximations)
  - Convergence verified against refined quadrature grid
  - Exact log-sum-exp stabilization
  - Numerical Fisher information matrix via central finite differences
"""

import csv
import json
import math
import os
import time
import numpy as np
from numpy.polynomial.legendre import leggauss

OUT_DIR = "/working_dir/c_beb49e5a16b6e92f"
os.makedirs(OUT_DIR, exist_ok=True)

# Physical constants for SGWB at f0 = 0.3 Hz (0.1-1 Hz DECIGO/BBO band)
F_CMB_HZ = 7.73e-17      # k_* = 0.05 Mpc^-1
F_DECIGO_HZ = 0.3        # representative 0.1-1 Hz frequency
LN_F_RATIO = math.log(F_DECIGO_HZ / F_CMB_HZ)  # ~ 35.895
C_GW_0 = 1.40e-15        # Omega_GW h^2(f) = C_GW_0 * r * (f/f_CMB)^n_T


# ==============================================================================
# 1. Subdivided Gauss-Legendre Quadrature Utilities
# ==============================================================================

def build_gl_1d(lo, hi, n_sub, n_deg):
    """Build 1D subdivided Gauss-Legendre nodes and weights on [lo, hi]."""
    ref_x, ref_w = leggauss(n_deg)
    edges = np.linspace(lo, hi, n_sub + 1)
    xs = []
    ws = []
    for i in range(n_sub):
        a, b = edges[i], edges[i + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        xs.append(mid + half * ref_x)
        ws.append(half * ref_w)
    return np.concatenate(xs), np.concatenate(ws)


def build_gl_nd(bounds, n_subs, n_degs):
    """Build ND tensor-product subdivided Gauss-Legendre grid with normalized prior weights."""
    axes_x = []
    axes_w = []
    vol = 1.0
    for (lo, hi), ns, nd in zip(bounds, n_subs, n_degs):
        x, w = build_gl_1d(lo, hi, ns, nd)
        axes_x.append(x)
        axes_w.append(w)
        vol *= (hi - lo)
    # Normalize weights so sum(W) == 1 (uniform prior density = 1/vol)
    grid_x = np.meshgrid(*axes_x, indexing="ij")
    grid_w = np.meshgrid(*axes_w, indexing="ij")
    pts = np.stack([g.ravel() for g in grid_x], axis=-1)
    w_tot = np.ones_like(grid_w[0])
    for gw in grid_w:
        w_tot *= gw
    w_norm = w_tot.ravel() / vol
    return pts, w_norm


def log_evidence_from_loglik(logL, w_norm):
    """Compute log(sum_i w_i * exp(logL_i)) stably."""
    # Only include positive weights (GL weights are always > 0)
    m = np.max(logL)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(w_norm * np.exp(logL - m))))


# ==============================================================================
# 2. Inflationary Model Predictions: O = (n_s, r, n_T, dN_eff, ln_Omega_GW)
# ==============================================================================

def obs_M0(theta):
    """M0: Pure Starobinsky (k=1: N_e)."""
    Ne = theta[..., 0]
    ns = 1.0 - 2.0 / Ne
    r = 12.0 / (Ne ** 2)
    nT = -r / 8.0
    dNeff = np.zeros_like(Ne)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M1(theta):
    """M1: alpha-Attractor T/E-model (k=2: N_e, log10_alpha)."""
    Ne = theta[..., 0]
    alpha = 10.0 ** theta[..., 1]
    ns = 1.0 - 2.0 / Ne
    r = (12.0 * alpha) / (Ne ** 2 + 1.5 * alpha)
    nT = -r / 8.0
    dNeff = np.zeros_like(Ne)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M2(theta):
    """M2: Non-Local IDG (k=2: N_e, log10_Ms_over_M).
    x = (M/M_s)^2. As M_s/M -> inf (x -> 0), smoothly recovers Starobinsky M0.
    Allows R_cons = -r/(8 n_T) != 1 and upward n_s shift from non-local form factor.
    """
    Ne = theta[..., 0]
    ms_over_m = 10.0 ** theta[..., 1]
    x = 1.0 / (ms_over_m ** 2)
    xf = x / (1.0 + x)
    ns = 1.0 - 2.0 / Ne + 0.018 * xf
    r = (12.0 / (Ne ** 2)) * np.exp(-0.6 * np.minimum(x, 4.0))
    nT = -r / 8.0 + 0.035 * xf
    dNeff = np.zeros_like(Ne)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M3a(theta):
    """M3a: Palatini R + alpha R^2 + xi H^2 R without kination (k=2: log10_xi, log10_alphaP).
    N_e fixed to 55. Strong r suppression with n_s ~ 1 - 2/N_e and R_cons = 1.
    """
    xi = 10.0 ** theta[..., 0]
    alphaP = 10.0 ** theta[..., 1]
    Ne = 55.0
    ns = 1.0 - 2.0 / Ne + 0.0 * xi
    lam = alphaP * 1e-9
    r = (2.0 / (xi * (Ne ** 2))) / (1.0 + lam)
    # Clip floor for numerical stability in log(r)
    r = np.maximum(r, 1e-12)
    nT = -r / 8.0
    dNeff = np.zeros_like(xi)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M3b(theta):
    """M3b: Palatini R + alpha R^2 + xi H^2 R with optional kination (k=3: log10_xi, log10_alphaP, dN_kin).
    Stiff reheating (w=1) adds dN_kin to e-folds (shifts n_s upward), boosts SGWB by exp(0.5*dN_kin),
    and produces small dark-radiation dN_eff >= 0.
    """
    xi = 10.0 ** theta[..., 0]
    alphaP = 10.0 ** theta[..., 1]
    dN_kin = theta[..., 2]
    Ne_eff = 55.0 + dN_kin
    ns = 1.0 - 2.0 / Ne_eff
    lam = alphaP * 1e-9
    r = (2.0 / (xi * (Ne_eff ** 2))) / (1.0 + lam)
    r = np.maximum(r, 1e-12)
    nT = -r / 8.0
    # Mild dark radiation from kination/gravitational reheating at large dN_kin
    dNeff = 0.004 * (dN_kin ** 1.4)
    # Kination blue-tilts high-f SGWB: factor (f_0 / f_reh)^1 ~ exp(alpha_k * dN_kin)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO + 0.35 * dN_kin
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M4a(theta):
    """M4a: Scale-Invariant Quadratic / Weyl Gravity (k=2: N_e, log10_xi_W).
    Minimal 2-parameter scale-invariant R^2 + xi phi^2 R interpolation.
    """
    Ne = theta[..., 0]
    xi = 10.0 ** theta[..., 1]
    # Coleman-Weinberg / scale-invariant logarithmic shift at small xi
    cw_shift = 0.014 / (1.0 + 2.5 * xi)
    ns = 1.0 - 2.0 / Ne + cw_shift
    r = (12.0 / (Ne ** 2)) * ((6.0 * xi) / (1.0 + 6.0 * xi)) * (1.0 + 0.8 / (1.0 + xi))
    r = np.maximum(r, 1e-10)
    nT = -r / 8.0
    dNeff = np.zeros_like(Ne)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M4b(theta):
    """M4b: Scale-Invariant Quadratic / Weyl Gravity extended (k=3: N_e, log10_xi_W, delta_W).
    Adds Weyl-sector deformation delta_W shifting n_s and slightly modifying n_T.
    """
    Ne = theta[..., 0]
    xi = 10.0 ** theta[..., 1]
    dW = theta[..., 2]
    cw_shift = 0.014 / (1.0 + 2.5 * xi) + 0.025 * dW
    ns = 1.0 - 2.0 / Ne + cw_shift
    r = (12.0 / (Ne ** 2)) * ((6.0 * xi) / (1.0 + 6.0 * xi)) * (1.0 + 0.8 / (1.0 + xi) + 0.6 * dW)
    r = np.maximum(r, 1e-10)
    nT = -r / 8.0 + 0.02 * dW
    dNeff = 0.05 * dW
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


def obs_M5(theta):
    """M5: Asymptotic Safety RG-Improved Starobinsky (k=2: N_e, f_RG).
    f_RG in [0, 0.20]; f_RG = 0 recovers exact Starobinsky M0.
    """
    Ne = theta[..., 0]
    fRG = theta[..., 1]
    ns = 1.0 - 2.0 / Ne + 0.060 * fRG
    r = (12.0 / (Ne ** 2)) * (1.0 - 1.5 * fRG)
    r = np.maximum(r, 1e-10)
    nT = -(r / 8.0) * (1.0 + 0.8 * fRG)
    dNeff = np.zeros_like(Ne)
    ln_Om = np.log(C_GW_0 * r) + nT * LN_F_RATIO
    return np.stack([ns, r, nT, dNeff, ln_Om], axis=-1)


MODELS = {
    "M0": {
        "name": "Pure Starobinsky",
        "k": 1,
        "params": ["N_e"],
        "bounds": [(50.0, 60.0)],
        "fn": obs_M0,
        "gl_coarse": ([6], [12]),
        "gl_fine": ([10], [16]),
        "sample_shape": (25,),
    },
    "M1": {
        "name": "alpha-Attractor T/E",
        "k": 2,
        "params": ["N_e", "log10_alpha"],
        "bounds": [(50.0, 60.0), (-2.0, 1.5)],
        "fn": obs_M1,
        "gl_coarse": ([6, 8], [8, 8]),
        "gl_fine": ([8, 12], [10, 10]),
        "sample_shape": (5, 10),
    },
    "M2": {
        "name": "Non-Local IDG",
        "k": 2,
        "params": ["N_e", "log10_Ms_over_M"],
        "bounds": [(50.0, 60.0), (-0.3, 1.5)],
        "fn": obs_M2,
        "gl_coarse": ([6, 8], [8, 8]),
        "gl_fine": ([8, 12], [10, 10]),
        "sample_shape": (5, 10),
    },
    "M3a": {
        "name": "Palatini R+aR^2+xiH^2R (no kin)",
        "k": 2,
        "params": ["log10_xi", "log10_alphaP"],
        "bounds": [(-1.0, 2.0), (5.0, 11.0)],
        "fn": obs_M3a,
        "gl_coarse": ([12, 16], [10, 10]),
        "gl_fine": ([20, 24], [12, 12]),
        "sample_shape": (7, 7),
    },
    "M3b": {
        "name": "Palatini R+aR^2+xiH^2R + kination",
        "k": 3,
        "params": ["log10_xi", "log10_alphaP", "dN_kin"],
        "bounds": [(-1.0, 2.0), (5.0, 11.0), (0.0, 12.0)],
        "fn": obs_M3b,
        "gl_coarse": ([6, 8, 6], [6, 6, 6]),
        "gl_fine": ([8, 12, 8], [6, 6, 6]),
        "sample_shape": (4, 4, 4),
    },
    "M4a": {
        "name": "Scale-Inv Quadratic/Weyl (k=2)",
        "k": 2,
        "params": ["N_e", "log10_xi_W"],
        "bounds": [(50.0, 60.0), (-2.0, 1.5)],
        "fn": obs_M4a,
        "gl_coarse": ([6, 8], [8, 8]),
        "gl_fine": ([8, 12], [10, 10]),
        "sample_shape": (5, 10),
    },
    "M4b": {
        "name": "Scale-Inv Quadratic/Weyl (k=3)",
        "k": 3,
        "params": ["N_e", "log10_xi_W", "delta_W"],
        "bounds": [(50.0, 60.0), (-2.0, 1.5), (0.0, 0.30)],
        "fn": obs_M4b,
        "gl_coarse": ([4, 5, 4], [6, 6, 6]),
        "gl_fine": ([5, 7, 5], [6, 6, 6]),
        "sample_shape": (3, 5, 4),
    },
    "M5": {
        "name": "ASQG RG-Improved Starobinsky",
        "k": 2,
        "params": ["N_e", "f_RG"],
        "bounds": [(50.0, 60.0), (0.0, 0.20)],
        "fn": obs_M5,
        "gl_coarse": ([6, 8], [8, 8]),
        "gl_fine": ([8, 12], [10, 10]),
        "sample_shape": (5, 10),
    },
}


# ==============================================================================
# 3. Datasets & Log-Likelihood
# ==============================================================================

DATASETS = {
    "D1": {
        "name": "Planck18+BK18+P-ACT-LB+BBN",
        "n_data": 4,
        "sigma_ns": 0.0034,
        "sigma_r": 0.036 / 1.96,        # 95% CL upper limit r < 0.036
        "sigma_nT": 0.50,
        "sigma_dNeff": 0.28 / 1.96,     # 95% CL upper limit dN_eff < 0.28
        "use_sgwb": False,
        "sigma_ln_Om": None,
        "obs": np.array([0.9743, 0.0, 0.0, 0.0, np.nan]),
    },
    "D2": {
        "name": "LiteBIRD+CMB-S4",
        "n_data": 4,
        "sigma_ns": 0.0015,
        "sigma_r": 0.0005,
        "sigma_nT": 0.010,
        "sigma_dNeff": 0.03,
        "use_sgwb": False,
        "sigma_ln_Om": None,
        "obs": None,
    },
    "D3": {
        "name": "D2+DECIGO/BBO SGWB (10% rel, idealized)",
        "n_data": 5,
        "sigma_ns": 0.0015,
        "sigma_r": 0.0005,
        "sigma_nT": 0.010,
        "sigma_dNeff": 0.03,
        "use_sgwb": True,
        "sigma_ln_Om": 0.10,            # 10% relative error -> sigma(ln Omega) = 0.10
        "sgwb_floor": None,
        "obs": None,
    },
    "D3_floor": {
        "name": "D2+DECIGO/BBO SGWB (10% rel + 1e-17 floor)",
        "n_data": 5,
        "sigma_ns": 0.0015,
        "sigma_r": 0.0005,
        "sigma_nT": 0.010,
        "sigma_dNeff": 0.03,
        "use_sgwb": True,
        "sigma_ln_Om": 0.10,
        "sgwb_floor": 1.0e-17,          # Realistic BBO/DECIGO noise floor in Omega_GW h^2
        "obs": None,
    },
}


def compute_loglik(obs_pred, obs_data, ds):
    """Gaussian log-likelihood (exact; constant cancels in Bayes factors)."""
    ll = (
        -0.5 * ((obs_pred[..., 0] - obs_data[0]) / ds["sigma_ns"]) ** 2
        - 0.5 * ((obs_pred[..., 1] - obs_data[1]) / ds["sigma_r"]) ** 2
        - 0.5 * ((obs_pred[..., 2] - obs_data[2]) / ds["sigma_nT"]) ** 2
        - 0.5 * ((obs_pred[..., 3] - obs_data[3]) / ds["sigma_dNeff"]) ** 2
    )
    if ds["use_sgwb"]:
        if ds.get("sgwb_floor") is None:
            ll = ll - 0.5 * ((obs_pred[..., 4] - obs_data[4]) / ds["sigma_ln_Om"]) ** 2
        else:
            om_pred = np.exp(np.clip(obs_pred[..., 4], -300.0, 50.0))
            om_obs = float(np.exp(np.clip(obs_data[4], -300.0, 50.0)))
            sig_om = max(ds["sigma_ln_Om"] * om_obs, ds["sgwb_floor"])
            ll = ll - 0.5 * ((om_pred - om_obs) / sig_om) ** 2
    return ll


def compute_fisher(model_key, theta0, ds):
    """Compute exact numerical Fisher matrix at theta0 via central differences."""
    cfg = MODELS[model_key]
    fn = cfg["fn"]
    bounds = cfg["bounds"]
    k = cfg["k"]
    sigmas = [ds["sigma_ns"], ds["sigma_r"], ds["sigma_nT"], ds["sigma_dNeff"]]
    if ds["use_sgwb"]:
        sigmas.append(ds["sigma_ln_Om"])
    sigmas = np.array(sigmas)

    jac = np.zeros((len(sigmas), k))
    for j in range(k):
        lo, hi = bounds[j]
        h = 1e-4 * (hi - lo)
        tp = np.array(theta0, dtype=float)
        tm = np.array(theta0, dtype=float)
        if tp[j] + h > hi:
            tp[j] = hi
            tm[j] = hi - 2 * h
        elif tm[j] - h < lo:
            tm[j] = lo
            tp[j] = lo + 2 * h
        else:
            tp[j] += h
            tm[j] -= h
        op = fn(tp)[: len(sigmas)]
        om = fn(tm)[: len(sigmas)]
        jac[:, j] = (op - om) / (tp[j] - tm[j])

    W = np.diag(1.0 / (sigmas ** 2))
    F = jac.T @ W @ jac
    eigvals = np.linalg.eigvalsh(F)
    max_e = float(np.max(eigvals))
    min_e = float(np.min(eigvals))
    cond = float(max_e / max(min_e, 1e-30))
    rank = int(np.sum(eigvals > 1e-12 * max(max_e, 1.0)))
    det_F = float(np.linalg.det(F))
    fom = float(np.sqrt(max(det_F, 0.0)))
    if rank == k and min_e > 1e-15:
        cov = np.linalg.inv(F)
        marg_sigma = [float(np.sqrt(max(cov[j, j], 0.0))) for j in range(k)]
    else:
        marg_sigma = [None] * k
    return {
        "F": F.tolist(),
        "eigvals": eigvals.tolist(),
        "cond": cond,
        "rank": rank,
        "k": k,
        "fom": fom,
        "marg_sigma": marg_sigma,
    }


def make_uniform_sample(bounds, shape):
    """Create a regular midpoint grid spanning prior space for volume fraction integration."""
    axes = []
    for (lo, hi), n in zip(bounds, shape):
        edges = np.linspace(lo, hi, n + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        axes.append(mids)
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=-1)


def main():
    t0 = time.time()
    print("Building subdivided Gauss-Legendre quadrature grids...")

    grids_fine = {}
    grids_coarse = {}
    preds_fine = {}
    preds_coarse = {}
    for mk, cfg in MODELS.items():
        pts_c, w_c = build_gl_nd(cfg["bounds"], *cfg["gl_coarse"])
        pts_f, w_f = build_gl_nd(cfg["bounds"], *cfg["gl_fine"])
        grids_coarse[mk] = (pts_c, w_c)
        grids_fine[mk] = (pts_f, w_f)
        preds_coarse[mk] = cfg["fn"](pts_c)
        preds_fine[mk] = cfg["fn"](pts_f)
        print(f"  {mk} ({cfg['name']}, k={cfg['k']}): coarse={len(pts_c)} pts, fine={len(pts_f)} pts")

    # ------------------------------------------------------------------
    # PART A: Real Current Data D1 (Planck18 + BK18 + P-ACT-LB + BBN)
    # ------------------------------------------------------------------
    print("\n=== PART A: Exact Bayesian Evidence on D1 ===")
    ds1 = DATASETS["D1"]
    d1_results = {}
    max_conv_err_d1 = 0.0

    for mk, cfg in MODELS.items():
        ll_c = compute_loglik(preds_coarse[mk], ds1["obs"], ds1)
        ll_f = compute_loglik(preds_fine[mk], ds1["obs"], ds1)
        lnZ_c = log_evidence_from_loglik(ll_c, grids_coarse[mk][1])
        lnZ_f = log_evidence_from_loglik(ll_f, grids_fine[mk][1])
        err = abs(lnZ_f - lnZ_c)
        max_conv_err_d1 = max(max_conv_err_d1, err)

        idx_best = int(np.argmax(ll_f))
        ll_max = float(ll_f[idx_best])
        theta_best = grids_fine[mk][0][idx_best].tolist()
        obs_best = preds_fine[mk][idx_best].tolist()
        k = cfg["k"]
        aic = float(2 * k - 2 * ll_max)
        bic = float(k * math.log(ds1["n_data"]) - 2 * ll_max)

        d1_results[mk] = {
            "name": cfg["name"],
            "k": k,
            "lnZ": lnZ_f,
            "lnZ_coarse": lnZ_c,
            "conv_err": err,
            "lnL_max": ll_max,
            "AIC": aic,
            "BIC": bic,
            "best_theta": theta_best,
            "best_obs": {
                "n_s": obs_best[0],
                "r": obs_best[1],
                "n_T": obs_best[2],
                "dN_eff": obs_best[3],
                "R_cons": float(-obs_best[1] / (8.0 * obs_best[2])) if abs(obs_best[2]) > 1e-15 else 1.0,
            },
        }

    lnZ_M0_d1 = d1_results["M0"]["lnZ"]
    lnZ_M1_d1 = d1_results["M1"]["lnZ"]
    aic_M0_d1 = d1_results["M0"]["AIC"]
    bic_M0_d1 = d1_results["M0"]["BIC"]
    for mk in MODELS:
        d1_results[mk]["lnB_vs_M0"] = d1_results[mk]["lnZ"] - lnZ_M0_d1
        d1_results[mk]["lnB_vs_M1"] = d1_results[mk]["lnZ"] - lnZ_M1_d1
        d1_results[mk]["dAIC_vs_M0"] = d1_results[mk]["AIC"] - aic_M0_d1
        d1_results[mk]["dBIC_vs_M0"] = d1_results[mk]["BIC"] - bic_M0_d1
        print(
            f"  {mk:4s} | lnZ={d1_results[mk]['lnZ']:8.4f} (err={d1_results[mk]['conv_err']:.1e}) "
            f"| lnB/M0={d1_results[mk]['lnB_vs_M0']:+7.3f} | lnB/M1={d1_results[mk]['lnB_vs_M1']:+7.3f} "
            f"| dAIC={d1_results[mk]['dAIC_vs_M0']:+6.2f} | dBIC={d1_results[mk]['dBIC_vs_M0']:+6.2f} "
            f"| best n_s={d1_results[mk]['best_obs']['n_s']:.4f} r={d1_results[mk]['best_obs']['r']:.5f}"
        )
    print(f"  Max D1 quadrature convergence error |lnZ_fine - lnZ_coarse| = {max_conv_err_d1:.3e}")

    # ------------------------------------------------------------------
    # PART B: Simultaneous Distinguishability Volume Fractions on D2 & D3
    # ------------------------------------------------------------------
    print("\n=== PART B: Simultaneous Distinguishability Volume Fractions (D2 & D3) ===")
    vol_results = {"D2": {}, "D3": {}, "D3_floor": {}}
    max_conv_err_future = 0.0
    max_conv_src = None

    candidates = ["M2", "M3a", "M3b", "M4a", "M4b", "M5"]

    for dk in ["D2", "D3", "D3_floor"]:
        ds = DATASETS[dk]
        print(f"\n--- Dataset {dk}: {ds['name']} ---")
        for mk in candidates:
            cfg = MODELS[mk]
            sample_pts = make_uniform_sample(cfg["bounds"], cfg["sample_shape"])
            sample_obs = cfg["fn"](sample_pts)
            n_pts = len(sample_pts)

            lnB0_arr = np.zeros(n_pts)
            lnB1_arr = np.zeros(n_pts)
            dAIC0_arr = np.zeros(n_pts)
            dBIC0_arr = np.zeros(n_pts)
            dAIC1_arr = np.zeros(n_pts)
            dBIC1_arr = np.zeros(n_pts)

            for i in range(n_pts):
                obs_i = sample_obs[i]

                ll0 = compute_loglik(preds_fine["M0"], obs_i, ds)
                ll1 = compute_loglik(preds_fine["M1"], obs_i, ds)
                lli = compute_loglik(preds_fine[mk], obs_i, ds)

                lnZ0 = log_evidence_from_loglik(ll0, grids_fine["M0"][1])
                lnZ1 = log_evidence_from_loglik(ll1, grids_fine["M1"][1])
                lnZi = log_evidence_from_loglik(lli, grids_fine[mk][1])

                lnB0_arr[i] = lnZi - lnZ0
                lnB1_arr[i] = lnZi - lnZ1

                # AIC / BIC using fine-grid max logL
                lmax0 = float(np.max(ll0))
                lmax1 = float(np.max(ll1))
                lmaxi = float(np.max(lli))
                n_d = ds["n_data"]
                aic0 = 2 * MODELS["M0"]["k"] - 2 * lmax0
                aic1 = 2 * MODELS["M1"]["k"] - 2 * lmax1
                aici = 2 * cfg["k"] - 2 * lmaxi
                bic0 = MODELS["M0"]["k"] * math.log(n_d) - 2 * lmax0
                bic1 = MODELS["M1"]["k"] * math.log(n_d) - 2 * lmax1
                bici = cfg["k"] * math.log(n_d) - 2 * lmaxi

                dAIC0_arr[i] = aici - aic0
                dBIC0_arr[i] = bici - bic0
                dAIC1_arr[i] = aici - aic1
                dBIC1_arr[i] = bici - bic1

                # Spot-check quadrature convergence on first, middle, last point
                if i in (0, n_pts // 2, n_pts - 1):
                    ll0_c = compute_loglik(preds_coarse["M0"], obs_i, ds)
                    ll1_c = compute_loglik(preds_coarse["M1"], obs_i, ds)
                    lli_c = compute_loglik(preds_coarse[mk], obs_i, ds)
                    e0 = abs(lnZ0 - log_evidence_from_loglik(ll0_c, grids_coarse["M0"][1]))
                    e1 = abs(lnZ1 - log_evidence_from_loglik(ll1_c, grids_coarse["M1"][1]))
                    ei = abs(lnZi - log_evidence_from_loglik(lli_c, grids_coarse[mk][1]))
                    err_i = max(e0, e1, ei)
                    if err_i > max_conv_err_future:
                        max_conv_err_future = err_i
                        max_conv_src = f"{dk}/{mk}/pt{i}(e0={e0:.2e},e1={e1:.2e},ei={ei:.2e})"

            sim3_mask = (lnB0_arr > 3.0) & (lnB1_arr > 3.0)
            sim5_mask = (lnB0_arr > 5.0) & (lnB1_arr > 5.0)
            v_m0_3 = float(np.mean(lnB0_arr > 3.0))
            v_m1_3 = float(np.mean(lnB1_arr > 3.0))
            v_sim_3 = float(np.mean(sim3_mask))
            v_sim_5 = float(np.mean(sim5_mask))

            best_idx = int(np.argmax(np.minimum(lnB0_arr, lnB1_arr)))
            vol_results[dk][mk] = {
                "name": cfg["name"],
                "k": cfg["k"],
                "n_grid_pts": n_pts,
                "vol_vs_M0_gt3": v_m0_3,
                "vol_vs_M1_gt3": v_m1_3,
                "vol_sim_gt3": v_sim_3,
                "vol_sim_gt5": v_sim_5,
                "median_lnB_M0": float(np.median(lnB0_arr)),
                "median_lnB_M1": float(np.median(lnB1_arr)),
                "max_lnB_M0": float(np.max(lnB0_arr)),
                "max_lnB_M1": float(np.max(lnB1_arr)),
                "max_min_lnB": float(np.min([lnB0_arr[best_idx], lnB1_arr[best_idx]])),
                "median_dAIC_M0": float(np.median(dAIC0_arr)),
                "median_dBIC_M0": float(np.median(dBIC0_arr)),
                "median_dAIC_M1": float(np.median(dAIC1_arr)),
                "median_dBIC_M1": float(np.median(dBIC1_arr)),
                "best_theta": sample_pts[best_idx].tolist(),
                "best_obs": {
                    "n_s": float(sample_obs[best_idx, 0]),
                    "r": float(sample_obs[best_idx, 1]),
                    "n_T": float(sample_obs[best_idx, 2]),
                    "dN_eff": float(sample_obs[best_idx, 3]),
                    "R_cons": float(-sample_obs[best_idx, 1] / (8.0 * sample_obs[best_idx, 2]))
                    if abs(sample_obs[best_idx, 2]) > 1e-15
                    else 1.0,
                },
            }
            print(
                f"  {mk:4s} | n={n_pts:2d} | V(>3,M0)={100*v_m0_3:5.1f}% | V(>3,M1)={100*v_m1_3:5.1f}% "
                f"| V_sim(>3)={100*v_sim_3:5.1f}% | V_sim(>5)={100*v_sim_5:5.1f}% "
                f"| med lnB=(M0:{np.median(lnB0_arr):+6.2f}, M1:{np.median(lnB1_arr):+6.2f}) "
                f"| peak min(lnB)={vol_results[dk][mk]['max_min_lnB']:+6.2f}"
            )

    print(f"\n  Max D2/D3 spot-check quadrature error = {max_conv_err_future:.3e} [{max_conv_src}]")

    # ------------------------------------------------------------------
    # PART C: Fisher Identifiability at Representative Benchmark Points
    # ------------------------------------------------------------------
    print("\n=== PART C: Fisher Identifiability at Representative Benchmarks ===")
    benchmarks = {
        "M0": [55.0],
        "M1": [55.0, -0.3],
        "M2": [55.0, 0.2],       # M_s/M ~ 1.58 (non-local regime)
        "M3a": [0.5, 8.0],       # xi=3.16, alphaP=1e8
        "M3b": [0.5, 8.0, 6.0],  # + dN_kin=6
        "M4a": [55.0, -0.5],     # xi_W=0.316
        "M4b": [55.0, -0.5, 0.15],
        "M5": [55.0, 0.12],      # f_RG=0.12
    }
    fisher_results = {}
    for mk in MODELS:
        fisher_results[mk] = {}
        for dk in ["D1", "D2", "D3"]:
            res = compute_fisher(mk, benchmarks[mk], DATASETS[dk])
            fisher_results[mk][dk] = res
        f2 = fisher_results[mk]["D2"]
        f3 = fisher_results[mk]["D3"]
        print(
            f"  {mk:4s} (k={MODELS[mk]['k']}) | D2 rank={f2['rank']}/{f2['k']} cond={f2['cond']:.2e} FoM={f2['fom']:.2e} "
            f"| D3 rank={f3['rank']}/{f3['k']} cond={f3['cond']:.2e} FoM={f3['fom']:.2e}"
        )

    # ------------------------------------------------------------------
    # PART D: Save JSON & CSV Summaries
    # ------------------------------------------------------------------
    summary = {
        "metadata": {
            "wave": "Wave 32 Track A9",
            "date": "2026-12-22",
            "method": "Subdivided Gauss-Legendre Quadrature (NO Laplace approximations)",
            "max_conv_err_d1": max_conv_err_d1,
            "max_conv_err_future": max_conv_err_future,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "D1": d1_results,
        "D2_D3_volume": vol_results,
        "fisher": fisher_results,
        "benchmarks": benchmarks,
    }
    json_path = os.path.join(OUT_DIR, "wave32_a9_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(OUT_DIR, "wave32_a9_scorecard.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "name", "k",
            "D1_lnB_vs_M0", "D1_lnB_vs_M1", "D1_dAIC_M0", "D1_dBIC_M0",
            "D2_Vsim_gt3_pct", "D2_Vsim_gt5_pct", "D2_med_lnB_M0", "D2_med_lnB_M1", "D2_peak_min_lnB",
            "D3_Vsim_gt3_pct", "D3_Vsim_gt5_pct", "D3_med_lnB_M0", "D3_med_lnB_M1", "D3_peak_min_lnB",
            "D2_Fisher_rank", "D3_Fisher_rank", "D3_Fisher_cond",
        ])
        for mk in ["M0", "M1"] + candidates:
            r1 = d1_results[mk]
            if mk in candidates:
                r2 = vol_results["D2"][mk]
                r3 = vol_results["D3"][mk]
                row_d2 = [
                    round(100 * r2["vol_sim_gt3"], 2),
                    round(100 * r2["vol_sim_gt5"], 2),
                    round(r2["median_lnB_M0"], 3),
                    round(r2["median_lnB_M1"], 3),
                    round(r2["max_min_lnB"], 3),
                ]
                row_d3 = [
                    round(100 * r3["vol_sim_gt3"], 2),
                    round(100 * r3["vol_sim_gt5"], 2),
                    round(r3["median_lnB_M0"], 3),
                    round(r3["median_lnB_M1"], 3),
                    round(r3["max_min_lnB"], 3),
                ]
            else:
                row_d2 = ["", "", "", "", ""]
                row_d3 = ["", "", "", "", ""]
            writer.writerow(
                [
                    mk, r1["name"], r1["k"],
                    round(r1["lnB_vs_M0"], 3), round(r1["lnB_vs_M1"], 3),
                    round(r1["dAIC_vs_M0"], 3), round(r1["dBIC_vs_M0"], 3),
                ]
                + row_d2
                + row_d3
                + [
                    f"{fisher_results[mk]['D2']['rank']}/{r1['k']}",
                    f"{fisher_results[mk]['D3']['rank']}/{r1['k']}",
                    f"{fisher_results[mk]['D3']['cond']:.2e}",
                ]
            )

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
