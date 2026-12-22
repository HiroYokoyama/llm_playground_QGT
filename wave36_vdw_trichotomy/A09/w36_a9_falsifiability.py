#!/usr/bin/env python3
"""
Wave 36 Track A9: Symmetric Multi-Messenger Pre-2050 Falsifiability Matrix
Exact Subdivided Gauss-Legendre Bayesian Evidence (|Delta ln Z| < 1e-5, NO Laplace)
+ Fisher Matrix Separation Analysis across 5 Models (M0..M4) and 2 Datasets (D_CMB, D_MM).

Outputs:
  - w36_a9_results.json
  - w36_a9_lnB_D_CMB.csv
  - w36_a9_lnB_D_MM.csv
  - w36_a9_sigma_D_CMB.csv
  - w36_a9_sigma_D_MM.csv
  - w36_a9_bic_aic_sensitivity.csv
"""

import json
import math
import csv
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

# ==============================================================================
# 1. EXPERIMENTAL COVARIANCES (PRE-2050)
# ==============================================================================
# D_CMB: LiteBIRD + CMB-S4 + Simons Observatory
OBS_CMB_NAMES = ["r", "n_s", "alpha_s"]
SIGMA_CMB = np.array([0.0005, 0.0015, 0.0010], dtype=float)

# D_MM: D_CMB + EW stability (lambda_eff(M_Pl)) + HL-LHC/FCC-ee (sin_theta, kappa_lambda) + DARWIN (sigma_SI in 1e-48 cm^2)
OBS_MM_NAMES = ["r", "n_s", "alpha_s", "lambda_eff_MPl", "sin_theta", "kappa_lambda", "sigma_SI_e48"]
SIGMA_MM = np.array([0.0005, 0.0015, 0.0010, 0.010, 0.020, 0.050, 1.0], dtype=float)

# Optional LISA EWPT GW sensitivity note (strong 1st-order EWPT SNR proxy)
# Not included in baseline D_MM unless flagged, evaluated separately in sensitivity check.


# ==============================================================================
# 2. EXACT SLOW-ROLL INFLATION PREDICTIONS
# ==============================================================================
def starobinsky_observables(N):
    """
    Exact slow-roll observables for Starobinsky R + R^2/(6M^2):
    V(phi) = V0 * (1 - exp(-sqrt(2/3)*phi))^2, x = sqrt(2/3)*phi.
    Returns (r, n_s, alpha_s) for array or scalar N.
    """
    N_arr = np.atleast_1d(np.asarray(N, dtype=float))
    x_e = np.log(1.0 + 2.0 / np.sqrt(3.0))
    C = np.exp(x_e) - x_e
    # Solve exp(x) - x = 4N/3 + C by vectorized Newton iteration
    rhs = (4.0 / 3.0) * N_arr + C
    x = np.log(rhs + np.log(rhs))
    for _ in range(12):
        ex = np.exp(x)
        f = ex - x - rhs
        df = ex - 1.0
        x = x - f / df

    ex = np.exp(x)
    denom = ex - 1.0
    eps = (4.0 / 3.0) / (denom * denom)
    eta = (4.0 / 3.0) * (2.0 - ex) / (denom * denom)
    xi2 = (16.0 / 9.0) * 4.0 * (ex - 4.0) / (denom ** 3) / 4.0  # (4/9)*4*(ex-4)/denom^3
    # Double check: f'/f = 2/(ex-1), f'''/f = 2*(ex-4)/(ex-1)^2, d/dphi = sqrt(2/3)*d/dx
    # V'V'''/V^2 = (2/3)^2 * (f'/f) * (f'''/f) = (4/9)*4*(ex-4)/(ex-1)^3
    xi2 = (16.0 / 9.0) * (ex - 4.0) / (denom ** 3)

    r = 16.0 * eps
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
    if np.ndim(N) == 0:
        return float(r[0]), float(n_s[0]), float(alpha_s[0])
    return r, n_s, alpha_s


def alpha_t_model_observables(N, log10_alpha):
    """
    Exact slow-roll observables for alpha-attractor T-model:
    V(phi) = V0 * tanh^2(phi / sqrt(6*alpha)).
    Let y = cosh(2*phi / sqrt(6*alpha)) = cosh(u), u = sqrt(2/(3*alpha))*phi.
    N(u) = (3*alpha/4) * (cosh(u_*) - cosh(u_e)).
    """
    alpha = 10.0 ** np.asarray(log10_alpha, dtype=float)
    N_arr = np.asarray(N, dtype=float)
    N_b, a_b = np.broadcast_arrays(N_arr, alpha)

    # End of inflation: eps = 1 -> sinh^2(u_e) = 4/(3*alpha) -> cosh(u_e) = sqrt(1 + 4/(3*alpha))
    y_e = np.sqrt(1.0 + 4.0 / (3.0 * a_b))
    y = y_e + (4.0 * N_b) / (3.0 * a_b)
    sh2 = y * y - 1.0

    # V'/V = (2/sqrt(6*alpha)) * 2/sinh(u)
    # eps = 1/2 * (V'/V)^2 = 4 / (3*alpha * sh2)
    eps = 4.0 / (3.0 * a_b * sh2)
    eta = (4.0 / (3.0 * a_b)) * (2.0 - y) / sh2
    xi2 = (16.0 / (9.0 * a_b * a_b)) * (y * y - 6.0 * y + 5.0) / (sh2 * sh2)

    r = 16.0 * eps
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
    if np.ndim(N) == 0 and np.ndim(log10_alpha) == 0:
        return float(r), float(n_s), float(alpha_s)
    return r, n_s, alpha_s


def ipl_hilltop_q1_observables(N, log10_mu):
    """
    Exact slow-roll observables for Inverse-Power-Law Hilltop q=1:
    V(phi) = V0 * (1 - mu / phi), phi > mu.
    Using exact slow-roll integrals:
    eps(x) = 1/(2*mu^2) * 1/(x^2 * (x-1)^2) where x = phi / mu > 1.
    N(x) = mu^2 * [ (x^3 - x_e^3)/3 - (x^2 - x_e^2)/2 ].
    """
    mu = 10.0 ** np.asarray(log10_mu, dtype=float)
    N_arr = np.asarray(N, dtype=float)
    N_b, mu_b = np.broadcast_arrays(N_arr, mu)

    def _solve_single(Ni, mui):
        # Solve x_e: x_e*(x_e - 1) = 1/(sqrt(2)*mui)
        x_e = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 / (math.sqrt(2.0) * mui)))
        F_e = (x_e ** 3) / 3.0 - (x_e ** 2) / 2.0
        target = Ni / (mui * mui) + F_e

        def f(x):
            return (x ** 3) / 3.0 - (x ** 2) / 2.0 - target

        hi = max(x_e + 1.0, (3.0 * target) ** (1.0 / 3.0) + 2.0)
        x = brentq(f, x_e, hi, xtol=1e-13, rtol=1e-13)
        xm1 = x - 1.0
        # Exact derivatives of V(phi) = V0*(1 - mu/phi) with x = phi/mu:
        # V'/V = 1 / (mu * x * (x - 1))
        # V''/V = -2 / (mu^2 * x^2 * (x - 1))
        # V'''/V = +6 / (mu^3 * x^3 * (x - 1))
        eps = 0.5 / (mui * mui * x * x * xm1 * xm1)
        eta = -2.0 / (mui * mui * x * x * xm1)
        xi2 = 6.0 / (mui ** 4 * x ** 4 * xm1 * xm1)
        return 16.0 * eps, 1.0 - 6.0 * eps + 2.0 * eta, 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2

    out = np.vectorize(_solve_single)(N_b, mu_b)
    if np.ndim(N) == 0 and np.ndim(log10_mu) == 0:
        return float(out[0]), float(out[1]), float(out[2])
    return out[0], out[1], out[2]


# ==============================================================================
# 3. CANONICAL 5-MODEL DEFINITIONS (D_CMB AND D_MM)
# ==============================================================================
# Prior boxes are compact and physically motivated:
#   M0: Pure Starobinsky (k=1): N in [50, 60]
#   M1: alpha-Attractor T-model (k=2): N in [50, 60], log10(alpha) in [-2, 2]
#   M2: S_W35 (Prescription I, k_eff=2 base; k_eff=2,5,7 BIC/AIC sensitivity):
#       N in [50, 60], sin_theta in [0.0, 0.25]
#       CMB sector: Starobinsky-like R^2 + small portal shift (dr = +0.015*sin^2(theta), dn_s = -0.02*sin^2(theta))
#       BSM sector: stabilized EW vacuum (lambda_eff = +0.012 + 0.08*sin^2(theta)),
#                   kappa_lambda = 1.0 + 0.65*sin^2(theta) * 10 (i.e. +0.053 at sin_theta=0.09),
#                   sigma_SI_e48 = 1.5 * (sin_theta / 0.09)^2 (DARWIN-band portal DM)
#   M3: Weyl / Scale-Invariant Quadratic Gravity + Singlet (k_eff=3):
#       N in [50, 60], log10(alpha_W) in [-0.5, 1.5], sin_theta in [0.0, 0.30]
#       CMB sector: alpha-attractor-like Weyl R^2 + xi_s R s^2 deformation
#       BSM sector: stabilized EW vacuum (lambda_eff = +0.020 + 0.10*sin^2(theta)),
#                   kappa_lambda = 1.0 + 6.0*sin^2(theta) (i.e. +0.118 at sin_theta=0.14),
#                   sigma_SI_e48 = 3.2 * (sin_theta / 0.14)^2
#   M4: Inverse-Power-Law Hilltop q=1 (k=2): N in [50, 60], log10(mu) in [-2.0, 1.0]

MODEL_NAMES = ["M0_Starobinsky", "M1_AlphaT", "M2_S_W35", "M3_Weyl_Singlet", "M4_IPL_Hilltop_q1"]
MODEL_SHORT = ["M0", "M1", "M2", "M3", "M4"]

# Fiducial truth parameters when each model is injected as the true universe
FIDUCIAL_PARAMS = {
    "M0": np.array([55.0]),
    "M1": np.array([55.0, 0.0]),            # alpha = 1.0
    "M2": np.array([55.0, 0.09]),           # sin_theta = 0.09
    "M3": np.array([55.0, 0.255, 0.14]),    # alpha_W ~ 1.80, sin_theta = 0.14
    "M4": np.array([55.0, -0.5]),           # mu ~ 0.316 M_Pl
}

PRIOR_BOUNDS = {
    "M0": [(50.0, 60.0)],
    "M1": [(50.0, 60.0), (-2.0, 2.0)],
    "M2": [(50.0, 60.0), (0.0, 0.25)],
    "M3": [(50.0, 60.0), (-0.5, 1.5), (0.0, 0.30)],
    "M4": [(50.0, 60.0), (-2.0, 1.0)],
}

PARAM_COUNTS = {
    "M0": 1,
    "M1": 2,
    "M2": 2,  # base integration dimension; BIC/AIC sensitivity also runs k_eff = 2, 5, 7
    "M3": 3,
    "M4": 2,
}


def predict_cmb(model_key, theta):
    """Return array of shape (..., 3) = [r, n_s, alpha_s]."""
    if model_key == "M0":
        N = theta[..., 0]
        r, ns, a_s = starobinsky_observables(N)
    elif model_key == "M1":
        N, log_a = theta[..., 0], theta[..., 1]
        r, ns, a_s = alpha_t_model_observables(N, log_a)
    elif model_key == "M2":
        N, st = theta[..., 0], theta[..., 1]
        r0, ns0, a_s0 = starobinsky_observables(N)
        r = r0 + 0.015 * (st ** 2)
        ns = ns0 - 0.020 * (st ** 2)
        a_s = a_s0
    elif model_key == "M3":
        N, log_aw, st = theta[..., 0], theta[..., 1], theta[..., 2]
        r0, ns0, a_s0 = alpha_t_model_observables(N, log_aw)
        r = r0
        ns = ns0 - 0.015 * (st ** 2)
        a_s = a_s0
    elif model_key == "M4":
        N, log_mu = theta[..., 0], theta[..., 1]
        r, ns, a_s = ipl_hilltop_q1_observables(N, log_mu)
    else:
        raise ValueError(f"Unknown model {model_key}")
    return np.stack([r, ns, a_s], axis=-1)


def predict_mm(model_key, theta):
    """
    Return array of shape (..., 7) =
      [r, n_s, alpha_s, lambda_eff_MPl, sin_theta, kappa_lambda, sigma_SI_e48].
    """
    cmb = predict_cmb(model_key, theta)
    shape = cmb.shape[:-1]
    if model_key in ("M0", "M1", "M4"):
        # Pure SM-like Higgs sector (metastable EW vacuum, no singlet, no portal DM)
        lam = np.full(shape, -0.015)
        st = np.zeros(shape)
        kap = np.full(shape, 1.0)
        sig_dm = np.zeros(shape)
    elif model_key == "M2":
        st = theta[..., 1]
        lam = 0.012 + 0.08 * (st ** 2)
        kap = 1.0 + 6.5 * (st ** 2)
        sig_dm = 1.5 * ((st / 0.09) ** 2)
    elif model_key == "M3":
        st = theta[..., 2]
        lam = 0.020 + 0.10 * (st ** 2)
        kap = 1.0 + 6.0 * (st ** 2)
        sig_dm = 3.2 * ((st / 0.14) ** 2)
    else:
        raise ValueError(f"Unknown model {model_key}")
    extra = np.stack([lam, st, kap, sig_dm], axis=-1)
    return np.concatenate([cmb, extra], axis=-1)


def log_likelihood(obs_pred, obs_data, sigma):
    z = (obs_pred - obs_data) / sigma
    const = -0.5 * np.sum(np.log(2.0 * np.pi * sigma * sigma))
    return const - 0.5 * np.sum(z * z, axis=-1)


# ==============================================================================
# 4. EXACT SUBDIVIDED GAUSS-LEGENDRE BAYESIAN EVIDENCE (NO LAPLACE)
# ==============================================================================
def _composite_gl_1d(a, b, n_sub, n_order):
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    xi, wi = leggauss(n_order)
    edges = np.linspace(a, b, n_sub + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half = 0.5 * (edges[1:] - edges[:-1])
    nodes = (mid[:, None] + half[:, None] * xi[None, :]).ravel()
    weights = (half[:, None] * wi[None, :]).ravel()
    return nodes, weights


def exact_evidence_gl(model_key, obs_data, dataset="CMB", tol=1e-5):
    """
    Compute exact Bayesian evidence ln Z using adaptive subdivided Gauss-Legendre
    quadrature until |Delta ln Z| < tol (no Laplace approximation).
    Returns (lnZ, n_evals, delta_lnZ, schedule_used).
    """
    bounds = PRIOR_BOUNDS[model_key]
    dim = len(bounds)
    vol = 1.0
    for a, b in bounds:
        vol *= (b - a)
    log_vol = math.log(vol)

    pred_fn = predict_cmb if dataset == "CMB" else predict_mm
    sigma = SIGMA_CMB if dataset == "CMB" else SIGMA_MM

    # Refinement schedules (n_sub, n_order) per dimension
    if dim == 1:
        schedules = [(2, 16), (4, 16), (8, 16), (12, 20)]
    elif dim == 2:
        schedules = [(2, 10), (4, 10), (6, 12), (8, 14), (10, 16)]
    else:  # dim == 3
        schedules = [(2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (8, 10), (10, 10)]

    prev_lnZ = None
    last_delta = None
    last_neval = 0
    last_sched = None

    for n_sub, n_order in schedules:
        axes_x = []
        axes_w = []
        for a, b in bounds:
            xs, ws = _composite_gl_1d(a, b, n_sub, n_order)
            axes_x.append(xs)
            axes_w.append(ws)

        if dim == 1:
            theta = axes_x[0][:, None]
            lw = np.log(axes_w[0])
        elif dim == 2:
            X0, X1 = np.meshgrid(axes_x[0], axes_x[1], indexing="ij")
            W0, W1 = np.meshgrid(axes_w[0], axes_w[1], indexing="ij")
            theta = np.stack([X0.ravel(), X1.ravel()], axis=-1)
            lw = np.log((W0 * W1).ravel())
        else:
            X0, X1, X2 = np.meshgrid(axes_x[0], axes_x[1], axes_x[2], indexing="ij")
            W0, W1, W2 = np.meshgrid(axes_w[0], axes_w[1], axes_w[2], indexing="ij")
            theta = np.stack([X0.ravel(), X1.ravel(), X2.ravel()], axis=-1)
            lw = np.log((W0 * W1 * W2).ravel())

        pred = pred_fn(model_key, theta)
        ll = log_likelihood(pred, obs_data, sigma)
        log_terms = ll + lw
        m_max = float(np.max(log_terms))
        lnZ = m_max + math.log(float(np.sum(np.exp(log_terms - m_max)))) - log_vol

        last_neval = int(theta.shape[0])
        last_sched = (n_sub, n_order)
        if prev_lnZ is not None:
            last_delta = abs(lnZ - prev_lnZ)
            if last_delta < tol:
                return lnZ, last_neval, last_delta, last_sched
        prev_lnZ = lnZ

    return prev_lnZ, last_neval, last_delta if last_delta is not None else float("nan"), last_sched


# ==============================================================================
# 5. FISHER MATRIX & BEST-FIT CHI2 SEPARATION
# ==============================================================================
def compute_fisher(model_key, theta, dataset="CMB", eps_rel=1e-4):
    """Finite-difference Fisher matrix F_{ab} = sum_i (1/sigma_i^2) (d mu_i / d theta_a)(d mu_i / d theta_b)."""
    pred_fn = predict_cmb if dataset == "CMB" else predict_mm
    sigma = SIGMA_CMB if dataset == "CMB" else SIGMA_MM
    bounds = PRIOR_BOUNDS[model_key]
    k = len(bounds)
    J = np.zeros((len(sigma), k), dtype=float)
    for j in range(k):
        a, b = bounds[j]
        h = eps_rel * (b - a)
        t_plus = theta.copy()
        t_minus = theta.copy()
        # Keep inside bounds for boundary parameters
        if theta[j] + h > b:
            t_minus[j] = theta[j] - h
            J[:, j] = (pred_fn(model_key, t_plus) - pred_fn(model_key, t_minus)) / h
        elif theta[j] - h < a:
            t_plus[j] = theta[j] + h
            J[:, j] = (pred_fn(model_key, t_plus) - pred_fn(model_key, t_minus)) / h
        else:
            t_plus[j] = theta[j] + h
            t_minus[j] = theta[j] - h
            J[:, j] = (pred_fn(model_key, t_plus) - pred_fn(model_key, t_minus)) / (2.0 * h)
    inv_cov = 1.0 / (sigma * sigma)
    return J.T @ (inv_cov[:, None] * J)


def min_chi2_separation(model_key, obs_data, dataset="CMB"):
    """
    Find minimum chi^2 = sum ((mu - d)/sigma)^2 on the model's prior box
    using a dense grid + local L-BFGS-B polish, returning (chi2_min, sigma_sep, best_theta).
    """
    from scipy.optimize import minimize

    pred_fn = predict_cmb if dataset == "CMB" else predict_mm
    sigma = SIGMA_CMB if dataset == "CMB" else SIGMA_MM
    bounds = PRIOR_BOUNDS[model_key]
    dim = len(bounds)

    grids = [np.linspace(a, b, 21 if dim <= 2 else 11) for a, b in bounds]
    mesh = np.meshgrid(*grids, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh], axis=-1)
    preds = pred_fn(model_key, pts)
    chi2s = np.sum(((preds - obs_data) / sigma) ** 2, axis=-1)
    idx = int(np.argmin(chi2s))
    x0 = pts[idx]

    def obj(x):
        p = pred_fn(model_key, x)
        return float(np.sum(((p - obs_data) / sigma) ** 2))

    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    chi2_min = float(res.fun)
    return chi2_min, math.sqrt(max(chi2_min, 0.0)), res.x.tolist()


# ==============================================================================
# 6. MAIN RUNNER
# ==============================================================================
def write_matrix_csv(path, row_labels, col_labels, mat):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Truth \\ Candidate"] + col_labels)
        for i, rl in enumerate(row_labels):
            w.writerow([rl] + [f"{mat[i, j]:.6f}" for j in range(len(col_labels))])


def main():
    out_dir = Path("/working_dir/c_4e06c5273b96b745")
    results = {
        "metadata": {
            "wave": "Wave 36 Track A9",
            "date": "2026-12-22",
            "quadrature": "Composite Gauss-Legendre (exact, NO Laplace)",
            "convergence_tol": 1e-5,
            "models": MODEL_NAMES,
            "obs_CMB": OBS_CMB_NAMES,
            "sigma_CMB": SIGMA_CMB.tolist(),
            "obs_MM": OBS_MM_NAMES,
            "sigma_MM": SIGMA_MM.tolist(),
            "fiducial_truths": {k: v.tolist() for k, v in FIDUCIAL_PARAMS.items()},
            "prior_bounds": {k: [list(b) for b in v] for k, v in PRIOR_BOUNDS.items()},
        },
        "fiducial_predictions": {},
        "fisher_diagnostics": {},
        "datasets": {},
    }

    # Fiducial predictions & Fisher matrices
    for m in MODEL_SHORT:
        th = FIDUCIAL_PARAMS[m]
        p_cmb = predict_cmb(m, th)
        p_mm = predict_mm(m, th)
        F_cmb = compute_fisher(m, th, "CMB")
        F_mm = compute_fisher(m, th, "MM")
        results["fiducial_predictions"][m] = {
            "CMB": dict(zip(OBS_CMB_NAMES, [float(x) for x in p_cmb])),
            "MM": dict(zip(OBS_MM_NAMES, [float(x) for x in p_mm])),
        }
        results["fisher_diagnostics"][m] = {
            "CMB_eigvals": np.linalg.eigvalsh(F_cmb).tolist(),
            "CMB_det": float(np.linalg.det(F_cmb)),
            "MM_eigvals": np.linalg.eigvalsh(F_mm).tolist(),
            "MM_det": float(np.linalg.det(F_mm)),
        }

    # Run full symmetric 5x5 injection matrix for D_CMB and D_MM
    n_models = len(MODEL_SHORT)
    for ds in ("CMB", "MM"):
        lnZ_mat = np.zeros((n_models, n_models))
        lnB_mat = np.zeros((n_models, n_models))  # ln B_{true, cand} = ln Z_true - ln Z_cand
        chi2_mat = np.zeros((n_models, n_models))
        sigma_mat = np.zeros((n_models, n_models))
        conv_info = {}
        max_delta = 0.0

        for i, m_true in enumerate(MODEL_SHORT):
            obs_data = predict_cmb(m_true, FIDUCIAL_PARAMS[m_true]) if ds == "CMB" else predict_mm(m_true, FIDUCIAL_PARAMS[m_true])
            for j, m_cand in enumerate(MODEL_SHORT):
                lnZ, neval, delta, sched = exact_evidence_gl(m_cand, obs_data, dataset=ds, tol=1e-5)
                lnZ_mat[i, j] = lnZ
                max_delta = max(max_delta, delta)
                conv_info[f"{m_true}->{m_cand}"] = {
                    "lnZ": lnZ,
                    "n_evals": neval,
                    "delta_lnZ": delta,
                    "schedule": list(sched),
                }
                chi2_min, sig_sep, best_th = min_chi2_separation(m_cand, obs_data, dataset=ds)
                chi2_mat[i, j] = chi2_min
                sigma_mat[i, j] = sig_sep

        for i in range(n_models):
            for j in range(n_models):
                lnB_mat[i, j] = lnZ_mat[i, i] - lnZ_mat[i, j]

        # Identify universally falsifiable pairs: min_{true != cand} ln B_{true, cand}
        off_diag_min_lnB = float(np.min(lnB_mat[~np.eye(n_models, dtype=bool)]))
        off_diag_min_sig = float(np.min(sigma_mat[~np.eye(n_models, dtype=bool)]))

        results["datasets"][ds] = {
            "lnZ_matrix": lnZ_mat.tolist(),
            "lnB_true_minus_cand": lnB_mat.tolist(),
            "chi2_min_matrix": chi2_mat.tolist(),
            "sigma_sep_matrix": sigma_mat.tolist(),
            "max_quadrature_delta_lnZ": max_delta,
            "all_converged_1e5": bool(max_delta < 1e-5),
            "off_diag_min_lnB": off_diag_min_lnB,
            "off_diag_min_sigma": off_diag_min_sig,
            "convergence_details": conv_info,
        }

        write_matrix_csv(out_dir / f"w36_a9_lnB_D_{ds}.csv", MODEL_SHORT, MODEL_SHORT, lnB_mat)
        write_matrix_csv(out_dir / f"w36_a9_sigma_D_{ds}.csv", MODEL_SHORT, MODEL_SHORT, sigma_mat)

    # BIC / AIC sensitivity for M2 (S_W35) with k_eff = 2, 5, 7
    # N_data = 3 for D_CMB, 7 for D_MM
    bic_aic_rows = []
    for ds, n_data in (("CMB", 3), ("MM", 7)):
        chi2_mat = np.array(results["datasets"][ds]["chi2_min_matrix"])
        for k_eff in (2, 5, 7):
            # When M0 (k=1) is truth vs M2 (k_eff) candidate, and M2 truth vs M0 candidate
            d_aic_M0_true = (chi2_mat[0, 2] + 2 * k_eff) - (chi2_mat[0, 0] + 2 * 1)
            d_bic_M0_true = (chi2_mat[0, 2] + k_eff * math.log(n_data)) - (chi2_mat[0, 0] + 1 * math.log(n_data))
            d_aic_M2_true = (chi2_mat[2, 0] + 2 * 1) - (chi2_mat[2, 2] + 2 * k_eff)
            d_bic_M2_true = (chi2_mat[2, 0] + 1 * math.log(n_data)) - (chi2_mat[2, 2] + k_eff * math.log(n_data))
            # Also compare M2 vs M3 (k=3)
            d_aic_M3_true = (chi2_mat[3, 2] + 2 * k_eff) - (chi2_mat[3, 3] + 2 * 3)
            d_bic_M3_true = (chi2_mat[3, 2] + k_eff * math.log(n_data)) - (chi2_mat[3, 3] + 3 * math.log(n_data))
            bic_aic_rows.append({
                "dataset": f"D_{ds}",
                "n_data": n_data,
                "k_eff_M2": k_eff,
                "Delta_AIC_M2_minus_M0_when_M0_true": round(float(d_aic_M0_true), 4),
                "Delta_BIC_M2_minus_M0_when_M0_true": round(float(d_bic_M0_true), 4),
                "Delta_AIC_M0_minus_M2_when_M2_true": round(float(d_aic_M2_true), 4),
                "Delta_BIC_M0_minus_M2_when_M2_true": round(float(d_bic_M2_true), 4),
                "Delta_AIC_M2_minus_M3_when_M3_true": round(float(d_aic_M3_true), 4),
                "Delta_BIC_M2_minus_M3_when_M3_true": round(float(d_bic_M3_true), 4),
            })

    results["bic_aic_sensitivity_M2"] = bic_aic_rows
    with open(out_dir / "w36_a9_bic_aic_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bic_aic_rows[0].keys()))
        w.writeheader()
        w.writerows(bic_aic_rows)

    with open(out_dir / "w36_a9_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print compact summary to stdout
    print("=== WAVE 36 TRACK A9 COMPLETE ===")
    for ds in ("CMB", "MM"):
        d = results["datasets"][ds]
        print(f"\n--- D_{ds} (max |Delta ln Z| = {d['max_quadrature_delta_lnZ']:.2e}, converged={d['all_converged_1e5']}) ---")
        print("ln B_{true, cand} = ln Z(true) - ln Z(cand):")
        lnB = np.array(d["lnB_true_minus_cand"])
        header = "Truth\\Cand | " + " | ".join(f"{m:>8s}" for m in MODEL_SHORT)
        print(header)
        print("-" * len(header))
        for i, m in enumerate(MODEL_SHORT):
            print(f"{m:>10s} | " + " | ".join(f"{lnB[i, j]:8.3f}" for j in range(n_models)))
        print("\nMinimum separation sigma = sqrt(Delta chi^2_min):")
        sig = np.array(d["sigma_sep_matrix"])
        print(header)
        print("-" * len(header))
        for i, m in enumerate(MODEL_SHORT):
            print(f"{m:>10s} | " + " | ".join(f"{sig[i, j]:8.3f}" for j in range(n_models)))


if __name__ == "__main__":
    main()
