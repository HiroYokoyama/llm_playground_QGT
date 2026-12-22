#!/usr/bin/env python3
"""
Wave 37 Track A8: Realistic Non-Diagonal Multi-Messenger Covariance &
2028-2050 Experimental Falsification Roadmap for the Master Trichotomy.

Computes:
1. Non-diagonal covariance matrices across 4 staged experimental epochs (2028-2050)
   with explicit physical correlations:
     - rho(n_s, r) = -0.25
     - rho(n_s, alpha_s) = -0.35
     - rho(r, alpha_s) = +0.10
     - rho(sin_theta, kappa_lambda) = +0.60
     - rho(sin_theta, delta_sigma_Zh) = -0.30
     - rho(kappa_lambda, delta_sigma_Zh) = -0.20
     - Correlated (m_t, alpha_s(M_Z)) propagation into min(lambda_H) with rho(m_t, alpha_s) = -0.35
2. Exact composite (subdivided) Gauss-Legendre Bayesian Evidence (|Delta ln Z| < 1e-5 verified)
   over N_* in [50, 60] for all 5 models across the 3 Master Trichotomy branches:
     - Branch I: M0 (Starobinsky R^2), M2 (S_W35 stabilized Higgs-portal)
     - Branch II: M4 (IPL Hilltop q=1)
     - Branch III: M5 (Warm Linear c=1)
     - Plus: M3 (Weyl / Scale-Invariant R^2)
3. Fisher separation (Mahalanobis sigma) matrices (both non-diagonal W37 and diagonal W36 baseline).
4. Year-by-year (2028-2050) falsification matrix giving exact first year & epoch
   reaching 3-sigma exclusion and 5-sigma (|ln B| > 5) decisive falsification.

All outputs are saved as JSON/CSV in /working_dir/c_74b5ff8dc9891844/.
"""

import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, log_ndtr

OUTDIR = Path("/working_dir/c_74b5ff8dc9891844")
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Model definitions (canonical analytical predictions as functions of N_*)
# ---------------------------------------------------------------------------
MODELS = ["M0", "M2", "M3", "M4", "M5"]
MODEL_META = {
    "M0": {"name": "Starobinsky R^2", "branch": "Branch I"},
    "M2": {"name": "S_W35 (Starobinsky + Portal)", "branch": "Branch I"},
    "M3": {"name": "Weyl / SI R^2", "branch": "Weyl/SI"},
    "M4": {"name": "IPL Hilltop q=1", "branch": "Branch II"},
    "M5": {"name": "Warm Linear c=1", "branch": "Branch III"},
}

# Observable vector order (7 Gaussian-likelihood observables):
# [n_s, r, alpha_s, sin_theta, kappa_lambda, delta_sigma_Zh, min_lambda_H]
OBS_NAMES = [
    "n_s",
    "r",
    "alpha_s",
    "sin_theta",
    "kappa_lambda",
    "delta_sigma_Zh",
    "min_lambda_H",
]

# Prior bounds on e-foldings N_*
N_MIN, N_MAX = 50.0, 60.0
N_REF = 55.0  # Fiducial Asimov truth e-foldings


def model_vector(model: str, N: float) -> np.ndarray:
    """Return 7-element observable vector [n_s, r, alpha_s, sin_th, k_lam, d_sigZh, min_lamH]."""
    if model == "M0":
        ns = 1.0 - 2.0 / N
        r = 12.0 / (N * N)
        alphas = -2.0 / (N * N)
        sin_th, k_lam, d_sig_zh, min_lam = 0.0, 1.00, 0.0, -0.0150
    elif model == "M2":
        ns = 1.0 - 2.0 / N
        r = 12.0 / (N * N)
        alphas = -2.0 / (N * N)
        sin_th = 0.080
        k_lam = 1.080
        d_sig_zh = -(sin_th ** 2)  # -0.0064
        min_lam = +0.0050  # Portal-stabilized absolute stability
    elif model == "M3":
        ns = 1.0 - 2.0 / N - 0.0020 * (55.0 / N)
        r = 10.5 / (N * N)
        alphas = -2.0 / (N * N)
        sin_th = 0.045
        k_lam = 1.030
        d_sig_zh = -(sin_th ** 2)  # -0.002025
        min_lam = +0.0010  # Near-critical SI stability
    elif model == "M4":
        ns = 1.0 - 2.25 / N
        r = 1.50 / (N * N)
        alphas = -2.25 / (N * N)
        sin_th, k_lam, d_sig_zh, min_lam = 0.0, 1.00, 0.0, -0.0150
    elif model == "M5":
        ns = 1.0 - 1.70 / N
        r = 1.0e-5
        alphas = -0.35 / (N * N)
        sin_th, k_lam, d_sig_zh, min_lam = 0.0, 1.00, 0.0, -0.0150
    else:
        raise ValueError(f"Unknown model: {model}")
    return np.array([ns, r, alphas, sin_th, k_lam, d_sig_zh, min_lam], dtype=float)


def model_bounds_pred(model: str) -> dict:
    """Return non-negative observables subject to upper-limit likelihoods."""
    if model == "M0":
        return {"gamma_m1": 0.0, "BR_inv": 0.0, "sigma_SI": 0.0}
    elif model == "M2":
        return {"gamma_m1": 0.0, "BR_inv": 0.0060, "sigma_SI": 2.0e-49}
    elif model == "M3":
        return {"gamma_m1": 3.0e-7, "BR_inv": 0.0010, "sigma_SI": 0.0}
    elif model == "M4":
        return {"gamma_m1": 0.0, "BR_inv": 0.0, "sigma_SI": 0.0}
    elif model == "M5":
        return {"gamma_m1": 0.0, "BR_inv": 0.0, "sigma_SI": 0.0}
    raise ValueError(f"Unknown model: {model}")


# ---------------------------------------------------------------------------
# 2. Epoch specifications & correlated covariance builder
# ---------------------------------------------------------------------------
EPOCHS = [
    {
        "id": "E1",
        "label": "Epoch 1 (2028-2030): SO + DESI DR3 + BepiColombo + LZ-full",
        "year_mid": 2029.0,
        "year_range": [2028, 2030],
        "sig_ns": 0.0020,
        "sig_r": 0.0030,
        "sig_alphas": 0.0030,
        "sig_sin_th": 0.18,
        "sig_k_lam": 1.50,
        "sig_d_sigZh": 0.040,
        "sig_mt_GeV": 0.30,
        "sig_alphas_MZ": 0.0009,
        "sig_min_lam_th": 0.0020,
        "lim_gamma_m1_95": 2.0e-6,
        "lim_BR_inv_95": 0.080,
        "lim_sigma_SI_90": 1.4e-48,
    },
    {
        "id": "E2",
        "label": "Epoch 2 (2033-2036): LiteBIRD + Euclid + HL-LHC",
        "year_mid": 2034.5,
        "year_range": [2033, 2036],
        "sig_ns": 0.0018,
        "sig_r": 0.0010,
        "sig_alphas": 0.0022,
        "sig_sin_th": 0.10,
        "sig_k_lam": 0.50,
        "sig_d_sigZh": 0.020,
        "sig_mt_GeV": 0.20,
        "sig_alphas_MZ": 0.0006,
        "sig_min_lam_th": 0.0020,
        "lim_gamma_m1_95": 1.5e-6,
        "lim_BR_inv_95": 0.025,
        "lim_sigma_SI_90": 1.0e-48,
    },
    {
        "id": "E3",
        "label": "Epoch 3 (2038-2042): CMB-S4 + DARWIN/XLZD",
        "year_mid": 2040.0,
        "year_range": [2038, 2042],
        "sig_ns": 0.0015,
        "sig_r": 0.0005,
        "sig_alphas": 0.0010,
        "sig_sin_th": 0.08,
        "sig_k_lam": 0.45,
        "sig_d_sigZh": 0.015,
        "sig_mt_GeV": 0.15,
        "sig_alphas_MZ": 0.0004,
        "sig_min_lam_th": 0.0018,
        "lim_gamma_m1_95": 1.0e-6,
        "lim_BR_inv_95": 0.020,
        "lim_sigma_SI_90": 1.5e-49,
    },
    {
        "id": "E4",
        "label": "Epoch 4 (2045-2050): FCC-ee + CMB-S4/LiteBIRD + XLZD",
        "year_mid": 2047.5,
        "year_range": [2045, 2050],
        "sig_ns": 0.0015,
        "sig_r": 0.0005,
        "sig_alphas": 0.0010,
        "sig_sin_th": 0.02,
        "sig_k_lam": 0.15,
        "sig_d_sigZh": 0.002,
        "sig_mt_GeV": 0.02,
        "sig_alphas_MZ": 0.0001,
        "sig_min_lam_th": 0.0010,
        "lim_gamma_m1_95": 5.0e-7,
        "lim_BR_inv_95": 0.003,
        "lim_sigma_SI_90": 1.0e-49,
    },
]

# Correlated RG propagation of (m_t, alpha_s(M_Z)) into min(lambda_H)
# Standard 2-loop/3-loop SM sensitivity at mu ~ 1e10-1e11 GeV:
D_LAM_D_MT = -0.020       # per GeV
D_LAM_D_ALPHAS = +0.006   # per 0.001 in alpha_s(M_Z)
RHO_MT_ALPHAS = -0.35


def sigma_min_lambda_H(sig_mt: float, sig_alphas_MZ: float, sig_th: float) -> float:
    """Propagate correlated (m_t, alpha_s(M_Z)) uncertainty + theory residual into min(lambda_H)."""
    g = np.array([D_LAM_D_MT, D_LAM_D_ALPHAS / 0.001], dtype=float)
    cov_sm = np.array([
        [sig_mt ** 2, RHO_MT_ALPHAS * sig_mt * sig_alphas_MZ],
        [RHO_MT_ALPHAS * sig_mt * sig_alphas_MZ, sig_alphas_MZ ** 2],
    ])
    var_param = float(g @ cov_sm @ g)
    return math.sqrt(var_param + sig_th ** 2)


def build_covariance(spec: dict, diagonal_only: bool = False) -> tuple[np.ndarray, dict]:
    """Build 7x7 covariance matrix and verify positive definiteness."""
    sig_lam = sigma_min_lambda_H(spec["sig_mt_GeV"], spec["sig_alphas_MZ"], spec["sig_min_lam_th"])
    sigmas = np.array([
        spec["sig_ns"],
        spec["sig_r"],
        spec["sig_alphas"],
        spec["sig_sin_th"],
        spec["sig_k_lam"],
        spec["sig_d_sigZh"],
        sig_lam,
    ], dtype=float)

    R = np.eye(7, dtype=float)
    if not diagonal_only:
        # CMB block: (0=n_s, 1=r, 2=alpha_s)
        R[0, 1] = R[1, 0] = -0.25
        R[0, 2] = R[2, 0] = -0.35
        R[1, 2] = R[2, 1] = +0.10
        # Higgs block: (3=sin_theta, 4=kappa_lambda, 5=delta_sigma_Zh)
        R[3, 4] = R[4, 3] = +0.60
        R[3, 5] = R[5, 3] = -0.30
        R[4, 5] = R[5, 4] = -0.20

    D = np.diag(sigmas)
    cov = D @ R @ D
    eigs_R = np.linalg.eigvalsh(R)
    eigs_C = np.linalg.eigvalsh(cov)
    assert np.all(eigs_R > 0), f"Correlation matrix not PD: {eigs_R}"
    assert np.all(eigs_C > 0), f"Covariance matrix not PD: {eigs_C}"
    diag_info = {
        "sig_min_lambda_H": sig_lam,
        "min_eig_R": float(eigs_R.min()),
        "max_eig_R": float(eigs_R.max()),
        "cond_R": float(eigs_R.max() / eigs_R.min()),
        "det_R": float(np.linalg.det(R)),
    }
    return cov, diag_info


# ---------------------------------------------------------------------------
# 3. Upper-bound log-likelihood & composite Gauss-Legendre Bayesian Evidence
# ---------------------------------------------------------------------------
def log_upper_bound_penalty(true_model: str, test_model: str, spec: dict, include_bounds: bool = True) -> float:
    """
    Asimov expected log-likelihood penalty from upper-bound channels:
      - BepiColombo PPN |gamma - 1|
      - Higgs BR_inv
      - Direct detection sigma_SI
    Uses half-normal / Gaussian measurement centered at true_model value with
    sigma = lim_CL / z_CL (exact Asimov expectation delta chi^2 / 2).
    """
    if not include_bounds:
        return 0.0
    t = model_bounds_pred(true_model)
    p = model_bounds_pred(test_model)

    # 95% two-sided for |gamma-1|, 95% one-sided for BR_inv, 90% one-sided for sigma_SI
    sig_g = spec["lim_gamma_m1_95"] / 1.96
    sig_br = spec["lim_BR_inv_95"] / 1.64485
    sig_dm = spec["lim_sigma_SI_90"] / 1.28155

    ll = -0.5 * ((p["gamma_m1"] - t["gamma_m1"]) / sig_g) ** 2
    ll += -0.5 * ((p["BR_inv"] - t["BR_inv"]) / sig_br) ** 2
    ll += -0.5 * ((p["sigma_SI"] - t["sigma_SI"]) / sig_dm) ** 2
    return float(ll)


def log_evidence_gl(
    true_model: str,
    test_model: str,
    cov: np.ndarray,
    spec: dict,
    n_sub: int = 8,
    n_gl: int = 16,
    include_bounds: bool = True,
) -> float:
    """
    Exact composite (subdivided) Gauss-Legendre integration of:
      Z = (1 / (N_MAX - N_MIN)) * integral_{N_MIN}^{N_MAX} L(data | test_model, N) dN
    Uses logsumexp for full floating-point stability.
    """
    inv_cov = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    k = len(OBS_NAMES)
    norm_const = -0.5 * (k * math.log(2.0 * math.pi) + logdet)
    bound_ll = log_upper_bound_penalty(true_model, test_model, spec, include_bounds=include_bounds)

    d_obs = model_vector(true_model, N_REF)
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    edges = np.linspace(N_MIN, N_MAX, n_sub + 1)

    log_terms = []
    for i in range(n_sub):
        a, b = edges[i], edges[i + 1]
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        nodes = mid + half * xi
        weights = (half * wi) / (N_MAX - N_MIN)
        for N_val, w in zip(nodes, weights):
            diff = d_obs - model_vector(test_model, float(N_val))
            chi2 = float(diff @ inv_cov @ diff)
            ll = norm_const - 0.5 * chi2 + bound_ll
            log_terms.append(math.log(w) + ll)

    return float(logsumexp(log_terms))


def fisher_sigma(
    true_model: str,
    test_model: str,
    cov: np.ndarray,
    spec: dict,
    include_bounds: bool = True,
) -> float:
    """Mahalanobis / Fisher separation sigma at fiducial N_* = 55."""
    inv_cov = np.linalg.inv(cov)
    diff = model_vector(true_model, N_REF) - model_vector(test_model, N_REF)
    chi2 = float(diff @ inv_cov @ diff)
    if include_bounds:
        chi2 += -2.0 * log_upper_bound_penalty(true_model, test_model, spec, include_bounds=True)
    return math.sqrt(max(chi2, 0.0))


# ---------------------------------------------------------------------------
# 4. Year-by-year interpolation (2028-2050)
# ---------------------------------------------------------------------------
def interpolate_spec(year: float) -> dict:
    """Log-linear interpolation of experimental 1-sigma & limit curves between epoch midpoints."""
    keys = [
        "sig_ns", "sig_r", "sig_alphas", "sig_sin_th", "sig_k_lam", "sig_d_sigZh",
        "sig_mt_GeV", "sig_alphas_MZ", "sig_min_lam_th",
        "lim_gamma_m1_95", "lim_BR_inv_95", "lim_sigma_SI_90",
    ]
    years = [e["year_mid"] for e in EPOCHS]
    if year <= years[0]:
        return dict(EPOCHS[0])
    if year >= years[-1]:
        return dict(EPOCHS[-1])
    for i in range(len(years) - 1):
        if years[i] <= year <= years[i + 1]:
            t = (year - years[i]) / (years[i + 1] - years[i])
            out = {"id": f"Y{int(year)}", "year_mid": float(year)}
            for k in keys:
                out[k] = math.exp((1.0 - t) * math.log(EPOCHS[i][k]) + t * math.log(EPOCHS[i + 1][k]))
            return out
    return dict(EPOCHS[-1])


# ---------------------------------------------------------------------------
# 5. Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== Wave 37 Track A8: Non-Diagonal Multi-Messenger Covariance & Falsification Roadmap ===")

    # 1. Verify covariance positive definiteness & GL quadrature convergence
    epoch_covs = {}
    epoch_diags = {}
    for ep in EPOCHS:
        cov, diag = build_covariance(ep, diagonal_only=False)
        epoch_covs[ep["id"]] = cov
        epoch_diags[ep["id"]] = diag
        print(f"[{ep['id']}] sig(min_lam_H)={diag['sig_min_lambda_H']:.5f}, "
              f"det(R)={diag['det_R']:.5f}, min_eig(R)={diag['min_eig_R']:.5f}, cond(R)={diag['cond_R']:.3f}")

    max_gl_err = 0.0
    for ep in EPOCHS:
        cov = epoch_covs[ep["id"]]
        for tm in MODELS:
            for hm in MODELS:
                z4 = log_evidence_gl(tm, hm, cov, ep, n_sub=4, n_gl=16, include_bounds=True)
                z8 = log_evidence_gl(tm, hm, cov, ep, n_sub=8, n_gl=16, include_bounds=True)
                err = abs(z8 - z4)
                if err > max_gl_err:
                    max_gl_err = err
    print(f"Max subdivided Gauss-Legendre convergence |Delta ln Z(8x16 - 4x16)| = {max_gl_err:.3e}")
    assert max_gl_err < 1e-5, f"GL quadrature error exceeded 1e-5: {max_gl_err}"

    # 2. Compute epoch-by-epoch Bayes Factor ln B_{true, test} and Fisher sigma matrices
    # (Both W37 non-diagonal+bounds and W36 diagonal-only baseline)
    epoch_results = {}
    csv_rows = []

    for ep in EPOCHS:
        eid = ep["id"]
        cov_nd = epoch_covs[eid]
        cov_dg, _ = build_covariance(ep, diagonal_only=True)

        lnB_nd = {}
        sig_nd = {}
        lnB_dg = {}
        sig_dg = {}
        for tm in MODELS:
            z_tt_nd = log_evidence_gl(tm, tm, cov_nd, ep, n_sub=8, n_gl=16, include_bounds=True)
            z_tt_dg = log_evidence_gl(tm, tm, cov_dg, ep, n_sub=8, n_gl=16, include_bounds=False)
            lnB_nd[tm] = {}
            sig_nd[tm] = {}
            lnB_dg[tm] = {}
            sig_dg[tm] = {}
            for hm in MODELS:
                z_th_nd = log_evidence_gl(tm, hm, cov_nd, ep, n_sub=8, n_gl=16, include_bounds=True)
                z_th_dg = log_evidence_gl(tm, hm, cov_dg, ep, n_sub=8, n_gl=16, include_bounds=False)
                b_nd = z_tt_nd - z_th_nd
                b_dg = z_tt_dg - z_th_dg
                s_nd = fisher_sigma(tm, hm, cov_nd, ep, include_bounds=True)
                s_dg = fisher_sigma(tm, hm, cov_dg, ep, include_bounds=False)
                lnB_nd[tm][hm] = round(b_nd, 6)
                sig_nd[tm][hm] = round(s_nd, 6)
                lnB_dg[tm][hm] = round(b_dg, 6)
                sig_dg[tm][hm] = round(s_dg, 6)
                csv_rows.append({
                    "epoch": eid,
                    "true_model": tm,
                    "test_model": hm,
                    "lnB_W37_nondiag": round(b_nd, 6),
                    "sigma_W37_nondiag": round(s_nd, 6),
                    "lnB_W36_diag": round(b_dg, 6),
                    "sigma_W36_diag": round(s_dg, 6),
                    "delta_lnB_W37_minus_W36": round(b_nd - b_dg, 6),
                })

        epoch_results[eid] = {
            "label": ep["label"],
            "year_range": ep["year_range"],
            "diagnostics": epoch_diags[eid],
            "lnB_W37_nondiag": lnB_nd,
            "sigma_W37_nondiag": sig_nd,
            "lnB_W36_diag": lnB_dg,
            "sigma_W36_diag": sig_dg,
        }

    # 3. Year-by-year falsification matrix (2028-2050)
    # Thresholds:
    #   3-sigma exclusion: Fisher sigma >= 3.0
    #   5-sigma decisive falsification: |ln B| >= 5.0 (AND/OR report Fisher sigma >= 5.0 separately)
    falsification_matrix = {}
    yearly_records = []

    for tm in MODELS:
        falsification_matrix[tm] = {}
        for hm in MODELS:
            if tm == hm:
                falsification_matrix[tm][hm] = {
                    "first_year_3sig_fisher": None,
                    "first_year_5sig_lnB5": None,
                    "first_year_5sig_fisher": None,
                    "first_epoch_3sig_fisher": None,
                    "first_epoch_5sig_lnB5": None,
                    "note": "self",
                }
                continue

            yr_3sig = None
            yr_lnB5 = None
            yr_5sig_f = None
            for yr in range(2028, 2051):
                sp = interpolate_spec(float(yr))
                cov_y, _ = build_covariance(sp, diagonal_only=False)
                z_tt = log_evidence_gl(tm, tm, cov_y, sp, n_sub=4, n_gl=16, include_bounds=True)
                z_th = log_evidence_gl(tm, hm, cov_y, sp, n_sub=4, n_gl=16, include_bounds=True)
                lnB = z_tt - z_th
                sf = fisher_sigma(tm, hm, cov_y, sp, include_bounds=True)
                yearly_records.append({
                    "year": yr,
                    "true_model": tm,
                    "test_model": hm,
                    "lnB": round(lnB, 5),
                    "fisher_sigma": round(sf, 5),
                })
                if yr_3sig is None and sf >= 3.0:
                    yr_3sig = yr
                if yr_lnB5 is None and abs(lnB) >= 5.0:
                    yr_lnB5 = yr
                if yr_5sig_f is None and sf >= 5.0:
                    yr_5sig_f = yr

            ep_3sig = None
            ep_lnB5 = None
            for ep in EPOCHS:
                eid = ep["id"]
                if ep_3sig is None and epoch_results[eid]["sigma_W37_nondiag"][tm][hm] >= 3.0:
                    ep_3sig = eid
                if ep_lnB5 is None and abs(epoch_results[eid]["lnB_W37_nondiag"][tm][hm]) >= 5.0:
                    ep_lnB5 = eid

            falsification_matrix[tm][hm] = {
                "first_year_3sig_fisher": yr_3sig if yr_3sig is not None else ">2050",
                "first_year_5sig_lnB5": yr_lnB5 if yr_lnB5 is not None else ">2050",
                "first_year_5sig_fisher": yr_5sig_f if yr_5sig_f is not None else ">2050",
                "first_epoch_3sig_fisher": ep_3sig if ep_3sig is not None else ">E4",
                "first_epoch_5sig_lnB5": ep_lnB5 if ep_lnB5 is not None else ">E4",
            }

    # 4. Print compact summary tables
    print("\n--- Epoch 4 (2045-2050) ln B_{true, test} (W37 Non-Diagonal + Bounds) ---")
    header = "True\\Test  " + "  ".join(f"{m:>8}" for m in MODELS)
    print(header)
    for tm in MODELS:
        row = f"{tm:<10}" + "  ".join(f"{epoch_results['E4']['lnB_W37_nondiag'][tm][hm]:>8.3f}" for hm in MODELS)
        print(row)

    print("\n--- Year-by-Year First Falsification (3sig Fisher / |lnB|>5) ---")
    print(header)
    for tm in MODELS:
        cells = []
        for hm in MODELS:
            if tm == hm:
                cells.append(f"{'---':>11}")
            else:
                e = falsification_matrix[tm][hm]
                s3 = str(e["first_year_3sig_fisher"])
                s5 = str(e["first_year_5sig_lnB5"])
                cells.append(f"{s3+'/'+s5:>11}")
        print(f"{tm:<10}" + "  ".join(cells))

    # 5. Save JSON & CSV artifacts
    summary = {
        "track": "Wave 37 Track A8",
        "date": "2026-12-22",
        "models": MODEL_META,
        "observables": OBS_NAMES,
        "correlations": {
            "rho_ns_r": -0.25,
            "rho_ns_alphas": -0.35,
            "rho_r_alphas": +0.10,
            "rho_sin_theta_kappa_lambda": +0.60,
            "rho_sin_theta_delta_sigma_Zh": -0.30,
            "rho_kappa_lambda_delta_sigma_Zh": -0.20,
            "rho_mt_alphas_MZ": -0.35,
            "d_min_lambda_H_d_mt_per_GeV": D_LAM_D_MT,
            "d_min_lambda_H_d_alphas_per_0.001": D_LAM_D_ALPHAS,
        },
        "gl_quadrature_max_error": max_gl_err,
        "epochs": epoch_results,
        "falsification_matrix": falsification_matrix,
    }
    json_path = OUTDIR / "w37_a8_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_epoch_path = OUTDIR / "w37_a8_epoch_matrix.csv"
    with open(csv_epoch_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    csv_yr_path = OUTDIR / "w37_a8_yearly_curves.csv"
    with open(csv_yr_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(yearly_records[0].keys()))
        w.writeheader()
        w.writerows(yearly_records)

    print(f"\nSaved:\n  {json_path}\n  {csv_epoch_path}\n  {csv_yr_path}")


if __name__ == "__main__":
    main()
