#!/usr/bin/env python3
"""
Wave 30 Track A9: Global Bayesian Model Comparison
Comparing 5 competing gravity/inflation models across D1, D2, and D3:
  M0: GR + Starobinsky R^2 (k_eff = 1: alpha_R)
  M1: Meromorphic Fakeon Quadratic Gravity (FQG) (k_eff = 2: alpha_R, m_chi)
  M2: Meromorphic FQG + stiff reheating / kination (k_eff = 3: alpha_R, m_chi, w_reh)
  M3: Palatini Higgs-R^2 + singlet portal + kination (k_eff = 4: xi, alpha_R, lambda_HS, w_reh)
  M4: Ghost-Free Infinite Derivative Gravity (IDG, e^{-Box/M^2}) + Starobinsky (k_eff = 2: alpha_R, M_IDG)

All integrations use high-precision adaptive quadrature / Monte Carlo with
fixed RNG seed for exact reproducibility.
"""

import csv
import json
import math
import numpy as np
from scipy import integrate, optimize

# ---------------------------------------------------------------------------
# Physical constants (natural units hbar = c = 1)
# ---------------------------------------------------------------------------
M_PL_GEV = 2.435e18          # Reduced Planck mass [GeV]
HBAR_C_GEV_M = 1.9732698e-16 # hbar*c [GeV * m]
LAMBDA_EW_M = 38e-6          # Eot-Wash 95% CL limit: 38 um
M_EW_GEV = HBAR_C_GEV_M / LAMBDA_EW_M  # ~5.193e-12 GeV (5.19 meV)

# Starobinsky scalaron mass fixed by Planck A_s = 2.10e-9 at N_* = 55
N_STAR_STD = 55.0
M_PHI_GEV = 3.0e13           # m_phi ~ 3.0e13 GeV -> H_* ~ m_phi / 2 ~ 1.5e13 GeV
T_END_OVER_T_REH = 1.0e9     # Benchmark reheating ratio for w_reh in [0, 1]
LN_T_RATIO = math.log(T_END_OVER_T_REH)  # 20.7233

# Log10 prior ranges
LOG10_M_MIN_WIDE = math.log10(M_EW_GEV)  # -11.2846
LOG10_M_MAX_WIDE = math.log10(M_PL_GEV)  # +18.3865
LOG10_M_MIN_INF = 12.0                   # Focused inflationary-scale prior
LOG10_M_MAX_INF = 16.0
LOG10_RATIO_MIN_COMPACT = -0.6           # log10(m_chi / m_phi) in [-0.6, +1.0]
LOG10_RATIO_MAX_COMPACT = 1.0

# Palatini Higgs-R^2 priors
LOG10_XI_MIN, LOG10_XI_MAX = 2.0, 9.0
LOG10_LHS_MIN, LOG10_LHS_MAX = -6.0, 0.0
W_MIN, W_MAX = 0.0, 1.0

# Fixed benchmark quartic coupling for Higgs at inflationary scale
LAMBDA_H = 0.01

# RNG seed for reproducible Monte Carlo cross-checks
RNG = np.random.default_rng(20261222)
N_MC = 200_000


# ---------------------------------------------------------------------------
# Observational datasets
# ---------------------------------------------------------------------------
DATASETS = {
    "D1": {
        "name": "Planck 2018 + BK18 + ACT DR6 + Eot-Wash + GW170817",
        "n_s_obs": 0.9709,
        "sigma_ns": 0.0038,
        "r_obs": 0.0,
        "r_95": 0.036,
        # Half-normal on r >= 0: P(r <= 0.036) = 0.95 => sigma_r = 0.036 / 1.959964
        "sigma_r": 0.036 / 1.959963984540054,
        "half_normal_r": True,
        "n_data": 4,  # n_s, r, Eot-Wash, GW170817
    },
    "D2": {
        "name": "Planck 2018 + BK18 + P-ACT-LB (w/ DESI) + Eot-Wash + GW170817",
        "n_s_obs": 0.9743,
        "sigma_ns": 0.0034,
        "r_obs": 0.0,
        "r_95": 0.036,
        "sigma_r": 0.036 / 1.959963984540054,
        "half_normal_r": True,
        "n_data": 4,
    },
}


# ---------------------------------------------------------------------------
# Forward models: (n_s, r) predictions
# ---------------------------------------------------------------------------
def n_star_of_w(w_reh):
    """Exact reheating shift relative to standard matter-like reheating (w=0, N_*=55)."""
    return N_STAR_STD + (4.0 * w_reh / (3.0 * (1.0 + w_reh))) * LN_T_RATIO


def starobinsky_ns_r(N_star):
    """Leading-order Starobinsky R^2 observables."""
    n_s = 1.0 - 2.0 / N_star
    r = 12.0 / (N_star ** 2)
    return n_s, r


def model_M0_obs():
    return starobinsky_ns_r(N_STAR_STD)


def model_M1_obs(log10_mchi):
    """Meromorphic FQG: r suppressed by Anselmi-Piva fakeon factor."""
    n_s, r_star = starobinsky_ns_r(N_STAR_STD)
    m_chi = 10.0 ** log10_mchi
    suppression = 1.0 / (1.0 + (M_PHI_GEV ** 2) / (2.0 * m_chi ** 2))
    return n_s, r_star * suppression


def model_M2_obs(log10_mchi, w_reh):
    """Meromorphic FQG + stiff reheating / kination."""
    N_star = n_star_of_w(w_reh)
    n_s, r_star = starobinsky_ns_r(N_star)
    m_chi = 10.0 ** log10_mchi
    suppression = 1.0 / (1.0 + (M_PHI_GEV ** 2) / (2.0 * m_chi ** 2))
    return n_s, r_star * suppression


def model_M3_obs(log10_xi, log10_lhs, w_reh):
    """
    Palatini Higgs-R^2 + singlet portal + kination.
    r = 2 / (xi * N_*^2) * 1 / (1 + 8 * lambda_H * alpha_R / xi^2)
    With alpha_R ~ 5.5e8 fixed by A_s normalization (or equivalently dominated by xi).
    """
    alpha_R_norm = (M_PL_GEV ** 2) / (12.0 * M_PHI_GEV ** 2)  # ~5.49e8
    N_star = n_star_of_w(w_reh)
    n_s = 1.0 - 2.0 / N_star
    xi = 10.0 ** log10_xi
    r = (2.0 / (xi * N_star ** 2)) / (1.0 + 8.0 * LAMBDA_H * alpha_R_norm / (xi ** 2))
    return n_s, r


def model_M4_obs(log10_m_idg):
    """Ghost-Free IDG (e^{-Box/M^2}) + Starobinsky: exponential tensor suppression."""
    n_s, r_star = starobinsky_ns_r(N_STAR_STD)
    m_idg = 10.0 ** log10_m_idg
    # Use clip to avoid underflow warnings when m_idg << m_phi
    exponent = min((M_PHI_GEV / m_idg) ** 2, 700.0)
    suppression = math.exp(-exponent)
    return n_s, r_star * suppression


# ---------------------------------------------------------------------------
# Chi-squared function (GW170817 and Eot-Wash satisfied inside prior bounds)
# ---------------------------------------------------------------------------
def chi2_of_obs(n_s, r, ds):
    chi2_ns = ((n_s - ds["n_s_obs"]) / ds["sigma_ns"]) ** 2
    chi2_r = ((r - ds["r_obs"]) / ds["sigma_r"]) ** 2
    return chi2_ns + chi2_r


# ---------------------------------------------------------------------------
# Exact numerical log-evidence relative to MLE / reference
# Using log-sum-exp trick for numerical stability
# ---------------------------------------------------------------------------
def log_mean_exp(log_vals):
    m = np.max(log_vals)
    return float(m + np.log(np.mean(np.exp(log_vals - m))))


def compute_evidence_for_dataset(ds, prior_mode="wide"):
    """Compute chi2_min, AIC, BIC, exact ln Z (and MC check), and ln B_{i0}."""
    if prior_mode == "wide":
        logm_min, logm_max = LOG10_M_MIN_WIDE, LOG10_M_MAX_WIDE
    elif prior_mode == "inflationary":
        logm_min, logm_max = LOG10_M_MIN_INF, LOG10_M_MAX_INF
    else:
        raise ValueError(f"Unknown prior_mode: {prior_mode}")

    # Common likelihood normalization cancels in ln B_{i0}
    # ln L(theta) = -0.5 * chi2(theta)
    results = {}

    # ----- M0: GR + Starobinsky R^2 (k_eff = 1, 0 free params beyond A_s) -----
    ns0, r0 = model_M0_obs()
    chi2_0 = chi2_of_obs(ns0, r0, ds)
    lnZ_0 = -0.5 * chi2_0
    results["M0"] = {
        "model": "GR + Starobinsky R^2",
        "k_eff": 1,
        "chi2_min": chi2_0,
        "n_s_bf": ns0,
        "r_bf": r0,
        "lnZ_exact": lnZ_0,
        "lnZ_mc": lnZ_0,
        "lnZ_laplace": lnZ_0,
        "best_params": {"N_star": N_STAR_STD},
    }

    # ----- M1: Meromorphic FQG (k_eff = 2, 1 free param: log10 m_chi) -----
    # Global MLE over log10_mchi
    res_m1 = optimize.minimize_scalar(
        lambda x: chi2_of_obs(*model_M1_obs(x), ds),
        bounds=(logm_min, logm_max),
        method="bounded",
    )
    ns1, r1 = model_M1_obs(res_m1.x)
    chi2_1 = float(res_m1.fun)

    # Exact 1D evidence via numerical quadrature (split at inflationary region for accuracy)
    def log_lik_m1(x):
        return -0.5 * chi2_of_obs(*model_M1_obs(x), ds)

    shift1 = -0.5 * chi2_1
    pts1 = [p for p in [11.0, 12.0, 13.0, 13.5, 14.0, 15.0] if logm_min < p < logm_max]
    val1, err1 = integrate.quad(
        lambda x: math.exp(log_lik_m1(x) - shift1),
        logm_min, logm_max,
        points=pts1,
        epsabs=1e-12, epsrel=1e-10, limit=200
    )
    lnZ_1_exact = shift1 + math.log(val1 / (logm_max - logm_min))

    # MC cross-check
    xs_m1 = RNG.uniform(logm_min, logm_max, N_MC)
    lns_m1 = np.array([log_lik_m1(x) for x in xs_m1])
    lnZ_1_mc = log_mean_exp(lns_m1)

    results["M1"] = {
        "model": "Meromorphic FQG",
        "k_eff": 2,
        "chi2_min": chi2_1,
        "n_s_bf": ns1,
        "r_bf": r1,
        "lnZ_exact": lnZ_1_exact,
        "lnZ_mc": lnZ_1_mc,
        "best_params": {"log10_mchi_GeV": float(res_m1.x)},
    }

    # ----- M2: Meromorphic FQG + kination (k_eff = 3, 2 free params: log10 m_chi, w_reh) -----
    def chi2_m2(theta):
        return chi2_of_obs(*model_M2_obs(theta[0], theta[1]), ds)

    res_m2 = optimize.minimize(
        chi2_m2,
        x0=[12.5, 0.99],
        bounds=[(logm_min, logm_max), (W_MIN, W_MAX)],
        method="L-BFGS-B",
    )
    ns2, r2 = model_M2_obs(res_m2.x[0], res_m2.x[1])
    chi2_2 = float(res_m2.fun)

    # Exact 2D evidence via Gauss-Legendre / grid-refined quadrature + MC cross-check
    def log_lik_m2_vec(logm_arr, w_arr):
        N_s = N_STAR_STD + (4.0 * w_arr / (3.0 * (1.0 + w_arr))) * LN_T_RATIO
        n_s = 1.0 - 2.0 / N_s
        r_star = 12.0 / (N_s ** 2)
        m_chi = 10.0 ** logm_arr
        r = r_star / (1.0 + (M_PHI_GEV ** 2) / (2.0 * m_chi ** 2))
        c2 = ((n_s - ds["n_s_obs"]) / ds["sigma_ns"]) ** 2 + ((r - ds["r_obs"]) / ds["sigma_r"]) ** 2
        return -0.5 * c2

    # High-accuracy 2D tensor grid integration (1000 x 200)
    grid_m = np.linspace(logm_min, logm_max, 1001)
    grid_w = np.linspace(W_MIN, W_MAX, 201)
    MM, WW = np.meshgrid(grid_m, grid_w, indexing="ij")
    LL2 = log_lik_m2_vec(MM, WW)
    shift2 = float(np.max(LL2))
    # Trapezoid rule in 2D
    int_w = np.trapezoid(np.exp(LL2 - shift2), grid_w, axis=1)
    int_mw = np.trapezoid(int_w, grid_m, axis=0)
    vol2 = (logm_max - logm_min) * (W_MAX - W_MIN)
    lnZ_2_exact = shift2 + math.log(float(int_mw) / vol2)

    # MC cross-check
    xs_m2_m = RNG.uniform(logm_min, logm_max, N_MC)
    xs_m2_w = RNG.uniform(W_MIN, W_MAX, N_MC)
    lnZ_2_mc = log_mean_exp(log_lik_m2_vec(xs_m2_m, xs_m2_w))

    results["M2"] = {
        "model": "Meromorphic FQG + kination",
        "k_eff": 3,
        "chi2_min": chi2_2,
        "n_s_bf": ns2,
        "r_bf": r2,
        "lnZ_exact": lnZ_2_exact,
        "lnZ_mc": lnZ_2_mc,
        "best_params": {
            "log10_mchi_GeV": float(res_m2.x[0]),
            "w_reh": float(res_m2.x[1]),
            "N_star": float(n_star_of_w(res_m2.x[1])),
        },
    }

    # ----- M3: Palatini Higgs-R^2 + singlet portal + kination (k_eff = 4) -----
    # lambda_HS is unconstrained by CMB/EW/GW at tree level, so its integral over
    # its normalized prior gives 1 identically (pure Occam penalty in AIC/BIC, zero
    # shift in Z only when normalized prior matches true parameter range).
    alpha_R_norm = (M_PL_GEV ** 2) / (12.0 * M_PHI_GEV ** 2)

    def log_lik_m3_vec(logxi_arr, w_arr):
        N_s = N_STAR_STD + (4.0 * w_arr / (3.0 * (1.0 + w_arr))) * LN_T_RATIO
        n_s = 1.0 - 2.0 / N_s
        xi = 10.0 ** logxi_arr
        r = (2.0 / (xi * N_s ** 2)) / (1.0 + 8.0 * LAMBDA_H * alpha_R_norm / (xi ** 2))
        c2 = ((n_s - ds["n_s_obs"]) / ds["sigma_ns"]) ** 2 + ((r - ds["r_obs"]) / ds["sigma_r"]) ** 2
        return -0.5 * c2

    res_m3 = optimize.minimize(
        lambda t: chi2_of_obs(*model_M3_obs(t[0], -3.0, t[1]), ds),
        x0=[5.0, 0.99],
        bounds=[(LOG10_XI_MIN, LOG10_XI_MAX), (W_MIN, W_MAX)],
        method="L-BFGS-B",
    )
    ns3, r3 = model_M3_obs(res_m3.x[0], -3.0, res_m3.x[1])
    chi2_3 = float(res_m3.fun)

    grid_xi = np.linspace(LOG10_XI_MIN, LOG10_XI_MAX, 501)
    XI, WW3 = np.meshgrid(grid_xi, grid_w, indexing="ij")
    LL3 = log_lik_m3_vec(XI, WW3)
    shift3 = float(np.max(LL3))
    int_w3 = np.trapezoid(np.exp(LL3 - shift3), grid_w, axis=1)
    int_xiw3 = np.trapezoid(int_w3, grid_xi, axis=0)
    vol3 = (LOG10_XI_MAX - LOG10_XI_MIN) * (W_MAX - W_MIN)
    lnZ_3_exact = shift3 + math.log(float(int_xiw3) / vol3)

    xs_m3_xi = RNG.uniform(LOG10_XI_MIN, LOG10_XI_MAX, N_MC)
    xs_m3_w = RNG.uniform(W_MIN, W_MAX, N_MC)
    lnZ_3_mc = log_mean_exp(log_lik_m3_vec(xs_m3_xi, xs_m3_w))

    results["M3"] = {
        "model": "Palatini Higgs-R^2 + portal + kination",
        "k_eff": 4,
        "chi2_min": chi2_3,
        "n_s_bf": ns3,
        "r_bf": r3,
        "lnZ_exact": lnZ_3_exact,
        "lnZ_mc": lnZ_3_mc,
        "best_params": {
            "log10_xi": float(res_m3.x[0]),
            "log10_lambda_HS": "unconstrained ([-6, 0])",
            "w_reh": float(res_m3.x[1]),
            "N_star": float(n_star_of_w(res_m3.x[1])),
        },
    }

    # ----- M4: Ghost-Free IDG (e^{-Box/M^2}) + Starobinsky (k_eff = 2) -----
    res_m4 = optimize.minimize_scalar(
        lambda x: chi2_of_obs(*model_M4_obs(x), ds),
        bounds=(logm_min, logm_max),
        method="bounded",
    )
    ns4, r4 = model_M4_obs(res_m4.x)
    chi2_4 = float(res_m4.fun)

    def log_lik_m4(x):
        return -0.5 * chi2_of_obs(*model_M4_obs(x), ds)

    shift4 = -0.5 * chi2_4
    pts4 = [p for p in [12.0, 13.0, 13.5, 14.0, 15.0] if logm_min < p < logm_max]
    val4, err4 = integrate.quad(
        lambda x: math.exp(log_lik_m4(x) - shift4),
        logm_min, logm_max,
        points=pts4,
        epsabs=1e-12, epsrel=1e-10, limit=200
    )
    lnZ_4_exact = shift4 + math.log(val4 / (logm_max - logm_min))

    xs_m4 = RNG.uniform(logm_min, logm_max, N_MC)
    lnZ_4_mc = log_mean_exp(np.array([log_lik_m4(x) for x in xs_m4]))

    results["M4"] = {
        "model": "Ghost-Free IDG + Starobinsky",
        "k_eff": 2,
        "chi2_min": chi2_4,
        "n_s_bf": ns4,
        "r_bf": r4,
        "lnZ_exact": lnZ_4_exact,
        "lnZ_mc": lnZ_4_mc,
        "best_params": {"log10_M_IDG_GeV": float(res_m4.x)},
    }

    # ----- Compute AIC, BIC, Delta values, and ln B_{i0} -----
    n_data = ds["n_data"]
    aic_0 = results["M0"]["chi2_min"] + 2.0 * results["M0"]["k_eff"]
    bic_0 = results["M0"]["chi2_min"] + results["M0"]["k_eff"] * math.log(n_data)
    bic_n2_0 = results["M0"]["chi2_min"] + results["M0"]["k_eff"] * math.log(2.0)

    for key, r in results.items():
        r["AIC"] = r["chi2_min"] + 2.0 * r["k_eff"]
        r["BIC_N4"] = r["chi2_min"] + r["k_eff"] * math.log(n_data)
        r["BIC_N2"] = r["chi2_min"] + r["k_eff"] * math.log(2.0)
        r["Delta_chi2"] = r["chi2_min"] - results["M0"]["chi2_min"]
        r["Delta_AIC"] = r["AIC"] - aic_0
        r["Delta_BIC_N4"] = r["BIC_N4"] - bic_0
        r["Delta_BIC_N2"] = r["BIC_N2"] - bic_n2_0
        r["lnB_i0_exact"] = r["lnZ_exact"] - results["M0"]["lnZ_exact"]
        r["lnB_i0_mc"] = r["lnZ_mc"] - results["M0"]["lnZ_mc"]
        # Bayes factor ratio interpretation
        r["B_i0_exact"] = math.exp(max(min(r["lnB_i0_exact"], 700.0), -700.0))

    return results


# ---------------------------------------------------------------------------
# D3: Future LiteBIRD + CMB-S4 mock analysis (sigma_r = 0.0005, sigma_ns = 0.002)
# Exact ln B_{M1, M0}(r_true) for r_true in [0.0004, 0.0040]
# ---------------------------------------------------------------------------
def compute_D3_bayes_factor_curve():
    sigma_r = 0.0005
    sigma_ns = 0.002
    ns_star, r_star = starobinsky_ns_r(N_STAR_STD)  # 0.963636, 0.003967

    r_grid = np.round(np.linspace(0.0004, 0.0040, 37), 6)

    priors = {
        "wide": (LOG10_M_MIN_WIDE, LOG10_M_MAX_WIDE),
        "inflationary": (LOG10_M_MIN_INF, LOG10_M_MAX_INF),
        "compact_ratio": (
            math.log10(M_PHI_GEV) + LOG10_RATIO_MIN_COMPACT,
            math.log10(M_PHI_GEV) + LOG10_RATIO_MAX_COMPACT,
        ),
    }

    def lnB_M1_M0(r_true, logm_min, logm_max):
        # n_s factor cancels identically between M0 and M1 at fixed N_*=55
        lnL0 = -0.5 * ((r_star - r_true) / sigma_r) ** 2

        def log_lik_m1(x):
            _, r1 = model_M1_obs(x)
            return -0.5 * ((r1 - r_true) / sigma_r) ** 2

        # Find peak log10_mchi analytically when r_true < r_star
        if r_true < r_star:
            ratio_sq = (r_star / r_true - 1.0) / 2.0
            m_peak = M_PHI_GEV / math.sqrt(ratio_sq)
            x_peak = min(max(math.log10(m_peak), logm_min), logm_max)
        else:
            x_peak = logm_max

        shift = log_lik_m1(x_peak)
        pts = sorted(set([
            p for p in [x_peak - 1.0, x_peak - 0.3, x_peak, x_peak + 0.3, x_peak + 1.0, 12.5, 13.5, 14.5]
            if logm_min < p < logm_max
        ]))
        val, _ = integrate.quad(
            lambda x: math.exp(log_lik_m1(x) - shift),
            logm_min, logm_max,
            points=pts,
            epsabs=1e-12, epsrel=1e-10, limit=300,
        )
        lnZ1 = shift + math.log(val / (logm_max - logm_min))
        lnB = lnZ1 - lnL0

        # Laplace approximation (only meaningful when peak is interior)
        # Fisher curvature in log10(m_chi)
        h = 1e-4
        if logm_min + h < x_peak < logm_max - h:
            d2 = -(log_lik_m1(x_peak + h) - 2.0 * log_lik_m1(x_peak) + log_lik_m1(x_peak - h)) / (h ** 2)
            if d2 > 0:
                lnZ1_lap = shift - math.log(logm_max - logm_min) + 0.5 * math.log(2.0 * math.pi / d2)
                lnB_lap = lnZ1_lap - lnL0
            else:
                lnB_lap = float("nan")
        else:
            lnB_lap = float("nan")

        return lnB, lnB_lap, x_peak

    # Build table across r_true grid
    rows = []
    for rt in r_grid:
        row = {"r_true": float(rt)}
        for pname, (lmin, lmax) in priors.items():
            lnB, lnB_lap, x_peak = lnB_M1_M0(float(rt), lmin, lmax)
            row[f"lnB_{pname}"] = lnB
            row[f"lnB_laplace_{pname}"] = lnB_lap
            row["log10_mchi_peak"] = x_peak
        rows.append(row)

    # Exact root-finding for ln B_{M1, M0} = +5.0 (decisive Jeffreys threshold)
    thresholds = {}
    for pname, (lmin, lmax) in priors.items():
        # Evaluate endpoints
        f_low = lnB_M1_M0(0.0004, lmin, lmax)[0] - 5.0
        f_high = lnB_M1_M0(0.0040, lmin, lmax)[0] - 5.0
        if f_low * f_high < 0:
            r_thresh = optimize.brentq(
                lambda r: lnB_M1_M0(r, lmin, lmax)[0] - 5.0,
                0.0004, 0.0040, xtol=1e-7
            )
            ratio_sq = (r_star / r_thresh - 1.0) / 2.0
            mchi_thresh = M_PHI_GEV / math.sqrt(ratio_sq)
            thresholds[pname] = {
                "prior_range_log10_GeV": [lmin, lmax],
                "prior_width_decades": lmax - lmin,
                "r_true_threshold_lnB_5": float(r_thresh),
                "m_chi_threshold_GeV": float(mchi_thresh),
                "sigma_separation_from_starobinsky": float((r_star - r_thresh) / sigma_r),
            }
        else:
            thresholds[pname] = {
                "prior_range_log10_GeV": [lmin, lmax],
                "prior_width_decades": lmax - lmin,
                "r_true_threshold_lnB_5": None,
                "note": f"No crossing in [0.0004, 0.0040]; lnB(0.0004)={f_low+5:.3f}, lnB(0.0040)={f_high+5:.3f}",
            }

    return {
        "sigma_r": sigma_r,
        "sigma_ns": sigma_ns,
        "r_starobinsky_N55": r_star,
        "n_s_starobinsky_N55": ns_star,
        "thresholds_lnB_gt_5": thresholds,
        "grid": rows,
    }


def main():
    summary = {
        "metadata": {
            "task": "Wave 30 Track A9 Global Bayesian Model Comparison",
            "date": "2026-12-22",
            "M_PL_GEV": M_PL_GEV,
            "M_PHI_GEV": M_PHI_GEV,
            "M_EW_GEV": M_EW_GEV,
            "N_STAR_STD": N_STAR_STD,
            "T_END_OVER_T_REH": T_END_OVER_T_REH,
            "priors": {
                "wide_log10_m_GeV": [LOG10_M_MIN_WIDE, LOG10_M_MAX_WIDE],
                "inflationary_log10_m_GeV": [LOG10_M_MIN_INF, LOG10_M_MAX_INF],
                "w_reh": [W_MIN, W_MAX],
                "log10_xi": [LOG10_XI_MIN, LOG10_XI_MAX],
                "log10_lambda_HS": [LOG10_LHS_MIN, LOG10_LHS_MAX],
            },
        },
        "D1_wide": compute_evidence_for_dataset(DATASETS["D1"], prior_mode="wide"),
        "D1_inflationary": compute_evidence_for_dataset(DATASETS["D1"], prior_mode="inflationary"),
        "D2_wide": compute_evidence_for_dataset(DATASETS["D2"], prior_mode="wide"),
        "D2_inflationary": compute_evidence_for_dataset(DATASETS["D2"], prior_mode="inflationary"),
        "D3_future": compute_D3_bayes_factor_curve(),
    }

    with open("w30_a9_bayesian_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save D1/D2 CSV table
    with open("w30_a9_d1_d2_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_prior", "model_id", "model", "k_eff",
            "chi2_min", "Delta_chi2", "AIC", "Delta_AIC",
            "BIC_N4", "Delta_BIC_N4", "BIC_N2", "Delta_BIC_N2",
            "lnB_i0_exact", "lnB_i0_mc", "n_s_bf", "r_bf"
        ])
        for ds_key in ["D1_wide", "D1_inflationary", "D2_wide", "D2_inflationary"]:
            for mid in ["M0", "M1", "M2", "M3", "M4"]:
                r = summary[ds_key][mid]
                writer.writerow([
                    ds_key, mid, r["model"], r["k_eff"],
                    f"{r['chi2_min']:.6f}", f"{r['Delta_chi2']:.6f}",
                    f"{r['AIC']:.6f}", f"{r['Delta_AIC']:.6f}",
                    f"{r['BIC_N4']:.6f}", f"{r['Delta_BIC_N4']:.6f}",
                    f"{r['BIC_N2']:.6f}", f"{r['Delta_BIC_N2']:.6f}",
                    f"{r['lnB_i0_exact']:.6f}", f"{r['lnB_i0_mc']:.6f}",
                    f"{r['n_s_bf']:.6f}", f"{r['r_bf']:.6e}",
                ])

    # Save D3 CSV curve
    with open("w30_a9_d3_curve.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "r_true", "log10_mchi_peak",
            "lnB_wide", "lnB_laplace_wide",
            "lnB_inflationary", "lnB_laplace_inflationary",
            "lnB_compact_ratio", "lnB_laplace_compact_ratio",
        ])
        for row in summary["D3_future"]["grid"]:
            writer.writerow([
                f"{row['r_true']:.6f}", f"{row['log10_mchi_peak']:.4f}",
                f"{row['lnB_wide']:.6f}", f"{row['lnB_laplace_wide']:.6f}",
                f"{row['lnB_inflationary']:.6f}", f"{row['lnB_laplace_inflationary']:.6f}",
                f"{row['lnB_compact_ratio']:.6f}", f"{row['lnB_laplace_compact_ratio']:.6f}",
            ])

    # Print dense summary to stdout
    print("=" * 95)
    print("D1 (ACT DR6: n_s = 0.9709 +/- 0.0038, BK18 r < 0.036, EW <= 38 um, GW170817)")
    print("=" * 95)
    for tag in ["D1_wide", "D1_inflationary"]:
        print(f"\n--- {tag} ---")
        print(f"{'Model':<4} {'k':>2} {'chi2':>8} {'dChi2':>8} {'dAIC':>7} {'dBIC(4)':>8} {'lnB_ex':>9} {'lnB_mc':>9} {'n_s_bf':>8} {'r_bf':>10}")
        for mid in ["M0", "M1", "M2", "M3", "M4"]:
            r = summary[tag][mid]
            print(f"{mid:<4} {r['k_eff']:>2} {r['chi2_min']:>8.4f} {r['Delta_chi2']:>8.4f} {r['Delta_AIC']:>7.3f} {r['Delta_BIC_N4']:>8.3f} {r['lnB_i0_exact']:>9.4f} {r['lnB_i0_mc']:>9.4f} {r['n_s_bf']:>8.5f} {r['r_bf']:>10.3e}")

    print("\n" + "=" * 95)
    print("D2 (P-ACT-LB w/ DESI: n_s = 0.9743 +/- 0.0034, BK18 r < 0.036, EW <= 38 um, GW170817)")
    print("=" * 95)
    for tag in ["D2_wide", "D2_inflationary"]:
        print(f"\n--- {tag} ---")
        print(f"{'Model':<4} {'k':>2} {'chi2':>8} {'dChi2':>8} {'dAIC':>7} {'dBIC(4)':>8} {'lnB_ex':>9} {'lnB_mc':>9} {'n_s_bf':>8} {'r_bf':>10}")
        for mid in ["M0", "M1", "M2", "M3", "M4"]:
            r = summary[tag][mid]
            print(f"{mid:<4} {r['k_eff']:>2} {r['chi2_min']:>8.4f} {r['Delta_chi2']:>8.4f} {r['Delta_AIC']:>7.3f} {r['Delta_BIC_N4']:>8.3f} {r['lnB_i0_exact']:>9.4f} {r['lnB_i0_mc']:>9.4f} {r['n_s_bf']:>8.5f} {r['r_bf']:>10.3e}")

    print("\n" + "=" * 95)
    print("D3 (LiteBIRD + CMB-S4 mock: sigma_r = 0.0005, sigma_ns = 0.002)")
    print("Exact discovery thresholds where ln B_{M1, M0} > +5.0:")
    print("=" * 95)
    for pname, t in summary["D3_future"]["thresholds_lnB_gt_5"].items():
        print(f"  {pname:<14}: {json.dumps(t)}")

    print("\nSelected grid points of ln B_{M1, M0}(r_true):")
    print(f"{'r_true':>8} {'log10_mchi':>10} {'lnB_wide':>10} {'lnB_inf':>10} {'lnB_comp':>10}")
    for row in summary["D3_future"]["grid"]:
        if round(row["r_true"] * 10000) % 2 == 0 or abs(row["r_true"] - 0.0019) < 1e-6:
            print(f"{row['r_true']:>8.4f} {row['log10_mchi_peak']:>10.3f} {row['lnB_wide']:>10.4f} {row['lnB_inflationary']:>10.4f} {row['lnB_compact_ratio']:>10.4f}")

    print("\nSaved: w30_a9_bayesian_summary.json, w30_a9_d1_d2_table.csv, w30_a9_d3_curve.csv")


if __name__ == "__main__":
    main()
