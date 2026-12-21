#!/usr/bin/env python3
"""
Wave 19 Agent 10:
Updated 2026-2040 Multi-Messenger Bayesian Posterior in the (kappa_rad, T_eff/T_H)
Theory Plane with W18-A2 Ergoregion-Stability Priors & W18-A1 Chaotic chi=4 Coherence.

Pure local Python (numpy/scipy only). No network calls.
"""

import json
import os
import numpy as np
from scipy import optimize, special, integrate

OUT_DIR = "/working_dir/c_0c56376a374a541c"
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# 1. WAVE 18 ANCHOR CONSTANTS & CALIBRATION
# ==============================================================================

# W18-A1: chi=4 chaotic brickwork dephasing & reflectivity anchors
SIGMA_PHI_INCOH = 2.55  # rad (baseline incoherent BM)
SIGMA_PHI_CHI4_MIN = 0.052  # rad (best-case chaotic chi=4)
SIGMA_PHI_CHI4_MAX = 0.114  # rad (worst-case chaotic chi=4)
SIGMA_PHI_CHI4_MID = 0.5 * (SIGMA_PHI_CHI4_MIN + SIGMA_PHI_CHI4_MAX)  # 0.083 rad

COH_INCOH = np.exp(-0.5 * SIGMA_PHI_INCOH**2)
COH_CHI4_MIN = np.exp(-0.5 * SIGMA_PHI_CHI4_MIN**2)  # ~0.9986
COH_CHI4_MAX = np.exp(-0.5 * SIGMA_PHI_CHI4_MAX**2)  # ~0.9935
COH_CHI4_MID = np.exp(-0.5 * SIGMA_PHI_CHI4_MID**2)

# Reflectivity anchors vs kappa_rad (from W18-A1)
# kappa_rad = 0.25 -> R0_eff in [0.59, 0.61] (mid 0.60)
# kappa_rad = 1.00 -> R0_eff in [0.035, 0.055] (mid 0.045)
KAPPA_ANCHORS = np.array([0.25, 1.00])
R0_ANCHOR_LOW = np.array([0.59, 0.035])
R0_ANCHOR_MID = np.array([0.60, 0.045])
R0_ANCHOR_HIGH = np.array([0.61, 0.055])

def fit_stretched_exp(k_pts, r_pts):
    """Fit R0_eff(kappa_rad) = exp(-alpha * kappa_rad^beta) exactly to 2 anchors."""
    y = -np.log(r_pts)
    beta = np.log(y[1] / y[0]) / np.log(k_pts[1] / k_pts[0])
    alpha = y[1] / (k_pts[1] ** beta)
    return alpha, beta

def fit_rational_decay(k_pts, r_pts):
    """Fit R0_eff(kappa_rad) = 1 / (1 + c * kappa_rad^p) exactly to 2 anchors."""
    u = 1.0 / r_pts - 1.0
    p = np.log(u[1] / u[0]) / np.log(k_pts[1] / k_pts[0])
    c = u[1] / (k_pts[1] ** p)
    return c, p

ALPHA_MID, BETA_MID = fit_stretched_exp(KAPPA_ANCHORS, R0_ANCHOR_MID)
ALPHA_LOW, BETA_LOW = fit_stretched_exp(KAPPA_ANCHORS, R0_ANCHOR_LOW)
ALPHA_HIGH, BETA_HIGH = fit_stretched_exp(KAPPA_ANCHORS, R0_ANCHOR_HIGH)
C_RAT_MID, P_RAT_MID = fit_rational_decay(KAPPA_ANCHORS, R0_ANCHOR_MID)

# W18-A2: Ergoregion-stability hard prior R0_crit(a, T_eff/T_H)
R0_CRIT_A070_TE1 = 1.0155
R0_CRIT_A090_TE1 = 1.0329
R0_CRIT_A099_TE1 = 1.1162
R0_CRIT_A099_TE5 = 0.9675
R0_CRIT_A099_TE10 = 0.9005
R0_CRIT_A099_TEINF = 0.8030

# Fit exact 3-param rational curve for a=0.99:
# R0_crit(x) = R_inf + A / (1 + B * x^gamma)
X_CRIT = np.array([1.0, 5.0, 10.0])
Y_CRIT = np.array([R0_CRIT_A099_TE1, R0_CRIT_A099_TE5, R0_CRIT_A099_TE10]) - R0_CRIT_A099_TEINF

def _crit_residuals(params):
    A, B, gamma = params
    return A / (1.0 + B * X_CRIT**gamma) - Y_CRIT

_sol = optimize.least_squares(_crit_residuals, x0=[0.35, 0.2, 0.9], bounds=([0.0, 0.0, 0.1], [2.0, 10.0, 3.0]))
A_CRIT, B_CRIT, GAMMA_CRIT = _sol.x

def r0_crit_a099(teff_ratio):
    """Smooth exact-interpolating W18-A2 stability ceiling at a=0.99."""
    return R0_CRIT_A099_TEINF + A_CRIT / (1.0 + B_CRIT * (np.asarray(teff_ratio) ** GAMMA_CRIT))

# W18-A7: Planckian OWA echoes at a=0.99 reach 5-sigma SNR_crit
SNR_CRIT_R10 = 21.1   # at R0 = 1.0
SNR_CRIT_R03 = 78.0   # at R0 = 0.3
SLOPE_SNR_R0 = np.log(SNR_CRIT_R03 / SNR_CRIT_R10) / np.log(1.0 / 0.3)  # ~1.086

# W18-A10: Unified 2026-2040 5-sigma OWA boundary
R0_OBS_5SIG_UNIMODAL = 0.07268
R0_OBS_5SIG_HIERARCH = 0.09958

# Log-RG CMB+LSS tension / detection significance (CMB-S4 + LiteBIRD + DESI/Euclid)
SIGMA_LOGRG_LOW = 4.65
SIGMA_LOGRG_HIGH = 6.07
SIGMA_LOGRG_MID = 0.5 * (SIGMA_LOGRG_LOW + SIGMA_LOGRG_HIGH)  # 5.36 sigma

# ==============================================================================
# 2. PHYSICS MAPPING ON THE 2D THEORY PLANE (kappa_rad, T_eff/T_H)
# ==============================================================================

def r0_eff_chaotic_stretched(kappa_rad, alpha=ALPHA_MID, beta=BETA_MID):
    """W18-A1 base horizon reflectivity controlled by kappa_rad (stretched exp)."""
    return np.exp(-alpha * (np.asarray(kappa_rad) ** beta))

def r0_eff_chaotic_rational(kappa_rad, c=C_RAT_MID, p=P_RAT_MID):
    """Alternative W18-A1 base horizon reflectivity (rational / Γ_rad/(Γ_rad+Γ_abs) form)."""
    return 1.0 / (1.0 + c * (np.asarray(kappa_rad) ** p))

def r0_eff_thermal_coupled(kappa_rad, teff_ratio, omega_over_2TH=0.35, alpha=ALPHA_MID, beta=BETA_MID):
    """
    Coupled (kappa_rad, T_eff/T_H) reflectivity model:
    Combines W18-A1 brickwork damping R0_base(kappa_rad) with the canonical OWA
    Boltzmann frequency factor normalized to 1 at T_eff/T_H = 1.0.
    Here omega_over_2TH = |omega - m Omega_H| / (2 T_H) at the echo band center
    (for a=0.99 Kerr, T_H -> small; effective residual detuning ~ 0.35).
    """
    r_base = r0_eff_chaotic_stretched(kappa_rad, alpha=alpha, beta=beta)
    boltz_ratio = np.exp(-omega_over_2TH * (1.0 / teff_ratio - 1.0))
    return np.clip(r_base * boltz_ratio, 0.0, 1.5)

def gw_echo_snr_5sigma_scaled(r0_obs, threshold=R0_OBS_5SIG_UNIMODAL, power=SLOPE_SNR_R0):
    """
    Effective multi-messenger stacked echo SNR (5-yr ET+CE + LISA) as a function of
    coherent observed reflectivity R0_obs.
    Calibrated so that SNR(threshold) = 5.0 exactly and SNR ~ R0_obs^power (W18-A7).
    """
    return 5.0 * (np.maximum(r0_obs, 0.0) / threshold) ** power

def ngeht_loglike(r0_eff, r_ngeht_sigma=0.65):
    """
    Weak complementary ngEHT horizon-scale photon-ring constraint on R0_eff.
    Modeled as a smooth upper-bound Gaussian likelihood centered at 0 with sigma=0.65
    (weakly disfavoring near-unity static reflectivity, contributing O(0.1-1) to ln B).
    """
    return -0.5 * (r0_eff / r_ngeht_sigma) ** 2

# ==============================================================================
# 3. 2D GRID EVALUATION: STABILITY, DISCOVERABILITY, FALSIFIABILITY, HIDDEN
# ==============================================================================

NK = 400
NT = 400
kappa_grid = np.linspace(0.05, 2.0, NK)
teff_grid = np.linspace(0.25, 10.0, NT)
KK, TT = np.meshgrid(kappa_grid, teff_grid, indexing="ij")

# Log-uniform prior weights on (kappa_rad, T_eff/T_H)
log_w_k = 1.0 / kappa_grid
log_w_t = 1.0 / teff_grid
W_LOG = np.outer(log_w_k, log_w_t)
W_LOG /= np.sum(W_LOG)

# Flat linear-uniform prior weights
W_FLAT = np.ones((NK, NT)) / (NK * NT)

# Ergoregion stability hard prior (W18-A2) at a=0.99 (tightest for T_eff/T_H >= 1)
R_CRIT_2D = r0_crit_a099(TT)

# Also compute stability mask using a=0.70, 0.90, 0.99 minimum at T_eff/T_H = 1
R_CRIT_ALL_SPINS_TE1 = min(R0_CRIT_A070_TE1, R0_CRIT_A090_TE1, R0_CRIT_A099_TE1)  # 1.0155

def compute_plane_fractions(model_name, r0_eff_2d, coh_factor, r_thresh, weights, r_crit_2d=R_CRIT_2D):
    """
    Compute exact fractions of the 2D plane and ergoregion-stable subspace:
    - f_stable: fraction of full [0.05,2.0]x[0.25,10.0] box that satisfies R0_eff < R0_crit
    - f_disc_of_stable: fraction of stable space with R0_obs >= r_thresh (5-sigma discoverable)
    - f_fals_of_stable: fraction of stable space falsifiable at 5-sigma under null echo data
                        (symmetric Gaussian likelihood -> identical threshold R0_obs >= r_thresh)
    - f_hidden_of_stable: fraction of stable space permanently hidden below the ET+CE+LISA floor
    """
    stable = (r0_eff_2d < r_crit_2d)
    r0_obs = r0_eff_2d * coh_factor
    disc = stable & (r0_obs >= r_thresh)
    hidden = stable & (r0_obs < r_thresh)
    w_stable = np.sum(weights[stable])
    return {
        "model": model_name,
        "coh_factor": float(coh_factor),
        "r_thresh": float(r_thresh),
        "f_stable_box": float(w_stable),
        "f_unstable_box": float(1.0 - w_stable),
        "f_disc_of_stable": float(np.sum(weights[disc]) / w_stable) if w_stable > 0 else 0.0,
        "f_fals_of_stable": float(np.sum(weights[disc]) / w_stable) if w_stable > 0 else 0.0,
        "f_hidden_of_stable": float(np.sum(weights[hidden]) / w_stable) if w_stable > 0 else 0.0,
        "f_disc_of_box": float(np.sum(weights[disc])),
        "f_hidden_of_box": float(np.sum(weights[hidden])),
        "max_r0_obs_stable": float(np.max(r0_obs[stable])) if np.any(stable) else 0.0,
        "mean_r0_obs_stable": float(np.sum(weights[stable] * r0_obs[stable]) / w_stable) if w_stable > 0 else 0.0,
    }

# Build model reflectivity surfaces
R_BASE_STRETCHED = r0_eff_chaotic_stretched(KK, ALPHA_MID, BETA_MID)
R_BASE_STRETCHED_LOW = r0_eff_chaotic_stretched(KK, ALPHA_LOW, BETA_LOW)
R_BASE_STRETCHED_HIGH = r0_eff_chaotic_stretched(KK, ALPHA_HIGH, BETA_HIGH)
R_BASE_RATIONAL = r0_eff_chaotic_rational(KK, C_RAT_MID, P_RAT_MID)
R_COUPLED_THERM = r0_eff_thermal_coupled(KK, TT, omega_over_2TH=0.35, alpha=ALPHA_MID, beta=BETA_MID)

plane_results = []
cases = [
    ("StretchedExp_chi4_mid_unimodal_FLAT", R_BASE_STRETCHED, COH_CHI4_MID, R0_OBS_5SIG_UNIMODAL, W_FLAT),
    ("StretchedExp_chi4_mid_hierarch_FLAT", R_BASE_STRETCHED, COH_CHI4_MID, R0_OBS_5SIG_HIERARCH, W_FLAT),
    ("StretchedExp_chi4_mid_unimodal_LOG", R_BASE_STRETCHED, COH_CHI4_MID, R0_OBS_5SIG_UNIMODAL, W_LOG),
    ("StretchedExp_chi4_mid_hierarch_LOG", R_BASE_STRETCHED, COH_CHI4_MID, R0_OBS_5SIG_HIERARCH, W_LOG),
    ("StretchedExp_chi4_best_unimodal_FLAT", R_BASE_STRETCHED_HIGH, COH_CHI4_MIN, R0_OBS_5SIG_UNIMODAL, W_FLAT),
    ("StretchedExp_chi4_worst_hierarch_FLAT", R_BASE_STRETCHED_LOW, COH_CHI4_MAX, R0_OBS_5SIG_HIERARCH, W_FLAT),
    ("Rational_chi4_mid_unimodal_FLAT", R_BASE_RATIONAL, COH_CHI4_MID, R0_OBS_5SIG_UNIMODAL, W_FLAT),
    ("Rational_chi4_mid_hierarch_FLAT", R_BASE_RATIONAL, COH_CHI4_MID, R0_OBS_5SIG_HIERARCH, W_FLAT),
    ("ThermalCoupled_chi4_mid_unimodal_FLAT", R_COUPLED_THERM, COH_CHI4_MID, R0_OBS_5SIG_UNIMODAL, W_FLAT),
    ("ThermalCoupled_chi4_mid_hierarch_FLAT", R_COUPLED_THERM, COH_CHI4_MID, R0_OBS_5SIG_HIERARCH, W_FLAT),
    ("ThermalCoupled_chi4_mid_unimodal_LOG", R_COUPLED_THERM, COH_CHI4_MID, R0_OBS_5SIG_UNIMODAL, W_LOG),
    ("ThermalCoupled_chi4_mid_hierarch_LOG", R_COUPLED_THERM, COH_CHI4_MID, R0_OBS_5SIG_HIERARCH, W_LOG),
    # Baseline incoherent BM comparison (sigma_phi = 2.55 rad)
    ("StretchedExp_INCOH_2.55rad_unimodal_FLAT", R_BASE_STRETCHED, COH_INCOH, R0_OBS_5SIG_UNIMODAL, W_FLAT),
    ("StretchedExp_INCOH_2.55rad_hierarch_FLAT", R_BASE_STRETCHED, COH_INCOH, R0_OBS_5SIG_HIERARCH, W_FLAT),
]
for args in cases:
    plane_results.append(compute_plane_fractions(*args))

# Check exact kappa_rad boundary for 5-sigma detection
def find_kappa_boundary(r_thresh, coh_factor, alpha=ALPHA_MID, beta=BETA_MID):
    target = r_thresh / coh_factor
    if target >= 1.0:
        return 0.0
    return (-np.log(target) / alpha) ** (1.0 / beta)

k_bound_uni_chi4 = find_kappa_boundary(R0_OBS_5SIG_UNIMODAL, COH_CHI4_MID)
k_bound_hie_chi4 = find_kappa_boundary(R0_OBS_5SIG_HIERARCH, COH_CHI4_MID)
k_bound_uni_rat = ( (1.0 / (R0_OBS_5SIG_UNIMODAL / COH_CHI4_MID) - 1.0) / C_RAT_MID ) ** (1.0 / P_RAT_MID)
k_bound_hie_rat = ( (1.0 / (R0_OBS_5SIG_HIERARCH / COH_CHI4_MID) - 1.0) / C_RAT_MID ) ** (1.0 / P_RAT_MID)

# ==============================================================================
# 4. MULTI-MESSENGER BAYESIAN EVIDENCE (ln Z) & LOG-BAYES FACTORS (ln B_ij)
# ==============================================================================

def logsumexp_weighted(log_likes, weights):
    """Compute ln(sum(w_k * exp(log_L_k))) stably."""
    w = np.asarray(weights, dtype=float)
    ll = np.asarray(log_likes, dtype=float)
    mask = w > 0
    log_terms = np.log(w[mask]) + ll[mask]
    return float(special.logsumexp(log_terms))

def compute_evidences(r0_data, r_thresh, sigma_logrg, r0_eff_2d, include_ngeht=True, prior_type="FLAT"):
    """
    Compute log-evidences ln Z for:
      H0: GR + Starobinsky (R0 = 0, no Log-RG CMB+LSS shift)
      H1: ICSF Classical (R0 = 0, Log-RG CMB+LSS shift detected at sigma_logrg)
      H2: ICSF + OWA (canonical T_eff = T_H slice, R0 in [0, R0_crit(a=0.99, 1.0)], coherent)
      H3_chaotic: ICSF + Chaotic chi=4 Brickwork Horizon in 2D (kappa_rad, T_eff/T_H),
                  ergoregion-stable, sigma_phi = 0.083 rad (band [0.052, 0.114])
      H3_incoh: Old incoherent BM horizon (sigma_phi = 2.55 rad) for contrast.

    Gaussian likelihood for effective echo amplitude R0_obs:
      sigma_R = r_thresh / 5.0 (so R0_obs = r_thresh is exact 5-sigma detection / exclusion)
      ln L_GW(R0_obs) = -0.5 * ((R0_obs - r0_data) / sigma_R)^2
    Cosmological Log-RG channel (CMB-S4 + LiteBIRD + DESI/Euclid):
      ln L_cosmo(H_ICSF) - ln L_cosmo(H0) = +0.5 * sigma_logrg^2
      (For H0: -0.5 * sigma_logrg^2; for H1/H2/H3: 0.0 under Log-RG data)
    ngEHT weak photon-ring prior (optional):
      ln L_ngEHT(R0_eff) = -0.5 * (R0_eff / 0.65)^2
    """
    sigma_R = r_thresh / 5.0
    w_2d = W_FLAT if prior_type == "FLAT" else W_LOG

    # Reference cosmo term: positive Log-RG signal detected at sigma_logrg
    lnL_cosmo_H0 = -0.5 * sigma_logrg**2
    lnL_cosmo_ICSF = 0.0

    # H0: GR + Starobinsky (R0 = 0)
    lnL_gw_0 = -0.5 * ((0.0 - r0_data) / sigma_R) ** 2
    lnL_ngeht_0 = ngeht_loglike(0.0) if include_ngeht else 0.0
    lnZ_H0 = lnL_cosmo_H0 + lnL_gw_0 + lnL_ngeht_0

    # H1: ICSF Classical (R0 = 0, Log-RG positive)
    lnZ_H1 = lnL_cosmo_ICSF + lnL_gw_0 + lnL_ngeht_0

    # H2: ICSF + OWA (1D canonical slice T_eff = T_H, R0 uniform in [0, R0_crit(a=0.99, 1.0)=1.1162]
    # Note: strictly physical R0 <= 1.0 is also checked; canonical W18-A2 gives 1.1162 at a=0.99,
    # while a=0.70 gives 1.0155, so physical cap is R0 in [0, 1.0].
    r_owa_grid = np.linspace(0.0, 1.0, 2000)
    w_owa = np.ones_like(r_owa_grid) / len(r_owa_grid)
    lnL_gw_owa = -0.5 * ((r_owa_grid - r0_data) / sigma_R) ** 2
    lnL_ngeht_owa = ngeht_loglike(r_owa_grid) if include_ngeht else 0.0
    lnZ_H2 = lnL_cosmo_ICSF + logsumexp_weighted(lnL_gw_owa + lnL_ngeht_owa, w_owa)

    # H3_chaotic: 2D (kappa_rad, T_eff/T_H) ergoregion-stable subspace, chi=4 coherence
    stable_mask = (r0_eff_2d < R_CRIT_2D)
    w_stable = np.where(stable_mask, w_2d, 0.0)
    w_stable /= np.sum(w_stable)

    lnL_ngeht_2d = ngeht_loglike(r0_eff_2d) if include_ngeht else 0.0

    def eval_h3(coh):
        r_obs_2d = r0_eff_2d * coh
        lnL_gw_2d = -0.5 * ((r_obs_2d - r0_data) / sigma_R) ** 2
        return lnL_cosmo_ICSF + logsumexp_weighted(lnL_gw_2d + lnL_ngeht_2d, w_stable)

    lnZ_H3_mid = eval_h3(COH_CHI4_MID)
    lnZ_H3_min = eval_h3(COH_CHI4_MIN)
    lnZ_H3_max = eval_h3(COH_CHI4_MAX)
    lnZ_H3_incoh = eval_h3(COH_INCOH)

    return {
        "r0_data": r0_data,
        "r_thresh": r_thresh,
        "sigma_R": sigma_R,
        "sigma_logrg": sigma_logrg,
        "prior_type": prior_type,
        "lnZ_H0": float(lnZ_H0),
        "lnZ_H1": float(lnZ_H1),
        "lnZ_H2": float(lnZ_H2),
        "lnZ_H3_chi4_mid": float(lnZ_H3_mid),
        "lnZ_H3_chi4_best": float(lnZ_H3_min),
        "lnZ_H3_chi4_worst": float(lnZ_H3_max),
        "lnZ_H3_incoh": float(lnZ_H3_incoh),
        # Key Log-Bayes Factors ln B_ij = ln Z_i - ln Z_j
        "lnB_H1_H0": float(lnZ_H1 - lnZ_H0),
        "lnB_H2_H0": float(lnZ_H2 - lnZ_H0),
        "lnB_H2_H1": float(lnZ_H2 - lnZ_H1),
        "lnB_H3_H0": float(lnZ_H3_mid - lnZ_H0),
        "lnB_H3_H1": float(lnZ_H3_mid - lnZ_H1),
        "lnB_H3_H2": float(lnZ_H3_mid - lnZ_H2),
        "lnB_H3_incoh_H3_chi4": float(lnZ_H3_incoh - lnZ_H3_mid),
        "lnB_H3_incoh_H1": float(lnZ_H3_incoh - lnZ_H1),
    }

scenarios = [
    ("S1_NullEcho_Unimodal_LogRG5.36", 0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "FLAT"),
    ("S2_NullEcho_Hierarch_LogRG5.36", 0.00, R0_OBS_5SIG_HIERARCH, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "FLAT"),
    ("S3_NullEcho_Unimodal_LogRG4.65", 0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_LOW, R_BASE_STRETCHED, "FLAT"),
    ("S4_NullEcho_Unimodal_LogRG6.07", 0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_HIGH, R_BASE_STRETCHED, "FLAT"),
    ("S5_NullEcho_Unimodal_LOGPRIOR",  0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "LOG"),
    ("S6_NullEcho_ThermalCoupled",     0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_COUPLED_THERM, "FLAT"),
    ("S7_Detect_R0.30_Unimodal",       0.30, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "FLAT"),
    ("S8_Detect_R0.30_Hierarch",       0.30, R0_OBS_5SIG_HIERARCH, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "FLAT"),
    ("S9_Detect_R0.05_Unimodal",       0.05, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, "FLAT"),
]

evidence_results = {}
for name, rdata, rthr, slog, r2d, ptype in scenarios:
    evidence_results[name] = compute_evidences(rdata, rthr, slog, r2d, include_ngeht=True, prior_type=ptype)

# Save structured output JSON
summary_json = {
    "calibration": {
        "alpha_mid": float(ALPHA_MID),
        "beta_mid": float(BETA_MID),
        "c_rat_mid": float(C_RAT_MID),
        "p_rat_mid": float(P_RAT_MID),
        "r0_crit_fit": {"R_inf": R0_CRIT_A099_TEINF, "A": float(A_CRIT), "B": float(B_CRIT), "gamma": float(GAMMA_CRIT)},
        "r0_crit_residuals": {
            "x=1": float(r0_crit_a099(1.0) - R0_CRIT_A099_TE1),
            "x=5": float(r0_crit_a099(5.0) - R0_CRIT_A099_TE5),
            "x=10": float(r0_crit_a099(10.0) - R0_CRIT_A099_TE10),
        },
        "coh_incoh": float(COH_INCOH),
        "coh_chi4_min": float(COH_CHI4_MIN),
        "coh_chi4_mid": float(COH_CHI4_MID),
        "coh_chi4_max": float(COH_CHI4_MAX),
        "coherence_boost_factor": float(COH_CHI4_MID / COH_INCOH),
        "snr_power_law_slope": float(SLOPE_SNR_R0),
        "kappa_bound_uni_chi4_stretched": float(k_bound_uni_chi4),
        "kappa_bound_hie_chi4_stretched": float(k_bound_hie_chi4),
        "kappa_bound_uni_chi4_rational": float(k_bound_uni_rat),
        "kappa_bound_hie_chi4_rational": float(k_bound_hie_rat),
    },
    "plane_fractions": plane_results,
    "bayesian_evidences": evidence_results,
}

json_path = os.path.join(OUT_DIR, "w19_a10_results.json")
with open(json_path, "w") as f:
    json.dump(summary_json, f, indent=2)

# Save full 2D grid arrays for reproducibility
npz_path = os.path.join(OUT_DIR, "w19_a10_grids.npz")
np.savez(
    npz_path,
    kappa_grid=kappa_grid,
    teff_grid=teff_grid,
    R_CRIT_2D=R_CRIT_2D,
    R_BASE_STRETCHED=R_BASE_STRETCHED,
    R_BASE_RATIONAL=R_BASE_RATIONAL,
    R_COUPLED_THERM=R_COUPLED_THERM,
)

# ==============================================================================
# 5. PRINT CLEAN REPORT TO STDOUT
# ==============================================================================

print("=== W19-A10 CALIBRATION VERIFICATION ===")
print(f"W18-A1 Stretched-exp fit: alpha={ALPHA_MID:.6f}, beta={BETA_MID:.6f} -> R(0.25)={r0_eff_chaotic_stretched(0.25):.4f}, R(1.0)={r0_eff_chaotic_stretched(1.0):.4f}")
print(f"W18-A1 Rational fit:      c={C_RAT_MID:.6f}, p={P_RAT_MID:.6f} -> R(0.25)={r0_eff_chaotic_rational(0.25):.4f}, R(1.0)={r0_eff_chaotic_rational(1.0):.4f}")
print(f"W18-A1 Coherence factors: incoh={COH_INCOH:.5f} | chi=4: [{COH_CHI4_MAX:.4f}, {COH_CHI4_MIN:.4f}] (mid={COH_CHI4_MID:.4f}), boost={COH_CHI4_MID/COH_INCOH:.2f}x")
print(f"W18-A2 R0_crit(a=0.99) fit: R_inf={R0_CRIT_A099_TEINF:.4f}, A={A_CRIT:.5f}, B={B_CRIT:.5f}, gamma={GAMMA_CRIT:.5f}")
print(f"  Check x=1.0:  {r0_crit_a099(1.0):.5f} (anchor {R0_CRIT_A099_TE1})")
print(f"  Check x=5.0:  {r0_crit_a099(5.0):.5f} (anchor {R0_CRIT_A099_TE5})")
print(f"  Check x=10.0: {r0_crit_a099(10.0):.5f} (anchor {R0_CRIT_A099_TE10})")
print(f"  Check x=0.25: {r0_crit_a099(0.25):.5f} (extrapolated)")
print(f"W18-A7 SNR scaling slope: power={SLOPE_SNR_R0:.4f} (R0=1.0->21.1, R0=0.3->78.0)")
print(f"5-sigma kappa_rad boundary (chi=4 mid):")
print(f"  Stretched-exp: unimodal={k_bound_uni_chi4:.4f}, hierarchical={k_bound_hie_chi4:.4f}")
print(f"  Rational:      unimodal={k_bound_uni_rat:.4f}, hierarchical={k_bound_hie_rat:.4f}")

print("\n=== 2D THEORY PLANE FRACTIONS (kappa_rad in [0.05, 2.0], T_eff/T_H in [0.25, 10.0]) ===")
header = f"{'Model':42s} | {'Stable%':7s} | {'Disc%':6s} | {'Fals%':6s} | {'Hid%':6s} | {'MeanR0':6s}"
print(header)
print("-" * len(header))
for r in plane_results:
    print(f"{r['model']:42s} | {100*r['f_stable_box']:6.2f}% | {100*r['f_disc_of_stable']:5.2f}% | {100*r['f_fals_of_stable']:5.2f}% | {100*r['f_hidden_of_stable']:5.2f}% | {r['mean_r0_obs_stable']:.4f}")

print("\n=== MULTI-MESSENGER LOG-BAYES FACTORS ln B_ij (2026-2040) ===")
bh = f"{'Scenario':32s} | {'H1/H0':7s} | {'H2/H0':7s} | {'H2/H1':7s} | {'H3/H0':7s} | {'H3/H1':7s} | {'H3/H2':7s} | {'Incoh/H1':8s}"
print(bh)
print("-" * len(bh))
for name, e in evidence_results.items():
    print(f"{name:32s} | {e['lnB_H1_H0']:+7.2f} | {e['lnB_H2_H0']:+7.2f} | {e['lnB_H2_H1']:+7.2f} | {e['lnB_H3_H0']:+7.2f} | {e['lnB_H3_H1']:+7.2f} | {e['lnB_H3_H2']:+7.2f} | {e['lnB_H3_incoh_H1']:+8.2f}")

print(f"\nSaved JSON: {json_path}")
print(f"Saved NPZ:  {npz_path}")
