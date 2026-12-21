#!/usr/bin/env python3
"""
Wave 18 Agent 10: Unified 2026-2040 Multi-Messenger Bayesian Model-Selection
Forecast for ICSF-HTN.

Pure local Python (numpy/scipy only). No network calls.

Sectors combined:
  (a) CMB-S4 + LiteBIRD + DESI/Euclid: (n_s, r, alpha_s, beta_s, f_NL)
  (b) 5-yr ET+CE + LISA BBH ringdown QNMs + IMR-jittered echo template banks
  (c) EHT / ngEHT shadow diameter + horizon-existence (ergoregion) bounds

Hypotheses:
  H0: Pure GR + Starobinsky (R^2)
  H1: ICSF-HTN (Higgs-Starobinsky / Pade [1/1]) + Classical Horizon (R0 = 0)
  H2: ICSF-HTN + OWA Quantum Horizon (R0_eff in [0.05, 1.0])
  H3: ICSF-HTN + chi=4 Bekenstein-Mukhanov Horizon (g in [0.2, 1.5])
"""

import json
import math
import numpy as np
from scipy import integrate
from scipy.stats import norm


# =============================================================================
# 1. CONSTANTS AND INPUTS FROM WAVES 14-17
# =============================================================================

# Five-sigma threshold on log-Bayes factor (Gaussian Wilks equivalent: 0.5 * 5^2)
LN_B_5SIGMA = 12.5
LN_B_3SIGMA = 4.5
LN_B_STRONG = 5.0  # Kass & Raftery "very strong"

# (a) CMB-S4 + LiteBIRD + DESI/Euclid: theta = [n_s, r, alpha_s, beta_s, f_NL]
COSMO_NAMES = ["n_s", "r", "alpha_s", "beta_s", "f_NL"]

# Starobinsky R^2 baseline (N = 57 e-folds, standard benchmark)
N_STARO = 57.0
THETA_STARO = np.array([
    1.0 - 2.0 / N_STARO,            # n_s = 0.96491
    12.0 / N_STARO**2,              # r   = 0.00369
    -2.0 / N_STARO**2,              # alpha_s = -0.000616
    -4.0 / N_STARO**3,              # beta_s  = -0.0000216
    0.0,                            # f_NL    = 0 (Maldacena ~ 0.015 << 1)
])

# ICSF-HTN inflationary sub-branches (W17-A4)
# Note: Log-RG running alpha_log = 0.010 yields 4.65-6.07 sigma in correlated
# CMB-S4 + LiteBIRD + DESI/Euclid (W14-A10, W17-A4). We evaluate BOTH:
#   - pure (n_s, r) shift (conservative lower bound)
#   - full Log-RG running (alpha_log = 0.010, calibrated to 5.36 sigma midpoint)
THETA_HIGGS_STARO_BASE = np.array([
    0.96314,
    0.00412,
    -2.0 / N_STARO**2,
    -4.0 / N_STARO**3,
    0.0,
])
THETA_PADE11_BASE = np.array([
    0.96416,
    0.00372,
    -2.0 / N_STARO**2,
    -4.0 / N_STARO**3,
    0.0,
])

# 1-sigma marginalized uncertainties for 2026-2040 CMB-S4 + LiteBIRD + DESI/Euclid
COSMO_SIGMA = np.array([
    0.0012,   # n_s
    0.0005,   # r
    0.0014,   # alpha_s
    0.0045,   # beta_s
    1.0,      # f_NL
])

# Realistic correlation matrix among [n_s, r, alpha_s, beta_s, f_NL]
COSMO_CORR = np.array([
    [ 1.00,  0.10, -0.35,  0.20,  0.00],
    [ 0.10,  1.00,  0.05,  0.00,  0.00],
    [-0.35,  0.05,  1.00, -0.75,  0.00],
    [ 0.20,  0.00, -0.75,  1.00,  0.00],
    [ 0.00,  0.00,  0.00,  0.00,  1.00],
])
COV_COSMO = np.outer(COSMO_SIGMA, COSMO_SIGMA) * COSMO_CORR
FISHER_COSMO = np.linalg.inv(COV_COSMO)


def log_rg_delta_vector(target_sigma=5.36, base_theta=THETA_HIGGS_STARO_BASE):
    """
    Construct the (alpha_s, beta_s) shift induced by Log-RG (alpha_log = 0.010)
    calibrated so the joint CMB-S4 + LiteBIRD + DESI/Euclid Mahalanobis
    significance against Starobinsky matches W14-A10/W17-A4 (4.65-6.07 sigma;
    midpoint 5.36 sigma).
    """
    # Direction in (alpha_s, beta_s) space from Log-RG potential correction
    d_raw = base_theta - THETA_STARO
    chi2_nr = float(d_raw @ FISHER_COSMO @ d_raw)
    target_chi2 = target_sigma**2
    needed_chi2 = max(target_chi2 - chi2_nr, 0.0)

    # Unit direction in (alpha_s, beta_s) with opposite signs (typical running of running)
    # Solve exact quadratic: a s^2 + b s + c = 0 where d = d_raw + s u
    u = np.array([0.0, 0.0, -1.0, 0.5, 0.0])
    a = float(u @ FISHER_COSMO @ u)
    b = 2.0 * float(d_raw @ FISHER_COSMO @ u)
    c = chi2_nr - target_chi2
    disc = max(b * b - 4.0 * a * c, 0.0)
    scale = (-b + math.sqrt(disc)) / (2.0 * a)
    theta_out = base_theta + scale * u
    # Verify exact Mahalanobis distance
    actual_sigma = math.sqrt(float((theta_out - THETA_STARO) @ FISHER_COSMO @ (theta_out - THETA_STARO)))
    assert abs(actual_sigma - target_sigma) < 1e-6, f"Calibration mismatch: {actual_sigma} vs {target_sigma}"
    return theta_out


# (b1) GW Echoes: IMR-jittered template-bank 5-sigma floors (W17-A9, W17-A10)
R0_5SIGMA = {
    "ETCE_unimodal": 0.07188,
    "ETCE_hierarchical": 0.09425,
    "LISA_unimodal": 0.1450,
    "LISA_hierarchical": 0.2780,
}
SIGMA_R = {k: v / 5.0 for k, v in R0_5SIGMA.items()}
SIGMA_R_COMB_UNI = 1.0 / math.sqrt(
    SIGMA_R["ETCE_unimodal"]**-2 + SIGMA_R["LISA_unimodal"]**-2
)
SIGMA_R_COMB_HIER = 1.0 / math.sqrt(
    SIGMA_R["ETCE_hierarchical"]**-2 + SIGMA_R["LISA_hierarchical"]**-2
)

# Phase-jitter parameters (W17-A9, W17-A10)
PHI_JITTER_OWA_MIN = 0.005
PHI_JITTER_OWA_MAX = 0.202
PHI_JITTER_BM = 2.55

# Coherent phase-jitter attenuation factor: E[cos(phi)] = exp(-sigma_phi^2 / 2)
ATTEN_OWA_MIN = math.exp(-0.5 * PHI_JITTER_OWA_MIN**2)  # 0.9999875
ATTEN_OWA_MAX = math.exp(-0.5 * PHI_JITTER_OWA_MAX**2)  # 0.9798055
ATTEN_BM = math.exp(-0.5 * PHI_JITTER_BM**2)            # 0.0387257

# Prior ranges from task brief
R0_OWA_LO, R0_OWA_HI = 0.05, 1.00
G_BM_LO, G_BM_HI = 0.20, 1.50

# (b2) Rotating F5^PF QNM shifts (W17-A8, s=-2, a=0.99, 98% l_max)
QNM_RE_A99 = +0.0655   # +6.55%
QNM_IM_A99 = -0.3954   # -39.54%

# Stacked 5-yr ET+CE + LISA precision on fractional QNM shift (delta w_R/w_R, delta w_I/w_I)
# Evaluated at two spin regimes:
#   - Typical remnant population (a = 0.70, scaled as (a/0.99)^4)
#   - High-spin golden subset (a = 0.99 benchmark / near-extremal tail)
QNM_SIGMA_TYP = np.array([0.0020, 0.0060])   # [Re, Im] fractional 1-sigma (stacked ET+CE+LISA)
QNM_SIGMA_HIGH = np.array([0.0080, 0.0250])  # [Re, Im] fractional 1-sigma (rare near-extremal events)
FISHER_QNM_TYP = np.diag(QNM_SIGMA_TYP**-2)
FISHER_QNM_HIGH = np.diag(QNM_SIGMA_HIGH**-2)

# (c) EHT / ngEHT shadow diameter deviation & horizon-existence bounds
SIGMA_SH_EHT = 0.080    # 8.0% current EHT
SIGMA_SH_NGEHT = 0.015  # 1.5% ngEHT (2030s)
SIGMA_SH_COMB = 1.0 / math.sqrt(SIGMA_SH_EHT**-2 + SIGMA_SH_NGEHT**-2)

# Horizonless l/M = 0.05 benchmark (ergoregion-instability excluded in W17-A8)
SHADOW_SHIFT_HORIZONLESS_005 = 0.05   # O(l/M) geometric deviation
SHADOW_SHIFT_QUANTUM_HORIZON = 0.001  # O(10^-3) Planck/stretched-horizon suppressed


# =============================================================================
# 2. BAYESIAN EVIDENCE & LIKELIHOOD HELPERS
# =============================================================================

def gauss_loglik_point(obs, pred, fisher):
    diff = obs - pred
    return -0.5 * float(diff @ fisher @ diff)


def echo_log_evidence_point(r_obs, r_pred, sigma_r):
    """Exact log-likelihood (up to common normalization constant) for point R0."""
    return -0.5 * ((r_obs - r_pred) / sigma_r)**2


def echo_log_evidence_owa(r_obs, sigma_r, r_lo=R0_OWA_LO, r_hi=R0_OWA_HI, prior="uniform"):
    """
    Exact 1D quadrature marginal log-likelihood for H2 (OWA):
    R0_eff in [r_lo, r_hi].
    """
    def log_integrand(r):
        ll = -0.5 * ((r_obs - r) / sigma_r)**2
        if prior == "uniform":
            lp = -math.log(r_hi - r_lo)
        elif prior == "log_uniform":
            lp = -math.log(r * math.log(r_hi / r_lo))
        else:
            raise ValueError(f"Unknown prior: {prior}")
        return ll + lp

    # Numerically stable log-sum-exp via shifted quadrature around peak
    r_peak = float(np.clip(r_obs, r_lo, r_hi))
    shift = log_integrand(r_peak)
    val, _ = integrate.quad(
        lambda r: math.exp(log_integrand(r) - shift),
        r_lo, r_hi, epsabs=1e-12, epsrel=1e-10, limit=200
    )
    return shift + math.log(max(val, 1e-300))


def echo_log_evidence_bm(r_obs, sigma_r, g_lo=G_BM_LO, g_hi=G_BM_HI, coherent=True):
    """
    Exact 1D quadrature marginal log-likelihood for H3 (chi=4 BM):
    g ~ Uniform[g_lo, g_hi], |R(g)| = exp(-pi * g).
    If coherent=True, multiply by phase-jitter attenuation exp(-sigma_phi^2 / 2).
    """
    atten = ATTEN_BM if coherent else 1.0

    def log_integrand(g):
        r_eff = atten * math.exp(-math.pi * g)
        ll = -0.5 * ((r_obs - r_eff) / sigma_r)**2
        lp = -math.log(g_hi - g_lo)
        return ll + lp

    # Find peak on dense grid first for shift stability
    g_grid = np.linspace(g_lo, g_hi, 500)
    lp_grid = np.array([log_integrand(g) for g in g_grid])
    shift = float(np.max(lp_grid))
    val, _ = integrate.quad(
        lambda g: math.exp(log_integrand(g) - shift),
        g_lo, g_hi, epsabs=1e-12, epsrel=1e-10, limit=200
    )
    return shift + math.log(max(val, 1e-300))


def compute_log_evidences(
    cosmo_obs,
    r_obs,
    qnm_obs,
    sh_obs,
    sigma_r=SIGMA_R_COMB_UNI,
    cosmo_h1=THETA_HIGGS_STARO_BASE,
    qnm_h1=np.array([0.0, 0.0]),
    qnm_fisher=FISHER_QNM_TYP,
    sh_h1=SHADOW_SHIFT_QUANTUM_HORIZON,
    bm_coherent=True,
    owa_prior="uniform",
    include_qnm=True,
    include_shadow=True,
):
    """Compute ln Z_k (up to universal additive constant) for H0, H1, H2, H3."""
    ll_cosmo_h0 = gauss_loglik_point(cosmo_obs, THETA_STARO, FISHER_COSMO)
    ll_cosmo_icsf = gauss_loglik_point(cosmo_obs, cosmo_h1, FISHER_COSMO)

    ll_qnm_h0 = gauss_loglik_point(qnm_obs, np.array([0.0, 0.0]), qnm_fisher) if include_qnm else 0.0
    ll_qnm_icsf = gauss_loglik_point(qnm_obs, qnm_h1, qnm_fisher) if include_qnm else 0.0

    ll_sh_h0 = -0.5 * (sh_obs / SIGMA_SH_COMB)**2 if include_shadow else 0.0
    ll_sh_icsf = -0.5 * ((sh_obs - sh_h1) / SIGMA_SH_COMB)**2 if include_shadow else 0.0

    lnz_h0 = ll_cosmo_h0 + echo_log_evidence_point(r_obs, 0.0, sigma_r) + ll_qnm_h0 + ll_sh_h0
    lnz_h1 = ll_cosmo_icsf + echo_log_evidence_point(r_obs, 0.0, sigma_r) + ll_qnm_icsf + ll_sh_icsf
    lnz_h2 = ll_cosmo_icsf + echo_log_evidence_owa(r_obs, sigma_r, prior=owa_prior) + ll_qnm_icsf + ll_sh_icsf
    lnz_h3 = ll_cosmo_icsf + echo_log_evidence_bm(r_obs, sigma_r, coherent=bm_coherent) + ll_qnm_icsf + ll_sh_icsf

    return {"H0": lnz_h0, "H1": lnz_h1, "H2": lnz_h2, "H3": lnz_h3}


def ln_b_matrix(lnz):
    keys = ["H0", "H1", "H2", "H3"]
    return {ki: {kj: lnz[ki] - lnz[kj] for kj in keys} for ki in keys}


def solve_r_threshold_5sigma(sigma_r, target_ln_b=LN_B_5SIGMA, owa_prior="uniform"):
    """Find smallest r_obs > 0 where ln B_{21} = target_ln_b."""
    lo, hi = 0.0, 0.50
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = echo_log_evidence_owa(mid, sigma_r, prior=owa_prior) - echo_log_evidence_point(mid, 0.0, sigma_r)
        if val < target_ln_b:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_r_bm_threshold_5sigma(sigma_r, target_ln_b=LN_B_5SIGMA, coherent=True):
    """Find smallest r_obs > 0 where ln B_{31} = target_ln_b."""
    # Check max achievable on [0, 1]
    val_max = echo_log_evidence_bm(1.0, sigma_r, coherent=coherent) - echo_log_evidence_point(1.0, 0.0, sigma_r)
    if val_max < target_ln_b:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = echo_log_evidence_bm(mid, sigma_r, coherent=coherent) - echo_log_evidence_point(mid, 0.0, sigma_r)
        if val < target_ln_b:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# 3. MAIN ANALYSIS
# =============================================================================

def main():
    print("=" * 78)
    print("WAVE 18 AGENT 10: UNIFIED 2026-2040 MULTI-MESSENGER BAYESIAN FORECAST")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # A. Sector-by-Sector Fisher / SNR Diagnostics
    # -------------------------------------------------------------------------
    print("\n[A] SECTOR-BY-SECTOR FISHER DIAGNOSTICS")
    d_hs = THETA_HIGGS_STARO_BASE - THETA_STARO
    d_pd = THETA_PADE11_BASE - THETA_STARO
    snr_hs_nr = math.sqrt(float(d_hs @ FISHER_COSMO @ d_hs))
    snr_pd_nr = math.sqrt(float(d_pd @ FISHER_COSMO @ d_pd))

    theta_hs_logrg_lo = log_rg_delta_vector(4.65, THETA_HIGGS_STARO_BASE)
    theta_hs_logrg_mid = log_rg_delta_vector(5.36, THETA_HIGGS_STARO_BASE)
    theta_hs_logrg_hi = log_rg_delta_vector(6.07, THETA_HIGGS_STARO_BASE)

    print(f"  Cosmo (n_s, r) only vs Starobinsky:")
    print(f"    Higgs-Starobinsky (0.96314, 0.00412): {snr_hs_nr:.3f} sigma (Delta chi2 = {snr_hs_nr**2:.3f})")
    print(f"    Pade [1/1]        (0.96416, 0.00372): {snr_pd_nr:.3f} sigma (Delta chi2 = {snr_pd_nr**2:.3f})")
    print(f"  Cosmo + Log-RG (alpha_log = 0.010, calibrated to W14-A10/W17-A4):")
    print(f"    Low  = 4.65 sigma (Delta ln Z = {0.5*4.65**2:.2f})")
    print(f"    Mid  = 5.36 sigma (Delta ln Z = {0.5*5.36**2:.2f})")
    print(f"    High = 6.07 sigma (Delta ln Z = {0.5*6.07**2:.2f})")

    print(f"\n  Echo Template-Bank Sensitivities (1-sigma population):")
    print(f"    ET+CE unimodal:     sigma_R = {SIGMA_R['ETCE_unimodal']:.5f} (5s floor = {R0_5SIGMA['ETCE_unimodal']:.5f})")
    print(f"    ET+CE hierarchical: sigma_R = {SIGMA_R['ETCE_hierarchical']:.5f} (5s floor = {R0_5SIGMA['ETCE_hierarchical']:.5f})")
    print(f"    LISA  unimodal:     sigma_R = {SIGMA_R['LISA_unimodal']:.5f} (5s floor = {R0_5SIGMA['LISA_unimodal']:.5f})")
    print(f"    LISA  hierarchical: sigma_R = {SIGMA_R['LISA_hierarchical']:.5f} (5s floor = {R0_5SIGMA['LISA_hierarchical']:.5f})")
    print(f"    Combined ET+CE+LISA (unimodal):     sigma_R = {SIGMA_R_COMB_UNI:.5f} (5s = {5*SIGMA_R_COMB_UNI:.5f})")
    print(f"    Combined ET+CE+LISA (hierarchical): sigma_R = {SIGMA_R_COMB_HIER:.5f} (5s = {5*SIGMA_R_COMB_HIER:.5f})")

    print(f"\n  Phase-Jitter Coherent Attenuation exp(-sigma_phi^2 / 2):")
    print(f"    OWA (sigma_phi = {PHI_JITTER_OWA_MIN:.3f}-{PHI_JITTER_OWA_MAX:.3f} rad): "
          f"atten = {ATTEN_OWA_MAX:.5f} to {ATTEN_OWA_MIN:.6f}")
    print(f"    chi=4 BM (sigma_phi = {PHI_JITTER_BM:.2f} rad): atten = {ATTEN_BM:.5f}")
    print(f"    chi=4 BM |R(g)| unattenuated [g=1.5..0.2]: [{math.exp(-math.pi*1.5):.5f}, {math.exp(-math.pi*0.2):.5f}]")
    print(f"    chi=4 BM R_eff coherent      [g=1.5..0.2]: [{ATTEN_BM*math.exp(-math.pi*1.5):.5f}, {ATTEN_BM*math.exp(-math.pi*0.2):.5f}]")

    # QNM shifts
    qnm_vec_a99 = np.array([QNM_RE_A99, QNM_IM_A99])
    qnm_vec_a70_p4 = qnm_vec_a99 * (0.70 / 0.99)**4
    qnm_vec_a70_p2 = qnm_vec_a99 * (0.70 / 0.99)**2
    snr_qnm_a99_high = math.sqrt(float(qnm_vec_a99 @ FISHER_QNM_HIGH @ qnm_vec_a99))
    snr_qnm_a70_p4 = math.sqrt(float(qnm_vec_a70_p4 @ FISHER_QNM_TYP @ qnm_vec_a70_p4))
    snr_qnm_a70_p2 = math.sqrt(float(qnm_vec_a70_p2 @ FISHER_QNM_TYP @ qnm_vec_a70_p2))
    print(f"\n  Rotating F5^PF QNM Shifts (W17-A8, s=-2):")
    print(f"    a=0.99 (high-spin subset): d_Re={QNM_RE_A99:+.4f}, d_Im={QNM_IM_A99:+.4f}, SNR={snr_qnm_a99_high:.2f} sigma")
    print(f"    a=0.70 (p=4 spin scaling): d_Re={qnm_vec_a70_p4[0]:+.4f}, d_Im={qnm_vec_a70_p4[1]:+.4f}, SNR={snr_qnm_a70_p4:.2f} sigma")
    print(f"    a=0.70 (p=2 spin scaling): d_Re={qnm_vec_a70_p2[0]:+.4f}, d_Im={qnm_vec_a70_p2[1]:+.4f}, SNR={snr_qnm_a70_p2:.2f} sigma")

    # EHT/ngEHT shadow
    print(f"\n  EHT / ngEHT Shadow Diameter (sigma_comb = {SIGMA_SH_COMB:.5f}):")
    print(f"    Horizonless l/M=0.05 (d_sh ~ 0.05): {SHADOW_SHIFT_HORIZONLESS_005/SIGMA_SH_COMB:.2f} sigma (plus ergoregion ruled out)")
    print(f"    Quantum-horizon O(10^-3):           {SHADOW_SHIFT_QUANTUM_HORIZON/SIGMA_SH_COMB:.3f} sigma (indistinguishable)")

    # -------------------------------------------------------------------------
    # B. Exact 5-sigma Decision Boundaries on Echo Reflectivity
    # -------------------------------------------------------------------------
    print("\n[B] 5-SIGMA BAYESIAN DECISION BOUNDARIES (ln B >= 12.5)")
    r_th_uni_u = solve_r_threshold_5sigma(SIGMA_R_COMB_UNI, LN_B_5SIGMA, "uniform")
    r_th_uni_lu = solve_r_threshold_5sigma(SIGMA_R_COMB_UNI, LN_B_5SIGMA, "log_uniform")
    r_th_hier_u = solve_r_threshold_5sigma(SIGMA_R_COMB_HIER, LN_B_5SIGMA, "uniform")
    r_th_et_uni = solve_r_threshold_5sigma(SIGMA_R["ETCE_unimodal"], LN_B_5SIGMA, "uniform")
    r_th_lisa_uni = solve_r_threshold_5sigma(SIGMA_R["LISA_unimodal"], LN_B_5SIGMA, "uniform")

    r_bm_coh = solve_r_bm_threshold_5sigma(SIGMA_R_COMB_UNI, LN_B_5SIGMA, coherent=True)
    r_bm_incoh = solve_r_bm_threshold_5sigma(SIGMA_R_COMB_UNI, LN_B_5SIGMA, coherent=False)
    print(f"  OWA vs Classical (ln B_21 = 12.5) R0_obs thresholds:")
    print(f"    Combined uni  (uniform prior):     R0_obs = {r_th_uni_u:.5f} ({r_th_uni_u/SIGMA_R_COMB_UNI:.2f} sigma)")
    print(f"    Combined uni  (log-uniform prior): R0_obs = {r_th_uni_lu:.5f} ({r_th_uni_lu/SIGMA_R_COMB_UNI:.2f} sigma)")
    print(f"    Combined hier (uniform prior):     R0_obs = {r_th_hier_u:.5f} ({r_th_hier_u/SIGMA_R_COMB_HIER:.2f} sigma)")
    print(f"    ET+CE uni only:                    R0_obs = {r_th_et_uni:.5f}")
    print(f"    LISA  uni only:                    R0_obs = {r_th_lisa_uni:.5f}")
    print(f"  chi=4 BM vs Classical (ln B_31 = 12.5) R0_obs thresholds:")
    print(f"    Coherent (sigma_phi=2.55):         {r_bm_coh if r_bm_coh is not None else 'UNREACHABLE (max R_eff=0.0207)'}")
    print(f"    Incoherent (unattenuated):         R0_obs = {r_bm_incoh:.5f} (g <= {-math.log(r_bm_incoh)/math.pi:.3f})")

    # Also find minimum g where incoherent BM achieves 5 sigma in Asimov data
    g_incoh_5s = -math.log(r_bm_incoh) / math.pi if r_bm_incoh is not None else None

    # -------------------------------------------------------------------------
    # C. Joint Log-Bayes Factor Matrices (Asimov Scenarios)
    # -------------------------------------------------------------------------
    print("\n[C] JOINT LOG-BAYES FACTOR MATRICES ln B_{ij} = ln Z_i - ln Z_j")
    print("    Baseline: CMB+LSS (Log-RG mid = 5.36s) + ET+CE+LISA uni + QNM off for H1-H3 vs H0 (classical ext.) + ngEHT")

    scenarios = {
        "S0_True_H0_GR": (THETA_STARO, 0.0, np.array([0.0, 0.0]), 0.0),
        "S1_True_H1_ICSF_Classical": (theta_hs_logrg_mid, 0.0, np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
        "S2a_True_H2_OWA_R0_0.10": (theta_hs_logrg_mid, 0.10 * ATTEN_OWA_MAX, np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
        "S2b_True_H2_OWA_R0_0.30": (theta_hs_logrg_mid, 0.30 * ATTEN_OWA_MAX, np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
        "S2c_True_H2_OWA_R0_1.00": (theta_hs_logrg_mid, 1.00 * ATTEN_OWA_MAX, np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
        "S3a_True_H3_BM_coh_g0.2": (theta_hs_logrg_mid, ATTEN_BM * math.exp(-0.2 * math.pi), np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
        "S3b_True_H3_BM_coh_g0.8": (theta_hs_logrg_mid, ATTEN_BM * math.exp(-0.8 * math.pi), np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON),
    }

    results = {}
    for name, (c_obs, r_obs, q_obs, s_obs) in scenarios.items():
        lnz = compute_log_evidences(
            c_obs, r_obs, q_obs, s_obs,
            sigma_r=SIGMA_R_COMB_UNI,
            cosmo_h1=theta_hs_logrg_mid,
            qnm_h1=np.array([0.0, 0.0]),
            bm_coherent=True,
            owa_prior="uniform",
        )
        mat = ln_b_matrix(lnz)
        results[name] = {"lnZ": lnz, "lnB": mat}
        print(f"\n  Scenario: {name} (R_obs = {r_obs:.5f})")
        print(f"    ln B_10 = {mat['H1']['H0']:+8.3f} | ln B_20 = {mat['H2']['H0']:+8.3f} | ln B_30 = {mat['H3']['H0']:+8.3f}")
        print(f"    ln B_21 = {mat['H2']['H1']:+8.3f} | ln B_31 = {mat['H3']['H1']:+8.3f} | ln B_23 = {mat['H2']['H3']:+8.3f}")

    # -------------------------------------------------------------------------
    # D. Sensitivity Sweep: Pure (n_s, r) vs Log-RG, Hier vs Uni, Coherent vs Incoh
    # -------------------------------------------------------------------------
    print("\n[D] SENSITIVITY CHECKS (True H1 / True H0 / True H3)")
    for label, cosmo_h1_v, c_true in [
        ("Higgs-Starobinsky (n_s,r only)", THETA_HIGGS_STARO_BASE, THETA_HIGGS_STARO_BASE),
        ("Pade [1/1]        (n_s,r only)", THETA_PADE11_BASE, THETA_PADE11_BASE),
        ("Log-RG low  (4.65s)", theta_hs_logrg_lo, theta_hs_logrg_lo),
        ("Log-RG mid  (5.36s)", theta_hs_logrg_mid, theta_hs_logrg_mid),
        ("Log-RG high (6.07s)", theta_hs_logrg_hi, theta_hs_logrg_hi),
    ]:
        lnz_t1 = compute_log_evidences(c_true, 0.0, np.array([0.0, 0.0]), SHADOW_SHIFT_QUANTUM_HORIZON,
                                       sigma_r=SIGMA_R_COMB_UNI, cosmo_h1=cosmo_h1_v)
        lnz_t0 = compute_log_evidences(THETA_STARO, 0.0, np.array([0.0, 0.0]), 0.0,
                                       sigma_r=SIGMA_R_COMB_UNI, cosmo_h1=cosmo_h1_v)
        print(f"  {label:32s}: ln B_10(true H1) = {lnz_t1['H1']-lnz_t1['H0']:+7.3f} | "
              f"ln B_01(true H0) = {lnz_t0['H0']-lnz_t0['H1']:+7.3f}")

    # Occam penalty under True H1 (R_obs = 0)
    print("\n  Occam Penalty for H2 and H3 under Null Echo Data (R_obs = 0):")
    for tag, sig in [("Combined unimodal", SIGMA_R_COMB_UNI), ("Combined hierarchical", SIGMA_R_COMB_HIER)]:
        l1 = echo_log_evidence_point(0.0, 0.0, sig)
        l2_u = echo_log_evidence_owa(0.0, sig, prior="uniform")
        l2_lu = echo_log_evidence_owa(0.0, sig, prior="log_uniform")
        l3_coh = echo_log_evidence_bm(0.0, sig, coherent=True)
        l3_inc = echo_log_evidence_bm(0.0, sig, coherent=False)
        print(f"    {tag:22s}: ln B_12(uni)={l1-l2_u:+6.3f}, ln B_12(log-uni)={l1-l2_lu:+6.3f}, "
              f"ln B_13(coh)={l1-l3_coh:+6.3f}, ln B_13(incoh)={l1-l3_inc:+6.3f}")

    # Incoherent BM scan over g
    print("\n  chi=4 BM Incoherent (Unattenuated) Detectability vs g (Combined uni):")
    for g in [0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
        r_true = math.exp(-math.pi * g)
        l1 = echo_log_evidence_point(r_true, 0.0, SIGMA_R_COMB_UNI)
        l2 = echo_log_evidence_owa(r_true, SIGMA_R_COMB_UNI)
        l3 = echo_log_evidence_bm(r_true, SIGMA_R_COMB_UNI, coherent=False)
        print(f"    g={g:.1f} -> |R|={r_true:.4f} | ln B_31={l3-l1:+8.2f} | ln B_21={l2-l1:+8.2f} | ln B_32={l3-l2:+6.2f}")

    # Save structured JSON summary for downstream audit
    out = {
        "cosmo_snr_nr": {
            "higgs_starobinsky_sigma": snr_hs_nr,
            "pade11_sigma": snr_pd_nr,
            "log_rg_range_sigma": [4.65, 5.36, 6.07],
        },
        "echo_sigma_1s": {
            "ETCE_unimodal": SIGMA_R["ETCE_unimodal"],
            "ETCE_hierarchical": SIGMA_R["ETCE_hierarchical"],
            "LISA_unimodal": SIGMA_R["LISA_unimodal"],
            "LISA_hierarchical": SIGMA_R["LISA_hierarchical"],
            "comb_unimodal": SIGMA_R_COMB_UNI,
            "comb_hierarchical": SIGMA_R_COMB_HIER,
        },
        "attenuation": {
            "OWA_min_jitter": ATTEN_OWA_MIN,
            "OWA_max_jitter": ATTEN_OWA_MAX,
            "BM_2p55rad": ATTEN_BM,
        },
        "decision_boundaries_5sigma": {
            "OWA_comb_uni_uniform": r_th_uni_u,
            "OWA_comb_uni_log_uniform": r_th_uni_lu,
            "OWA_comb_hier_uniform": r_th_hier_u,
            "ETCE_uni_only": r_th_et_uni,
            "LISA_uni_only": r_th_lisa_uni,
            "BM_coherent": r_bm_coh,
            "BM_incoherent": r_bm_incoh,
            "BM_incoherent_g_max": g_incoh_5s,
        },
        "scenarios": results,
    }
    with open("wave18_multimessenger_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved structured results to wave18_multimessenger_results.json")


if __name__ == "__main__":
    main()
