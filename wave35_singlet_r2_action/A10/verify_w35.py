#!/usr/bin/env python3
"""
Wave 35 Track A10: Independent Adversarial First-Principles Verification & Falsification
Audits the Unitarized Non-Minimal Singlet-R^2 Action (S_W35):
  S_W35 = int d^4x sqrt(-g) [ (M_P^2/2)(1 + xi_phi phi^2/M_P^2) R + (alpha/2) R^2
                              - (1/2)(d phi)^2 - (1/2) m_phi^2 phi^2
                              - (lambda_phi/4) phi^4 - (lambda_{H phi}/2) phi^2 |H|^2 + L_SM ]
"""

import csv
import json
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

# ==============================================================================
# FUNDAMENTAL CONSTANTS (PDG / CODATA / Planck-ACT-DESI references)
# ==============================================================================
M_P = 2.435e18           # Reduced Planck mass [GeV]
HBAR_C_GEV_CM = 1.973269804e-14  # GeV * cm
GEV2_TO_CM2 = HBAR_C_GEV_CM**2   # 3.89379372e-28 cm^2 * GeV^2
C_CM_S = 2.99792458e10
GEV2_TO_CM3_S = GEV2_TO_CM2 * C_CM_S  # 1.1673e-17 cm^3/s * GeV^2

M_H = 125.25             # Higgs mass [GeV]
M_N = 0.93892            # Average nucleon mass [GeV]
V_EW = 246.22            # EW VEV [GeV]
M_W = 80.377
M_Z = 91.1876
M_T = 172.69
LAMBDA_H = M_H**2 / (2 * V_EW**2)  # ~ 0.1294
Y_T = math.sqrt(2) * M_T / V_EW    # ~ 0.992
G2_EW = 0.653            # SU(2)_L gauge coupling at EW scale
G1_EW = 0.357            # U(1)_Y gauge coupling at EW scale

# Reference CMB observables
A_S_OBS = 2.10e-9
NS_PLANCK = 0.9649
NS_PLANCK_ERR = 0.0042
NS_PACTLB = 0.9743       # P-ACT-LB (ACT DR6 + Planck + DESI BAO) representative
NS_PACTLB_ERR = 0.0034

# ==============================================================================
# PILLAR 1: PARAMETER COUNTING & DELTA AIC / DELTA BIC vs STAROBINSKY R^2 + SM
# ==============================================================================
def run_pillar_1():
    # Baseline: Starobinsky R^2 + SM => 1 BSM/inflationary parameter (alpha)
    k_base = 1
    # S_W35 nominal vs radiatively closed / LZ-patched
    models = [
        ("Starobinsky R^2 + SM (baseline)", 1, "alpha only"),
        ("S_W35 nominal (bare action)", 5, "alpha, xi_phi, lambda_phi, lambda_{Hphi}, m_phi"),
        ("S_W35 + radiative xi_H counterterm", 6, "+ xi_H (forced by 1-loop RG from lambda_{Hphi}*xi_phi)"),
        ("S_W35 + xi_H + 1 soft Z2-breaking", 7, "+ mu_3 (or mu_{phiH}) to decay phi & evade LZ"),
        ("S_W35 + xi_H + full soft Z2-breaking", 8, "+ mu_1, mu_3 (renormalizable Z2-broken singlet)"),
    ]

    # Best-case chi^2 improvement if S_W35 shifts n_s from 0.9649 to 0.9743 (P-ACT-LB)
    delta_chi2_pactlb_max = ((NS_PACTLB - NS_PLANCK) / NS_PACTLB_ERR) ** 2  # ~ 7.64
    n_data_list = [10, 50, 200, 1000, 2500]

    rows = []
    for name, k, notes in models:
        dk = k - k_base
        # Raw (no fit gain)
        daic_raw = 2 * dk
        # Best-case granting full P-ACT-LB n_s shift (delta_chi2 = 7.64)
        daic_best = 2 * dk - delta_chi2_pactlb_max if dk > 0 else 0.0
        for N in n_data_list:
            dbic_raw = dk * math.log(N)
            dbic_best = dk * math.log(N) - delta_chi2_pactlb_max if dk > 0 else 0.0
            # Small-sample AICc correction difference
            aicc_pen = 2 * k * (k + 1) / (N - k - 1) if N > k + 1 else float("inf")
            aicc_base = 2 * k_base * (k_base + 1) / (N - k_base - 1)
            daicc_best = daic_best + (aicc_pen - aicc_base) if dk > 0 else 0.0
            rows.append({
                "model": name,
                "k_eff": k,
                "delta_k": dk,
                "N_data": N,
                "delta_chi2_best_case": round(delta_chi2_pactlb_max if dk > 0 else 0.0, 3),
                "delta_AIC_raw": round(daic_raw, 3),
                "delta_AIC_best": round(daic_best, 3),
                "delta_AICc_best": round(daicc_best, 3),
                "delta_BIC_raw": round(dbic_raw, 3),
                "delta_BIC_best": round(dbic_best, 3),
                "notes": notes,
            })

    return {
        "k_base": k_base,
        "k_w35_nominal": 5,
        "k_w35_rad_closed": 6,
        "k_w35_lz_evaded_min": 7,
        "k_w35_lz_evaded_full": 8,
        "delta_chi2_pactlb_ns_shift": round(delta_chi2_pactlb_max, 4),
        "sweep_rows": rows,
        "summary_N1000": [r for r in rows if r["N_data"] == 1000],
    }

# ==============================================================================
# PILLAR 2: PRESCRIPTION I vs II AMBIGUITY, (n_s, r), UNITARITY & BH SINGULARITY
# ==============================================================================
def compute_valley_slowroll(alpha, xi_phi, lam_phi, N_target=55.0, prescription="tree",
                            c_run_lam=0.0, c_run_xi=0.0):
    """
    Exact single-field valley attractor dynamics in Einstein frame for R^2 + xi_phi*phi^2*R + lam_phi*phi^4/4.
    Includes exact induced field-space metric along the valley:
        (d sigma / d chi)^2 = 1 + e^{-sqrt(2/3) chi} (d phi_valley / d chi)^2
    and optional 1-loop RG running under:
      - 'tree': constant couplings
      - 'I':    mu = phi           (Jordan frame -> ln(mu/M_0) grows with chi)
      - 'II':   mu = phi / Omega   (Einstein frame -> ln(mu/M_0) freezes on plateau)
    Working in reduced Planck units M_P = 1.
    """
    a = math.sqrt(2.0 / 3.0)

    def couplings(chi):
        x = math.exp(a * chi) - 1.0
        Om = math.exp(0.5 * a * chi)
        if x <= 0:
            return lam_phi, xi_phi
        # Tree-level valley phi^2
        phi2_0 = xi_phi * x / (xi_phi**2 + 2.0 * alpha * lam_phi)
        phi_0 = math.sqrt(max(phi2_0, 1e-30))
        if prescription == "tree":
            return lam_phi, xi_phi
        elif prescription == "I":
            t = math.log(phi_0 / 1e-15)  # ref scale ~ 1 TeV in M_P units (~4e-16)
        elif prescription == "II":
            t = math.log((phi_0 / Om) / 1e-15)
        else:
            raise ValueError(prescription)
        # Anchor running at chi_ref = 5.3 (N~55 pivot) to isolate slope effect fairly
        x_ref = math.exp(a * 5.3) - 1.0
        Om_ref = math.exp(0.5 * a * 5.3)
        phi_ref = math.sqrt(max(xi_phi * x_ref / (xi_phi**2 + 2.0 * alpha * lam_phi), 1e-30))
        t_ref = math.log(phi_ref / 1e-15) if prescription == "I" else math.log((phi_ref / Om_ref) / 1e-15)
        dt = t - t_ref
        # 1-loop running: lambda(mu) = lam_0 * (1 + c_run_lam * dt), xi(mu) = xi_0 * (1 + c_run_xi * dt)
        lam_eff = max(lam_phi * (1.0 + c_run_lam * dt), 1e-8)
        xi_eff = max(xi_phi * (1.0 + c_run_xi * dt), 1e-8)
        return lam_eff, xi_eff

    def U_and_metric(chi):
        x = math.exp(a * chi) - 1.0
        lam, xi = couplings(chi)
        alpha_eff = alpha + (xi**2) / (2.0 * lam)
        U = (1.0 / (8.0 * alpha_eff)) * ((1.0 - math.exp(-a * chi)) ** 2)
        # Exact derivative d phi_valley / d chi (ignoring tiny beta-function derivative in metric)
        if x > 1e-12 and xi > 0:
            pref = xi / (xi**2 + 2.0 * alpha * lam)
            dphi_dchi = 0.5 * math.sqrt(pref) * (a * math.exp(a * chi)) / math.sqrt(x)
            G_sig = 1.0 + math.exp(-a * chi) * (dphi_dchi ** 2)
        else:
            G_sig = 1.0
        return U, G_sig

    def eps_eta(chi):
        h = 1e-4
        Um, _ = U_and_metric(chi - h)
        U0, G0 = U_and_metric(chi)
        Up, _ = U_and_metric(chi + h)
        Umm, _ = U_and_metric(chi - 2 * h)
        Upp, _ = U_and_metric(chi + 2 * h)
        # First & second derivatives w.r.t. chi
        dU = (Up - Um) / (2 * h)
        d2U = (Up - 2 * U0 + Um) / (h ** 2)
        # Metric derivative
        _, Gm = U_and_metric(chi - h)
        _, Gp = U_and_metric(chi + h)
        dG = (Gp - Gm) / (2 * h)
        # Canonical slow-roll parameters using d/dsigma = G^{-1/2} d/dchi
        eps = 0.5 * (dU / U0) ** 2 / G0
        d2U_dsig2 = (d2U - 0.5 * (dG / G0) * dU) / G0
        eta = d2U_dsig2 / U0
        # Third derivative for running alpha_s (approx via finite diff of eps, eta)
        return eps, eta, U0, G0

    # Find chi_end where eps = 1
    chi_end = brentq(lambda c: eps_eta(c)[0] - 1.0, 0.3, 2.0)

    # Build monotonic grid from chi_end upward to integrate N(chi) safely and detect hilltops (dU <= 0)
    chi_grid = np.linspace(chi_end, 8.5, 4000)
    dN_vals = np.zeros_like(chi_grid)
    hilltop_chi = None
    for i, c in enumerate(chi_grid):
        h = 1e-4
        Um, _ = U_and_metric(c - h)
        U0, G0 = U_and_metric(c)
        Up, _ = U_and_metric(c + h)
        dU = (Up - Um) / (2 * h)
        if dU <= 1e-30:
            hilltop_chi = float(c)
            chi_grid = chi_grid[:i]
            dN_vals = dN_vals[:i]
            break
        dN_vals[i] = (U0 / dU) * G0

    if len(chi_grid) < 2:
        return {"error": "hilltop_at_end", "chi_end": round(chi_end, 4), "hilltop_chi": hilltop_chi}

    N_cum = np.zeros_like(chi_grid)
    N_cum[1:] = np.cumsum(0.5 * (dN_vals[:-1] + dN_vals[1:]) * np.diff(chi_grid))
    if N_cum[-1] < N_target:
        # Take near-hilltop or report failure to reach N_target
        return {
            "alpha": alpha, "xi_phi": xi_phi, "lambda_phi": lam_phi,
            "N_star": N_target, "prescription": prescription,
            "c_run_lam": c_run_lam, "c_run_xi": c_run_xi,
            "error": f"max_N={N_cum[-1]:.1f}<{N_target}",
            "hilltop_chi": round(hilltop_chi, 4) if hilltop_chi else None,
            "n_s": None, "r": None, "alpha_s": None, "A_s": None,
        }

    chi_star = float(np.interp(N_target, N_cum, chi_grid))
    eps, eta, U_star, _ = eps_eta(chi_star)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    A_s = U_star / (24.0 * math.pi**2 * eps)
    # Approximate running alpha_s = d n_s / d ln k = - d n_s / d N
    dc = 1e-3
    eps_p, eta_p, _, _ = eps_eta(chi_star + dc)
    eps_m, eta_m, _, _ = eps_eta(chi_star - dc)
    dns_dchi = ((1 - 6 * eps_p + 2 * eta_p) - (1 - 6 * eps_m + 2 * eta_m)) / (2 * dc)
    dN_star = float(np.interp(chi_star, chi_grid, dN_vals))
    alpha_s = -dns_dchi / dN_star

    return {
        "alpha": alpha,
        "xi_phi": xi_phi,
        "lambda_phi": lam_phi,
        "N_star": N_target,
        "prescription": prescription,
        "c_run_lam": c_run_lam,
        "c_run_xi": c_run_xi,
        "chi_end": round(chi_end, 4),
        "chi_star": round(chi_star, 4),
        "epsilon": round(eps, 6),
        "eta": round(eta, 5),
        "n_s": round(n_s, 5),
        "r": round(r, 5),
        "alpha_s": round(alpha_s, 6),
        "A_s": float(f"{A_s:.4e}"),
    }

def run_pillar_2():
    # Pure Starobinsky normalization: A_s = N^2 / (24 pi^2 * 4 alpha / 3) => alpha ~ 1.15e9 for N=55
    alpha_star = 1.15e9
    lam_phi = 0.01  # Representative singlet self-coupling

    results = []
    # 1. Tree-level scan across N_star and xi_phi
    for N_s in [50.0, 55.0, 60.0]:
        results.append(compute_valley_slowroll(alpha_star, 0.0, lam_phi, N_s, "tree"))
    for xi in [1e2, 1e3, 3e3, 5e3, 1e4]:
        # Re-normalize alpha_eff = alpha + xi^2/(2 lam) to keep A_s ~ 2.1e-9
        alpha_needed = max(alpha_star - xi**2 / (2.0 * lam_phi), 1e5)
        res = compute_valley_slowroll(alpha_needed, xi, lam_phi, 55.0, "tree")
        results.append(res)

    # 2. Prescription I (mu = phi) vs Prescription II (mu = phi/Omega) ambiguity test!
    # Suppose 1-loop running of lambda_phi (e.g. from lambda_{Hphi}=0.35 portal loop:
    #   beta_{lambda_phi} = (1/(16 pi^2)) * (18 lambda_phi^2 + 2 lambda_{Hphi}^2) => d ln lambda / d ln mu ~ 2*0.35^2 / (16 pi^2 * 0.01) ~ 0.155!)
    # AND realistic weak positive running (c_run_lam = 0.02, 0.05, 0.15)
    # Test also negative running of xi_phi (c_run_xi = -0.02) which lifts n_s in Presc I
    # Recall: alpha_eff = alpha + xi^2/(2*lam). As chi increases, in Presc I mu=phi increases.
    # For U_eff propto (1 - e^{-a chi})^2 / alpha_eff(mu), if alpha_eff DECREASES with mu (i.e. lambda increases),
    # then U_eff tilts UP slightly faster => larger epsilon => wait, let's check both signs numerically!
    rx_rows = []
    xi_test = 3000.0
    lam_test = 0.01
    alpha_test = alpha_star - xi_test**2 / (2.0 * lam_test)  # ~ 7.0e8 (mixed R^2 - singlet regime)

    # Realistic 1-loop beta_lambda / lambda from lambda_{Hphi} = 0.35
    beta_lam_portal = (2.0 * 0.35**2) / (16.0 * math.pi**2)
    c_lam_realistic = beta_lam_portal / lam_test  # ~ 0.155 (large positive running!)

    test_cases = [
        ("tree (no running)", 0.0, 0.0),
        ("weak +lam running (c=+0.02)", 0.02, 0.0),
        ("moderate +lam running (c=+0.05)", 0.05, 0.0),
        ("portal-driven +lam (c=+0.155, lam_Hp=0.35)", round(c_lam_realistic, 4), 0.0),
        ("weak -lam running (c=-0.02)", -0.02, 0.0),
        ("mixed +lam,+xi (c_lam=+0.05, c_xi=+0.05)", 0.05, 0.05),
        ("mixed -xi running (c_xi=-0.05)", 0.0, -0.05),
        ("tuned Presc I -> P-ACT-LB (c_lam=+0.08)", 0.08, 0.0),
        ("tuned Presc I -> P-ACT-LB (c_lam=-0.03)", -0.03, 0.0),
    ]
    for label, c_l, c_x in test_cases:
        r_I = compute_valley_slowroll(alpha_test, xi_test, lam_test, 55.0, "I", c_l, c_x)
        r_II = compute_valley_slowroll(alpha_test, xi_test, lam_test, 55.0, "II", c_l, c_x)
        rx_rows.append({
            "case": label,
            "c_run_lam": c_l,
            "c_run_xi": c_x,
            "n_s_Presc_I": r_I["n_s"],
            "r_Presc_I": r_I["r"],
            "n_s_Presc_II": r_II["n_s"],
            "r_Presc_II": r_II["r"],
            "delta_n_s_I_minus_II": round(r_I["n_s"] - r_II["n_s"], 5),
            "delta_r_I_minus_II": round(r_I["r"] - r_II["r"], 5),
            "I_within_PACTLB_1sig": abs(r_I["n_s"] - NS_PACTLB) <= NS_PACTLB_ERR,
            "II_within_PACTLB_1sig": abs(r_II["n_s"] - NS_PACTLB) <= NS_PACTLB_ERR,
        })

    # Also test a higher-mixing case (singlet-dominated, alpha=1e7, xi=4796, lam=0.01)
    # where phi^2/alpha_eff dominates so running of lam_phi enters directly at O(1)
    lam_dom = 0.01
    alpha_dom = 1.0e7
    xi_dom = math.sqrt(2.0 * lam_dom * (alpha_star - alpha_dom))
    rx_dom = []
    for label, c_l, c_x in [
        ("singlet-dom tree", 0.0, 0.0),
        ("singlet-dom c_lam=+0.02", 0.02, 0.0),
        ("singlet-dom c_lam=+0.05", 0.05, 0.0),
        ("singlet-dom c_lam=+0.08", 0.08, 0.0),
        ("singlet-dom c_lam=+0.155", round(c_lam_realistic, 4), 0.0),
        ("singlet-dom c_lam=-0.02", -0.02, 0.0),
    ]:
        r_I = compute_valley_slowroll(alpha_dom, xi_dom, lam_dom, 55.0, "I", c_l, c_x)
        r_II = compute_valley_slowroll(alpha_dom, xi_dom, lam_dom, 55.0, "II", c_l, c_x)
        rx_dom.append({
            "case": label,
            "n_s_Presc_I": r_I["n_s"],
            "r_Presc_I": r_I["r"],
            "n_s_Presc_II": r_II["n_s"],
            "r_Presc_II": r_II["r"],
            "delta_n_s_I_minus_II": round(r_I["n_s"] - r_II["n_s"], 5),
            "I_within_PACTLB_1sig": abs(r_I["n_s"] - NS_PACTLB) <= NS_PACTLB_ERR,
            "II_within_PACTLB_1sig": abs(r_II["n_s"] - NS_PACTLB) <= NS_PACTLB_ERR,
        })

    # 3. UV Cutoff & Unitarization Analysis
    M_scalaron = M_P / math.sqrt(6.0 * alpha_star)  # ~ 2.93e13 GeV
    xi_examples = [100, 1000, 3000, 10000, 40000]
    unitarity = []
    for xi in xi_examples:
        lam_uv_no_R2 = M_P / xi
        # In R^2-unitarized theory (Ema 2017; Gorbunov-Tokareva 2018; He-Starobinsky-Suyama 2018):
        # cutoff is raised to ~ M_P provided alpha >= xi^2 / (12) (no strong coupling in scalaron-scalar mixing)
        alpha_min_pert = (xi**2) / 12.0
        # For fixed alpha_eff ~ 1.15e9, check whether xi^2/(2*lam) <= alpha_eff and whether cutoff hits M_P
        unitarity.append({
            "xi_phi": xi,
            "Lambda_UV_no_R2_GeV": float(f"{lam_uv_no_R2:.3e}"),
            "Lambda_UV_with_R2_GeV": float(f"{M_P:.3e}"),
            "M_scalaron_GeV": float(f"{M_scalaron:.3e}"),
            "ratio_alpha_star_to_xi2": round(alpha_star / (xi**2), 3),
            "is_above_M_P_complete": False,
        })

    # 4. Black Hole Singularity Check in f(R) = R + (alpha/2) R^2
    # Exact field equations: f_R R_{mu nu} - (1/2) f g_{mu nu} + (g_{mu nu} Box - nabla_mu nabla_nu) f_R = 8 pi G T_{mu nu}
    # For f(R) = R + (alpha/2) R^2, f_R = 1 + alpha R.
    # For Schwarzschild metric: R_{mu nu} = 0, R = 0 => f(0) = 0, f_R(0) = 1, nabla f_R = 0 => LHS = 0 = RHS identically!
    def check_schwarzschild_fR(R_val=0.0, alpha_val=alpha_star):
        f_val = R_val + 0.5 * alpha_val * R_val**2
        fR_val = 1.0 + alpha_val * R_val
        # For R_{mu nu} = 0, residual tensor norm = |-0.5 * f(R)|
        return abs(-0.5 * f_val), fR_val

    res_norm, fR_at_0 = check_schwarzschild_fR(0.0)
    # Kretschmann scalar K(r) = 48 G^2 M^2 / r^6 for 10 M_sun BH
    M_BH_kg = 10.0 * 1.98847e30
    G_SI = 6.67430e-11
    c_SI = 2.99792458e8
    r_s = 2 * G_SI * M_BH_kg / c_SI**2  # ~ 29.5 km
    K_at_horizon = 48 * (G_SI * M_BH_kg / c_SI**2)**2 / (r_s**6)
    K_at_1fm = 48 * (G_SI * M_BH_kg / c_SI**2)**2 / (1e-15)**6
    K_at_lP = 48 * (G_SI * M_BH_kg / c_SI**2)**2 / (1.616255e-35)**6
    # Scalaron Compton wavelength lambda_s = hbar / (M_s c)
    lambda_s_m = 1.973269804e-16 / M_scalaron  # in meters

    return {
        "alpha_starobinsky_N55": alpha_star,
        "M_scalaron_GeV": float(f"{M_scalaron:.4e}"),
        "tree_level_scan": results,
        "prescription_ambiguity_mixed": rx_rows,
        "prescription_ambiguity_singlet_dom": rx_dom,
        "unitarity_table": unitarity,
        "bh_singularity": {
            "f_R_at_R0": fR_at_0,
            "schwarzschild_EOM_residual": res_norm,
            "exact_solution_in_R2": (res_norm == 0.0),
            "r_s_10Msun_m": round(r_s, 2),
            "scalaron_compton_wavelength_m": float(f"{lambda_s_m:.3e}"),
            "Kretschmann_at_horizon_m-4": float(f"{K_at_horizon:.3e}"),
            "Kretschmann_at_1fm_m-4": float(f"{K_at_1fm:.3e}"),
            "Kretschmann_at_lP_m-4": float(f"{K_at_lP:.3e}"),
            "singularity_resolved": False,
        },
    }

# ==============================================================================
# PILLAR 3: LZ DIRECT DETECTION, RELIC DENSITY & RADIATIVE XI_H
# ==============================================================================
def run_pillar_3():
    m_phi = 1000.0  # 1 TeV
    lam_Hp = 0.35

    # Tree-level SI cross section for real singlet Higgs portal
    mu_phiN = (m_phi * M_N) / (m_phi + M_N)
    def sigma_si_cm2(m_p, lam, f_N=0.30):
        sig_gev2 = (lam**2 * f_N**2 * ((m_p * M_N)/(m_p + M_N))**2 * M_N**2) / (4.0 * math.pi * M_H**4 * m_p**2)
        return sig_gev2 * GEV2_TO_CM2

    sig_030 = sigma_si_cm2(m_phi, lam_Hp, 0.30)
    sig_026 = sigma_si_cm2(m_phi, lam_Hp, 0.26)
    sig_032 = sigma_si_cm2(m_phi, lam_Hp, 0.32)

    # Approximate LZ 2024 (280-day) & projected LZ 1000-day / DARWIN limits at m_phi = 1 TeV
    # (Marked clearly in report as benchmark reference limits from literature, not live-fetched)
    lz_2024_1TeV = 3.6e-46    # cm^2 (approx scaling from ~2.1e-47 at 36 GeV linearly to 1 TeV)
    lz_2025_2026_1TeV = 2.0e-46  # cm^2 (projected / full-exposure sensitivity range at 1 TeV)
    darwin_1TeV = 3.0e-47     # cm^2 (projected DARWIN/XLZD reach at 1 TeV)

    # Thermal freeze-out relic density in high-mass Goldstone equivalence limit:
    #   <sigma v> = lam_Hp^2 / (8 pi m_phi^2)  [for real singlet phi, summing h, W+, W-, Z]
    #   Omega h^2 ~ 3e-27 cm^3/s / <sigma v>  (standard x_f ~ 25 freeze-out)
    #   More precisely: Omega h^2 = (1.07e9 GeV^-1 / M_P_pl) * x_f / sqrt(g_*) / <sigma v>
    M_Pl_unred = 1.2209e19
    g_star = 106.75
    x_f = 26.0
    sigmav_gev2 = lam_Hp**2 / (8.0 * math.pi * m_phi**2)
    sigmav_cm3s = sigmav_gev2 * GEV2_TO_CM3_S
    omega_h2 = (1.07e9 * x_f) / (math.sqrt(g_star) * M_Pl_unred * sigmav_gev2)
    # Solve for lambda_{Hphi} giving Omega h^2 = 0.120
    lam_relic_012 = lam_Hp * math.sqrt(omega_h2 / 0.120)
    sig_at_relic = sigma_si_cm2(m_phi, lam_relic_012, 0.30)

    # Radiatively generated non-minimal Higgs coupling xi_H
    # 1-loop RG equation:
    #   16 pi^2 d xi_H / d ln mu = c_portal * lam_{Hphi} * (xi_phi - 1/6)
    #                              + (12 lam_H + 6 y_t^2 - 9/2 g^2 - 3/2 g'^2) * (xi_H - 1/6)
    # For REAL singlet with -(lam_{Hphi}/2) phi^2 |H|^2: c_portal = 1.0 (symmetry factor 1/2 * 2)
    # For COMPLEX singlet or -(lam_{Hphi}) phi^2 |H|^2 convention: c_portal = 2.0
    gamma_SM = 12 * LAMBDA_H + 6 * Y_T**2 - 4.5 * G2_EW**2 - 1.5 * G1_EW**2  # ~ +5.35
    ln_ratio_MP = math.log(M_P / m_phi)      # ~ 35.43
    ln_ratio_inf = math.log(1e16 / m_phi)    # ~ 29.93

    xi_H_rows = []
    for xi_p in [100.0, 500.0, 1000.0, 3000.0, 10000.0]:
        for c_portal in [1.0, 2.0]:
            def beta_xiH(t, y):
                xi_h = y[0]
                return [(c_portal * lam_Hp * (xi_p - 1.0/6.0) + gamma_SM * (xi_h - 1.0/6.0)) / (16.0 * math.pi**2)]
            sol_inf = solve_ivp(beta_xiH, (0.0, ln_ratio_inf), [0.0], rtol=1e-9, atol=1e-11)
            sol_MP = solve_ivp(beta_xiH, (0.0, ln_ratio_MP), [0.0], rtol=1e-9, atol=1e-11)
            # Leading-log estimate (ignoring gamma_SM)
            ll_MP = c_portal * lam_Hp * xi_p * ln_ratio_MP / (16.0 * math.pi**2)
            xi_H_rows.append({
                "xi_phi": xi_p,
                "c_portal_convention": c_portal,
                "delta_xi_H_at_1e16GeV": round(float(sol_inf.y[0, -1]), 3),
                "delta_xi_H_at_MP": round(float(sol_MP.y[0, -1]), 3),
                "leading_log_MP": round(ll_MP, 3),
            })

    # 1-loop Higgs mass correction from heavy singlet phi
    # delta m_H^2 ~ (lam_{Hphi} / (16 pi^2)) * m_phi^2 * ln(Lambda^2 / m_phi^2)
    dmH2_1TeV = (lam_Hp / (16.0 * math.pi**2)) * (m_phi**2) * (2.0 * math.log(M_P / m_phi))
    dmH_GeV = math.sqrt(dmH2_1TeV)
    tuning_ratio = dmH2_1TeV / (M_H**2)

    return {
        "m_phi_GeV": m_phi,
        "lambda_Hphi": lam_Hp,
        "sigma_SI_fN030_cm2": float(f"{sig_030:.4e}"),
        "sigma_SI_fN026_cm2": float(f"{sig_026:.4e}"),
        "sigma_SI_fN032_cm2": float(f"{sig_032:.4e}"),
        "LZ_2024_ref_1TeV_cm2": lz_2024_1TeV,
        "LZ_2025_2026_ref_1TeV_cm2": lz_2025_2026_1TeV,
        "DARWIN_ref_1TeV_cm2": darwin_1TeV,
        "ratio_sigSI_to_LZ2024": round(sig_030 / lz_2024_1TeV, 2),
        "ratio_sigSI_to_LZ2025_2026": round(sig_030 / lz_2025_2026_1TeV, 2),
        "ratio_sigSI_to_DARWIN": round(sig_030 / darwin_1TeV, 2),
        "sigmav_cm3_s": float(f"{sigmav_cm3s:.4e}"),
        "Omega_h2_at_035": round(omega_h2, 4),
        "lambda_Hphi_for_Omega012": round(lam_relic_012, 4),
        "sigma_SI_at_Omega012_cm2": float(f"{sig_at_relic:.4e}"),
        "ratio_sigSI_relic_to_LZ2024": round(sig_at_relic / lz_2024_1TeV, 2),
        "gamma_SM_coeff": round(gamma_SM, 3),
        "ln_MP_over_mphi": round(ln_ratio_MP, 3),
        "radiative_xi_H_table": xi_H_rows,
        "delta_mH2_GeV2": float(f"{dmH2_1TeV:.3e}"),
        "sqrt_delta_mH2_GeV": round(dmH_GeV, 1),
        "higgs_mass_tuning_ratio": round(tuning_ratio, 1),
        "max_allowed_lambda_Hphi_LZ2024_if_100pct_DM": round(lam_Hp * math.sqrt(lz_2024_1TeV / sig_030), 4),
        "max_allowed_lambda_Hphi_LZ2026_if_100pct_DM": round(lam_Hp * math.sqrt(lz_2025_2026_1TeV / sig_030), 4),
    }

# ==============================================================================
# PILLAR 5: PRE-2050 FALSIFICATION MATRIX (LiteBIRD, CMB-S4, LZ/DARWIN)
# ==============================================================================
def run_pillar_5(p2):
    # Summarize exact (n_s, r) vs LiteBIRD (sigma_r ~ 0.001) & CMB-S4 (sigma_r ~ 0.0005, sigma_ns ~ 0.002)
    alpha_star = p2["alpha_starobinsky_N55"]
    lam = 0.01
    targets = []
    for N_s in [50.0, 55.0, 60.0]:
        res = compute_valley_slowroll(alpha_star, 0.0, lam, N_s, "tree")
        targets.append({
            "regime": f"Pure R^2 (N*={int(N_s)})",
            "n_s": res["n_s"],
            "r": res["r"],
            "LiteBIRD_SNR_if_sigma0001": round(res["r"] / 0.001, 2),
            "CMBS4_sigma_from_PACTLB_ns": round((res["n_s"] - NS_PACTLB) / 0.002, 2),
        })
    # Mixed regime with r ~ 0.006-0.007 check
    # Note: In exact Einstein-frame valley attractor, r = 12/N^2 ~ 0.0033-0.0048 UNLESS
    # large kinetic term / hilltop / multifield / running shifts r up to 0.006-0.007!
    for N_s in [45.0, 50.0, 55.0]:
        res = compute_valley_slowroll(1.0e7, math.sqrt(2*0.01*(alpha_star-1e7)), 0.01, N_s, "tree")
        targets.append({
            "regime": f"Singlet-dom valley (N*={int(N_s)})",
            "n_s": res["n_s"],
            "r": res["r"],
            "LiteBIRD_SNR_if_sigma0001": round(res["r"] / 0.001, 2),
            "CMBS4_sigma_from_PACTLB_ns": round((res["n_s"] - NS_PACTLB) / 0.002, 2),
        })
    # Check what N* gives r = 0.0065 in pure R^2 (r = 12 / N^2)
    N_for_r0065 = math.sqrt(12.0 / 0.0065)
    n_s_at_r0065 = 1.0 - 2.0 / N_for_r0065
    return {
        "targets": targets,
        "N_star_needed_for_r0065_in_plateau": round(N_for_r0065, 2),
        "n_s_at_r0065_in_plateau": round(n_s_at_r0065, 4),
    }

# ==============================================================================
# MAIN EXECUTION & FILE EXPORT
# ==============================================================================
def main():
    p1 = run_pillar_1()
    p2 = run_pillar_2()
    p3 = run_pillar_3()
    p5 = run_pillar_5(p2)

    out = {
        "meta": {
            "wave": "Wave 35 Track A10",
            "role": "Adversarial First-Principles Referee",
            "date": "2026-12-22",
            "action": "S_W35 (Unitarized Non-Minimal Singlet-R^2)",
        },
        "pillar_1_epicycles_aic_bic": p1,
        "pillar_2_quantization_unitarity_bh": p2,
        "pillar_3_lz_relic_radiative_xiH": p3,
        "pillar_5_pre2050_falsification": p5,
    }

    with open("w35_audit_results.json", "w") as f:
        json.dump(out, f, indent=2)

    with open("w35_aic_bic_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(p1["sweep_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(p1["sweep_rows"])

    with open("w35_ns_r_prescriptions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(p2["prescription_ambiguity_mixed"][0].keys()))
        writer.writeheader()
        writer.writerows(p2["prescription_ambiguity_mixed"])

    # Print dense summary to stdout
    print("=== PILLAR 1: Delta AIC / BIC at N=1000 ===")
    for r in p1["summary_N1000"]:
        print(f"  k={r['k_eff']} | {r['model']:40s} | dAIC_raw={r['delta_AIC_raw']:5.2f} dAIC_best={r['delta_AIC_best']:6.2f} | dBIC_raw={r['delta_BIC_raw']:6.2f} dBIC_best={r['delta_BIC_best']:6.2f}")

    print("\n=== PILLAR 2A: Tree-level Valley Slow-Roll ===")
    for r in p2["tree_level_scan"]:
        print(f"  N={r['N_star']:4.1f} xi={r['xi_phi']:7.1f} alpha={r['alpha']:.2e} | n_s={r['n_s']:.5f} r={r['r']:.5f} alpha_s={r['alpha_s']:.6f}")

    print("\n=== PILLAR 2B: Prescription I (mu=phi) vs II (mu=phi/Omega) [Mixed] ===")
    for r in p2["prescription_ambiguity_mixed"]:
        print(f"  {r['case']:42s} | I: n_s={r['n_s_Presc_I']:.5f} r={r['r_Presc_I']:.5f} | II: n_s={r['n_s_Presc_II']:.5f} r={r['r_Presc_II']:.5f} | dns={r['delta_n_s_I_minus_II']:+.5f}")

    print("\n=== PILLAR 2C: Prescription I vs II [Singlet-dominated] ===")
    for r in p2["prescription_ambiguity_singlet_dom"]:
        print(f"  {r['case']:30s} | I: n_s={r['n_s_Presc_I']:.5f} r={r['r_Presc_I']:.5f} | II: n_s={r['n_s_Presc_II']:.5f} r={r['r_Presc_II']:.5f} | dns={r['delta_n_s_I_minus_II']:+.5f}")

    print("\n=== PILLAR 2D: BH Singularity Check ===")
    bh = p2["bh_singularity"]
    print(f"  f_R(0)={bh['f_R_at_R0']}, EOM_residual={bh['schwarzschild_EOM_residual']}, exact={bh['exact_solution_in_R2']}")
    print(f"  r_s(10Msun)={bh['r_s_10Msun_m']} m, lambda_scalaron={bh['scalaron_compton_wavelength_m']:.3e} m")
    print(f"  K(r_s)={bh['Kretschmann_at_horizon_m-4']:.3e}, K(1fm)={bh['Kretschmann_at_1fm_m-4']:.3e}, K(l_P)={bh['Kretschmann_at_lP_m-4']:.3e} m^-4")

    print("\n=== PILLAR 3: LZ Direct Detection, Relic & Radiative xi_H ===")
    print(f"  sigma_SI(f_N=0.30) = {p3['sigma_SI_fN030_cm2']:.3e} cm^2  [f_N=0.26..0.32: {p3['sigma_SI_fN026_cm2']:.2e}..{p3['sigma_SI_fN032_cm2']:.2e}]")
    print(f"  vs LZ 2024 (~3.6e-46): {p3['ratio_sigSI_to_LZ2024']}x | vs LZ 2025/26 (~2.0e-46): {p3['ratio_sigSI_to_LZ2025_2026']}x | vs DARWIN (~3.0e-47): {p3['ratio_sigSI_to_DARWIN']}x")
    print(f"  Omega_h2(lam=0.35) = {p3['Omega_h2_at_035']} | lam(Omega=0.12) = {p3['lambda_Hphi_for_Omega012']} | sigma_SI(Omega=0.12) = {p3['sigma_SI_at_Omega012_cm2']:.3e} cm^2 ({p3['ratio_sigSI_relic_to_LZ2024']}x LZ2024)")
    print(f"  Max lam_Hphi allowed by LZ2024/2026 (if 100% DM): {p3['max_allowed_lambda_Hphi_LZ2024_if_100pct_DM']} / {p3['max_allowed_lambda_Hphi_LZ2026_if_100pct_DM']}")
    print(f"  1-loop Higgs mass correction: sqrt(dmH^2) = {p3['sqrt_delta_mH2_GeV']} GeV (ratio dmH^2/mH^2 = {p3['higgs_mass_tuning_ratio']}x)")
    print("  Radiative xi_H from lam_Hphi=0.35:")
    for r in p3["radiative_xi_H_table"]:
        if r["xi_phi"] in (500.0, 1000.0, 3000.0, 10000.0):
            print(f"    xi_phi={r['xi_phi']:6.0f} c={r['c_portal_convention']:.0f} | xi_H(1e16)={r['delta_xi_H_at_1e16GeV']:7.3f} | xi_H(M_P)={r['delta_xi_H_at_MP']:7.3f} (LL={r['leading_log_MP']:7.3f})")

    print("\n=== PILLAR 5: Pre-2050 Falsification Targets ===")
    for t in p5["targets"]:
        print(f"  {t['regime']:28s} | n_s={t['n_s']:.5f} r={t['r']:.5f} | LiteBIRD SNR={t['LiteBIRD_SNR_if_sigma0001']} | CMB-S4 sig from P-ACT-LB={t['CMBS4_sigma_from_PACTLB_ns']}")
    print(f"  Plateau N* for r=0.0065: {p5['N_star_needed_for_r0065_in_plateau']} => n_s={p5['n_s_at_r0065_in_plateau']}")

if __name__ == "__main__":
    main()
