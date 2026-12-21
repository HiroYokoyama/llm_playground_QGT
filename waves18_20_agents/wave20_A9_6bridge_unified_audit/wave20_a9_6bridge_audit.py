#!/usr/bin/env python3
"""
Wave 20 Agent 9: Unified 6-Bridge Cross-Sector Planck-Scale Consistency
& Covariance Audit for ICSF-HTN (Waves 1-19).

Pure local Python (numpy / scipy) only. No network calls.
All primary input intervals are drawn strictly from the Wave 20 task brief
(Waves 1-19 reported summaries). Derived statistical quantities, ratios,
covariance sweeps, and closure thresholds are computed locally and labeled.
"""

import json
import math
import numpy as np
from scipy import stats


def two_sided_p_from_z(z: float) -> float:
    return float(2.0 * stats.norm.sf(abs(z)))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper bound on binomial proportion p."""
    if k == n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def main() -> None:
    results = {}

    # -------------------------------------------------------------------------
    # BRIDGE 1: UV FRG <-> M=6 ASS Discrete Causal-Set Propagator
    # -------------------------------------------------------------------------
    g_W_lo, g_W_hi = 8.35, 8.58
    m2_lo, m2_hi = 8.02, 8.15  # in M_Pl
    kl_digits = 14.8           # W18-A4 / W19-A4
    sunrise_lo, sunrise_hi = 19.0, 30.0  # 2-loop sunrise suppression factor

    g_W_mid = 0.5 * (g_W_lo + g_W_hi)
    m2_mid = 0.5 * (m2_lo + m2_hi)

    # Length scales in units of l_P (natural units hbar = c = 1, M_Pl = 1/l_P)
    l_bar_lo, l_bar_hi = 1.0 / m2_hi, 1.0 / m2_lo
    l_bar_mid = 0.5 * (l_bar_lo + l_bar_hi)

    lam_C_lo, lam_C_hi = 2.0 * math.pi / m2_hi, 2.0 * math.pi / m2_lo
    lam_C_mid = 0.5 * (lam_C_lo + lam_C_hi)

    # Effective dimensionless coupling & loop-suppression consistency
    alpha_W_lo = g_W_lo**2 / (16.0 * math.pi**2)
    alpha_W_hi = g_W_hi**2 / (16.0 * math.pi**2)
    alpha_W_mid = 0.5 * (alpha_W_lo + alpha_W_hi)

    # Implied mass-ratio factor from sqrt(sunrise suppression) vs m_2 / M_Pl
    sunrise_sqrt_lo, sunrise_sqrt_hi = math.sqrt(sunrise_lo), math.sqrt(sunrise_hi)

    # Compare Compton scale lam_C = 2pi/m_2 to O(1) l_P discrete scale (l_0 = 1.0 l_P)
    ratio_lamC_lP = lam_C_mid / 1.0
    ratio_lbar_lP = l_bar_mid / 1.0
    kl_rel_err = 10.0 ** (-kl_digits)

    results["bridge_1"] = {
        "name": "UV FRG <-> M=6 ASS Discrete Propagator",
        "g_W_star": [g_W_lo, g_W_hi],
        "m2_MPl": [m2_lo, m2_hi],
        "l_bar_lP": [round(l_bar_lo, 5), round(l_bar_hi, 5)],
        "lambda_C_2pi_over_m2_lP": [round(lam_C_lo, 5), round(lam_C_hi, 5)],
        "ratio_lambda_C_to_1lP": round(ratio_lamC_lP, 4),
        "ratio_lbar_to_1lP": round(ratio_lbar_lP, 4),
        "alpha_W_loop_param": [round(alpha_W_lo, 4), round(alpha_W_hi, 4)],
        "kl_digits": kl_digits,
        "kl_implied_rel_error": f"{kl_rel_err:.2e}",
        "sunrise_2loop_suppression": [sunrise_lo, sunrise_hi],
        "sqrt_sunrise_scale": [round(sunrise_sqrt_lo, 3), round(sunrise_sqrt_hi, 3)],
        "chi2_stat": None,  # Exact M=6 pole position l_0 & s-regulated c_R not given in brief
        "status": "PARTIAL",
        "note": (
            "Compton scale 2*pi/m_2 = 0.777 l_P is O(1) l_P and KL=14.8 digits with "
            "19-30x 2-loop sunrise suppression; exact pole-to-l_0 match and c_R remain unverified."
        ),
    }

    # -------------------------------------------------------------------------
    # BRIDGE 2: 4D Causal-Set BD4 <-> Continuum GR / Semiclassical Kruskal MM
    # -------------------------------------------------------------------------
    z_mat_shallow = 3.06   # W18-A9
    z_mat_deep = 6.03      # W18-A9 deep-bulk Matter-FLRW
    z_schw_weyl = -4.68    # W18-A5 exact null-geodesic Schwarzschild Weyl

    chi2_mat_shallow = z_mat_shallow**2
    chi2_mat_deep = z_mat_deep**2
    chi2_schw_weyl = z_schw_weyl**2

    # Independent 2-observable combined chi2 (using deep-bulk Matter-FLRW + Schwarzschild Weyl)
    chi2_b2_indep = chi2_mat_deep + chi2_schw_weyl
    p_b2_indep = float(stats.chi2.sf(chi2_b2_indep, df=2))
    z_b2_eff = float(stats.norm.isf(p_b2_indep / 2.0))

    # Sign-opposition test: pure multiplicative scaling cannot flip sign of one without worsening the other
    # Check ratio of magnitudes
    mag_ratio_b2 = abs(z_mat_deep) / abs(z_schw_weyl)

    results["bridge_2"] = {
        "name": "4D Causal-Set BD4 <-> Continuum GR / Kruskal MM",
        "z_matter_flrw_shallow": z_mat_shallow,
        "z_matter_flrw_deep": z_mat_deep,
        "z_schwarzschild_weyl": z_schw_weyl,
        "chi2_matter_shallow": round(chi2_mat_shallow, 4),
        "chi2_matter_deep": round(chi2_mat_deep, 4),
        "chi2_schw_weyl": round(chi2_schw_weyl, 4),
        "chi2_combined_2dof_indep": round(chi2_b2_indep, 4),
        "p_value_2dof_indep": f"{p_b2_indep:.3e}",
        "z_eff_2dof_indep": round(z_b2_eff, 3),
        "magnitude_ratio_deep_to_weyl": round(mag_ratio_b2, 4),
        "opposite_sign_conflict": True,
        "status": "TENSION",
        "note": (
            "Deep-bulk Matter-FLRW (+6.03 sigma) and null-geodesic Schwarzschild Weyl (-4.68 sigma) "
            "have opposite signs; combined independent chi2=58.26 (2 dof, p=2.2e-13). "
            "A single multiplicative calibration factor cannot close both simultaneously."
        ),
    }

    # -------------------------------------------------------------------------
    # BRIDGE 3: 4D Kruskal MM Remnant <-> chi=4 HTN Petz-Recovery / Page Curve
    # -------------------------------------------------------------------------
    r_min_w18 = 1.21723          # W18-A6 / W19-A6 Bianchi-closed MM remnant (l_P)
    K_core_w18 = 5.2003          # W18-A6 / W19-A6
    r_min_w16_lo, r_min_w16_hi = 1.217, 1.31  # W16 MM range (l_P)
    r_min_w16_mid = 0.5 * (r_min_w16_lo + r_min_w16_hi)
    r_min_w16_hw = 0.5 * (r_min_w16_hi - r_min_w16_lo)  # half-width
    sigma_w16_uniform = r_min_w16_hw / math.sqrt(3.0)

    r_c_w16 = 1.286              # W16 chi=4 Petz r_c (l_P)
    r_c_w18_lo, r_c_w18_hi = 1.2815, 1.2837  # W18-A8 (l_P)
    r_c_w18_mid = 0.5 * (r_c_w18_lo + r_c_w18_hi)
    r_c_w18_hw = 0.5 * (r_c_w18_hi - r_c_w18_lo)

    bek_violations, bek_total = 0, 16329
    bek_upper_95 = clopper_pearson_upper(bek_violations, bek_total, alpha=0.05)

    # Ratios and offsets
    ratio_rc_w18_to_rmin_w18 = r_c_w18_mid / r_min_w18
    pct_diff_rc_w18_to_rmin_w18 = (ratio_rc_w18_to_rmin_w18 - 1.0) * 100.0
    delta_r_w18 = r_c_w18_mid - r_min_w18

    ratio_rc_w18_to_rmin_w16mid = r_c_w18_mid / r_min_w16_mid
    pct_diff_w16mid = (ratio_rc_w18_to_rmin_w16mid - 1.0) * 100.0
    delta_r_w16mid = r_c_w18_mid - r_min_w16_mid

    # z-scores under different uncertainty models
    z_vs_w16_gaussian = delta_r_w16mid / math.sqrt(r_min_w16_hw**2 + r_c_w18_hw**2)
    z_vs_w16_uniform = delta_r_w16mid / math.sqrt(sigma_w16_uniform**2 + r_c_w18_hw**2)
    # Using Bianchi-closed point vs W16 MM systematic envelope half-width
    z_w18_vs_envelope = delta_r_w18 / math.sqrt(r_min_w16_hw**2 + r_c_w18_hw**2)
    # Raw statistical-only tension (if MM had zero theoretical uncertainty)
    z_w18_raw_stat_only = delta_r_w18 / r_c_w18_hw

    # Shift from W16 to W18 in r_c
    rc_shift = r_c_w18_mid - r_c_w16
    rc_shift_pct = (rc_shift / r_c_w16) * 100.0

    results["bridge_3"] = {
        "name": "Kruskal MM Remnant <-> chi=4 HTN Petz / Page Curve",
        "r_min_w18_lP": r_min_w18,
        "K_core_w18": K_core_w18,
        "r_min_w16_range_lP": [r_min_w16_lo, r_min_w16_hi],
        "r_c_w16_lP": r_c_w16,
        "r_c_w18_range_lP": [r_c_w18_lo, r_c_w18_hi],
        "r_c_w18_mid_lP": round(r_c_w18_mid, 5),
        "r_c_w18_halfwidth_lP": round(r_c_w18_hw, 5),
        "r_c_shift_w16_to_w18_lP": round(rc_shift, 5),
        "r_c_shift_w16_to_w18_pct": round(rc_shift_pct, 3),
        "ratio_rc_w18_to_rmin_w18": round(ratio_rc_w18_to_rmin_w18, 5),
        "pct_diff_rc_w18_to_rmin_w18": round(pct_diff_rc_w18_to_rmin_w18, 3),
        "delta_r_w18_lP": round(delta_r_w18, 5),
        "ratio_rc_w18_to_rmin_w16mid": round(ratio_rc_w18_to_rmin_w16mid, 5),
        "pct_diff_w16mid": round(pct_diff_w16mid, 3),
        "rc_inside_w16_rmin_band": bool(r_min_w16_lo <= r_c_w18_lo and r_c_w18_hi <= r_min_w16_hi),
        "z_vs_w16_band_gaussian": round(z_vs_w16_gaussian, 4),
        "chi2_vs_w16_band_gaussian": round(z_vs_w16_gaussian**2, 4),
        "z_vs_w16_band_uniform": round(z_vs_w16_uniform, 4),
        "z_w18_point_vs_w16_envelope": round(z_w18_vs_envelope, 4),
        "chi2_w18_point_vs_w16_envelope": round(z_w18_vs_envelope**2, 4),
        "z_w18_raw_no_theory_err": round(z_w18_raw_stat_only, 2),
        "bekenstein_violations": f"{bek_violations}/{bek_total}",
        "bekenstein_upper_95cl": f"{bek_upper_95:.3e}",
        "status": "UNIFIED",
        "note": (
            "r_c (1.2815-1.2837 l_P) lies inside W16 MM band [1.217, 1.31] l_P (z=0.41 sigma) "
            "and is within +5.37% (+0.0654 l_P) of exact Bianchi-closed W18/19 r_min=1.21723 l_P. "
            "0/16,329 Bekenstein violations (95% CL upper bound 1.84e-4)."
        ),
    }

    # -------------------------------------------------------------------------
    # BRIDGE 4: 4D Causal-Set Link Topology <-> Haar-RTN Entanglement Spectrum
    # -------------------------------------------------------------------------
    z_rad_flrw = -3.55  # W19-A9 Radiation-FLRW where R = 0
    chi2_b4 = z_rad_flrw**2
    p_b4 = two_sided_p_from_z(z_rad_flrw)

    results["bridge_4"] = {
        "name": "4D Causal-Set Link Topology <-> Haar-RTN Spectrum",
        "ordering_preserved": "Mink > Mat > Rad (qualitative match)",
        "z_rad_flrw_R0": z_rad_flrw,
        "chi2_rad_flrw": round(chi2_b4, 4),
        "p_value_rad_flrw": f"{p_b4:.3e}",
        "status": "TENSION",
        "note": (
            "FLRW deceleration ordering Mink > Mat > Rad holds qualitatively, but "
            "Radiation-FLRW (where GR Ricci scalar R=0 identically) shows -3.55 sigma "
            "deviation (chi2=12.60, p=3.85e-4)."
        ),
    }

    # -------------------------------------------------------------------------
    # BRIDGE 5: Microscopic chi=4 Horizon S-Matrix <-> Macroscopic OWA Echoes
    # -------------------------------------------------------------------------
    kappa_lo, kappa_hi = 0.0317, 0.1622   # W18-A1 / W19-A1
    sphi_lo, sphi_hi = 0.052, 0.114       # rad
    owa_ratio = 1.009                     # W19-A2 OWA vs single-mode QNM

    # Effective single-bounce reflectivity proxies (R_eff <= 1)
    R_lin_lo, R_lin_hi = 1.0 - kappa_hi, 1.0 - kappa_lo
    R_exp_lo, R_exp_hi = math.exp(-kappa_hi), math.exp(-kappa_lo)

    # Phase coherence attenuation per bounce: C_1 = exp(-sigma_phi^2 / 2)
    C1_hi = math.exp(-0.5 * sphi_lo**2)
    C1_lo = math.exp(-0.5 * sphi_hi**2)
    # After N=10 bounces (incoherent / random walk: exp(-N * sigma_phi^2 / 2))
    C10_hi = math.exp(-0.5 * 10.0 * sphi_lo**2)
    C10_lo = math.exp(-0.5 * 10.0 * sphi_hi**2)
    # After N=10 bounces (coherent / systematic: exp(-N^2 * sigma_phi^2 / 2))
    C10_coh_hi = math.exp(-0.5 * 100.0 * sphi_lo**2)
    C10_coh_lo = math.exp(-0.5 * 100.0 * sphi_hi**2)

    # Number of bounces to reach 1/e coherence (incoherent)
    n_dec_lo = 2.0 / (sphi_hi**2)
    n_dec_hi = 2.0 / (sphi_lo**2)

    # Ergoregion stability margin relative to R_0,crit = 1.0
    ergo_margin_lo = 1.0 - R_lin_hi  # smallest margin (at kappa_lo)
    ergo_margin_hi = 1.0 - R_lin_lo  # largest margin (at kappa_hi)

    results["bridge_5"] = {
        "name": "chi=4 Horizon S-Matrix <-> Macroscopic OWA Echoes",
        "kappa_rad_opt": [kappa_lo, kappa_hi],
        "sigma_phi_rad": [sphi_lo, sphi_hi],
        "R_eff_1_minus_kappa": [round(R_lin_lo, 4), round(R_lin_hi, 4)],
        "R_eff_exp_minus_kappa": [round(R_exp_lo, 4), round(R_exp_hi, 4)],
        "ergoregion_margin_1_minus_R": [round(ergo_margin_lo, 4), round(ergo_margin_hi, 4)],
        "C1_single_bounce_coherence": [round(C1_lo, 5), round(C1_hi, 5)],
        "C10_incoherent_coherence": [round(C10_lo, 4), round(C10_hi, 4)],
        "C10_coherent_coherence": [round(C10_coh_lo, 4), round(C10_coh_hi, 4)],
        "N_bounces_to_1_over_e_incoherent": [round(n_dec_lo, 1), round(n_dec_hi, 1)],
        "qnm_degeneracy_pct": 100.0,
        "owa_vs_qnm_ratio": owa_ratio,
        "status": "PARTIAL",
        "note": (
            "R_eff < 1 < R_0,crit is consistent with 100% OWA ergoregion quenching (T_eff=T_H), "
            "and sigma_phi in [0.052, 0.114] rad yields >99.35% single-bounce coherence. "
            "However, Gamma_abs/Gamma_rad tension and OWA 1.009x vs single-mode QNM degeneracy remain open."
        ),
    }

    # -------------------------------------------------------------------------
    # BRIDGE 6: UV FRG / Inflationary Sector <-> CMB-S4 / LiteBIRD
    # -------------------------------------------------------------------------
    n_classes_tested = 4  # SM, 2-scalar, composite, Palatini
    n_classes_passed = 0
    pass_rate = n_classes_passed / n_classes_tested

    results["bridge_6"] = {
        "name": "UV FRG / Inflation (xi* No-Go) <-> CMB-S4 / LiteBIRD",
        "models_tested": ["SM", "2-scalar", "composite", "Palatini"],
        "models_passing_naturalness": f"{n_classes_passed}/{n_classes_tested}",
        "pass_rate_pct": pass_rate * 100.0,
        "chi2_stat": None,  # Exact xi*, r, n_s values not given in brief
        "status": "BROKEN",
        "note": (
            "Universal xi* Naturalness No-Go closed across all 4/4 tested model classes "
            "(SM, 2-scalar, composite, Palatini). Structural bridge to CMB-S4/LiteBIRD is broken "
            "under minimal xi* inflationary embeddings."
        ),
    }

    # -------------------------------------------------------------------------
    # CROSS-SECTOR COVARIANCE & MAHALANOBIS CHI^2 SWEEP
    # -------------------------------------------------------------------------
    # Quantified z-vector for the 4 continuously measured tensions:
    # [z_B2_mat_deep, z_B2_schw_weyl, z_B3_w16_band, z_B4_rad_flrw]
    z_vec = np.array([z_mat_deep, z_schw_weyl, z_vs_w16_gaussian, z_rad_flrw])
    labels_z = ["B2_MatFLRW_deep", "B2_SchwWeyl", "B3_r_c_vs_W16", "B4_RadFLRW_R0"]

    cov_sweep = []
    for rho_cs in [0.0, 0.3, 0.5, 0.7, 0.9]:
        # Correlation matrix: causal-set observables (0,1,3) share correlation rho_cs
        # B3 (index 2) is independent of causal-set discretization (rho = 0)
        C = np.eye(4)
        for i in [0, 1, 3]:
            for j in [0, 1, 3]:
                if i != j:
                    C[i, j] = rho_cs
        chi2_m = float(z_vec @ np.linalg.inv(C) @ z_vec)
        p_m = float(stats.chi2.sf(chi2_m, df=4))
        z_eq = float(stats.norm.isf(p_m / 2.0)) if p_m > 0 else float("inf")
        cov_sweep.append({
            "rho_causal_set": rho_cs,
            "mahalanobis_chi2_4dof": round(chi2_m, 4),
            "p_value_4dof": f"{p_m:.3e}",
            "effective_sigma": round(z_eq, 3),
            "condition_number": round(float(np.linalg.cond(C)), 3),
        })

    # Also test signed negative correlation between B2_MatFLRW (+6.03) and B2_SchwWeyl (-4.68)
    # to show that anti-correlation increases Mahalanobis tension sharply
    C_anti = np.eye(4)
    C_anti[0, 1] = C_anti[1, 0] = -0.5
    C_anti[0, 3] = C_anti[3, 0] = -0.5
    C_anti[1, 3] = C_anti[3, 1] = 0.5
    chi2_anti = float(z_vec @ np.linalg.inv(C_anti) @ z_vec)

    results["covariance_sweep_4dof"] = {
        "z_vector_labels": labels_z,
        "z_vector_values": [round(float(x), 4) for x in z_vec],
        "rho_sweep": cov_sweep,
        "anti_correlated_test_rho_minus_0p5": {
            "chi2_4dof": round(chi2_anti, 4),
            "note": "Sign-opposed errors amplify tension if the observable covariance is positive/opposite.",
        },
    }

    # -------------------------------------------------------------------------
    # CLOSURE GAP & SYSTEMATIC FLOOR NEEDED TO REACH |z| <= 2.0 / 3.0
    # -------------------------------------------------------------------------
    # If true deviation Delta is unchanged, what multiplicative inflation f_sys
    # of sigma (i.e. sigma_tot = f_sys * sigma_stat) is needed for |z| <= target?
    def needed_sigma_mult(z_val: float, target: float) -> float:
        return round(abs(z_val) / target, 3)

    # Extra systematic uncertainty added in quadrature (in units of sigma_stat):
    # z_new = z / sqrt(1 + s_add^2) = target => s_add = sqrt((z/target)^2 - 1)
    def needed_quad_sys(z_val: float, target: float) -> float:
        ratio = abs(z_val) / target
        return round(math.sqrt(max(0.0, ratio**2 - 1.0)), 3)

    closure = {}
    for name, zv in zip(labels_z, z_vec):
        closure[name] = {
            "current_abs_z": round(abs(float(zv)), 3),
            "sigma_mult_for_2sig": needed_sigma_mult(zv, 2.0),
            "quad_sys_in_sigma_for_2sig": needed_quad_sys(zv, 2.0),
            "sigma_mult_for_3sig": needed_sigma_mult(zv, 3.0),
            "quad_sys_in_sigma_for_3sig": needed_quad_sys(zv, 3.0),
        }

    # Also test what % shift in r_min_w18 closes exact Bianchi-closed point to r_c_w18_mid
    closure["B3_r_min_shift_to_match_rc"] = {
        "r_min_w18": r_min_w18,
        "r_c_w18_mid": round(r_c_w18_mid, 5),
        "required_delta_r_lP": round(delta_r_w18, 5),
        "required_pct_shift": round(pct_diff_rc_w18_to_rmin_w18, 3),
    }

    results["closure_gap_analysis"] = closure

    # -------------------------------------------------------------------------
    # OVERALL SCORECARD
    # -------------------------------------------------------------------------
    counts = {"UNIFIED": 0, "PARTIAL": 0, "TENSION": 0, "BROKEN": 0}
    for k in [f"bridge_{i}" for i in range(1, 7)]:
        counts[results[k]["status"]] += 1

    # Verdict rule: PASS requires >=5/6 UNIFIED and 0 BROKEN.
    # PARTIAL requires at least 1 UNIFIED and not majority BROKEN.
    if counts["UNIFIED"] >= 5 and counts["BROKEN"] == 0 and counts["TENSION"] == 0:
        verdict = "PASS"
    elif counts["BROKEN"] >= 3 or counts["UNIFIED"] == 0:
        verdict = "FAIL"
    else:
        verdict = "PARTIAL"

    results["scorecard_summary"] = {
        "counts": counts,
        "unified_fraction": f"{counts['UNIFIED']}/6",
        "overall_verdict": verdict,
    }

    out_path = "/working_dir/c_2c12b4cea1fec541/wave20_a9_audit_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print concise ledger output
    print("=== WAVE 20 AGENT 9: 6-BRIDGE AUDIT SUMMARY ===")
    for i in range(1, 7):
        b = results[f"bridge_{i}"]
        print(f"Bridge {i} [{b['status']:7s}]: {b['name']}")
    print("Scorecard counts:", counts, "| Overall Verdict:", verdict)
    print("\n--- Bridge 1 ---")
    print(json.dumps(results["bridge_1"], indent=2))
    print("\n--- Bridge 2 ---")
    print(json.dumps(results["bridge_2"], indent=2))
    print("\n--- Bridge 3 ---")
    print(json.dumps(results["bridge_3"], indent=2))
    print("\n--- Bridge 4 ---")
    print(json.dumps(results["bridge_4"], indent=2))
    print("\n--- Bridge 5 ---")
    print(json.dumps(results["bridge_5"], indent=2))
    print("\n--- Bridge 6 ---")
    print(json.dumps(results["bridge_6"], indent=2))
    print("\n--- Covariance Sweep (4 dof) ---")
    for row in cov_sweep:
        print(row)
    print("Anti-correlated test:", results["covariance_sweep_4dof"]["anti_correlated_test_rho_minus_0p5"])
    print("\n--- Closure Gap Analysis ---")
    print(json.dumps(results["closure_gap_analysis"], indent=2))
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
