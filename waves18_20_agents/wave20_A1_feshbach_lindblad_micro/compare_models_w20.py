#!/usr/bin/env python3
"""
Wave 20 Agent 1: Microscopic Per-Mode Horizon Absorption Width Comparison
Models I, II (IIa & IIb), and III across Kerr spin a in {0.60, 0.70, 0.80, 0.90, 0.95, 0.99}

Inputs from W19-A1 (exact Kerr l=2, m=2, s=-2 Sasaki-Nakamura optical inversion):
  a            = [0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
  T_22         = [0.4803, 0.4778, 0.4660, 0.4207, 0.3461, 0.1191]
  kappa_rad    = [0.1622, 0.1610, 0.1556, 0.1356, 0.1058, 0.0317]
  M = 30 M_sun => ln(M / l_P) = 90.8

ET+CE 5-yr 5-sigma detection floors:
  unimodal     = 0.0719
  hierarchical = 0.0943
"""

import json
import numpy as np

# Load chi=4 Haar-brickwork statistics produced by feshbach_chi4_horizon.py
with open("/working_dir/c_e24fca7c98d3f52e/feshbach_chi4_results.json", "r") as f:
    w20_chi4 = json.load(f)["chi4_brickwork_stats"]

# Exact W19-A1 Kerr l=2, m=2 data
SPINS = np.array([0.60, 0.70, 0.80, 0.90, 0.95, 0.99])
T_22 = np.array([0.4803, 0.4778, 0.4660, 0.4207, 0.3461, 0.1191])
KAPPA_RAD = np.array([0.1622, 0.1610, 0.1556, 0.1356, 0.1058, 0.0317])

LN_M_OVER_LP = 90.8  # M = 30 M_sun
FLOOR_UNIMODAL = 0.0719
FLOOR_HIERARCHICAL = 0.0943


def kerr_thermo(a):
    """Exact Kerr thermodynamics in G=c=hbar=k_B=1, M=1 units."""
    rp = 1.0 + np.sqrt(1.0 - a ** 2)
    omega_H = a / (2.0 * rp)
    kappa_H = np.sqrt(1.0 - a ** 2) / (2.0 * rp)
    T_H = kappa_H / (2.0 * np.pi)
    # Berti-Cardoso-Starinets (2006) analytical fit for fundamental (l=2,m=2,n=0) QNM freq
    omega_22 = 1.5251 - 1.1568 * ((1.0 - a) ** 0.1292)
    return rp, omega_H, T_H, omega_22


def echo_observables(kappa_rad, T_22, eta):
    """
    Given exterior coupling kappa_rad, transmission T_22, and absorption ratio
    eta = Gamma_abs / Gamma_rad = kappa_abs / kappa_rad, return:
      R_echo_HF   : Hauser-Feshbach fluctuation amplitude sqrt(P_fluct)
                    = 2*kappa_rad / ((1 + kappa_rad + kappa_abs) * sqrt(kappa_rad + kappa_abs))
      R_echo_BR   : Doorway branching amplitude sqrt(T_22 / (1 + eta))
      sigma_phi   : Phase smear (rad) from cavity resonance broadening, capped at pi/sqrt(3)
      V_BM        : Echo modulation visibility 2*R_echo_HF / (1 + R_echo_HF^2)
    """
    kappa_abs = kappa_rad * eta
    kappa_tot = kappa_rad + kappa_abs
    R_echo_HF = (2.0 * kappa_rad) / ((1.0 + kappa_tot) * np.sqrt(kappa_tot))
    R_echo_BR = np.sqrt(T_22 / (1.0 + eta))
    # Resonance phase dispersion: FWHM phase angle in rad (uniform chaotic limit = pi/sqrt(3) ~ 1.8138)
    sigma_phi = np.minimum(np.pi / np.sqrt(3.0), np.arctan(kappa_tot) * (2.0 / np.sqrt(3.0)))
    V_BM = (2.0 * R_echo_HF) / (1.0 + R_echo_HF ** 2)
    return R_echo_HF, R_echo_BR, sigma_phi, V_BM


def verdict_flag(R):
    if R >= FLOOR_HIERARCHICAL:
        return "PASS (hier+uni)"
    elif R >= FLOOR_UNIMODAL:
        return "PASS (uni only)"
    else:
        return "FAIL"


def main():
    rp, omega_H, T_H, omega_22 = kerr_thermo(SPINS)
    # Optical-cavity escape width Gamma_rad = (pi * T_H / ln(M/l_P)) * T_22
    Gamma_rad = (np.pi * T_H / LN_M_OVER_LP) * T_22
    # Cavity free spectral range / round-trip scale Delta_E = pi * T_H / ln(M/l_P)
    Delta_E = np.pi * T_H / LN_M_OVER_LP

    # Check exact consistency of T_22 = 4*kappa/(1+kappa)^2
    T_22_check = 4.0 * KAPPA_RAD / ((1.0 + KAPPA_RAD) ** 2)
    max_T_err = float(np.max(np.abs(T_22 - T_22_check)))
    print(f"W19-A1 Optical inversion check max |T_22 - 4k/(1+k)^2| = {max_T_err:.2e}")
    print(f"chi=4 brickwork stats loaded: |V_dw(H0)|/Delta = {w20_chi4['H0_offdiag_rms_over_Delta']:.4f}, "
          f"|H2_off|/pi = {w20_chi4['H2_coupling_norm_over_pi']:.4f}, <r> = {w20_chi4['mean_r_ratio']:.4f}\n")

    all_tables = {}

    def record_model(name, eta_arr, extra_info=None):
        rows = []
        for i, a in enumerate(SPINS):
            R_hf, R_br, sig_phi, V_bm = echo_observables(KAPPA_RAD[i], T_22[i], eta_arr[i])
            rows.append({
                "a": float(a),
                "T_22": float(T_22[i]),
                "kappa_rad": float(KAPPA_RAD[i]),
                "Gamma_abs_over_Gamma_rad": float(eta_arr[i]),
                "R_echo_HF": float(R_hf),
                "R_echo_BR": float(R_br),
                "sigma_phi_rad": float(sig_phi),
                "V_BM": float(V_bm),
                "status_HF": verdict_flag(R_hf),
                "status_BR": verdict_flag(R_br),
            })
        all_tables[name] = {"rows": rows, "extra": extra_info or {}}

        print(f"=== {name} ===")
        print(f"{'a':>5} {'T_22':>6} {'k_rad':>6} {'G_abs/G_rad':>12} {'R_HF':>8} {'R_BR':>8} {'sig_phi':>8} {'V_BM':>8} {'HF Status':>16} {'BR Status':>16}")
        for r in rows:
            print(f"{r['a']:5.2f} {r['T_22']:6.4f} {r['kappa_rad']:6.4f} {r['Gamma_abs_over_Gamma_rad']:12.4e} "
                  f"{r['R_echo_HF']:8.4f} {r['R_echo_BR']:8.4f} {r['sigma_phi_rad']:8.4f} {r['V_BM']:8.4f} "
                  f"{r['status_HF']:>16} {r['status_BR']:>16}")
        print()

    # ------------------------------------------------------------------
    # Model I: Full scrambling bath Gamma_abs = 2*pi*T_H*lambda_L
    # ------------------------------------------------------------------
    for lam in [1.0, 0.1]:
        Gamma_scr = 2.0 * np.pi * T_H * lam
        eta_I = Gamma_scr / Gamma_rad  # = 2 * lam * ln(M/l_P) / T_22
        record_model(f"Model I (Full scrambling, lambda_L={lam})", eta_I, {"lambda_L": lam})

    # ------------------------------------------------------------------
    # Model IIa: Bare CUE/brickwork H_0 single-mode doorway element
    # |V_dw| / Delta = H0_offdiag_rms_over_Delta (~4.6459) => Gamma_down / Delta = 2*pi*(|V_dw|/Delta)^2 (~135.6)
    # Total for M_eff coupled QNM modes: eta = M_eff * (Gamma_down / Delta) / T_22
    # ------------------------------------------------------------------
    g_bare_ratio = w20_chi4["H0_FGR_per_mode_Gamma_down_over_Delta"]
    for M_eff in [1, 5, 10]:
        eta_IIa = (M_eff * g_bare_ratio) / T_22
        record_model(f"Model IIa (Bare H0 FGR doorway, M_eff={M_eff})", eta_IIa,
                     {"M_eff": M_eff, "Gamma_down_per_mode_over_Delta": g_bare_ratio})

    # ------------------------------------------------------------------
    # Model IIb: Normalized 2-body Haar gate coupling per mode
    # g_dw = H2_offdiag_rms / pi = 0.1437 (zero free parameters)
    # Gamma_down / Delta_E = 2*pi * g_dw^2 = 0.1297 per coupled QNM mode
    # ------------------------------------------------------------------
    g_2body = w20_chi4["H2_coupling_norm_over_pi"]
    gamma_down_2body_over_Delta = 2.0 * np.pi * (g_2body ** 2)
    for M_eff in [1, 3, 5, 10]:
        eta_IIb = (M_eff * gamma_down_2body_over_Delta) / T_22
        record_model(f"Model IIb (2-body Haar gate FGR, M_eff={M_eff})", eta_IIb,
                     {"M_eff": M_eff, "g_2body": g_2body,
                      "Gamma_down_per_mode_over_Delta": gamma_down_2body_over_Delta})

    # ------------------------------------------------------------------
    # Model III: Hawking thermal-bath detailed-balance leakage
    # (dE/dt)_22 = (T_22 / (2*pi)) * T_H^2 / (exp(k / T_H) - 1),  k = omega_22 - 2*Omega_H
    # Gamma_abs^Hawking = (1 / T_H) * (dE/dt)_22 = T_22 * T_H / (2*pi * (exp(k/T_H) - 1))
    # => eta_III = ln(M/l_P) / (2*pi^2 * (exp(k/T_H) - 1))
    # ------------------------------------------------------------------
    k_corot = omega_22 - 2.0 * omega_H
    exponent = k_corot / T_H
    # Safe expm1 calculation for large exponents
    bose_factor = np.where(exponent > 500.0, 0.0, 1.0 / np.expm1(exponent))
    Gamma_abs_III = (T_22 * T_H / (2.0 * np.pi)) * bose_factor
    eta_III = Gamma_abs_III / Gamma_rad
    record_model("Model III (Hawking thermal detailed-balance, k=omega_22-2*Omega_H)", eta_III, {
        "k_corot": [float(x) for x in k_corot],
        "T_H": [float(x) for x in T_H],
        "omega_H": [float(x) for x in omega_H],
        "omega_22": [float(x) for x in omega_22],
        "k_over_T_H": [float(x) for x in exponent],
        "bose_factor": [float(x) for x in bose_factor],
    })

    # Also test Model III thermal-scale bound (k = T_H, i.e. worst-case resonant thermal quanta)
    # eta = ln(M/l_P) / (2*pi^2 * (e - 1))
    eta_III_thermal = np.full_like(SPINS, LN_M_OVER_LP / (2.0 * (np.pi ** 2) * (np.e - 1.0)))
    record_model("Model III-bound (Hawking thermal peak k=T_H)", eta_III_thermal,
                 {"k_over_T_H": 1.0, "note": "Upper bound assuming resonant thermal quanta at k=T_H"})

    out_path = "/working_dir/c_e24fca7c98d3f52e/compare_models_w20_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "W19_max_T22_consistency_err": max_T_err,
            "floors": {"unimodal": FLOOR_UNIMODAL, "hierarchical": FLOOR_HIERARCHICAL},
            "models": all_tables,
        }, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
