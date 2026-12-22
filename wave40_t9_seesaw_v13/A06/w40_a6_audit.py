#!/usr/bin/env python3
"""
Wave 40 Track A6: Strong CP Axion Quality Problem & Cosmological Constant EFT Scope Audit
Date: 2026-12-22

Computes:
1. Planck-suppressed PQ-breaking operators V_PQV = c_n (Phi^n / M_P^{n-4}) + h.c.
   across the W38-A6 post-inflationary N_DW = 1 window f_a in [1.1e10, 2.2e11] GeV
   (m_a in [26, 500] ueV), using chi_QCD = (75.5 MeV)^4.
   Determines exact Delta theta_bar(n, f_a) and n_min(f_a) for |theta_bar| < 1e-10
   across both unreduced M_P = 1.2209e19 GeV and reduced M_Pl = 2.435e18 GeV,
   and sensitivity scan |c_n| in [1e-3, 1].
2. Exact nonlinear minimization check vs linearized formula, plus axion mass shift
   delta(m_a^2)/m_a^2 and Z_N discrete gauge symmetry anomaly / complexity accounting.
3. Cosmological Constant decoupling & fine-tuning ratios across Planck, Starobinsky
   inflation, GUT/PQ, EW, and QCD scales.
"""

import json
import math
import os
import numpy as np
from scipy.optimize import brentq

OUT_DIR = "/working_dir/c_dc4a3e2030a29e8c"

# Physical constants (PDG / Planck 2018 standard values, natural units hbar = c = 1)
M_P_UNRED = 1.22089e19      # GeV, G_N^{-1/2}
M_PL_RED = 2.43536e18       # GeV, (8 pi G_N)^{-1/2}
CHI_QCD_SCALE = 0.0755      # GeV (75.5 MeV)
CHI_QCD = CHI_QCD_SCALE**4  # GeV^4
THETA_BAR_LIMIT = 1.0e-10   # neutron EDM bound |theta_bar| < 1e-10
V_EW = 246.22               # GeV (Higgs VEV)
M_H = 125.25                # GeV

# W38-A6 post-inflationary N_DW = 1 PQ Axion window
F_A_MIN = 1.1e10            # GeV
F_A_MAX = 2.2e11            # GeV
F_A_BENCHMARKS = [1.1e10, 3.0e10, 5.0e10, 1.0e11, 2.2e11]

# Axion mass consistency: m_a = sqrt(chi_QCD) / f_a
def axion_mass_uev(f_a_gev: float) -> float:
    m_a_gev = math.sqrt(CHI_QCD) / f_a_gev
    return m_a_gev * 1.0e15  # 1 GeV = 1e15 ueV

# PQ-breaking potential amplitude:
# V_PQV = c_n (Phi^n / M_scale^{n-4}) + h.c., with Phi = (f_a / sqrt(2)) e^{i a/f_a} (N_DW = 1)
#       = 2 |c_n| (f_a / sqrt(2))^n / M_scale^{n-4} * cos(n * theta + delta_n)
# Linearized shift at worst-case phase sin(delta_n) = 1:
#   chi_QCD * theta = 2 * n * |c_n| * (f_a / sqrt(2))^n / M_scale^{n-4}
def delta_theta_linear(n: int, f_a: float, c_n: float, M_scale: float, include_sqrt2: bool = True) -> float:
    phi_vev = f_a / math.sqrt(2.0) if include_sqrt2 else f_a
    log_val = (
        math.log(2.0)
        + math.log(n)
        + math.log(c_n)
        + n * math.log(phi_vev)
        - (n - 4) * math.log(M_scale)
        - 4.0 * math.log(CHI_QCD_SCALE)
    )
    if log_val > 700:
        return float("inf")
    if log_val < -700:
        return 0.0
    return math.exp(log_val)

def delta_theta_exact_small_min(n: int, f_a: float, c_n: float, M_scale: float, delta: float = math.pi / 2.0) -> float:
    """Solve exact stationarity dV/dtheta = 0: sin(theta) - n * A * sin(n*theta + delta) = 0 near theta=0."""
    phi_vev = f_a / math.sqrt(2.0)
    log_A = (
        math.log(2.0)
        + math.log(c_n)
        + n * math.log(phi_vev)
        - (n - 4) * math.log(M_scale)
        - 4.0 * math.log(CHI_QCD_SCALE)
    )
    if log_A > 50:
        return None
    if log_A < -300:
        return delta_theta_linear(n, f_a, c_n, M_scale, True)
    A = math.exp(log_A)
    def dV_norm(theta):
        return math.sin(theta) - n * A * math.sin(n * theta + delta)
    # Bracket near theta = 0 (for delta = pi/2, dV(0) = -n*A < 0, root is positive)
    lin = n * A
    hi = min(max(2.0 * lin, 1e-30), math.pi / (2.0 * n))
    if dV_norm(0.0) * dV_norm(hi) > 0:
        return None
    root = brentq(dV_norm, 0.0, hi, xtol=1e-30, rtol=1e-13)
    return abs(float(root))

def n_min_required(f_a: float, c_n: float, M_scale: float, theta_limit: float = THETA_BAR_LIMIT, include_sqrt2: bool = True):
    """Return smallest integer n >= 5 such that delta_theta_linear < theta_limit, plus continuous root."""
    for n in range(5, 30):
        dt = delta_theta_linear(n, f_a, c_n, M_scale, include_sqrt2)
        if dt < theta_limit:
            # Also find continuous n where log10(dt) = log10(theta_limit) using bisection
            lo, hi = n - 1.0, float(n)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                phi_vev = f_a / math.sqrt(2.0) if include_sqrt2 else f_a
                log_val = (
                    math.log(2.0)
                    + math.log(mid)
                    + math.log(c_n)
                    + mid * math.log(phi_vev)
                    - (mid - 4.0) * math.log(M_scale)
                    - 4.0 * math.log(CHI_QCD_SCALE)
                )
                if log_val < math.log(theta_limit):
                    hi = mid
                else:
                    lo = mid
            return n, 0.5 * (lo + hi), dt
    return None, None, None

def run_axion_audit():
    results = {
        "parameters": {
            "M_P_unreduced_GeV": M_P_UNRED,
            "M_Pl_reduced_GeV": M_PL_RED,
            "chi_QCD_scale_GeV": CHI_QCD_SCALE,
            "chi_QCD_GeV4": CHI_QCD,
            "theta_bar_limit": THETA_BAR_LIMIT,
            "f_a_min_GeV": F_A_MIN,
            "f_a_max_GeV": F_A_MAX,
            "m_a_at_f_a_min_ueV": axion_mass_uev(F_A_MIN),
            "m_a_at_f_a_max_ueV": axion_mass_uev(F_A_MAX),
        },
        "benchmarks": [],
        "n_min_matrix": [],
        "delta_theta_table_unred_c1": [],
        "delta_theta_table_red_c1": [],
    }

    # Verify mass window mapping
    for fa in F_A_BENCHMARKS:
        results["benchmarks"].append({
            "f_a_GeV": fa,
            "m_a_ueV": axion_mass_uev(fa),
        })

    # Table of Delta theta_bar(n, f_a) for n = 5..14, |c_n| = 1, sin(delta) = 1
    for n in range(5, 15):
        row_unred = {"n": n}
        row_red = {"n": n}
        for fa in [F_A_MIN, 5.0e10, F_A_MAX]:
            key = f"f_a_{fa:.1e}"
            dt_u = delta_theta_linear(n, fa, 1.0, M_P_UNRED, True)
            dt_r = delta_theta_linear(n, fa, 1.0, M_PL_RED, True)
            dt_u_exact = delta_theta_exact_small_min(n, fa, 1.0, M_P_UNRED, math.pi / 2.0)
            row_unred[key] = dt_u
            row_unred[key + "_exact"] = dt_u_exact if dt_u < 1.0 else None
            row_unred[key + "_passes"] = dt_u < THETA_BAR_LIMIT
            row_red[key] = dt_r
            row_red[key + "_passes"] = dt_r < THETA_BAR_LIMIT
        results["delta_theta_table_unred_c1"].append(row_unred)
        results["delta_theta_table_red_c1"].append(row_red)

    # Sensitivity scan: |c_n| in [1e-3, 1], both M_P and M_Pl, and convention without 1/sqrt(2)
    c_values = [1.0, 1.0e-1, 1.0e-2, 1.0e-3]
    for M_label, M_val in [("M_P_unred", M_P_UNRED), ("M_Pl_red", M_PL_RED)]:
        for conv_label, incl_sqrt2 in [("Phi=f_a/sqrt(2)", True), ("Phi=f_a", False)]:
            for c_n in c_values:
                for fa in [F_A_MIN, F_A_MAX]:
                    n_min, n_cont, dt_at_nmin = n_min_required(fa, c_n, M_val, THETA_BAR_LIMIT, incl_sqrt2)
                    # Also compute delta_theta at n_min - 1
                    dt_prev = delta_theta_linear(n_min - 1, fa, c_n, M_val, incl_sqrt2) if n_min else None
                    # Axion mass squared fractional shift at n_min: ~ n * dt
                    dm2_frac = n_min * dt_at_nmin if (n_min and dt_at_nmin is not None) else None
                    results["n_min_matrix"].append({
                        "M_scale": M_label,
                        "convention": conv_label,
                        "c_n": c_n,
                        "f_a_GeV": fa,
                        "m_a_ueV": axion_mass_uev(fa),
                        "n_min": n_min,
                        "n_continuous": round(n_cont, 3) if n_cont else None,
                        "delta_theta_at_n_min": dt_at_nmin,
                        "delta_theta_at_n_min_minus_1": dt_prev,
                        "delta_m_a2_over_m_a2_at_n_min": dm2_frac,
                    })

    # Log10 suppression factor per increment of n
    log10_step_unred_min = math.log10((F_A_MIN / math.sqrt(2.0)) / M_P_UNRED)
    log10_step_unred_max = math.log10((F_A_MAX / math.sqrt(2.0)) / M_P_UNRED)
    log10_step_red_min = math.log10((F_A_MIN / math.sqrt(2.0)) / M_PL_RED)
    log10_step_red_max = math.log10((F_A_MAX / math.sqrt(2.0)) / M_PL_RED)
    results["suppression_per_dim"] = {
        "log10_phi_over_MP_unred_at_famin": log10_step_unred_min,
        "log10_phi_over_MP_unred_at_famax": log10_step_unred_max,
        "log10_phi_over_MPl_red_at_famin": log10_step_red_min,
        "log10_phi_over_MPl_red_at_famax": log10_step_red_max,
    }

    return results

def run_cc_audit():
    """Cosmological Constant decoupling & fine-tuning scope audit."""
    # Planck 2018 (TT,TE,EE+lowE+lensing+BAO): H_0 = 67.4 km/s/Mpc, Omega_Lambda = 0.6847
    H0_km_s_Mpc = 67.4
    Omega_Lambda = 0.6847
    # 1 Mpc = 3.085677581e22 m; hbar = 6.582119569e-25 GeV*s
    Mpc_in_km = 3.085677581e19
    H0_per_s = H0_km_s_Mpc / Mpc_in_km
    hbar_GeV_s = 6.582119569e-25
    H0_GeV = H0_per_s * hbar_GeV_s

    rho_crit_0 = 3.0 * M_PL_RED**2 * H0_GeV**2   # GeV^4
    rho_Lambda = Omega_Lambda * rho_crit_0       # GeV^4
    rho_Lambda_scale_meV = (rho_Lambda**0.25) * 1.0e12  # 1 GeV = 1e12 meV

    # Starobinsky inflation (R^2) benchmarks:
    # A_s = 2.1e-9, N_* = 55 -> r = 12 / N_*^2 = 3.967e-3 -> H_* = pi * M_Pl * sqrt(r * A_s / 2)
    A_s = 2.1e-9
    N_star = 55.0
    r_star = 12.0 / (N_star**2)
    H_star_GeV = math.pi * M_PL_RED * math.sqrt(r_star * A_s / 2.0)
    V_star_GeV4 = 3.0 * M_PL_RED**2 * H_star_GeV**2
    V_star_scale_GeV = V_star_GeV4**0.25

    # Also check N_* = 50 and N_* = 60 sensitivity for Starobinsky
    starobinsky_scan = []
    for N in [50.0, 55.0, 60.0]:
        r = 12.0 / N**2
        H = math.pi * M_PL_RED * math.sqrt(r * A_s / 2.0)
        V = 3.0 * M_PL_RED**2 * H**2
        starobinsky_scan.append({
            "N_star": N,
            "r": r,
            "H_star_GeV": H,
            "V_star_GeV4": V,
            "V_star_1_4_GeV": V**0.25,
            "rho_Lambda_over_V_star": rho_Lambda / V,
            "log10_ratio": math.log10(rho_Lambda / V),
        })

    # Energy density hierarchy comparisons
    scales = [
        ("Planck (unreduced M_P^4)", M_P_UNRED**4),
        ("Planck (reduced M_Pl^4)", M_PL_RED**4),
        ("Starobinsky Inflation (3 M_Pl^2 H_*^2, N*=55)", V_star_GeV4),
        ("PQ Scale max (f_a = 2.2e11 GeV)^4", F_A_MAX**4),
        ("PQ Scale min (f_a = 1.1e10 GeV)^4", F_A_MIN**4),
        ("EW Scale (v_EW^4, v_EW=246.22 GeV)", V_EW**4),
        ("EW Higgs potential |V_H(min)| = lambda v^4 / 4", (M_H**2 / (2.0 * V_EW**2)) * (V_EW**4) / 4.0),
        ("QCD topological susceptibility (75.5 MeV)^4", CHI_QCD),
        ("BBN (T = 1 MeV, g_* = 10.75)", (math.pi**2 / 30.0) * 10.75 * (1.0e-3)**4),
        ("Recombination (T = 0.26 eV, g_* = 3.36)", (math.pi**2 / 30.0) * 3.36 * (0.26e-9)**4),
    ]

    ratios = []
    for name, rho in scales:
        ratios.append({
            "scale_name": name,
            "rho_GeV4": rho,
            "rho_Lambda_over_rho": rho_Lambda / rho,
            "log10_rho_Lambda_over_rho": math.log10(rho_Lambda / rho),
        })

    return {
        "H0_km_s_Mpc": H0_km_s_Mpc,
        "H0_GeV": H0_GeV,
        "Omega_Lambda": Omega_Lambda,
        "rho_crit_0_GeV4": rho_crit_0,
        "rho_Lambda_GeV4": rho_Lambda,
        "rho_Lambda_1_4_meV": rho_Lambda_scale_meV,
        "Starobinsky_N55_H_star_GeV": H_star_GeV,
        "Starobinsky_N55_V_star_GeV4": V_star_GeV4,
        "Starobinsky_N55_V_star_1_4_GeV": V_star_scale_GeV,
        "starobinsky_scan": starobinsky_scan,
        "hierarchy_ratios": ratios,
    }

def main():
    axion = run_axion_audit()
    cc = run_cc_audit()
    output = {
        "audit_id": "W40-A6",
        "date": "2026-12-22",
        "axion_quality_problem": axion,
        "cosmological_constant_scope": cc,
    }
    json_path = os.path.join(OUT_DIR, "w40_a6_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    print("=== W40-A6 AXION QUALITY PROBLEM SUMMARY ===")
    p = axion["parameters"]
    print(f"chi_QCD = ({p['chi_QCD_scale_GeV']*1e3:.1f} MeV)^4 = {p['chi_QCD_GeV4']:.4e} GeV^4")
    print(f"f_a window: [{p['f_a_min_GeV']:.1e}, {p['f_a_max_GeV']:.1e}] GeV")
    print(f"m_a window: [{p['m_a_at_f_a_max_ueV']:.2f}, {p['m_a_at_f_a_min_ueV']:.2f}] ueV")
    print("\n--- Delta theta_bar(n, f_a) for |c_n|=1, sin(delta)=1, Phi=f_a/sqrt(2) ---")
    print("Unreduced M_P = 1.22089e19 GeV:")
    for row in axion["delta_theta_table_unred_c1"]:
        print(f"  n={row['n']:2d} | f_a=1.1e10: {row['f_a_1.1e+10']:.3e} ({'PASS' if row['f_a_1.1e+10_passes'] else 'FAIL'}) "
              f"| f_a=5.0e10: {row['f_a_5.0e+10']:.3e} ({'PASS' if row['f_a_5.0e+10_passes'] else 'FAIL'}) "
              f"| f_a=2.2e11: {row['f_a_2.2e+11']:.3e} ({'PASS' if row['f_a_2.2e+11_passes'] else 'FAIL'})")
    print("\nReduced M_Pl = 2.43536e18 GeV:")
    for row in axion["delta_theta_table_red_c1"]:
        print(f"  n={row['n']:2d} | f_a=1.1e10: {row['f_a_1.1e+10']:.3e} ({'PASS' if row['f_a_1.1e+10_passes'] else 'FAIL'}) "
              f"| f_a=5.0e10: {row['f_a_5.0e+10']:.3e} ({'PASS' if row['f_a_5.0e+10_passes'] else 'FAIL'}) "
              f"| f_a=2.2e11: {row['f_a_2.2e+11']:.3e} ({'PASS' if row['f_a_2.2e+11_passes'] else 'FAIL'})")

    print("\n--- n_min Sensitivity Matrix (Phi=f_a/sqrt(2)) ---")
    for row in axion["n_min_matrix"]:
        if row["convention"] == "Phi=f_a/sqrt(2)":
            print(f"  {row['M_scale']:9s} | c_n={row['c_n']:5.0e} | f_a={row['f_a_GeV']:.1e} | n_min={row['n_min']:2d} (cont={row['n_continuous']:.2f}) | dt(n_min)={row['delta_theta_at_n_min']:.2e} | dt(n_min-1)={row['delta_theta_at_n_min_minus_1']:.2e}")

    print("\n--- Exact Nonlinear Check (|c_n|=1, M_P unred, f_a=1.1e10, n=10 vs n=11) ---")
    for row in axion["delta_theta_table_unred_c1"]:
        if row["n"] in [9, 10, 11, 12]:
            print(f"  n={row['n']:2d} | lin={row['f_a_1.1e+10']:.6e} | exact={row['f_a_1.1e+10_exact']}")

    print("\n=== W40-A6 COSMOLOGICAL CONSTANT SUMMARY ===")
    print(f"H_0 = {cc['H0_km_s_Mpc']} km/s/Mpc = {cc['H0_GeV']:.4e} GeV")
    print(f"rho_Lambda = {cc['rho_Lambda_GeV4']:.4e} GeV^4 = ({cc['rho_Lambda_1_4_meV']:.3f} meV)^4")
    print(f"Starobinsky (N*=55): H_* = {cc['Starobinsky_N55_H_star_GeV']:.4e} GeV, V_* = {cc['Starobinsky_N55_V_star_GeV4']:.4e} GeV^4 = ({cc['Starobinsky_N55_V_star_1_4_GeV']:.3e} GeV)^4")
    for r in cc["hierarchy_ratios"]:
        print(f"  {r['scale_name']:48s}: rho = {r['rho_GeV4']:.3e} GeV^4 | rho_Lambda/rho = {r['rho_Lambda_over_rho']:.3e} (10^{r['log10_rho_Lambda_over_rho']:.2f})")
    print(f"\nSaved full JSON to {json_path}")

if __name__ == "__main__":
    main()
