#!/usr/bin/env python3
"""
Wave 35 Track A5 - Step 3: Exact Self-Consistent Reheating Temperature T_reh,
Reheating Duration N_reh, Pivot E-Fold Shift N_*(T_reh), (n_s, r) Shifts vs W34-A5,
Backreaction-Capped Higgs Variance <h^2>, and Preheating GW Delta N_eff.
"""

import csv
import json
import numpy as np
from scipy.optimize import brentq

M_P_GEV = 2.435e18
BETA = 1.0 / np.sqrt(6.0)
A_S_OBS = 2.1e-9
N_STAR_W34 = 55.74

# Cosmological constants for k_* = 0.05 Mpc^-1
K_STAR_GEV = 0.05 * 6.392e-39 * 1.0  # 1 Mpc^-1 = 6.392e-39 GeV => 0.05 Mpc^-1 = 3.196e-40 GeV? Wait check:
# hbar*c = 1.97327e-16 GeV*m; 1 Mpc = 3.08568e22 m => 1 Mpc^-1 = 6.3949e-39 GeV.
# k_* = 0.05 Mpc^-1 = 0.05 * 6.3949e-39 = 3.1974e-40 GeV.
K_STAR_GEV = 0.05 * 6.3949e-39
T0_GEV = 2.3486e-13        # 2.7255 K in GeV
G_STAR_REH = 106.75        # SM relativistic dof at high T
G_STAR_S_0 = 43.0 / 11.0   # 3.9091
G_STAR_S_REH = 106.75

OMEGA_GW_PER_DNEFF = 5.6e-6  # Delta N_eff = Omega_GW h^2 / 5.6e-6


def starobinsky_obs(N_star):
    """Exact Starobinsky slow-roll (s_star, eps_star, eta_star, n_s, r, H_star/M_P)."""
    s_end = np.log(1.0 + 2.0 / np.sqrt(3.0)) / (2.0 * BETA)
    N_fn = lambda s: 0.75 * (np.exp(2.0 * BETA * s) - np.exp(2.0 * BETA * s_end) - 2.0 * BETA * (s - s_end)) - N_star
    s_star = brentq(N_fn, s_end + 0.5, 10.0)
    eb = np.exp(2.0 * BETA * s_star)
    eps = (4.0 / 3.0) / (eb - 1.0) ** 2
    eta = -(4.0 / 3.0) * (eb - 2.0) / (eb - 1.0) ** 2
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    # H_* from A_s = H_*^2 / (8 pi^2 M_P^2 eps)
    H_star_GeV = np.sqrt(8.0 * np.pi**2 * eps * A_S_OBS) * M_P_GEV
    # V_end / V_star = (1 - e^{-2*beta*s_end})^2 / (1 - e^{-2*beta*s_star})^2
    v_ratio = (1.0 - np.exp(-2.0 * BETA * s_end)) ** 2 / (1.0 - 1.0 / eb) ** 2
    # rho_end = (3/2) V_end (since eps_H = 1 => rho = 3/2 V)
    V_star_GeV4 = 3.0 * (H_star_GeV**2) * (M_P_GEV**2)
    rho_end_GeV4 = 1.5 * v_ratio * V_star_GeV4
    return {
        "N_star": float(N_star),
        "s_star": float(s_star),
        "eps_star": float(eps),
        "eta_star": float(eta),
        "n_s": float(n_s),
        "r": float(r),
        "H_star_GeV": float(H_star_GeV),
        "rho_end_14_GeV": float(rho_end_GeV4**0.25),
    }


def solve_N_star_for_reheating(N_reh, w_reh):
    """Solve self-consistent N_* given N_reh and w_reh for k_* = 0.05 Mpc^-1."""
    def residual(N_s):
        obs = starobinsky_obs(N_s)
        N_rhs = (
            np.log(T0_GEV / K_STAR_GEV)
            + (1.0 / 3.0) * np.log(G_STAR_S_0 / G_STAR_S_REH)
            + 0.25 * np.log(np.pi**2 * G_STAR_REH / 30.0)
            + np.log(obs["H_star_GeV"] / obs["rho_end_14_GeV"])
            - 0.25 * (1.0 - 3.0 * w_reh) * N_reh
        )
        return N_s - N_rhs

    N_sol = brentq(residual, 40.0, 68.0)
    obs = starobinsky_obs(N_sol)
    rho_end_GeV4 = obs["rho_end_14_GeV"] ** 4
    rho_reh_GeV4 = rho_end_GeV4 * np.exp(-3.0 * (1.0 + w_reh) * N_reh)
    T_reh_GeV = (30.0 / (np.pi**2 * G_STAR_REH)) ** 0.25 * (rho_reh_GeV4**0.25)
    return {
        **obs,
        "N_reh": float(N_reh),
        "w_reh": float(w_reh),
        "T_reh_GeV": float(T_reh_GeV),
    }


def backreaction_efold(mu_max_Ms, H_end_Ms, w_eff, ln_factor=28.0):
    """
    Exact e-fold N_br where rho_chi/rho_bg reaches 1 from vacuum noise:
      2 * mu_max * t(N_br) = ln_factor (with ln_factor ~ ln(rho_end / rho_vac) ~ 25-35)
    For rho_bg ~ a^{-3(1+w)}, t(N) = (1 / (c * H_end)) * (exp(c*N) - 1), c = 1.5*(1+w).
    """
    c = 1.5 * (1.0 + w_eff)
    dtau_br = ln_factor / (2.0 * mu_max_Ms)
    N_br = np.log(1.0 + c * H_end_Ms * dtau_br) / c
    return float(N_br), float(dtau_br)


def main():
    with open("w35_a5_background_summary.json") as f:
        bg_data = json.load(f)
    with open("w35_a5_preheating_summary.json") as f:
        ph_data = json.load(f)

    # 1. Instantaneous reheating baseline (check exact agreement with W34-A5 N_* = 55.74)
    inst = solve_N_star_for_reheating(N_reh=0.0, w_reh=0.0)
    w34 = starobinsky_obs(N_STAR_W34)
    print("=== Instantaneous Reheating Calibration Check ===")
    print(f"Exact k_*=0.05 Mpc^-1, N_reh=0: N_*={inst['N_star']:.3f}, n_s={inst['n_s']:.6f}, r={inst['r']:.6f}, T_inst={inst['T_reh_GeV']:.3e} GeV")
    print(f"W34-A5 benchmark (N_*=55.74):   N_*={w34['N_star']:.3f}, n_s={w34['n_s']:.6f}, r={w34['r']:.6f}")

    # Pure perturbative gravitational scalaron decay (for lower-bound T_reh comparison)
    M_s_eff_GeV = bg_data["sr_baseline_W34"]["M_s_eff_GeV"]
    Gamma_grav_GeV = (M_s_eff_GeV**3) / (192.0 * np.pi * M_P_GEV**2)
    T_reh_grav_GeV = (90.0 / (np.pi**2 * G_STAR_REH)) ** 0.25 * np.sqrt(Gamma_grav_GeV * M_P_GEV)
    rho_end_GeV4 = w34["rho_end_14_GeV"] ** 4
    rho_grav_GeV4 = (np.pi**2 * G_STAR_REH / 30.0) * T_reh_grav_GeV**4
    N_reh_grav = np.log(rho_end_GeV4 / rho_grav_GeV4) / 3.0  # w=0
    grav_case = solve_N_star_for_reheating(N_reh=N_reh_grav, w_reh=0.0)
    print(f"Gravitational decay only (w=0): N_reh={N_reh_grav:.2f}, T_reh={grav_case['T_reh_GeV']:.3e} GeV, N_*={grav_case['N_star']:.3f}, n_s={grav_case['n_s']:.6f}, r={grav_case['r']:.6f}")

    # 2. Evaluate each alpha/xi^2 in {1, 2, 5}
    rows = []
    full_out = {
        "instantaneous_exact": inst,
        "w34_baseline": w34,
        "grav_decay_baseline": grav_case,
        "benchmarks": [],
    }

    for bm, ph in zip(bg_data["benchmarks"], ph_data):
        ratio = bm["alpha_over_xi2"]
        w_eff = bm["w_eff_mean"]
        H_end_Ms = bm["H_end_over_Ms_eff"]
        M_s_GeV = bm["M_s_eff_GeV"]

        # Dominant channel: faster of Higgs broad resonance vs singlet self-resonance
        mu_h = ph["higgs_xiH0"]["mu_max_Ms_eff"]
        k_h = ph["higgs_xiH0"]["k_max_Ms_eff"]
        mu_phi = ph["singlet"]["mu_max_Ms_eff"]
        k_phi = ph["singlet"]["k_max_Ms_eff"]

        # Backreaction e-folds (using ln(rho_end/rho_vac) ~ 28 for broad resonance k_max ~ 30-100 M_s)
        N_br_h, _ = backreaction_efold(mu_h, H_end_Ms, w_eff, ln_factor=28.0)
        N_br_phi, _ = backreaction_efold(mu_phi, H_end_Ms, w_eff, ln_factor=26.0)
        N_br_dom = min(N_br_h, N_br_phi)
        dom_channel = "singlet_self_resonance" if N_br_phi < N_br_h else "higgs_portal_resonance"

        # Self-consistent reheating assuming rapid thermalization after backreaction (N_reh = N_br_dom)
        # Plus a moderate rescattering delay (+1.5 e-folds) to show bracket
        reh_fast = solve_N_star_for_reheating(N_reh=N_br_dom, w_reh=w_eff)
        reh_rescat = solve_N_star_for_reheating(N_reh=N_br_dom + 1.5, w_reh=w_eff)

        # Backreaction-capped Higgs variance <h^2>_br at N = N_br_h
        # rho_bg(N_br_h) = rho_end * exp(-3*(1+w_eff)*N_br_h)
        rho_br_GeV4 = (bm["rho_end_14_GeV"] ** 4) * np.exp(-3.0 * (1.0 + w_eff) * N_br_h)
        k_phys_br_GeV = (k_h / np.exp(N_br_h)) * M_s_GeV
        # Capped variance assuming O(0.5) energy transferred to Higgs modes at omega ~ k_phys_br
        var_h2_br_GeV2 = 0.5 * rho_br_GeV4 / (k_phys_br_GeV**2)
        sqrt_h2_br_GeV = np.sqrt(var_h2_br_GeV2)
        Lambda_I_SM = 1.0e10  # bare SM instability scale (GeV)

        # Preheating GW estimate (Dufaux et al. 2007 / Figueroa-Torrenti 2017 scaling):
        # Peak wavenumber at backreaction: k_p = k_dom / a_br
        k_dom = k_phi if dom_channel == "singlet_self_resonance" else k_h
        k_phys_dom_GeV = (k_dom / np.exp(N_br_dom)) * M_s_GeV
        rho_br_dom_GeV4 = (bm["rho_end_14_GeV"] ** 4) * np.exp(-3.0 * (1.0 + w_eff) * N_br_dom)
        H_br_dom_GeV = np.sqrt(rho_br_dom_GeV4 / (3.0 * M_P_GEV**2))
        # GW peak frequency today (Hz)
        f_peak_Hz = 4.0e10 * (k_phys_dom_GeV / (rho_br_dom_GeV4**0.25))
        # GW energy fraction at production: Omega_GW,br ~ 0.05 * (H_br / k_phys_br)^2
        # Redshift dilution to today: 1.67e-5 * (100 / g_*)^(1/3)
        omega_gw_br = 0.05 * (H_br_dom_GeV / k_phys_dom_GeV) ** 2
        omega_gw_0_h2 = 1.67e-5 * ((100.0 / G_STAR_REH) ** (1.0 / 3.0)) * omega_gw_br
        delta_N_eff = omega_gw_0_h2 / OMEGA_GW_PER_DNEFF

        # Shifts vs W34-A5 baseline
        dN_star = reh_fast["N_star"] - w34["N_star"]
        dn_s = reh_fast["n_s"] - w34["n_s"]
        dr = reh_fast["r"] - w34["r"]

        entry = {
            "alpha_over_xi2": ratio,
            "lambda_phi": bm["lambda_phi"],
            "w_eff_mean": w_eff,
            "mu_h_max_Ms": mu_h,
            "k_h_max_Ms": k_h,
            "mu_phi_max_Ms": mu_phi,
            "k_phi_max_Ms": k_phi,
            "N_br_higgs": N_br_h,
            "N_br_singlet": N_br_phi,
            "dominant_channel": dom_channel,
            "N_preheat_eff": N_br_dom,
            "reheating_fast": reh_fast,
            "reheating_plus_1p5_rescatter": reh_rescat,
            "delta_vs_W34_fast": {
                "dN_star": float(dN_star),
                "dn_s": float(dn_s),
                "dr": float(dr),
            },
            "higgs_variance_capped": {
                "sqrt_h2_br_GeV": float(sqrt_h2_br_GeV),
                "rho_br_14_GeV": float(rho_br_GeV4**0.25),
                "ratio_to_SM_Lambda_I_1e10": float(sqrt_h2_br_GeV / Lambda_I_SM),
                "bare_EW_vacuum_safe": bool(sqrt_h2_br_GeV < Lambda_I_SM),
            },
            "preheating_GW": {
                "k_phys_br_GeV": float(k_phys_dom_GeV),
                "H_br_GeV": float(H_br_dom_GeV),
                "f_peak_today_Hz": float(f_peak_Hz),
                "Omega_GW_br": float(omega_gw_br),
                "Omega_GW_0_h2": float(omega_gw_0_h2),
                "Delta_N_eff": float(delta_N_eff),
                "passes_Planck_0p28": bool(delta_N_eff < 0.28),
                "passes_CMBS4_0p03": bool(delta_N_eff < 0.03),
            },
        }
        full_out["benchmarks"].append(entry)

        rows.append({
            "alpha_over_xi2": ratio,
            "lambda_phi": f"{bm['lambda_phi']:.5f}",
            "w_eff_mean": f"{w_eff:.4f}",
            "mu_h_Ms": f"{mu_h:.4f}",
            "mu_phi_Ms": f"{mu_phi:.4f}",
            "N_br_higgs": f"{N_br_h:.3f}",
            "N_br_singlet": f"{N_br_phi:.3f}",
            "T_reh_fast_GeV": f"{reh_fast['T_reh_GeV']:.3e}",
            "N_star_fast": f"{reh_fast['N_star']:.3f}",
            "dN_star": f"{dN_star:+.3f}",
            "n_s_fast": f"{reh_fast['n_s']:.6f}",
            "dn_s": f"{dn_s:+.6f}",
            "r_fast": f"{reh_fast['r']:.6f}",
            "dr": f"{dr:+.6f}",
            "sqrt_h2_br_GeV": f"{sqrt_h2_br_GeV:.3e}",
            "f_GW_Hz": f"{f_peak_Hz:.3e}",
            "Omega_GW_0_h2": f"{omega_gw_0_h2:.3e}",
            "Delta_N_eff": f"{delta_N_eff:.3e}",
        })

        print(f"\n--- alpha/xi^2 = {ratio} (lam_phi={bm['lambda_phi']:.5f}, w_eff={w_eff:.4f}) ---")
        print(f"  N_br(higgs)={N_br_h:.3f}, N_br(singlet)={N_br_phi:.3f} -> dom={dom_channel} ({N_br_dom:.3f} e-folds)")
        print(f"  T_reh(fast)={reh_fast['T_reh_GeV']:.3e} GeV, N_*={reh_fast['N_star']:.3f} (dN_*={dN_star:+.3f})")
        print(f"  n_s={reh_fast['n_s']:.6f} (dn_s={dn_s:+.6f}), r={reh_fast['r']:.6f} (dr={dr:+.6f})")
        print(f"  T_reh(+1.5 rescat)={reh_rescat['T_reh_GeV']:.3e} GeV, N_*={reh_rescat['N_star']:.3f}")
        print(f"  Capped sqrt(<h^2>)_br={sqrt_h2_br_GeV:.3e} GeV ({sqrt_h2_br_GeV/Lambda_I_SM:.2e} x Lambda_I)")
        print(f"  GW: f_peak={f_peak_Hz:.2e} Hz, Omega_GW h^2={omega_gw_0_h2:.2e}, Delta N_eff={delta_N_eff:.2e}")

    with open("w35_a5_reheating_summary.json", "w") as f:
        json.dump(full_out, f, indent=2)

    with open("w35_a5_summary_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved w35_a5_reheating_summary.json and w35_a5_summary_table.csv")


if __name__ == "__main__":
    main()
