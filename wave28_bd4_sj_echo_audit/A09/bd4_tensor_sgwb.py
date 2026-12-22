#!/usr/bin/env python3
"""
Wave 28 Track A9 — Observable 3: Non-Local BD4 Tensor Tilt & High-Frequency SGWB Cutoff
Evaluates causal-set non-local d'Alembertian (Belenchia, Benincasa & Liberati 2015, JHEP 03 (2015) 036)
modifications to Starobinsky R^2 inflation:
  - Tensor-to-scalar ratio r, tensor tilt n_T, fractional correction delta_P_T / P_T
  - High-frequency SGWB spectrum Omega_GW(f) h^2 vs LISA, ET, CMB-S4/LiteBIRD, and resonant cavities
  - UV cutoff frequency f_UV today for ell_k = ell_P vs ell_smear = 10^2 - 10^5 ell_P
"""
import json
import math
import csv

# Physical constants (GeV / SI)
M_PL_RED_GEV = 2.43536e18          # reduced Planck mass sqrt(hbar c / 8 pi G)
M_P_FULL_GEV = 1.22091e19          # full Planck mass sqrt(hbar c / G)
ELL_P_M = 1.616255e-35             # Planck length in meters
ELL_P_GEV_INV = 1.0 / M_P_FULL_GEV # 8.1906e-20 GeV^-1
A_S = 2.10e-9                      # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1
OMEGA_R_H2 = 4.183e-5              # radiation density today
GEV_TO_HZ = 2.417989e23            # 1 GeV / h = 2.418e23 Hz (frequency = E / (2 pi hbar))
T_0_GEV = 2.7255 * 8.617333e-14    # 2.3486e-13 GeV

# Starobinsky R^2 inflation baseline at N_* = 55 (also check 50, 60)
def starobinsky_params(N_star=55.0):
    n_s = 1.0 - 2.0 / N_star
    r = 12.0 / (N_star**2)
    n_T = -r / 8.0
    # H_inf = pi * M_Pl_red * sqrt(r * A_s / 2)
    H_inf_gev = math.pi * M_PL_RED_GEV * math.sqrt(r * A_S / 2.0)
    # Slow-roll epsilon = r / 16
    eps = r / 16.0
    # End of inflation Hubble scale (approx factor ~0.4-0.6 of H_* for Starobinsky)
    H_end_gev = 0.5 * H_inf_gev
    return {
        "N_star": N_star,
        "n_s": n_s,
        "r": r,
        "n_T": n_T,
        "epsilon": eps,
        "H_inf_GeV": H_inf_gev,
        "H_inf_over_MPl_red": H_inf_gev / M_PL_RED_GEV,
        "H_inf_over_MP_full": H_inf_gev / M_P_FULL_GEV,
        "H_end_GeV": H_end_gev,
    }


def redshift_factor_a_end_over_a0(H_end_gev, T_reh_gev=None):
    """
    Instantaneous reheating (standard upper bound on f_UV):
      rho_end = 3 M_Pl_red^2 H_end^2 = (pi^2/30) g_* T_reh^4
      a_end / a_0 = (g_{s0} / g_{s*})^{1/3} * (T_0 / T_reh)
    For Starobinsky R^2 with scalaron decay, T_reh ~ 3e9 GeV (delayed reheating).
    We compute BOTH instantaneous reheating (max f_UV) and Starobinsky T_reh ~ 3e9 GeV.
    """
    g_star = 106.75
    g_s0 = 3.91
    if T_reh_gev is None:
        rho_end = 3.0 * M_PL_RED_GEV**2 * H_end_gev**2
        T_reh_gev = (30.0 * rho_end / (math.pi**2 * g_star))**0.25
        a_ratio = (g_s0 / g_star)**(1.0 / 3.0) * (T_0_GEV / T_reh_gev)
    else:
        # Matter-dominated reheating phase (w=0) from rho_end to rho_reh:
        # a_end / a_reh = (rho_reh / rho_end)^{1/3}
        rho_end = 3.0 * M_PL_RED_GEV**2 * H_end_gev**2
        rho_reh = (math.pi**2 / 30.0) * g_star * T_reh_gev**4
        a_end_a_reh = (rho_reh / rho_end)**(1.0 / 3.0)
        a_reh_a0 = (g_s0 / g_star)**(1.0 / 3.0) * (T_0_GEV / T_reh_gev)
        a_ratio = a_end_a_reh * a_reh_a0
    return a_ratio, T_reh_gev


def main():
    st = starobinsky_params(55.0)
    print("=== Starobinsky R^2 Baseline (N_* = 55) ===")
    for k, v in st.items():
        print(f"  {k:22s} = {v:.6e}" if isinstance(v, float) and (v < 0.01 or v > 100) else f"  {k:22s} = {v:.6f}")

    # Reheating redshift factors
    a_inst, T_inst = redshift_factor_a_end_over_a0(st["H_end_GeV"], T_reh_gev=None)
    a_st, T_st = redshift_factor_a_end_over_a0(st["H_end_GeV"], T_reh_gev=3.1e9)
    print(f"\nInstantaneous reheating: T_reh = {T_inst:.2e} GeV, a_end/a_0 = {a_inst:.3e}")
    print(f"Starobinsky reheating:   T_reh = {T_st:.2e} GeV, a_end/a_0 = {a_st:.3e}")

    # Horizon frequency at end of inflation (redshifted to today):
    f_end_inst_hz = st["H_end_GeV"] * GEV_TO_HZ * a_inst
    f_end_st_hz = st["H_end_GeV"] * GEV_TO_HZ * a_st
    print(f"f_end (horizon at end of inflation): inst={f_end_inst_hz:.2e} Hz, Starobinsky={f_end_st_hz:.2e} Hz")

    # Sweep non-locality scale ell_k / ell_P
    ell_ratios = [1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6]
    rows = []
    print("\n=== Causal-Set Non-Local BD4 Scale Sweep ===")
    for ratio in ell_ratios:
        ell_k_gev_inv = ratio * ELL_P_GEV_INV
        M_k_gev = 1.0 / ell_k_gev_inv  # energy scale 1/ell_k
        x = st["H_inf_GeV"] * ell_k_gev_inv
        x2 = x**2
        # Leading non-local BD4 modification to tensor power spectrum at horizon exit:
        # delta P_T / P_T ~ c_1 * (H_inf * ell_k)^2 * ln(1 / (H_inf * ell_k)^2)  (with c_1 ~ O(1))
        ln_term = math.log(1.0 / x2) if x2 < 1.0 else 0.0
        frac_dPT_quad = x2                          # pure (H ell_k)^2
        frac_dPT_log = x2 * abs(ln_term)            # BD4 log-enhanced O((H ell_k)^2 ln(1/(H ell_k)^2))
        delta_nT_est = 2.0 * st["epsilon"] * frac_dPT_log  # scale dependence via dH/dN = -eps H
        delta_r_est = st["r"] * frac_dPT_log

        # UV cutoff frequency for mode p = 1/ell_k at end of inflation (today)
        f_UV_inst_hz = M_k_gev * GEV_TO_HZ * a_inst
        f_UV_st_hz = M_k_gev * GEV_TO_HZ * a_st

        # Check EFT validity: H_inf * ell_k < 1
        eft_valid = x < 1.0

        row = {
            "ell_k_over_ell_P": ratio,
            "M_k_GeV": M_k_gev,
            "H_inf_times_ell_k": x,
            "frac_dPT_quad": frac_dPT_quad,
            "frac_dPT_BD4_log": frac_dPT_log,
            "delta_r_abs": delta_r_est,
            "delta_nT_abs": delta_nT_est,
            "f_UV_inst_Hz": f_UV_inst_hz,
            "f_UV_Starobinsky_Hz": f_UV_st_hz,
            "EFT_valid": eft_valid,
        }
        rows.append(row)
        print(
            f"ell_k={ratio:7.0e} ell_P | M_k={M_k_gev:.2e} GeV | H*ell_k={x:.2e} | "
            f"(H*ell_k)^2={frac_dPT_quad:.2e} | BD4 log={frac_dPT_log:.2e} | "
            f"dn_T={delta_nT_est:.2e} | f_UV(inst)={f_UV_inst_hz:.2e} Hz | f_UV(R2)={f_UV_st_hz:.2e} Hz"
        )

    # SGWB energy density Omega_GW(f) h^2 for Starobinsky R^2 across bands
    # Standard formula for modes re-entering during radiation domination:
    # Omega_GW(f) h^2 ~ (Omega_r h^2 / 24) * (g_s0/g_*)^(1/3) * P_T(f)
    # where P_T(f) = r * A_s * (f / f_CMB)^n_T
    f_CMB = 0.05 / (3.08567758e22 / 2.99792458e8)  # 0.05 Mpc^-1 in Hz ~ 7.73e-17 Hz
    g_ratio = (3.91 / 106.75)**(1.0 / 3.0)
    prefac = (OMEGA_R_H2 / 24.0) * g_ratio  # ~ 5.8e-7

    bands = [
        ("CMB (LiteBIRD / CMB-S4)", 7.7e-17, 1e-16, "sigma(r) ~ 1e-3 (LiteBIRD) to 5e-4 (CMB-S4)"),
        ("PTA (NANOGrav / SKA)", 1e-8, 1e-10, "SKA ~ 1e-10 (stochastic background)"),
        ("LISA (2035+)", 3e-3, 1e-13, "LISA peak Omega_GW h^2 ~ 1e-13"),
        ("Einstein Telescope (2035+)", 100.0, 1e-12, "ET peak Omega_GW h^2 ~ 1e-12"),
        ("Resonant cavities (MHz-GHz)", 1e8, 1e-12, "Optimistic projected strain h_c ~ 1e-30 => Omega h^2 ~ 1e-12 to 1e-4"),
    ]
    sgwb_rows = []
    print("\n=== Starobinsky R^2 SGWB Omega_GW(f) h^2 vs Detector Sensitivities ===")
    for name, f_hz, sens, note in bands:
        P_T = st["r"] * A_S * (f_hz / f_CMB)**st["n_T"]
        om_gw_h2 = prefac * P_T
        snr_margin = om_gw_h2 / sens
        # Note: resonant cavities and ET are way above Starobinsky floor ~ 1e-16!
        sgwb_rows.append({
            "band": name,
            "freq_Hz": f_hz,
            "Omega_GW_h2_Starobinsky": om_gw_h2,
            "detector_sens_Omega_h2": sens,
            "ratio_signal_to_sens": snr_margin,
            "note": note,
        })
        print(f"  {name:28s} | f={f_hz:8.1e} Hz | Omega_GW h^2={om_gw_h2:.2e} | sens={sens:.1e} | ratio={snr_margin:.2e}")

    out_dir = "/working_dir/c_2f4c7ac2c98493b2"
    with open(f"{out_dir}/bd4_tensor_sgwb_results.json", "w") as f:
        json.dump({
            "starobinsky_baseline": st,
            "reheating": {
                "T_reh_inst_GeV": T_inst, "a_end_over_a0_inst": a_inst, "f_end_inst_Hz": f_end_inst_hz,
                "T_reh_Starobinsky_GeV": T_st, "a_end_over_a0_Starobinsky": a_st, "f_end_Starobinsky_Hz": f_end_st_hz,
            },
            "bd4_scale_sweep": rows,
            "sgwb_bands": sgwb_rows,
        }, f, indent=2)

    with open(f"{out_dir}/bd4_scale_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved JSON and CSV to {out_dir}/bd4_tensor_sgwb_*")


if __name__ == "__main__":
    main()
