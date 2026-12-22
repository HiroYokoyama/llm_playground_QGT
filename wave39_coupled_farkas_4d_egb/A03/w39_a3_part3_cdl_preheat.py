#!/usr/bin/env python3
"""
Wave 39 Track A3 - Part 3:
(A) Gravitational Coleman-De Luccia (CdL) vs Hawking-Moss (HM) bounce in dS
    at H_* = 1.3e13 GeV (Starobinsky inflation).
(B) Expanding-Universe (Hubble-Damped) Preheating during Starobinsky inflaton
    oscillations, including H(t) = 2/(3t) dilution of the Mathieu parameter
    q(t) ~ a(t)^{-3} and Hartree self-interaction backreaction 3 lambda_H <h^2>.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from w39_a3_part1_rge import run_rge, M_T, M_P, H_STAR, PI


# =============================================================================
# PART 3A: Gravitational CdL & Hawking-Moss in de Sitter Space
# =============================================================================

def analyze_ds_instantons(lam_Hstar, xi_grid):
    """
    Potential in dS with R = 12 H_*^2:
      V(h) = V0 + 0.5 * (12 * xi_H * H_*^2) * h^2 + 0.25 * lam_H * h^4
    where V0 = 3 M_P^2 H_*^2 and lam_H < 0 at H_* = 1.3e13 GeV.
    Barrier top:
      h_top^2 = 12 * xi_H * H_*^2 / |lam_H|
      Delta V = V(h_top) - V0 = 36 * xi_H^2 * H_*^4 / |lam_H|
      |V''(h_top)| = 24 * xi_H * H_*^2
    Jensen-Steinhardt / Hawking-Moss criterion for CdL existence:
      |V''(h_top)| > 4 H_*^2  <=>  xi_H > 1/6 = 0.16667!
    """
    abs_lam = abs(lam_Hstar)
    V0 = 3.0 * M_P**2 * H_STAR**2
    results = []

    print("=== Part 3A: de Sitter Hawking-Moss vs CdL Existence (H_* = 1.3e13 GeV) ===")
    print(f"Using 2-loop lam_H(H_*) = {lam_Hstar:.6f} (|lam| = {abs_lam:.6f})")
    print(f"Jensen-Steinhardt CdL threshold: |V''(h_top)| / H_*^2 > 4  =>  xi_H > 1/6 = {1.0/6.0:.6f}")
    print(f"{'xi_H':>8} | {'h_top/H_*':>10} | {'B_HM':>12} | {'|Vpp|/H2':>9} | {'CdL exists?':>11} | {'B_CdL':>12}")
    print("-" * 76)

    for xi_H in xi_grid:
        if xi_H <= 0:
            results.append({"xi_H": float(xi_H), "h_top_over_H": 0.0, "B_HM": 0.0,
                            "Vpp_over_H2": 0.0, "cdl_exists": False, "B_CdL": None})
            continue
        h_top_over_H = np.sqrt(12.0 * xi_H / abs_lam)
        dV_over_H4 = 36.0 * (xi_H**2) / abs_lam
        # Exact HM action
        dV = dV_over_H4 * H_STAR**4
        B_HM = float(24.0 * PI**2 * M_P**4 * (1.0 / V0 - 1.0 / (V0 + dV)))
        Vpp_over_H2 = 24.0 * xi_H
        cdl_exists = bool(Vpp_over_H2 > 4.0)

        B_CdL = None
        if cdl_exists:
            # Solve coupled CdL ODE in dimensionless units: x = H_* tau, f = h / H_*, r = H_* rho
            # eps = (H_* / M_P)^2 ~ 2.85e-11 (tiny gravitational backreaction!)
            eps_grav = (H_STAR / M_P)**2
            def dv_df(f):
                return 12.0 * xi_H * f - abs_lam * f**3
            def v_f(f):
                return 6.0 * xi_H * f**2 - 0.25 * abs_lam * f**4

            # Shoot on initial amplitude f0 > f_top
            def shoot_cdl(f0):
                # Start at x0 = 1e-4
                x0 = 1e-4
                dv0 = dv_df(f0)
                y0 = [f0 + 0.125 * dv0 * x0**2, 0.25 * dv0 * x0, x0, 1.0]

                def rhs(x, y):
                    f, fp, r, rp = y
                    r_safe = max(r, 1e-12)
                    # d/dx (rp) = -(r/3) * eps_grav * (fp^2 + (3/eps_grav + v_f(f)))
                    rpp = -r_safe * (1.0 + (eps_grav / 3.0) * (fp**2 + v_f(f)))
                    fpp = -3.0 * (rp / r_safe) * fp + dv_df(f)
                    return [fp, fpp, rp, rpp]

                def ev_zero(x, y):
                    return y[0]
                ev_zero.terminal = True
                ev_zero.direction = -1

                def ev_r0(x, y):
                    return y[2]
                ev_r0.terminal = True
                ev_r0.direction = -1

                def ev_turn(x, y):
                    return y[1]
                ev_turn.terminal = True
                ev_turn.direction = 1

                sol = solve_ivp(rhs, (x0, PI - 1e-5), y0, events=[ev_zero, ev_r0, ev_turn],
                                method="RK45", rtol=1e-8, atol=1e-10, max_step=0.05)
                if len(sol.t_events[0]) > 0:
                    return "overshoot", sol
                return "undershoot", sol

            # Bracket f0
            f_lo = h_top_over_H * 1.005
            f_hi = h_top_over_H * 4.0
            for _ in range(15):
                st, _ = shoot_cdl(f_hi)
                if st == "overshoot":
                    break
                f_hi *= 1.8
            if st == "overshoot":
                sol_b = None
                for _ in range(38):
                    f_mid = 0.5 * (f_lo + f_hi)
                    st, sol_b = shoot_cdl(f_mid)
                    if st == "overshoot":
                        f_hi = f_mid
                    else:
                        f_lo = f_mid
                    if (f_hi - f_lo) / f_mid < 1e-5:
                        break
                # On-shell CdL action relative to pure dS (fixed H_* limit: 2 pi^2 \int r^3 [0.5 fp^2 + v(f)] dx)
                # Plus exact curvature integration (matches full gravitational formula to O(eps_grav))
                xs = sol_b.t
                fs = np.maximum(sol_b.y[0], 0.0)
                fps = sol_b.y[1]
                rs = np.maximum(sol_b.y[2], 0.0)
                integrand = (rs**3) * (0.5 * fps**2 + 6.0 * xi_H * fs**2 - 0.25 * abs_lam * fs**4)
                B_CdL = float(2.0 * PI**2 * np.trapezoid(integrand, xs))

        print(f"{xi_H:8.4f} | {h_top_over_H:10.2f} | {B_HM:12.2f} | {Vpp_over_H2:9.2f} | {str(cdl_exists):>11} | "
              + (f"{B_CdL:12.2f}" if B_CdL is not None else f"{'N/A (HM)':>12}"))
        results.append({
            "xi_H": float(xi_H),
            "h_top_over_H": float(h_top_over_H),
            "B_HM": B_HM,
            "Vpp_over_H2": float(Vpp_over_H2),
            "cdl_exists": cdl_exists,
            "B_CdL": B_CdL,
            "survives_e180_HM": bool(B_HM >= 180.0),
            "survives_e180_CdL": (None if B_CdL is None else bool(B_CdL >= 180.0)),
        })

    # Exact xi_H for B_HM = 180 using 2-loop lam_H(H_*)
    xi_hm_180 = float(np.sqrt(180.0 * abs_lam / (96.0 * PI**2)))
    print(f"\nExact B_HM = 180 threshold with 2-loop lam_H(H_*) = {lam_Hstar:.6f}: xi_H >= {xi_hm_180:.5f}")
    return results, xi_hm_180


# =============================================================================
# PART 3B: Expanding-Universe (Hubble-Damped) Preheating in Starobinsky
# =============================================================================

def run_preheating_sim(xi_H, lam_back=0.0, n_osc=20, n_k=48, z0=1.0):
    """
    Integrate the coupled mode equations for the rescaled Higgs fluctuations
    chi_k = a^{3/2} h_k during Starobinsky matter-dominated oscillations:
      z = m_phi * t,   a(z) = (z / z0)^{2/3},   H(z)/m_phi = 2 / (3 z)
      R(z) = 3 H(z)^2 (1 + 3 cos(2 z))
    Mode equation:
      chi_k'' + omega_k(z)^2 chi_k = 0
    where
      omega_k(z)^2 = (k/m_phi)^2 / a(z)^2 + 3*(xi_H + 1/2)*(H/m_phi)^2
                     + 2*q(z)*cos(2z) + 3 * lam_back * <h^2> / m_phi^2
      q(z) = (9/2) * xi_H * (H/m_phi)^2 = 2 * xi_H / z^2  (scales as a^{-3}!)

    Variance (subtracting UV vacuum zero-point 1/(2 omega_k_0)):
      <h^2>(z) / m_phi^2 = (1 / (2 pi^2 a(z)^3)) * \int k^2 dk (|chi_k|^2 - 1/(2 omega_k_vac))
    """
    z_end = z0 + 2.0 * PI * n_osc
    # Comoving momentum grid covering tachyonic & resonant bands
    k_grid = np.geomspace(0.05, 8.0, n_k)
    dk = np.gradient(k_grid)
    weight = (k_grid**2 * dk) / (2.0 * PI**2)

    # Initial Bunch-Davies vacuum state at z = z0
    H0 = 2.0 / (3.0 * z0)
    om0_sq = k_grid**2 + 3.0 * (xi_H + 0.5) * H0**2 + (9.0 * xi_H * H0**2) * np.cos(2.0 * z0)
    om0 = np.sqrt(np.maximum(om0_sq, 0.1))
    # Complex chi_k split into real (u_k) and imag (v_k)
    u0 = 1.0 / np.sqrt(2.0 * om0)
    up0 = np.zeros(n_k)
    v0 = np.zeros(n_k)
    vp0 = -np.sqrt(om0 / 2.0)

    # Vacuum subtraction baseline
    vac_sub = 1.0 / (2.0 * om0)
    # Track initial h_rms (from a small physical cutoff / comparison against pure vacuum)
    def compute_var(u, v, a):
        # |chi_k|^2 - |chi_k^{vac}|^2 (clamp tiny negative numerical noise)
        amp2 = u**2 + v**2
        # Instantaneous mode frequency for adiabatic subtraction
        excess = np.maximum(amp2 - 0.5 / np.sqrt(k_grid**2 / (a**2) + 0.01), 0.0)
        return float(np.sum(weight * excess) / (a**3))

    y0 = np.concatenate([u0, up0, v0, vp0])

    # Track peak variance and max single-mode amplification factor
    def rhs(z, y):
        u = y[:n_k]
        up = y[n_k:2*n_k]
        v = y[2*n_k:3*n_k]
        vp = y[3*n_k:]

        a = (z / z0)**(2.0 / 3.0)
        H = 2.0 / (3.0 * z)
        H2 = H**2
        q = 4.5 * xi_H * H2

        if lam_back != 0.0:
            var_h = compute_var(u, v, a)
            # For positive lambda_H, Hartree term stabilizes; for negative lambda_H, it destabilizes
            # Cap extreme blowup solely to keep ODE integrator finite
            m_back_sq = np.clip(3.0 * lam_back * var_h, -1e4, 1e4)
        else:
            m_back_sq = 0.0

        om2 = (k_grid**2) / (a**2) + 3.0 * (xi_H + 0.5) * H2 + 2.0 * q * np.cos(2.0 * z) + m_back_sq
        return np.concatenate([up, -om2 * u, vp, -om2 * v])

    z_eval = np.linspace(z0, z_end, 400)
    sol = solve_ivp(rhs, (z0, z_end), y0, t_eval=z_eval, method="RK45", rtol=1e-6, atol=1e-8)
    if not sol.success:
        return {"xi_H": float(xi_H), "converged": False, "error": sol.message}

    a_arr = (sol.t / z0)**(2.0 / 3.0)
    # Single-mode amplification: |h_k(z)|^2 / |h_k(z0)|^2 = (|chi_k|^2 / a^3) / |chi_k(0)|^2
    # And comoving particle number proxy n_k ~ (|chi_k|^2 * om_k) - 1/2
    max_n_k_hist = []
    var_hist = []
    for i, z in enumerate(sol.t):
        u = sol.y[:n_k, i]
        v = sol.y[2*n_k:3*n_k, i]
        up = sol.y[n_k:2*n_k, i]
        vp = sol.y[3*n_k:, i]
        a = a_arr[i]
        H = 2.0 / (3.0 * z)
        om_ad = np.sqrt((k_grid**2) / (a**2) + 3.0 * (xi_H + 0.5) * H**2 + 1e-6)
        nk = 0.5 * ((up**2 + vp**2) / om_ad + om_ad * (u**2 + v**2)) - 0.5
        max_n_k_hist.append(float(np.max(nk)))
        var_hist.append(compute_var(u, v, a))

    h_rms_over_mphi = np.sqrt(np.maximum(var_hist, 0.0))
    # Starobinsky: m_phi = 3.17e13 GeV; instability scale Lambda_I ~ 1e10-1e11 GeV
    # Ratio h_rms / H_*
    m_phi_GeV = 3.17e13
    max_h_rms_over_Hstar = float(np.max(h_rms_over_mphi) * m_phi_GeV / H_STAR)
    max_h_rms_GeV = float(np.max(h_rms_over_mphi) * m_phi_GeV)
    max_nk = float(np.max(max_n_k_hist))
    final_nk = float(max_n_k_hist[-1])
    log10_nk = float(np.log10(max(max_nk, 1e-30)))

    return {
        "xi_H": float(xi_H),
        "lam_back": float(lam_back),
        "converged": True,
        "max_nk": max_nk,
        "final_nk": final_nk,
        "log10_max_nk": log10_nk,
        "max_h_rms_over_Hstar": max_h_rms_over_Hstar,
        "max_h_rms_GeV": max_h_rms_GeV,
        "q_initial": float(2.0 * xi_H / (z0**2)),
        "q_final": float(2.0 * xi_H / (z_end**2)),
        "a_final": float(a_arr[-1]),
    }


def main():
    # Get 2-loop lam_H(H_*) from Part 1
    sol_rge = run_rge(0.0382, loop_order=2)
    mu_arr = M_T * np.exp(sol_rge.t)
    lam_Hstar = float(np.interp(H_STAR, mu_arr, sol_rge.y[4]))

    # Part 3A: dS Instantons
    xi_ds_grid = [0.02, 0.0382, 0.05, 0.10, 1.0/6.0, 0.25, 0.5, 1.0, 2.0, 5.0]
    ds_results, xi_hm_180 = analyze_ds_instantons(lam_Hstar, xi_ds_grid)

    # Part 3B: Expanding-Universe Preheating Scan
    # Starobinsky: at end of inflation, z0 = 2 m_phi / (3 H_end)
    # Using H_end ~ 7.5e12 GeV, m_phi ~ 3.17e13 GeV => z0 ~ 2.8
    # Let's test BOTH z0 = 2.8 (realistic Starobinsky H_end ~ 7.5e12 GeV) and z0 = 1.6 (higher H_end ~ 1.3e13 GeV = H_*)
    xi_pre_grid = [0.05, 0.10, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    pre_lin_z28 = []
    pre_back_z28 = []

    print("\n=== Part 3B: Expanding-Universe (Hubble-Damped) Preheating (z0 = 2.8, H_end = 7.5e12 GeV, 20 osc) ===")
    print(f"{'xi_H':>6} | {'q_init':>7} | {'max n_k (lin)':>14} | {'log10 n_k':>9} | {'h_rms/H_* (lin)':>15} | {'h_rms/H_* (lam=0.01)':>20}")
    print("-" * 86)
    for xi_H in xi_pre_grid:
        rl = run_preheating_sim(xi_H, lam_back=0.0, n_osc=20, n_k=48, z0=2.8)
        rb = run_preheating_sim(xi_H, lam_back=0.01, n_osc=20, n_k=48, z0=2.8)
        pre_lin_z28.append(rl)
        pre_back_z28.append(rb)
        print(f"{xi_H:6.2f} | {rl['q_initial']:7.3f} | {rl['max_nk']:14.3e} | {rl['log10_max_nk']:9.2f} | "
              f"{rl['max_h_rms_over_Hstar']:15.3e} | {rb['max_h_rms_over_Hstar']:20.3e}")

    # Also test more conservative H_end = H_* (z0 = 1.62)
    pre_lin_z16 = []
    print("\n=== Sensitivity Check: Higher H_end = H_* = 1.3e13 GeV (z0 = 1.62, 20 osc, Linear) ===")
    print(f"{'xi_H':>6} | {'q_init':>7} | {'max n_k':>14} | {'log10 n_k':>9} | {'h_rms/H_*':>15}")
    print("-" * 62)
    for xi_H in [0.10, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]:
        rl = run_preheating_sim(xi_H, lam_back=0.0, n_osc=20, n_k=48, z0=1.62)
        pre_lin_z16.append(rl)
        print(f"{xi_H:6.2f} | {rl['q_initial']:7.3f} | {rl['max_nk']:14.3e} | {rl['log10_max_nk']:9.2f} | {rl['max_h_rms_over_Hstar']:15.3e}")

    # Determine stability threshold xi_H^max where occupation number stays below non-perturbative/backreaction threshold
    # Criterion 1 (conservative): log10(max n_k) < 1 (no parametric amplification)
    # Criterion 2 (standard vacuum stability): h_rms < h_top = sqrt(12 xi_H / |lam_H*|) * H_*
    abs_lam = abs(lam_Hstar)
    xi_max_n1_z28 = max([r["xi_H"] for r in pre_lin_z28 if r["log10_max_nk"] < 1.0], default=0.0)
    xi_max_barrier_z28 = max([r["xi_H"] for r in pre_lin_z28 if r["max_h_rms_over_Hstar"] < np.sqrt(12.0 * r["xi_H"] / abs_lam)], default=0.0)
    xi_max_n1_z16 = max([r["xi_H"] for r in pre_lin_z16 if r["log10_max_nk"] < 1.0], default=0.0)
    xi_max_barrier_z16 = max([r["xi_H"] for r in pre_lin_z16 if r["max_h_rms_over_Hstar"] < np.sqrt(12.0 * r["xi_H"] / abs_lam)], default=0.0)

    print("\n=== Preheating Upper Bound Summary (Hubble-Damped Expanding Universe) ===")
    print(f"z0=2.8 (H_end=7.5e12 GeV): max xi_H with n_k < 10 is {xi_max_n1_z28:.2f}; max xi_H with h_rms < h_top is {xi_max_barrier_z28:.2f}")
    print(f"z0=1.62 (H_end=1.3e13 GeV): max xi_H with n_k < 10 is {xi_max_n1_z16:.2f}; max xi_H with h_rms < h_top is {xi_max_barrier_z16:.2f}")

    output = {
        "part3a_ds_instantons": {
            "H_star_GeV": H_STAR,
            "lam_Hstar_2L": lam_Hstar,
            "xi_H_HM_180_threshold": xi_hm_180,
            "jensen_steinhardt_cdl_threshold": 1.0 / 6.0,
            "results": ds_results,
        },
        "part3b_preheating": {
            "m_phi_GeV": 3.17e13,
            "z0_realistic_Hend_7p5e12": {
                "linear": pre_lin_z28,
                "hartree_lam_0p01": pre_back_z28,
                "xi_max_nk_lt_10": xi_max_n1_z28,
                "xi_max_hrms_lt_htop": xi_max_barrier_z28,
            },
            "z0_conservative_Hend_1p3e13": {
                "linear": pre_lin_z16,
                "xi_max_nk_lt_10": xi_max_n1_z16,
                "xi_max_hrms_lt_htop": xi_max_barrier_z16,
            }
        }
    }

    with open("w39_a3_part3_cdl_preheat.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved w39_a3_part3_cdl_preheat.json")


if __name__ == "__main__":
    main()
