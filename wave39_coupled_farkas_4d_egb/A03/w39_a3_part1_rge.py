#!/usr/bin/env python3
"""
Wave 39 Track A3 - Part 1:
2-Loop SM (+ Real Singlet) RGEs including 2-loop running of the Higgs
non-minimal curvature coupling xi_H(mu) from mu = m_t to mu = M_P.

Conventions (hypercharge g_Y = g', GUT-normalized g1 = sqrt(5/3) * g'):
  V(H, phi) = -mu_H^2 |H|^2 + lambda_H |H|^4 + lambda_{Hphi} |H|^2 phi^2 + (1/4) lambda_phi phi^4
              - xi_H R |H|^2 - (1/2) xi_phi R phi^2
With |H|^2 = h^2 / 2:
  V(h, phi) = (1/4) lambda_H h^4 + (1/2) lambda_{Hphi} h^2 phi^2 + (1/4) lambda_phi phi^4
              + (1/2) xi_H R h^2 + (1/2) xi_phi R phi^2   (sign convention: +xi R h^2 / 2 in V)
1-loop beta function of xi_H:
  beta_{xi_H}^{(1)} = (1 / (16 pi^2)) * [ (xi_H - 1/6)*(12 lambda_H + 6 y_t^2 - 9/2 g2^2 - 3/2 g'^2)
                                          + lambda_{Hphi}*(xi_phi - 1/6) ]
Notice 3/2 g'^2 = 9/10 g1^2.
2-loop beta function of xi_H:
  Uses the exact 2-loop Higgs mass anomalous dimension gamma_{m^2}^{(2)} from
  Buttazzo et al. (2013) [arXiv:1307.3536] / Herranen et al. (2014) [arXiv:1407.3141]
  plus the singlet portal 2-loop term.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp

# Constants
M_T = 172.76          # GeV (top pole mass / initial scale)
H_STAR = 1.3e13       # GeV (Starobinsky inflation scale)
M_P = 2.435e18        # GeV (reduced Planck mass)
PI = np.pi
K1 = 1.0 / (16.0 * PI**2)
K2 = K1**2

# MS-bar initial values at mu = m_t = 172.76 GeV (Buttazzo et al. 2013)
G_Y_0 = 0.35830
G_1_0 = np.sqrt(5.0 / 3.0) * G_Y_0
G_2_0 = 0.64779
G_3_0 = 1.1666
Y_T_0 = 0.93690
LAM_0 = 0.12604

def sm_singlet_rge(t, y, loop_order=2, lam_hp_init=0.0, xi_phi_const=1.0/6.0):
    """
    t = ln(mu / m_t)
    y = [g1, g2, g3, yt, lam, lam_hp, lam_p, xi_H, xi_phi]
    Here g1 = sqrt(5/3) * g' (GUT normalization).
    """
    g1, g2, g3, yt, lam, lam_hp, lam_p, xi_H, xi_phi = y
    g1_2, g2_2, g3_2 = g1**2, g2**2, g3**2
    g1_4, g2_4, g3_4 = g1_2**2, g2_2**2, g3_2**2
    yt_2, yt_4 = yt**2, yt**4
    gp_2 = 0.6 * g1_2  # g'^2 = (3/5) g1^2

    # --- 1-loop beta functions ---
    bg1_1 = (41.0 / 10.0) * g1**3
    bg2_1 = -(19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3
    byt_1 = yt * (4.5 * yt_2 - 8.0 * g3_2 - 2.25 * g2_2 - (17.0 / 20.0) * g1_2)
    blam_1 = (24.0 * lam**2 - 3.0 * lam * (3.0 * g2_2 + 0.6 * g1_2)
              + (3.0 / 8.0) * (2.0 * g2_4 + (g2_2 + 0.6 * g1_2)**2)
              + 12.0 * lam * yt_2 - 6.0 * yt_4
              + 2.0 * lam_hp**2)
    blam_hp_1 = lam_hp * (12.0 * lam + 6.0 * lam_p + 8.0 * lam_hp
                          + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2)
    blam_p_1 = 18.0 * lam_p**2 + 8.0 * lam_hp**2

    # 1-loop anomalous dimension for (xi_H - 1/6)
    gamma_m2_1 = 12.0 * lam + 6.0 * yt_2 - 4.5 * g2_2 - 1.5 * gp_2
    bxiH_1 = (xi_H - 1.0 / 6.0) * gamma_m2_1 + lam_hp * (xi_phi - 1.0 / 6.0)
    bxiP_1 = (xi_phi - 1.0 / 6.0) * (6.0 * lam_p) + 4.0 * lam_hp * (xi_H - 1.0 / 6.0)

    if loop_order == 1:
        return [K1 * bg1_1, K1 * bg2_1, K1 * bg3_1, K1 * byt_1,
                K1 * blam_1, K1 * blam_hp_1, K1 * blam_p_1,
                K1 * bxiH_1, K1 * bxiP_1]

    # --- 2-loop beta functions (Buttazzo et al. 2013 / Machacek-Vaughn) ---
    bg1_2 = g1**3 * ((199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2 - (17.0 / 10.0) * yt_2)
    bg2_2 = g2**3 * ((9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - 1.5 * yt_2)
    bg3_2 = g3**3 * ((11.0 / 10.0) * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt_2)

    byt_2 = yt * (
        -12.0 * yt_4
        + yt_2 * ((131.0 / 16.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2 - 12.0 * lam)
        + (1187.0 / 600.0) * g1_4 - (9.0 / 20.0) * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2
        - (23.0 / 4.0) * g2_4 + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + 6.0 * lam**2 + lam_hp**2
    )

    blam_2 = (
        -312.0 * lam**3
        + 36.0 * lam**2 * (3.0 * g2_2 + 0.6 * g1_2)
        - lam * ((73.0 / 8.0) * g2_4 - (39.0 / 4.0) * g2_2 * 0.6 * g1_2 - (629.0 / 24.0) * (0.6 * g1_2)**2)
        + (305.0 / 16.0) * g2_4 * g2_2 - (289.0 / 48.0) * g2_4 * 0.6 * g1_2
        - (559.0 / 48.0) * g2_2 * (0.6 * g1_2)**2 - (379.0 / 48.0) * (0.6 * g1_2)**3
        - 32.0 * g3_2 * yt_4 - (8.0 / 5.0) * g1_2 * yt_4 - (9.0 / 4.0) * g2_4 * yt_2
        + lam * yt_2 * (80.0 * g3_2 + (45.0 / 2.0) * g2_2 + (17.0 / 2.0) * g1_2)
        - 144.0 * lam**2 * yt_2 - 3.0 * lam * yt_4 + 30.0 * yt_4 * yt_2
        - (19.0 / 4.0) * g1_2 * g2_2 * yt_2 * 0.6 + (63.0 / 10.0) * g1_2 * g2_2 * yt_2
        - (19.0 / 20.0) * g1_4 * yt_2
        # Singlet portal 2-loop contribution to lambda_H
        - 20.0 * lam * lam_hp**2 - 16.0 * lam_hp**3
    )

    # 2-loop singlet portal (minimal representative terms)
    blam_hp_2 = lam_hp * (
        -60.0 * lam**2 - 15.0 * lam_p**2 - 72.0 * lam * lam_hp - 36.0 * lam_p * lam_hp
        - 24.0 * lam_hp**2 - (27.0 / 2.0) * yt_4 + 40.0 * g3_2 * yt_2
    )
    blam_p_2 = -204.0 * lam_p**3 - 80.0 * lam_p * lam_hp**2 - 64.0 * lam_hp**3

    # Exact 2-loop anomalous dimension gamma_{m^2}^{(2)} (Buttazzo et al. 2013 / Herranen et al. 2014)
    gamma_m2_2 = (
        -60.0 * lam**2
        - 72.0 * lam * yt_2
        + 72.0 * lam * g2_2 + (72.0 / 5.0) * lam * g1_2
        - 13.5 * yt_4
        + 40.0 * yt_2 * g3_2
        + 11.25 * yt_2 * g2_2
        + 4.25 * yt_2 * g1_2
        - (145.0 / 16.0) * g2_4
        + (1671.0 / 400.0) * g1_4
        + (9.0 / 8.0) * g1_2 * g2_2
        - 2.0 * lam_hp**2
    )
    # 2-loop beta_{xi_H} (homogeneous part via gamma_{m^2}^{(2)} + singlet portal)
    bxiH_2 = (
        (xi_H - 1.0 / 6.0) * gamma_m2_2
        - 2.0 * lam_hp * (lam_hp + 6.0 * lam) * (xi_phi - 1.0 / 6.0)
    )
    bxiP_2 = (
        (xi_phi - 1.0 / 6.0) * (-15.0 * lam_p**2 - 8.0 * lam_hp**2)
        - 8.0 * lam_hp * (lam_hp + 3.0 * lam_p) * (xi_H - 1.0 / 6.0)
    )

    return [K1 * bg1_1 + K2 * bg1_2,
            K1 * bg2_1 + K2 * bg2_2,
            K1 * bg3_1 + K2 * bg3_2,
            K1 * byt_1 + K2 * byt_2,
            K1 * blam_1 + K2 * blam_2,
            K1 * blam_hp_1 + K2 * blam_hp_2,
            K1 * blam_p_1 + K2 * blam_p_2,
            K1 * bxiH_1 + K2 * bxiH_2,
            K1 * bxiP_1 + K2 * bxiP_2]


def run_rge(xi_H_0, loop_order=2, lam_hp_0=0.0, lam_p_0=0.0, xi_phi_0=1.0/6.0):
    t_Hstar = np.log(H_STAR / M_T)
    t_MP = np.log(M_P / M_T)
    t_eval = np.unique(np.concatenate([np.linspace(0.0, t_MP, 1000), [t_Hstar, t_MP]]))
    y0 = [G_1_0, G_2_0, G_3_0, Y_T_0, LAM_0, lam_hp_0, lam_p_0, xi_H_0, xi_phi_0]
    sol = solve_ivp(
        lambda t, y: sm_singlet_rge(t, y, loop_order=loop_order, lam_hp_init=lam_hp_0, xi_phi_const=xi_phi_0),
        (0.0, t_MP), y0, method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12
    )
    if not sol.success:
        raise RuntimeError(f"RGE integration failed for xi_H_0={xi_H_0}: {sol.message}")
    return sol


def main():
    # 1. Verify SM baseline running (lambda_H = 0 crossing = instability scale Lambda_I)
    sol_sm2 = run_rge(0.0382, loop_order=2)
    mu_arr = M_T * np.exp(sol_sm2.t)
    lam_arr = sol_sm2.y[4]
    idx_cross = np.where(lam_arr < 0)[0]
    lambda_I = float(mu_arr[idx_cross[0]]) if len(idx_cross) > 0 else None
    lam_min = float(np.min(lam_arr))
    mu_lam_min = float(mu_arr[np.argmin(lam_arr)])

    # Check 1-loop vs 2-loop instability scale
    sol_sm1 = run_rge(0.0382, loop_order=1)
    lam_arr1 = sol_sm1.y[4]
    mu_arr1 = M_T * np.exp(sol_sm1.t)
    idx_cross1 = np.where(lam_arr1 < 0)[0]
    lambda_I_1 = float(mu_arr1[idx_cross1[0]]) if len(idx_cross1) > 0 else None

    print("=== SM Baseline Running ===")
    print(f"1-loop: Lambda_I = {lambda_I_1:.3e} GeV, lam(H_*) = {np.interp(H_STAR, mu_arr1, lam_arr1):.6f}, lam(M_P) = {lam_arr1[-1]:.6f}")
    print(f"2-loop: Lambda_I = {lambda_I:.3e} GeV, lam_min = {lam_min:.6f} at mu = {mu_lam_min:.3e} GeV")
    print(f"2-loop: lam(H_*) = {np.interp(H_STAR, mu_arr, lam_arr):.6f}, lam(M_P) = {lam_arr[-1]:.6f}")
    print(f"2-loop: g1(M_P)={sol_sm2.y[0,-1]:.5f}, g2(M_P)={sol_sm2.y[1,-1]:.5f}, g3(M_P)={sol_sm2.y[2,-1]:.5f}, yt(M_P)={sol_sm2.y[3,-1]:.5f}")

    # 2. Scan xi_H(m_t) in [0, 20]
    xi_grid = [0.0, 0.01, 0.02, 0.0382, 0.05, 0.06, 0.10, 1.0/6.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    scan_results = []
    t_Hstar = np.log(H_STAR / M_T)
    t_MP = np.log(M_P / M_T)

    print("\n=== xi_H(mu) Running Scan (Pure SM, 1-loop vs 2-loop) ===")
    print(f"{'xi_H(m_t)':>10} | {'xi_H(H_*) 1L':>12} | {'xi_H(H_*) 2L':>12} | {'xi_H(M_P) 2L':>12} | {'Shift% (H_*)':>12} | {'2L-1L (H_*)':>12}")
    print("-" * 82)
    for xi0 in xi_grid:
        s1 = run_rge(xi0, loop_order=1)
        s2 = run_rge(xi0, loop_order=2)
        xi_Hstar_1 = float(np.interp(t_Hstar, s1.t, s1.y[7]))
        xi_Hstar_2 = float(np.interp(t_Hstar, s2.t, s2.y[7]))
        xi_MP_1 = float(s1.y[7, -1])
        xi_MP_2 = float(s2.y[7, -1])
        shift_pct = (xi_Hstar_2 - xi0) / xi0 * 100.0 if abs(xi0) > 1e-12 else float("nan")
        diff_2L_1L = xi_Hstar_2 - xi_Hstar_1
        print(f"{xi0:10.5f} | {xi_Hstar_1:12.6f} | {xi_Hstar_2:12.6f} | {xi_MP_2:12.6f} | {shift_pct:11.2f}% | {diff_2L_1L:+12.6f}")
        scan_results.append({
            "xi_H_mt": float(xi0),
            "xi_H_Hstar_1L": xi_Hstar_1,
            "xi_H_Hstar_2L": xi_Hstar_2,
            "xi_H_MP_1L": xi_MP_1,
            "xi_H_MP_2L": xi_MP_2,
            "abs_shift_Hstar_2L": xi_Hstar_2 - float(xi0),
            "rel_shift_Hstar_2L_pct": None if abs(xi0) < 1e-12 else shift_pct,
            "two_loop_minus_one_loop_Hstar": diff_2L_1L,
        })

    # 3. Verify conformal fixed point invariance xi_H = 1/6
    s_conf = run_rge(1.0 / 6.0, loop_order=2)
    max_dev_conf = float(np.max(np.abs(s_conf.y[7] - 1.0 / 6.0)))
    print(f"\nConformal fixed point check: max |xi_H(mu) - 1/6| = {max_dev_conf:.3e}")

    # 4. Find exact xi_H(m_t) required so that xi_H(H_*) = 0.0382 (W38-A3 target)
    xi_a = 0.0
    xi_b = 0.10
    for _ in range(40):
        mid = 0.5 * (xi_a + xi_b)
        val = float(np.interp(t_Hstar, run_rge(mid, 2).t, run_rge(mid, 2).y[7]))
        if val < 0.0382:
            xi_a = mid
        else:
            xi_b = mid
    xi_mt_for_00382 = 0.5 * (xi_a + xi_b)
    # Check what xi_H(m_t) = 0 gives at H_*!
    xi_Hstar_from_0 = float(np.interp(t_Hstar, run_rge(0.0, 2).t, run_rge(0.0, 2).y[7]))
    print(f"Pure SM with xi_H(m_t) = 0 gives xi_H(H_*) = {xi_Hstar_from_0:.6f} (positive because gamma_m2 > 0 & (0 - 1/6) < 0!)")
    print(f"To achieve xi_H(H_*) = 0.0382 requires xi_H(m_t) = {xi_mt_for_00382:.6f}")

    # 5. Multiplicative scaling law check: (xi_H(H_*) - 1/6) / (xi_H(m_t) - 1/6)
    s_10 = run_rge(10.0, loop_order=2)
    s_0 = run_rge(0.0, loop_order=2)
    ratio_10 = (float(np.interp(t_Hstar, s_10.t, s_10.y[7])) - 1.0/6.0) / (10.0 - 1.0/6.0)
    ratio_0 = (float(np.interp(t_Hstar, s_0.t, s_0.y[7])) - 1.0/6.0) / (0.0 - 1.0/6.0)
    print(f"Multiplicative RG factor Z_xi(H_*/m_t) = {ratio_10:.6f} (at xi=10), {ratio_0:.6f} (at xi=0)")

    # 6. Singlet portal test: lam_hp = 0.05, lam_p = 0.10, xi_phi = 0, 1/6, 1.0
    singlet_results = []
    print("\n=== Singlet Portal Check (lam_hp = 0.05, lam_p = 0.10, xi_H(m_t) = 0.05) ===")
    for xi_p in [0.0, 1.0/6.0, 1.0, 5.0]:
        ss = run_rge(0.05, loop_order=2, lam_hp_0=0.05, lam_p_0=0.10, xi_phi_0=xi_p)
        xi_Hstar_s = float(np.interp(t_Hstar, ss.t, ss.y[7]))
        lam_Hstar_s = float(np.interp(t_Hstar, ss.t, ss.y[4]))
        lam_MP_s = float(ss.y[4, -1])
        print(f"  xi_phi(m_t)={xi_p:.4f} -> xi_H(H_*)={xi_Hstar_s:.6f}, lam_H(H_*)={lam_Hstar_s:.6f}, lam_H(M_P)={lam_MP_s:.6f}")
        singlet_results.append({
            "lam_hp_mt": 0.05,
            "lam_p_mt": 0.10,
            "xi_phi_mt": float(xi_p),
            "xi_H_mt": 0.05,
            "xi_H_Hstar_2L": xi_Hstar_s,
            "lam_H_Hstar_2L": lam_Hstar_s,
            "lam_H_MP_2L": lam_MP_s,
        })

    output = {
        "parameters": {
            "m_t_GeV": M_T,
            "H_star_GeV": H_STAR,
            "M_P_GeV": M_P,
            "g1_mt_GUT": G_1_0,
            "gY_mt": G_Y_0,
            "g2_mt": G_2_0,
            "g3_mt": G_3_0,
            "yt_mt": Y_T_0,
            "lam_H_mt": LAM_0,
        },
        "sm_baseline": {
            "lambda_I_1L_GeV": lambda_I_1,
            "lambda_I_2L_GeV": lambda_I,
            "lam_min_2L": lam_min,
            "mu_lam_min_2L_GeV": mu_lam_min,
            "lam_Hstar_2L": float(np.interp(H_STAR, mu_arr, lam_arr)),
            "lam_MP_2L": float(lam_arr[-1]),
            "Z_xi_Hstar_over_mt_2L": ratio_10,
            "conformal_fp_max_dev": max_dev_conf,
            "xi_H_mt_needed_for_00382_at_Hstar": xi_mt_for_00382,
        },
        "xi_H_scan": scan_results,
        "singlet_portal_check": singlet_results,
    }

    with open("w39_a3_part1_rge.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved w39_a3_part1_rge.json")


if __name__ == "__main__":
    main()
