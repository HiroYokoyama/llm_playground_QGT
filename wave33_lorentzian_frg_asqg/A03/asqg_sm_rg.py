#!/usr/bin/env python3
"""
Wave 33 Track A3: Full Coupled 2-loop SM + ASQG RG Flow
Includes all three gravitational anomalous dimensions:
  beta_g_i^{grav}     = -f_g * g_N(mu) * g_i
  beta_{y_t}^{grav}   = -f_y * g_N(mu) * y_t
  beta_{lam_H}^{grav} = +f_lam * g_N(mu) * lam_H
with smooth FRG Newton-coupling running:
  g_N(mu) = (mu/M_QG)^2 / (1 + (mu/M_QG)^2 / g_star)
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ==============================================================================
# Physical constants (PDG 2022/2023 values as specified in prompt)
# ==============================================================================
M_Z = 91.1876              # GeV
M_P_REDUCED = 2.435e18     # GeV (reduced Planck mass M_P = 1/sqrt(8 pi G))
M_P_FULL = 1.2209e19       # GeV (full Planck mass)
V_EW = 246.22              # GeV (Higgs VEV)

M_H_PDG = 125.25           # GeV
M_H_ERR = 0.17             # GeV
M_T_PDG = 172.69           # GeV
M_T_ERR = 0.30             # GeV
ALPHA_S_PDG = 0.1179       # at M_Z
ALPHA_S_ERR = 0.0009

G_STAR_DEFAULT = 0.5       # Standard FRG UV fixed point for dimensionless Newton coupling

# ==============================================================================
# Buttazzo et al. (2013) [arXiv:1307.3536] MS-bar matching at mu = M_t
# ==============================================================================
def msbar_inputs_at_mt(M_H, M_t, alpha_s_MZ):
    """
    Returns (g1, g2, g3, y_t, lam_H) in MS-bar at mu = M_t,
    using Buttazzo et al. (2013) Eq. (53)-(57) / Table 1 central-value expansions.
    g1 is GUT-normalized: g1 = sqrt(5/3) * g'.
    V(H) = m^2 H^dag H + lam_H (H^dag H)^2  =>  M_H^2 = 2 * lam_H * v^2 (tree).
    """
    d_mt = M_t - 173.10
    d_mh = M_H - 125.09
    d_as = (alpha_s_MZ - 0.1184) / 0.0007

    # Buttazzo et al. (2013) Eq. (53)-(56) / arXiv:1307.3536v4 at mu = 173.10 GeV
    # Shift linearly to actual M_t using leading-order running from 173.10 to M_t
    g_prime_0 = 0.35761 + 0.00011 * d_mt
    g2_0 = 0.64822 + 0.00004 * d_mt
    g3_0 = 1.1666 + 0.00314 * d_as - 0.00046 * d_mt
    yt_0 = 0.93558 + 0.00506 * d_mt - 0.00042 * d_as
    lam_0 = 0.12604 + 0.00206 * d_mh - 0.00004 * d_mt

    g1 = math.sqrt(5.0 / 3.0) * g_prime_0
    return np.array([g1, g2_0, g3_0, yt_0, lam_0], dtype=float)


def invert_mh_from_lam(lam_at_mt, M_t, alpha_s_MZ):
    """Exact inverse of Buttazzo et al. matching for M_H given lam_H(M_t)."""
    d_mt = M_t - 173.10
    return 125.09 + (lam_at_mt - 0.12604 + 0.00004 * d_mt) / 0.00206


# ==============================================================================
# Smooth FRG Newton coupling running
# ==============================================================================
def g_newton(t, log_MQG, g_star=G_STAR_DEFAULT):
    """
    g_N(mu) = (mu/M_QG)^2 / (1 + (mu/M_QG)^2 / g_star)
    where t = ln(mu / GeV), log_MQG = ln(M_QG / GeV).
    Numerically stable for all t.
    """
    x = 2.0 * (t - log_MQG)
    if x > 50.0:
        return g_star
    if x < -100.0:
        return 0.0
    ex = math.exp(x)
    return ex / (1.0 + ex / g_star)


# ==============================================================================
# Full 2-loop SM + ASQG beta functions: dX/dt, t = ln(mu/GeV)
# ==============================================================================
B_IJ = np.array([
    [199.0 / 50.0,  27.0 / 10.0,  44.0 / 5.0],
    [  9.0 / 10.0,  35.0 /  6.0,  12.0      ],
    [ 11.0 / 10.0,   9.0 /  2.0, -26.0      ]
], dtype=float)

C_IT = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0], dtype=float)
B_1L = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0], dtype=float)

PI2_1 = 1.0 / (16.0 * math.pi**2)
PI2_2 = PI2_1 * PI2_1


def beta_func(t, y, f_g=0.0, f_y=0.0, f_lam=0.0, log_MQG=math.log(M_P_REDUCED),
              g_star=G_STAR_DEFAULT, include_2loop=True, grav_on=True):
    g1, g2, g3, yt, lam = y
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    yt_2 = yt * yt
    lam_2 = lam * lam

    # 1-loop SM
    bg1_1 = B_1L[0] * g1_2 * g1
    bg2_1 = B_1L[1] * g2_2 * g2
    bg3_1 = B_1L[2] * g3_2 * g3

    byt_1 = yt * (4.5 * yt_2 - 0.85 * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)

    blam_1 = (24.0 * lam_2 + 12.0 * lam * yt_2 - 6.0 * yt_2 * yt_2
              - lam * (1.8 * g1_2 + 9.0 * g2_2)
              + 0.135 * g1_2 * g1_2 + 0.45 * g1_2 * g2_2 + 1.125 * g2_2 * g2_2)

    dg1 = PI2_1 * bg1_1
    dg2 = PI2_1 * bg2_1
    dg3 = PI2_1 * bg3_1
    dyt = PI2_1 * byt_1
    dlam = PI2_1 * blam_1

    if include_2loop:
        g_vec2 = np.array([g1_2, g2_2, g3_2])
        bg_2 = np.array([g1_2 * g1, g2_2 * g2, g3_2 * g3]) * (B_IJ @ g_vec2 - C_IT * yt_2)
        dg1 += PI2_2 * bg_2[0]
        dg2 += PI2_2 * bg_2[1]
        dg3 += PI2_2 * bg_2[2]

        g1_4, g2_4, g3_4 = g1_2 * g1_2, g2_2 * g2_2, g3_2 * g3_2
        yt_4 = yt_2 * yt_2

        byt_2 = yt * (
            -12.0 * yt_4 + 6.0 * lam_2 - 12.0 * lam * yt_2
            + (1187.0 / 600.0) * g1_4 - (23.0 / 4.0) * g2_4 - 108.0 * g3_4
            - (9.0 / 20.0) * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2 + 9.0 * g2_2 * g3_2
            + yt_2 * ((393.0 / 80.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2)
        )
        dyt += PI2_2 * byt_2

        blam_2 = (
            -312.0 * lam_2 * lam - 144.0 * lam_2 * yt_2 - 3.0 * lam * yt_4 + 30.0 * yt_4 * yt_2
            + lam_2 * (21.6 * g1_2 + 108.0 * g2_2)
            + lam * yt_2 * (8.5 * g1_2 + 22.5 * g2_2 + 80.0 * g3_2)
            - yt_4 * (1.6 * g1_2 + 32.0 * g3_2)
            + lam * ((1887.0 / 200.0) * g1_4 + (117.0 / 20.0) * g1_2 * g2_2 - (73.0 / 8.0) * g2_4)
            - yt_2 * ((171.0 / 100.0) * g1_4 - (63.0 / 10.0) * g1_2 * g2_2 + (9.0 / 4.0) * g2_4)
            - (3411.0 / 2000.0) * g1_4 * g1_2
            - (1677.0 / 400.0) * g1_4 * g2_2
            - (289.0 / 80.0) * g1_2 * g2_4
            + (305.0 / 16.0) * g2_4 * g2_2
        )
        dlam += PI2_2 * blam_2

    if grav_on:
        gn = g_newton(t, log_MQG, g_star)
        if gn != 0.0:
            dg1 += -f_g * gn * g1
            dg2 += -f_g * gn * g2
            dg3 += -f_g * gn * g3
            dyt += -f_y * gn * yt
            dlam += +f_lam * gn * lam

    return np.array([dg1, dg2, dg3, dyt, dlam], dtype=float)


def integrate_rg(y0, mu_start, mu_end, f_g=0.0, f_y=0.0, f_lam=0.0,
                 M_QG=M_P_REDUCED, g_star=G_STAR_DEFAULT, grav_on=True,
                 n_eval=None, rtol=1e-7, atol=1e-9):
    t0 = math.log(mu_start)
    t1 = math.log(mu_end)
    log_MQG = math.log(M_QG)
    t_eval = np.linspace(t0, t1, n_eval) if n_eval is not None else None
    sol = solve_ivp(
        lambda t, y: beta_func(t, y, f_g=f_g, f_y=f_y, f_lam=f_lam,
                               log_MQG=log_MQG, g_star=g_star, grav_on=grav_on),
        (t0, t1), y0, method='RK45', t_eval=t_eval, rtol=rtol, atol=atol, max_step=0.5
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    return sol


def find_instability_scale(M_H, M_t, alpha_s_MZ, f_g=0.0, f_y=0.0, f_lam=0.0,
                           M_QG=M_P_REDUCED, g_star=G_STAR_DEFAULT, mu_max=1e25):
    """Returns dict with mu_I (first zero of lam_H), lam_min, mu_min, lam_at_MP, lam_at_mu_max."""
    y0 = msbar_inputs_at_mt(M_H, M_t, alpha_s_MZ)
    sol = integrate_rg(y0, M_t, mu_max, f_g=f_g, f_y=f_y, f_lam=f_lam,
                       M_QG=M_QG, g_star=g_star, n_eval=1200)
    ts = sol.t
    lams = sol.y[4]
    yts = sol.y[3]

    # Minimum lambda_H up to M_P_REDUCED
    mask_mp = ts <= math.log(M_P_REDUCED)
    idx_min = int(np.argmin(lams[mask_mp]))
    lam_min_mp = float(lams[mask_mp][idx_min])
    mu_min_mp = float(math.exp(ts[mask_mp][idx_min]))

    # Interpolate lam_H at M_P_REDUCED
    lam_at_mp = float(np.interp(math.log(M_P_REDUCED), ts, lams))
    yt_at_mp = float(np.interp(math.log(M_P_REDUCED), ts, yts))

    # First zero crossing (instability scale mu_I)
    mu_I = None
    for i in range(len(lams) - 1):
        if lams[i] >= 0.0 and lams[i + 1] < 0.0:
            # Linear interpolation in t
            frac = lams[i] / (lams[i] - lams[i + 1])
            t_zero = ts[i] + frac * (ts[i + 1] - ts[i])
            mu_I = float(math.exp(t_zero))
            break

    return {
        "mu_I": mu_I,
        "log10_mu_I": math.log10(mu_I) if mu_I is not None else None,
        "lam_min_below_MP": lam_min_mp,
        "mu_min_below_MP": mu_min_mp,
        "lam_at_MP": lam_at_mp,
        "yt_at_MP": yt_at_mp,
        "lam_at_mu_max": float(lams[-1]),
        "yt_at_mu_max": float(yts[-1]),
        "g1_at_mu_max": float(sol.y[0, -1]),
        "g2_at_mu_max": float(sol.y[1, -1]),
        "g3_at_mu_max": float(sol.y[2, -1]),
    }


def solve_MH_for_boundary(target_lam, mu_target, M_t, alpha_s_MZ, f_g=0.0, f_y=0.0,
                          f_lam=0.0, M_QG=M_P_REDUCED, g_star=G_STAR_DEFAULT):
    """Find M_H such that lam_H(mu_target) = target_lam."""
    def residual(M_H):
        y0 = msbar_inputs_at_mt(M_H, M_t, alpha_s_MZ)
        sol = integrate_rg(y0, M_t, mu_target, f_g=f_g, f_y=f_y, f_lam=f_lam,
                           M_QG=M_QG, g_star=g_star, rtol=1e-7, atol=1e-9)
        return float(sol.y[4, -1]) - target_lam

    return float(brentq(residual, 118.0, 145.0, xtol=1e-4))


def main():
    print("=" * 72)
    print("WAVE 33 TRACK A3: FULL COUPLED 2-LOOP SM + ASQG RG FLOW")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 0. Benchmark verification (pure SM + minimal SW with f_g=f_y=0)
    # ------------------------------------------------------------------
    print("\n[0] BENCHMARK VERIFICATION")
    sm_pdg = find_instability_scale(M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                                    f_g=0.0, f_y=0.0, f_lam=0.0, mu_max=1e25)
    print(f"Pure SM (M_H={M_H_PDG}, M_t={M_T_PDG}, a_s={ALPHA_S_PDG}):")
    print(f"  mu_I               = {sm_pdg['mu_I']:.3e} GeV (log10 = {sm_pdg['log10_mu_I']:.3f})")
    print(f"  lam_H(M_P)         = {sm_pdg['lam_at_MP']:.6f}")
    print(f"  min lam_H (<= M_P) = {sm_pdg['lam_min_below_MP']:.6f} at {sm_pdg['mu_min_below_MP']:.3e} GeV")
    print(f"  y_t(M_P)           = {sm_pdg['yt_at_MP']:.6f}")

    # Check minimal SW: lam_H(M_P) = 0 with f_g=0, f_y=0
    mh_sw_mp = solve_MH_for_boundary(0.0, M_P_REDUCED, M_T_PDG, ALPHA_S_PDG,
                                     f_g=0.0, f_y=0.0, f_lam=0.0, M_QG=M_P_REDUCED)
    mh_sw_mpfull = solve_MH_for_boundary(0.0, M_P_FULL, M_T_PDG, ALPHA_S_PDG,
                                         f_g=0.0, f_y=0.0, f_lam=0.0, M_QG=M_P_FULL)
    print(f"Minimal SW (lam_H(M_P)=0, f_g=f_y=0):")
    print(f"  M_H^SW (M_P = 2.435e18 GeV) = {mh_sw_mp:.4f} GeV (delta vs PDG = {mh_sw_mp - M_H_PDG:+.4f} GeV)")
    print(f"  M_H^SW (M_Pl = 1.221e19 GeV) = {mh_sw_mpfull:.4f} GeV (delta vs PDG = {mh_sw_mpfull - M_H_PDG:+.4f} GeV)")

    # Check what happens with f_lam > 0 running upward from M_H = 125.25 GeV
    sw_up = find_instability_scale(M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                                   f_g=0.0, f_y=0.0, f_lam=1.0,
                                   M_QG=M_P_REDUCED, mu_max=1e25)
    print(f"Upward from M_H=125.25 GeV, f_g=0, f_y=0, f_lam=1.0:")
    print(f"  lam_H(M_P) = {sw_up['lam_at_MP']:.6f}, lam_H(1e25 GeV) = {sw_up['lam_at_mu_max']:.6e}")

    # ------------------------------------------------------------------
    # 1. Part (a): Scan (f_g, f_y, f_lam) at M_QG = M_P_REDUCED
    #    UV boundary condition: lam_H(mu_UV) = 0 at mu_UV = 1e25 GeV
    # ------------------------------------------------------------------
    print("\n[1] PART (a): SCAN (f_g, f_y, f_lam) AT M_QG = M_P_REDUCED, mu_UV = 1e25 GeV")
    mu_UV = 1e25
    fg_grid = [0.0, 0.05, 0.10, 0.15, 0.20]
    fy_grid = [-0.5, -0.3, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    flam_grid = [0.1, 0.5, 1.0, 2.5, 5.0]

    scan_rows = []
    # For UV BC lam_H(mu_UV) = 0, determine predicted M_H at central (M_t, alpha_s)
    # Also compute lam_H(mu_UV) when starting from M_H = 125.25 GeV
    for fg in fg_grid:
        for fy in fy_grid:
            for flam in flam_grid:
                # 1) Solve M_H s.t. lam_H(mu_UV) = 0
                try:
                    mh_pred = solve_MH_for_boundary(
                        0.0, mu_UV, M_T_PDG, ALPHA_S_PDG,
                        f_g=fg, f_y=fy, f_lam=flam, M_QG=M_P_REDUCED, g_star=G_STAR_DEFAULT
                    )
                except Exception as e:
                    mh_pred = None

                # 2) Compute lam_H(mu_UV), mu_I, lam_H(M_P) at M_H = 125.25 GeV
                res_125 = find_instability_scale(
                    M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                    f_g=fg, f_y=fy, f_lam=flam, M_QG=M_P_REDUCED, g_star=G_STAR_DEFAULT,
                    mu_max=mu_UV
                )
                in_1sigma = (mh_pred is not None) and (abs(mh_pred - M_H_PDG) <= M_H_ERR)
                in_2sigma = (mh_pred is not None) and (abs(mh_pred - M_H_PDG) <= 2.0 * M_H_ERR)
                in_3sigma = (mh_pred is not None) and (abs(mh_pred - M_H_PDG) <= 3.0 * M_H_ERR)

                scan_rows.append({
                    "f_g": fg,
                    "f_y": fy,
                    "f_lam": flam,
                    "M_H_pred_GeV": mh_pred,
                    "dM_H_vs_PDG": (mh_pred - M_H_PDG) if mh_pred is not None else None,
                    "in_1sigma": in_1sigma,
                    "in_2sigma": in_2sigma,
                    "in_3sigma": in_3sigma,
                    "mu_I_at_125_GeV": res_125["mu_I"],
                    "lam_at_MP_at_125": res_125["lam_at_MP"],
                    "lam_at_UV_at_125": res_125["lam_at_mu_max"],
                    "yt_at_UV_at_125": res_125["yt_at_mu_max"],
                    "g1_at_UV_at_125": res_125["g1_at_mu_max"],
                })

    # Write CSV
    csv_path = "scan_fg_fy_flam.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scan_rows)

    valid_mh = [r for r in scan_rows if r["M_H_pred_GeV"] is not None]
    mh_vals = [r["M_H_pred_GeV"] for r in valid_mh]
    print(f"Total grid points: {len(scan_rows)}, converged: {len(valid_mh)}")
    print(f"Predicted M_H range across entire (f_g, f_y, f_lam) grid: [{min(mh_vals):.4f}, {max(mh_vals):.4f}] GeV")
    n1 = sum(1 for r in valid_mh if r["in_1sigma"])
    n2 = sum(1 for r in valid_mh if r["in_2sigma"])
    n3 = sum(1 for r in valid_mh if r["in_3sigma"])
    print(f"Matches PDG M_H=125.25+/-0.17 GeV: 1sigma={n1}, 2sigma={n2}, 3sigma={n3}")

    # Find best (closest to 125.25) across the grid
    best = min(valid_mh, key=lambda r: abs(r["M_H_pred_GeV"] - M_H_PDG))
    print(f"Closest grid point: f_g={best['f_g']}, f_y={best['f_y']}, f_lam={best['f_lam']} "
          f"=> M_H={best['M_H_pred_GeV']:.4f} GeV (diff={best['dM_H_vs_PDG']:+.4f} GeV)")

    # Print representative table at f_lam = 1.0
    print("\nRepresentative slice at f_lam = 1.0, M_QG = M_P_REDUCED, mu_UV = 1e25 GeV:")
    print(f"{'f_g':>5} {'f_y':>6} {'M_H_pred':>10} {'dM_H':>9} {'lam(M_P)':>11} {'lam(UV)':>12} {'mu_I(GeV)':>12}")
    for r in scan_rows:
        if r["f_lam"] == 1.0 and r["f_g"] in (0.0, 0.10, 0.20) and r["f_y"] in (-0.5, -0.2, 0.0, 0.1, 0.2, 0.5):
            mh_s = f"{r['M_H_pred_GeV']:10.4f}" if r['M_H_pred_GeV'] is not None else "   >145.00"
            dmh_s = f"{r['dM_H_vs_PDG']:+9.4f}" if r['dM_H_vs_PDG'] is not None else "      N/A"
            mui_s = f"{r['mu_I_at_125_GeV']:12.3e}" if r['mu_I_at_125_GeV'] is not None else "      STABLE"
            print(f"{r['f_g']:5.2f} {r['f_y']:6.2f} {mh_s} {dmh_s} "
                  f"{r['lam_at_MP_at_125']:11.6f} {r['lam_at_UV_at_125']:12.4e} {mui_s}")

    # Test UV fixed-point y_t* condition explicitly: beta_yt = 0 at g_N = g_star
    # When f_y > 0, gravitational term -f_y g_* y_t balances 1-loop (9/2 y_t^2 - 8 g_3^2 - ...)
    print("\nASQG UV Fixed Point Check (g_N -> g_* = 0.5):")
    for fg in [0.0, 0.05, 0.1, 0.2]:
        for fy in [0.0, 0.1, 0.2, 0.5]:
            # Approximate 1-loop UV fixed point for g1 if fg > 0
            g1_star = math.sqrt(16.0 * math.pi**2 * fg * G_STAR_DEFAULT / (41.0 / 10.0)) if fg > 0 else 0.0
            # Approximate 1-loop UV fixed point for yt (with g2=g3=0 in deep UV)
            yt_star_sq = (16.0 * math.pi**2 * fy * G_STAR_DEFAULT + 0.85 * g1_star**2) / 4.5
            yt_star = math.sqrt(max(0.0, yt_star_sq))
            print(f"  f_g={fg:4.2f}, f_y={fy:4.2f} => g1*={g1_star:.4f}, y_t*={yt_star:.4f}")

    # Also test what f_y (at f_g = 0, 0.1, 0.2; f_lam = 1.0) is needed to get M_H = 125.25 GeV
    print("\nExact f_y needed for lam_H(mu_UV=1e25) = 0 at M_H = 125.25 GeV (M_QG = M_P):")
    fy_solutions = {}
    for fg in [0.0, 0.05, 0.10, 0.15, 0.20]:
        try:
            def res_fy(fy):
                return find_instability_scale(
                    M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                    f_g=fg, f_y=fy, f_lam=1.0, M_QG=M_P_REDUCED, mu_max=mu_UV
                )["lam_at_mu_max"]
            r_lo, r_hi = res_fy(-1.0), res_fy(2.0)
            if r_lo * r_hi < 0:
                fy_sol = float(brentq(res_fy, -1.0, 2.0, xtol=1e-4))
                fy_solutions[str(fg)] = fy_sol
                print(f"  f_g={fg:.2f}: f_y = {fy_sol:.4f}")
            else:
                fy_solutions[str(fg)] = None
                print(f"  f_g={fg:.2f}: NO SOLUTION in [-1, 2] (lam(UV)@fy=-1: {r_lo:.3e}, @fy=2: {r_hi:.3e})")
        except Exception as e:
            fy_solutions[str(fg)] = None
            print(f"  f_g={fg:.2f}: error {e}")

    # ------------------------------------------------------------------
    # 2. Part (b): Exact scale-separation obstruction test
    # ------------------------------------------------------------------
    print("\n[2] PART (b): SCALE-SEPARATION OBSTRUCTION TEST (M_QG = M_P)")
    gn_at_muI = g_newton(math.log(sm_pdg["mu_I"]), math.log(M_P_REDUCED), G_STAR_DEFAULT)
    print(f"g_N(mu_I = {sm_pdg['mu_I']:.3e} GeV) at M_QG = M_P_REDUCED: {gn_at_muI:.3e}")

    obstruction_rows = []
    for fy in [-0.5, -0.2, 0.0, 0.2, 0.5]:
        r = find_instability_scale(
            M_H_PDG, M_T_PDG, ALPHA_S_PDG,
            f_g=0.2, f_y=fy, f_lam=1.0, M_QG=M_P_REDUCED, mu_max=1e20
        )
        obstruction_rows.append({"f_y": fy, **r})
        print(f"  f_g=0.20, f_y={fy:+5.2f}, f_lam=1.0 => mu_I={r['mu_I']:.4e} GeV, "
              f"lam_H(M_P)={r['lam_at_MP']:.6f}, min_lam={r['lam_min_below_MP']:.6f}")

    # Check exact stability boundary in pure SM (f_g=f_y=f_lam=0):
    # What M_t is needed for lam_H(mu) >= 0 up to M_P at M_H = 125.25 GeV?
    def lam_min_vs_mt(mt):
        return find_instability_scale(M_H_PDG, mt, ALPHA_S_PDG, mu_max=M_P_REDUCED)["lam_min_below_MP"]

    mt_crit = float(brentq(lam_min_vs_mt, 165.0, 173.0, xtol=1e-4))
    sigma_mt = (M_T_PDG - mt_crit) / M_T_ERR
    print(f"\nPure SM critical top mass for lam_H >= 0 up to M_P (at M_H=125.25, a_s=0.1179):")
    print(f"  M_t^crit = {mt_crit:.4f} GeV (shift = {mt_crit - M_T_PDG:+.4f} GeV, {sigma_mt:.2f} sigma below PDG)")

    # What alpha_s is needed at fixed M_H=125.25, M_t=172.69?
    def lam_min_vs_as(as_mz):
        return find_instability_scale(M_H_PDG, M_T_PDG, as_mz, mu_max=M_P_REDUCED)["lam_min_below_MP"]

    as_crit = float(brentq(lam_min_vs_as, 0.118, 0.130, xtol=1e-5))
    sigma_as = (as_crit - ALPHA_S_PDG) / ALPHA_S_ERR
    print(f"Pure SM critical alpha_s(M_Z) for lam_H >= 0 up to M_P (at M_H=125.25, M_t=172.69):")
    print(f"  alpha_s^crit = {as_crit:.5f} (shift = {as_crit - ALPHA_S_PDG:+.5f}, {sigma_as:.2f} sigma above PDG)")

    # ------------------------------------------------------------------
    # 3. Part (c): Lowering M_QG < M_P & Minimal Threshold Physics + Sensitivities
    # ------------------------------------------------------------------
    print("\n[3] PART (c): LOWERING M_QG < M_P, THRESHOLD PHYSICS & FINE-TUNING")
    mqg_scan = []
    for exp_mqg in [9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 14.0, 16.0, math.log10(M_P_REDUCED)]:
        MQG = 10.0 ** exp_mqg
        for fy in [0.1, 0.2, 0.5]:
            r = find_instability_scale(
                M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                f_g=0.0, f_y=fy, f_lam=1.0, M_QG=MQG, mu_max=1e20
            )
            stable = (r["mu_I"] is None) and (r["lam_min_below_MP"] >= 0.0)
            mqg_scan.append({
                "log10_MQG": exp_mqg,
                "MQG_GeV": MQG,
                "f_y": fy,
                "stable_all_mu": stable,
                "lam_min_below_MP": r["lam_min_below_MP"],
                "lam_at_MP": r["lam_at_MP"],
                "mu_I_GeV": r["mu_I"],
            })

    # Find exact M_QG^max for stability at f_y = 0.1, 0.2, 0.5 (f_g=0, f_lam=1.0)
    mqg_max_results = {}
    for fy in [0.1, 0.2, 0.5]:
        def min_lam_mqg(log10_m):
            r = find_instability_scale(
                M_H_PDG, M_T_PDG, ALPHA_S_PDG,
                f_g=0.0, f_y=fy, f_lam=1.0, M_QG=10.0**log10_m, mu_max=1e20
            )
            return r["lam_min_below_MP"]

        try:
            v_lo = min_lam_mqg(8.5)
            v_hi = min_lam_mqg(12.0)
            if v_lo * v_hi < 0:
                log10_mqg_max = float(brentq(min_lam_mqg, 8.5, 12.0, xtol=1e-3))
                mqg_max_results[str(fy)] = 10.0 ** log10_mqg_max
                print(f"  f_y={fy:.2f} (f_g=0, f_lam=1.0): M_QG^max = {10.0**log10_mqg_max:.3e} GeV (log10 = {log10_mqg_max:.3f})")
            else:
                mqg_max_results[str(fy)] = None
                print(f"  f_y={fy:.2f}: no root in [10^8.5, 10^12] (v_lo={v_lo:.4e}, v_hi={v_hi:.4e})")
        except Exception as e:
            mqg_max_results[str(fy)] = None
            print(f"  f_y={fy:.2f}: error {e}")

    # Minimal singlet scalar threshold jump delta_lam at mu_th to keep lam_H >= 0 up to M_P
    print("\nMinimal threshold jump delta_lam_H = lam_HS^2 / (4 lam_S) at mu_th for stability up to M_P:")
    thresh_results = {}
    y0_125 = msbar_inputs_at_mt(M_H_PDG, M_T_PDG, ALPHA_S_PDG)
    for exp_th in [7.0, 8.0, 9.0, 10.0]:
        mu_th = 10.0 ** exp_th
        sol_low = integrate_rg(y0_125, M_T_PDG, mu_th)
        y_th = sol_low.y[:, -1].copy()

        def min_lam_after_jump(dlam):
            y_jump = y_th.copy()
            y_jump[4] += dlam
            sol_hi = integrate_rg(y_jump, mu_th, M_P_REDUCED, n_eval=500)
            return float(np.min(sol_hi.y[4]))

        dlam_min = float(brentq(min_lam_after_jump, 0.0, 0.05, xtol=1e-6))
        thresh_results[f"1e{int(exp_th)}"] = dlam_min
        print(f"  mu_th = 1e{int(exp_th)} GeV: delta_lam_min = {dlam_min:.6f}")

    # Fine-tuning sensitivities dM_H / df_y, dM_H / df_g, dM_H / df_lam, dM_H / dM_t, dM_H / dalpha_s
    print("\nFine-tuning sensitivities (for UV BC lam_H(mu_UV=1e25)=0):")
    def eval_mh(fg, fy, flam, mt, as_mz, mqg):
        return solve_MH_for_boundary(0.0, mu_UV, mt, as_mz, f_g=fg, f_y=fy,
                                     f_lam=flam, M_QG=mqg, g_star=G_STAR_DEFAULT)

    base = eval_mh(0.1, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)
    eps_f = 0.01
    eps_mt = 0.1
    eps_as = 0.0005

    sens_MP = {
        "base_point": {"f_g": 0.1, "f_y": 0.1, "f_lam": 1.0, "M_QG": M_P_REDUCED, "M_H_GeV": base},
        "dMH_dfy_GeV": (eval_mh(0.1, 0.1 + eps_f, 1.0, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)
                        - eval_mh(0.1, 0.1 - eps_f, 1.0, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)) / (2.0 * eps_f),
        "dMH_dfg_GeV": (eval_mh(0.1 + eps_f, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)
                        - eval_mh(0.1 - eps_f, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)) / (2.0 * eps_f),
        "dMH_dflam_GeV": (eval_mh(0.1, 0.1, 1.0 + 0.1, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)
                          - eval_mh(0.1, 0.1, 1.0 - 0.1, M_T_PDG, ALPHA_S_PDG, M_P_REDUCED)) / 0.2,
        "dMH_dMt_GeV_per_GeV": (eval_mh(0.1, 0.1, 1.0, M_T_PDG + eps_mt, ALPHA_S_PDG, M_P_REDUCED)
                                - eval_mh(0.1, 0.1, 1.0, M_T_PDG - eps_mt, ALPHA_S_PDG, M_P_REDUCED)) / (2.0 * eps_mt),
        "dMH_das_GeV_per_0p001": 0.001 * (eval_mh(0.1, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG + eps_as, M_P_REDUCED)
                                          - eval_mh(0.1, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG - eps_as, M_P_REDUCED)) / (2.0 * eps_as),
    }
    print(f"At M_QG = M_P_REDUCED (f_g=0.1, f_y=0.1, f_lam=1.0, M_H={base:.4f} GeV):")
    print(f"  dM_H / df_y             = {sens_MP['dMH_dfy_GeV']:+.4f} GeV")
    print(f"  dM_H / df_g             = {sens_MP['dMH_dfg_GeV']:+.4f} GeV")
    print(f"  dM_H / df_lam           = {sens_MP['dMH_dflam_GeV']:+.4f} GeV")
    print(f"  dM_H / dM_t             = {sens_MP['dMH_dMt_GeV_per_GeV']:+.4f} GeV/GeV")
    print(f"  dM_H / dalpha_s (x1e-3) = {sens_MP['dMH_das_GeV_per_0p001']:+.4f} GeV per 0.001")

    # Sensitivity at lowered M_QG = 1e10 GeV
    base_low = eval_mh(0.0, 0.1, 1.0, M_T_PDG, ALPHA_S_PDG, 1e10)
    sens_low = {
        "base_point": {"f_g": 0.0, "f_y": 0.1, "f_lam": 1.0, "M_QG": 1e10, "M_H_GeV": base_low},
        "dMH_dfy_GeV": (eval_mh(0.0, 0.1 + eps_f, 1.0, M_T_PDG, ALPHA_S_PDG, 1e10)
                        - eval_mh(0.0, 0.1 - eps_f, 1.0, M_T_PDG, ALPHA_S_PDG, 1e10)) / (2.0 * eps_f),
        "dMH_dMt_GeV_per_GeV": (eval_mh(0.0, 0.1, 1.0, M_T_PDG + eps_mt, ALPHA_S_PDG, 1e10)
                                - eval_mh(0.0, 0.1, 1.0, M_T_PDG - eps_mt, ALPHA_S_PDG, 1e10)) / (2.0 * eps_mt),
    }
    print(f"At M_QG = 1e10 GeV (f_g=0.0, f_y=0.1, f_lam=1.0, M_H={base_low:.4f} GeV):")
    print(f"  dM_H / df_y             = {sens_low['dMH_dfy_GeV']:+.4f} GeV")
    print(f"  dM_H / dM_t             = {sens_low['dMH_dMt_GeV_per_GeV']:+.4f} GeV/GeV")

    # Save full JSON summary
    summary = {
        "constants": {
            "M_H_PDG": M_H_PDG, "M_H_ERR": M_H_ERR,
            "M_T_PDG": M_T_PDG, "M_T_ERR": M_T_ERR,
            "ALPHA_S_PDG": ALPHA_S_PDG, "ALPHA_S_ERR": ALPHA_S_ERR,
            "M_P_REDUCED": M_P_REDUCED, "M_P_FULL": M_P_FULL,
            "g_star": G_STAR_DEFAULT, "mu_UV": mu_UV,
        },
        "benchmark": {
            "pure_SM_PDG": sm_pdg,
            "M_H_SW_MP_reduced": mh_sw_mp,
            "M_H_SW_MP_full": mh_sw_mpfull,
            "upward_flam_1_from_125": sw_up,
        },
        "part_a_summary": {
            "n_grid": len(scan_rows),
            "n_converged": len(valid_mh),
            "M_H_min_GeV": min(mh_vals),
            "M_H_max_GeV": max(mh_vals),
            "n_1sigma": n1, "n_2sigma": n2, "n_3sigma": n3,
            "best_point": best,
            "fy_solutions_for_125_25_at_flam_1": fy_solutions,
        },
        "part_b_obstruction": {
            "g_N_at_mu_I": gn_at_muI,
            "rows_fg_0p2": obstruction_rows,
            "M_t_crit_pure_SM_GeV": mt_crit,
            "M_t_crit_sigma": sigma_mt,
            "alpha_s_crit_pure_SM": as_crit,
            "alpha_s_crit_sigma": sigma_as,
        },
        "part_c_lower_mqg_and_thresholds": {
            "mqg_max_for_stability_GeV": mqg_max_results,
            "mqg_scan": mqg_scan,
            "minimal_threshold_delta_lam": thresh_results,
            "sensitivities_MP": sens_MP,
            "sensitivities_1e10": sens_low,
        }
    }
    with open("wave33_a3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved scan_fg_fy_flam.csv and wave33_a3_summary.json successfully.")


if __name__ == "__main__":
    main()
