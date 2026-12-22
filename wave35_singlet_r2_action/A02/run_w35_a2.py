"""
Wave 35 Track A2:
Full Coupled 2-Loop SM + Real Singlet RGEs with Running xi_phi, xi_H, alpha,
Threshold Matching at M_phi in [1 TeV, 10^9 GeV], and PDG +/- 2-sigma Map.

Conventions:
  V(H, phi) = -mu_H^2 |H|^2 + lambda_H |H|^4
              + (1/2) m_phi^2 phi^2 + (1/2) lambda_{H phi} |H|^2 phi^2 + (1/4) lambda_phi phi^4
  GUT normalization: g1^2 = (5/3) g'^2.
  Curved-space conformal-sign convention (where xi = +1/6 is the conformal fixed point):
    beta_{xi_phi}^{(1)} = (1/(16 pi^2)) [ 6 lambda_phi (xi_phi - 1/6) + 4 lambda_{H phi} (xi_H - 1/6) ]
    beta_{xi_H}^{(1)}   = (1/(16 pi^2)) [ (xi_H - 1/6)(12 lambda_H + 6 y_t^2 - (9/2) g2^2 - (9/10) g1^2)
                                          + lambda_{H phi}(xi_phi - 1/6) ]
    beta_alpha^{(1)}    = (+/- 1/(16 pi^2)) [ (1/2)(xi_phi - 1/6)^2 + 2(xi_H - 1/6)^2 ]
  Both sign conventions for beta_alpha are evaluated and reported explicitly.
  Also checks sign of xi_H(mu) against Higgs-direction tachyonic instability during inflation.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

PI = math.pi
LOOP1 = 1.0 / (16.0 * PI * PI)
LOOP2 = LOOP1 * LOOP1

M_P = 2.435e18  # Reduced Planck mass in GeV
T_MP = math.log(M_P)

# PDG values from task prompt
PDG_CENTRAL = {"M_H": 125.25, "M_t": 172.69, "alpha_s": 0.1179, "M_W": 80.377}
PDG_SIGMA = {"M_H": 0.17, "M_t": 0.30, "alpha_s": 0.0009}

# Threshold matching at mu = M_t from Buttazzo et al. (2013), arXiv:1307.3536
def match_at_mt(M_H, M_t, alpha_s, M_W=80.377):
    dMt = M_t - 173.34
    dMH = M_H - 125.66
    das = (alpha_s - 0.1184) / 0.0007
    dMW = M_W - 80.384

    g3 = 1.1666 + 0.00314 * das - 0.00046 * dMt
    g2 = 0.64822 + 0.00004 * dMt + 0.00011 * dMW
    gp = 0.35761 + 0.00011 * dMt - 0.00021 * dMW
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93558 + 0.00550 * dMt - 0.00042 * das - 0.00042 * dMW
    lamH = 0.12711 + 0.00206 * dMH - 0.00004 * dMt
    return g1, g2, g3, yt, lamH


def sm_2loop_betas(g1, g2, g3, yt, lamH):
    g12, g22, g32, yt2 = g1*g1, g2*g2, g3*g3, yt*yt
    g14, g24, g34, yt4 = g12*g12, g22*g22, g32*g32, yt2*yt2
    l2 = lamH * lamH

    # 1-loop
    bg1_1 = (41.0 / 10.0) * g1 * g12
    bg2_1 = (-19.0 / 6.0) * g2 * g22
    bg3_1 = -7.0 * g3 * g32
    byt_1 = yt * (4.5 * yt2 - (17.0 / 20.0) * g12 - 2.25 * g22 - 8.0 * g32)
    blH_1 = (
        24.0 * l2
        - (9.0 / 5.0 * g12 + 9.0 * g22) * lamH
        + (27.0 / 200.0) * g14
        + (9.0 / 20.0) * g12 * g22
        + (9.0 / 8.0) * g24
        + 12.0 * lamH * yt2
        - 6.0 * yt4
    )

    # 2-loop (Buttazzo et al. 2013 / Machacek-Vaughn)
    bg1_2 = g1 * g12 * ((199.0 / 50.0) * g12 + (27.0 / 10.0) * g22 + (44.0 / 5.0) * g32 - (17.0 / 10.0) * yt2)
    bg2_2 = g2 * g22 * ((9.0 / 10.0) * g12 + (35.0 / 6.0) * g22 + 12.0 * g32 - 1.5 * yt2)
    bg3_2 = g3 * g32 * ((11.0 / 10.0) * g12 + 4.5 * g22 - 26.0 * g32 - 2.0 * yt2)

    byt_2 = yt * (
        -12.0 * yt4
        + yt2 * ((131.0 / 16.0) * g12 + (225.0 / 16.0) * g22 + 36.0 * g32 - 12.0 * lamH)
        + 6.0 * l2
        + (1187.0 / 600.0) * g14
        - (9.0 / 20.0) * g12 * g22
        + (19.0 / 15.0) * g12 * g32
        - (23.0 / 4.0) * g24
        + 9.0 * g22 * g32
        - 108.0 * g34
    )

    blH_2 = (
        -312.0 * l2 * lamH
        - 144.0 * l2 * yt2
        + 36.0 * l2 * (0.6 * g12 + 3.0 * g22)
        - 3.0 * lamH * yt4
        + lamH * yt2 * ((17.0 / 2.0) * g12 + (45.0 / 2.0) * g22 + 80.0 * g32)
        + lamH * ((1883.0 / 200.0) * g14 + (117.0 / 20.0) * g12 * g22 - (73.0 / 8.0) * g24)
        + 30.0 * yt4 * yt2
        - 32.0 * yt4 * g32
        - (8.0 / 5.0) * yt4 * g12
        - (9.0 / 4.0) * yt2 * ((19.0 / 25.0) * g14 - (42.0 / 5.0) * g12 * g22 + g24)
        - (3411.0 / 2000.0) * g14 * g12
        - (1677.0 / 400.0) * g14 * g22
        - (289.0 / 80.0) * g12 * g24
        + (305.0 / 16.0) * g24 * g22
    )

    return (
        LOOP1 * bg1_1 + LOOP2 * bg1_2,
        LOOP1 * bg2_1 + LOOP2 * bg2_2,
        LOOP1 * bg3_1 + LOOP2 * bg3_2,
        LOOP1 * byt_1 + LOOP2 * byt_2,
        LOOP1 * blH_1 + LOOP2 * blH_2,
    )


def rhs_sm(t, y):
    g1, g2, g3, yt, lamH = y
    if max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lamH)) > 10.0:
        return [0.0] * 5
    return list(sm_2loop_betas(g1, g2, g3, yt, lamH))


def rhs_full(t, y, alpha_sign=-1.0):
    g1, g2, g3, yt, lamH, lamHp, lamp, xiH, xip, alpha = y
    # Guard against runaway (caught by terminal event too)
    if max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lamH), abs(lamHp), abs(lamp)) > 15.0:
        return [0.0] * 10

    bg1, bg2, bg3, byt, blH = sm_2loop_betas(g1, g2, g3, yt, lamH)

    g12, g22, g32, yt2 = g1*g1, g2*g2, g3*g3, yt*yt
    g14, g24, yt4 = g12*g12, g22*g22, yt2*yt2
    lH2 = lamH * lamH
    lHp2 = lamHp * lamHp
    lp2 = lamp * lamp

    # 2-loop singlet contribution to yt and lamH
    byt += LOOP2 * (0.25 * lHp2 * yt)
    blH += LOOP1 * (0.5 * lHp2) + LOOP2 * (-5.0 * lamH * lHp2 - 2.0 * lamHp * lHp2)

    # 1-loop & 2-loop beta_{lambda_{H phi}}
    blHp_1 = lamHp * (12.0 * lamH + 6.0 * lamp + 4.0 * lamHp + 6.0 * yt2 - 4.5 * g22 - 0.9 * g12)
    blHp_2 = lamHp * (
        (1671.0 / 400.0) * g14
        + (9.0 / 8.0) * g12 * g22
        - (145.0 / 16.0) * g24
        + 4.25 * g12 * yt2
        + 11.25 * g22 * yt2
        + 40.0 * g32 * yt2
        - 13.5 * yt4
        - 60.0 * lH2
        - 15.0 * lp2
        - 11.0 * lHp2
        - 36.0 * lamH * lamHp
        - 18.0 * lamp * lamHp
        + lamH * (7.2 * g12 + 36.0 * g22 - 36.0 * yt2)
        + lamHp * (1.2 * g12 + 6.0 * g22 - 6.0 * yt2)
    )
    blHp = LOOP1 * blHp_1 + LOOP2 * blHp_2

    # 1-loop & 2-loop beta_{lambda_phi}
    blp_1 = 18.0 * lp2 + 2.0 * lHp2
    blp_2 = -204.0 * lamp * lp2 - 20.0 * lamp * lHp2 - 8.0 * lamHp * lHp2 + lHp2 * (4.8 * g12 + 24.0 * g22 - 24.0 * yt2)
    blp = LOOP1 * blp_1 + LOOP2 * blp_2

    # Curved-space 1-loop RG equations for xi_H, xi_phi, alpha
    # Conformal fixed point: xi = 1/6
    c_xiH = xiH - 1.0 / 6.0
    c_xip = xip - 1.0 / 6.0

    bxiH = LOOP1 * (c_xiH * (12.0 * lamH + 6.0 * yt2 - 4.5 * g22 - 0.9 * g12) + lamHp * c_xip)
    bxip = LOOP1 * (6.0 * lamp * c_xip + 4.0 * lamHp * c_xiH)
    balpha = alpha_sign * LOOP1 * (0.5 * c_xip * c_xip + 2.0 * c_xiH * c_xiH)

    return [bg1, bg2, bg3, byt, blH, blHp, blp, bxiH, bxip, balpha]


def landau_event(t, y, *args):
    # Trigger if any quartic exceeds 4*pi (perturbative Landau pole criterion)
    lamH, lamHp, lamp = y[4], y[5], y[6]
    return 4.0 * PI - max(abs(lamH), abs(lamHp), abs(lamp))

landau_event.terminal = True
landau_event.direction = -1


def integrate_point(M_H, M_t, alpha_s, M_phi, lamHp0, lamp0, xiH0=0.0, xip0=10.0,
                    alpha_over_xi2_0=3.0, alpha_sign=-1.0, save_traj=False):
    g1, g2, g3, yt, lamH = match_at_mt(M_H, M_t, alpha_s)
    t_mt = math.log(M_t)
    t_mphi = math.log(M_phi)

    # Step 1: Pure SM running from M_t to M_phi
    if t_mphi > t_mt:
        sol_sm = solve_ivp(rhs_sm, (t_mt, t_mphi), [g1, g2, g3, yt, lamH],
                           method="Radau", rtol=1e-8, atol=1e-10)
        g1_m, g2_m, g3_m, yt_m, lamH_m = sol_sm.y[:, -1]
        sm_min_lamH = float(np.min(sol_sm.y[4]))
    else:
        g1_m, g2_m, g3_m, yt_m, lamH_m = g1, g2, g3, yt, lamH
        sm_min_lamH = lamH

    alpha0 = alpha_over_xi2_0 * (xip0 ** 2)
    y0 = [g1_m, g2_m, g3_m, yt_m, lamH_m, lamHp0, lamp0, xiH0, xip0, alpha0]

    # Step 2: Coupled SM + singlet + curved-space running from M_phi to M_P
    t_eval = np.linspace(t_mphi, T_MP, 200) if save_traj else None
    sol = solve_ivp(
        rhs_full, (t_mphi, T_MP), y0, args=(alpha_sign,),
        method="Radau", rtol=1e-8, atol=1e-10,
        events=landau_event, t_eval=t_eval
    )

    landau_hit = len(sol.t_events[0]) > 0
    if landau_hit:
        t_lp = float(sol.t_events[0][0])
        mu_lp = math.exp(t_lp)
    else:
        mu_lp = None

    lamH_arr = sol.y[4]
    lamHp_arr = sol.y[5]
    lamp_arr = sol.y[6]
    xiH_arr = sol.y[7]
    xip_arr = sol.y[8]
    alpha_arr = sol.y[9]

    min_lamH = float(min(sm_min_lamH, np.min(lamH_arr)))
    min_lamp = float(np.min(lamp_arr))
    min_lamHp = float(np.min(lamHp_arr))

    # Vacuum stability: lambda_H > 0, lambda_phi > 0, and if lambda_{H phi} < 0, lambda_{H phi}^2 < 4 lambda_H lambda_phi
    bf_ok = True
    for lH, lHp, lp in zip(lamH_arr, lamHp_arr, lamp_arr):
        if lH < 0.0 or lp < 0.0:
            bf_ok = False
            break
        if lHp < 0.0 and (lHp * lHp >= 4.0 * lH * lp):
            bf_ok = False
            break
    if sm_min_lamH < 0.0:
        bf_ok = False

    max_quartic = float(max(np.max(np.abs(lamH_arr)), np.max(np.abs(lamHp_arr)), np.max(np.abs(lamp_arr))))

    # Extract values at H_inf ~ 1e13 GeV (if reached) and M_P (or end)
    def interp_at(mu_target, arr):
        tt = math.log(mu_target)
        if tt < sol.t[0] or tt > sol.t[-1]:
            return float("nan")
        return float(np.interp(tt, sol.t, arr))

    xip_mp = float(xip_arr[-1])
    xiH_mp = float(xiH_arr[-1])
    alpha_mp = float(alpha_arr[-1])
    ratio_mp = alpha_mp / (xip_mp ** 2) if abs(xip_mp) > 1e-12 else float("nan")

    xip_hinf = interp_at(1e13, xip_arr)
    xiH_hinf = interp_at(1e13, xiH_arr)
    alpha_hinf = interp_at(1e13, alpha_arr)
    ratio_hinf = alpha_hinf / (xip_hinf ** 2) if (not math.isnan(xip_hinf) and abs(xip_hinf) > 1e-12) else float("nan")

    res = {
        "M_H": M_H, "M_t": M_t, "alpha_s": alpha_s,
        "M_phi": M_phi, "lamHp0": lamHp0, "lamp0": lamp0,
        "xiH0": xiH0, "xip0": xip0, "alpha_over_xi2_0": alpha_over_xi2_0,
        "alpha_sign": alpha_sign,
        "landau_hit": landau_hit, "mu_lp": mu_lp,
        "max_quartic": max_quartic,
        "min_lamH": min_lamH, "min_lamp": min_lamp, "min_lamHp": min_lamHp,
        "lamH_mp": float(lamH_arr[-1]), "lamHp_mp": float(lamHp_arr[-1]), "lamp_mp": float(lamp_arr[-1]),
        "ew_stable": bool(bf_ok and not landau_hit),
        "xiH_hinf": xiH_hinf, "xip_hinf": xip_hinf, "alpha_hinf": alpha_hinf, "ratio_hinf": ratio_hinf,
        "xiH_mp": xiH_mp, "xip_mp": xip_mp, "alpha_mp": alpha_mp, "ratio_mp": ratio_mp,
        "sweet_spot_hinf": bool((not math.isnan(ratio_hinf)) and (1.0 <= ratio_hinf <= 5.0)),
        "sweet_spot_mp": bool((not math.isnan(ratio_mp)) and (1.0 <= ratio_mp <= 5.0)),
    }
    if save_traj:
        res["traj_mu"] = np.exp(sol.t).tolist()
        res["traj_lamH"] = lamH_arr.tolist()
        res["traj_lamHp"] = lamHp_arr.tolist()
        res["traj_lamp"] = lamp_arr.tolist()
        res["traj_xiH"] = xiH_arr.tolist()
        res["traj_xip"] = xip_arr.tolist()
        res["traj_alpha"] = alpha_arr.tolist()
    return res


def run_pure_sm_check():
    """Verify pure SM 2-loop running and instability scale across PDG +/- 2 sigma."""
    cases = [
        ("central", PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"]),
        ("worst_1sigma", PDG_CENTRAL["M_H"] - PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - PDG_SIGMA["alpha_s"]),
        ("best_1sigma", PDG_CENTRAL["M_H"] + PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + PDG_SIGMA["alpha_s"]),
        ("worst_2sigma", PDG_CENTRAL["M_H"] - 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - 2*PDG_SIGMA["alpha_s"]),
        ("best_2sigma", PDG_CENTRAL["M_H"] + 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + 2*PDG_SIGMA["alpha_s"]),
    ]
    out = {}
    for name, mh, mt, a_s in cases:
        g1, g2, g3, yt, lH = match_at_mt(mh, mt, a_s)
        t_mt = math.log(mt)
        t_eval = np.linspace(t_mt, T_MP, 400)
        sol = solve_ivp(rhs_sm, (t_mt, T_MP), [g1, g2, g3, yt, lH],
                        method="Radau", rtol=1e-9, atol=1e-11, t_eval=t_eval)
        lH_arr = sol.y[4]
        neg_idx = np.where(lH_arr < 0)[0]
        lam_I = float(math.exp(sol.t[neg_idx[0]])) if len(neg_idx) > 0 else None
        out[name] = {
            "M_H": mh, "M_t": mt, "alpha_s": a_s,
            "lamH_mt": float(lH),
            "lamH_mp": float(lH_arr[-1]),
            "min_lamH": float(np.min(lH_arr)),
            "Lambda_I_GeV": lam_I,
        }
    return out


def main():
    print("=== 1. Pure SM 2-Loop Check ===")
    sm_check = run_pure_sm_check()
    for k, v in sm_check.items():
        li = f"{v['Lambda_I_GeV']:.2e} GeV" if v["Lambda_I_GeV"] else "Stable"
        print(f"  {k:13s}: lamH(Mt)={v['lamH_mt']:.5f}, lamH(MP)={v['lamH_mp']:.5f}, min={v['min_lamH']:.5f}, Lambda_I={li}")

    print("\n=== 2. Benchmark Running of (xi_phi, xi_H, alpha, alpha/xi_phi^2) ===")
    # Test W34-A5 benchmark: M_phi=1 TeV, lamHp=0.32, lamp=0.01, xi_H0=0, xi_phi0=10, alpha/xi^2 in [1, 3, 5]
    bench_results = []
    for alpha_sign, sname in [(-1.0, "QFT_neg"), (+1.0, "prompt_pos")]:
        for r0 in [1.0, 2.0, 3.0, 5.0]:
            for xip0 in [1.0, 10.0, 100.0]:
                res = integrate_point(
                    PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"],
                    M_phi=1e3, lamHp0=0.32, lamp0=0.01, xiH0=0.0, xip0=xip0,
                    alpha_over_xi2_0=r0, alpha_sign=alpha_sign
                )
                res["sign_label"] = sname
                bench_results.append(res)
                if xip0 == 10.0:
                    print(f"  sign={sname:10s} r0={r0:.1f} xip0={xip0:5.1f} -> "
                          f"xip(MP)={res['xip_mp']:7.3f}, xiH(MP)={res['xiH_mp']:7.3f}, "
                          f"alpha/xi^2(Hinf)={res['ratio_hinf']:6.3f}, alpha/xi^2(MP)={res['ratio_mp']:6.3f}, "
                          f"EW_ok={res['ew_stable']}")

    print("\n=== 3. xi_H(M_phi) & Tachyonic Instability Scan ===")
    xiH_scan = []
    for xiH0 in [-1.0, -0.5, -0.1, 0.0, 1.0/6.0, 1.0, 5.0]:
        for lamHp0 in [0.25, 0.30, 0.35]:
            res = integrate_point(
                PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"],
                M_phi=1e3, lamHp0=lamHp0, lamp0=0.01, xiH0=xiH0, xip0=10.0,
                alpha_over_xi2_0=3.0, alpha_sign=-1.0
            )
            xiH_scan.append(res)
            print(f"  lamHp0={lamHp0:.2f} xiH0={xiH0:6.3f} -> "
                  f"xiH(Hinf)={res['xiH_hinf']:7.4f}, xiH(MP)={res['xiH_mp']:7.4f}, "
                  f"xip(MP)={res['xip_mp']:7.3f}, ratio(MP)={res['ratio_mp']:6.3f}, "
                  f"EW_ok={res['ew_stable']}")

    print("\n=== 4. Full Grid Scan: (M_phi, lambda_{H phi}, PDG sigma) ===")
    M_phi_grid = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]
    lamHp_grid = [0.15, 0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    lamp_grid = [0.001, 0.01, 0.05]
    pdg_cases = [
        ("central", PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"]),
        ("minus1sig_stab", PDG_CENTRAL["M_H"] - PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - PDG_SIGMA["alpha_s"]),
        ("plus1sig_stab", PDG_CENTRAL["M_H"] + PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + PDG_SIGMA["alpha_s"]),
        ("minus2sig_stab", PDG_CENTRAL["M_H"] - 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] + 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] - 2*PDG_SIGMA["alpha_s"]),
        ("plus2sig_stab", PDG_CENTRAL["M_H"] + 2*PDG_SIGMA["M_H"], PDG_CENTRAL["M_t"] - 2*PDG_SIGMA["M_t"], PDG_CENTRAL["alpha_s"] + 2*PDG_SIGMA["alpha_s"]),
    ]

    grid_rows = []
    for pdg_name, mh, mt, a_s in pdg_cases:
        for M_phi in M_phi_grid:
            for lamHp0 in lamHp_grid:
                for lamp0 in lamp_grid:
                    res = integrate_point(
                        mh, mt, a_s, M_phi=M_phi, lamHp0=lamHp0, lamp0=lamp0,
                        xiH0=0.0, xip0=10.0, alpha_over_xi2_0=3.0, alpha_sign=-1.0
                    )
                    res["pdg_case"] = pdg_name
                    grid_rows.append(res)

    # Summarize surviving window per (pdg_case, M_phi, lamp0=0.01)
    print("\n  Surviving lambda_{H phi} range at lambda_phi(M_phi)=0.01 (no Landau pole below M_P, EW stable):")
    surviving_summary = []
    for pdg_name, _, _, _ in pdg_cases:
        for M_phi in M_phi_grid:
            sub = [r for r in grid_rows if r["pdg_case"] == pdg_name and r["M_phi"] == M_phi and r["lamp0"] == 0.01]
            ok = [r["lamHp0"] for r in sub if r["ew_stable"]]
            lp = [r["lamHp0"] for r in sub if r["landau_hit"]]
            row = {
                "pdg_case": pdg_name,
                "M_phi_GeV": M_phi,
                "lamp0": 0.01,
                "surviving_lamHp": ok,
                "min_lamHp": min(ok) if ok else None,
                "max_lamHp": max(ok) if ok else None,
                "landau_lamHp": lp,
            }
            surviving_summary.append(row)
            if pdg_name in ("central", "minus1sig_stab", "minus2sig_stab"):
                if ok:
                    print(f"    {pdg_name:15s} M_phi={M_phi:8.1e} -> lamHp in [{min(ok):.2f}, {max(ok):.2f}] (Landau >= {min(lp):.2f})" if lp else
                          f"    {pdg_name:15s} M_phi={M_phi:8.1e} -> lamHp in [{min(ok):.2f}, {max(ok):.2f}] (no Landau)")
                else:
                    print(f"    {pdg_name:15s} M_phi={M_phi:8.1e} -> NONE")

    print("\n=== 5. High-xi_phi Sensitivity & lambda_phi(M_phi) Effect on alpha/xi_phi^2 ===")
    ratio_scan = []
    for lamp0 in [0.001, 0.01, 0.05, 0.10, 0.20]:
        for alpha_sign, sname in [(-1.0, "QFT_neg"), (+1.0, "prompt_pos")]:
            res = integrate_point(
                PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"],
                M_phi=1e3, lamHp0=0.32, lamp0=lamp0, xiH0=0.0, xip0=10.0,
                alpha_over_xi2_0=1.5, alpha_sign=alpha_sign
            )
            res["sign_label"] = sname
            ratio_scan.append(res)
            print(f"  sign={sname:10s} lamp0={lamp0:.3f} -> xip(MP)={res['xip_mp']:7.3f}, "
                  f"alpha(MP)/xip(MP)^2={res['ratio_mp']:6.3f} (from 1.500), "
                  f"sweet={res['sweet_spot_mp']}, EW_ok={res['ew_stable']}")

    # Save trajectory for central benchmark
    traj_neg = integrate_point(
        PDG_CENTRAL["M_H"], PDG_CENTRAL["M_t"], PDG_CENTRAL["alpha_s"],
        M_phi=1e3, lamHp0=0.32, lamp0=0.01, xiH0=0.0, xip0=10.0,
        alpha_over_xi2_0=3.0, alpha_sign=-1.0, save_traj=True
    )

    # Save JSON and CSV outputs
    summary = {
        "sm_check": sm_check,
        "bench_results": bench_results,
        "xiH_scan": xiH_scan,
        "surviving_summary": surviving_summary,
        "ratio_scan": ratio_scan,
        "traj_benchmark_qft_neg": traj_neg,
    }
    with open("w35_a2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fieldnames = [
        "pdg_case", "M_H", "M_t", "alpha_s", "M_phi", "lamHp0", "lamp0",
        "xiH0", "xip0", "alpha_over_xi2_0", "ew_stable", "landau_hit", "mu_lp",
        "max_quartic", "min_lamH", "lamH_mp", "lamHp_mp", "lamp_mp",
        "xiH_hinf", "xip_hinf", "ratio_hinf", "xiH_mp", "xip_mp", "ratio_mp",
        "sweet_spot_hinf", "sweet_spot_mp"
    ]
    with open("w35_a2_grid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in grid_rows:
            writer.writerow({k: r.get(k) for k in fieldnames})

    print("\nSaved w35_a2_summary.json and w35_a2_grid.csv")


if __name__ == "__main__":
    main()
