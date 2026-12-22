#!/usr/bin/env python3
"""
Wave 31 Track A6: Full coupled 2-loop SM + 1-loop FQG + 1 real singlet S RGEs.
Checks EW vacuum stability (lambda_H > 0), singlet stability (lambda_S > 0),
boundedness from below (lambda_HS > -sqrt(lambda_H * lambda_S)), perturbativity
(|lambda_i| < 4*pi), and absence of xi_H, xi_S, f_0^2 Landau poles up to M_P.

Conventions:
  V(H, S) = lambda_H (H^dagger H)^2 + lambda_HS (H^dagger H) S^2 + (lambda_S / 4) S^4
  L_grav  = (M_P^2 / 2) R + (1 / (6 f_0^2)) R^2 - (1 / (2 f_2^2)) C_{mu nu rho sigma}^2
            - xi_H (H^dagger H) R - (1/2) xi_S S^2 R
  (Salvio & Strumia arXiv:1403.4226 / 1705.03896 conventions; conformal point xi = -1/6)
  GUT normalization for hypercharge: g_1 = sqrt(5/3) g'
"""

import csv
import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp

OUT_DIR = "/working_dir/c_43a67360f7b0493f"
os.makedirs(OUT_DIR, exist_ok=True)

# Physical constants and PDG/Buttazzo central inputs
M_Z = 91.1876       # GeV
M_T = 172.69        # GeV
M_H = 125.25        # GeV
ALPHA_S_MZ = 0.1179
M_P = 2.435e18      # Reduced Planck mass (GeV)
M_P_FULL = 1.2209e19

T_START = 0.0                  # mu = M_T
T_END = math.log(M_P / M_T)    # ln(M_P / M_T) ~ 37.185
T_FULL_MP = math.log(M_P_FULL / M_T)

# Buttazzo et al. (2013) [arXiv:1307.3536] NNLO matching at mu = M_t
def sm_initial_conditions(mt=M_T, mh=M_H, alpha_s=ALPHA_S_MZ):
    g3 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (mt - 173.34)
    g2 = 0.64779 + 0.00004 * (mt - 173.34) + 0.00011 * (80.384 - 80.377) / 0.015
    gp = 0.35830 + 0.00011 * (mt - 173.34) - 0.00020 * (80.384 - 80.377) / 0.015
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = (0.93690 + 0.00556 * (mt - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007)
    lam_h = (0.12604 + 0.00206 * (mh - 125.15) - 0.00004 * (mt - 173.34))
    return g1, g2, g3, yt, lam_h

# Starobinsky scalaron coupling f_0 from A_s = 2.1e-9:
# M / M_P ~ 1.3e-5, alpha_R = 1/(6 f_0^2) = M_P^2 / (12 M^2) => f_0 = sqrt(2) M / M_P ~ 1.84e-5
F0_STAROBINSKY = 1.84e-5
INV16PI2 = 1.0 / (16.0 * math.pi**2)
INV16PI2_SQ = INV16PI2**2

def beta_rhs(t, y, include_fqg=True, use_m2_threshold=False):
    """
    y = [g1, g2, g3, yt, lam_h, lam_hs, lam_s, xi_h, xi_s, f0_sq, f2_sq]
    """
    g1, g2, g3, yt, lam_h, lam_hs, lam_s, xi_h, xi_s, f0_sq, f2_sq = y

    # Guard against numerical blow-up during adaptive step trials
    if (abs(lam_h) > 1e3 or abs(lam_hs) > 1e3 or abs(lam_s) > 1e3 or
        abs(xi_h) > 1e6 or abs(xi_s) > 1e6 or
        f0_sq > 1e3 or f2_sq > 1e3 or f0_sq < 0.0 or f2_sq < 0.0 or
        abs(yt) > 1e2 or abs(g1) > 1e2 or abs(g2) > 1e2 or abs(g3) > 1e2):
        return np.zeros(11)

    g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
    g1_4, g2_4, g3_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2
    yt_2, yt_4 = yt*yt, yt**4

    # 1-loop gauge (singlet S is gauge neutral)
    dg1 = INV16PI2 * (41.0 / 10.0) * g1_2 * g1
    dg2 = INV16PI2 * (-19.0 / 6.0) * g2_2 * g2
    dg3 = INV16PI2 * (-7.0) * g3_2 * g3

    # 2-loop gauge
    dg1 += INV16PI2_SQ * g1_2 * g1 * (
        (199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2
    )
    dg2 += INV16PI2_SQ * g2_2 * g2 * (
        (9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2
    )
    dg3 += INV16PI2_SQ * g3_2 * g3 * (
        (11.0/10.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2
    )

    # 1-loop top Yukawa
    dyt = INV16PI2 * yt * (4.5*yt_2 - (17.0/20.0)*g1_2 - 2.25*g2_2 - 8.0*g3_2)
    # 2-loop top Yukawa (including +1/2 lam_hs^2 portal contribution)
    dyt += INV16PI2_SQ * yt * (
        -12.0*yt_4
        + yt_2 * ((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2 - 12.0*lam_h)
        + 6.0*lam_h*lam_h + 0.5*lam_hs*lam_hs
        + (1187.0/600.0)*g1_4 - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
        - (23.0/4.0)*g2_4 + 9.0*g2_2*g3_2 - 108.0*g3_4
    )

    # 1-loop Higgs quartic (V = lam_h |H|^4 + lam_hs |H|^2 S^2 + lam_s/4 S^4)
    dlam_h = INV16PI2 * (
        24.0*lam_h*lam_h + 12.0*lam_h*yt_2 - 6.0*yt_4
        - 3.0*lam_h*(0.6*g1_2 + 3.0*g2_2)
        + (3.0/8.0)*(0.6*g1_2 + g2_2)**2 + 0.75*g2_4
        + 2.0*lam_hs*lam_hs
    )
    # 2-loop Higgs quartic (Buttazzo et al. 2013 + portal 2-loop terms)
    dlam_h += INV16PI2_SQ * (
        -312.0*lam_h**3 - 144.0*lam_h*lam_h*yt_2 - 3.0*lam_h*yt_4 + 30.0*yt_4*yt_2
        + lam_h*lam_h*((108.0/5.0)*g1_2 + 108.0*g2_2)
        + lam_h*yt_2*(8.5*g1_2 + 22.5*g2_2 + 80.0*g3_2)
        - yt_4*(1.6*g1_2 + 32.0*g3_2)
        + lam_h*((1887.0/200.0)*g1_4 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_4)
        - 0.75*yt_2*(3.8*g1_4 - 4.2*g1_2*g2_2 + 0.75*g2_4)
        - (3411.0/2000.0)*g1_4*g1_2 - (1677.0/400.0)*g1_4*g2_2
        - (289.0/80.0)*g1_2*g2_4 + (305.0/16.0)*g2_4*g2_2
        - 20.0*lam_h*lam_hs*lam_hs - 8.0*lam_hs**3
    )

    # 1-loop singlet portal and self-coupling
    dlam_hs = INV16PI2 * lam_hs * (
        12.0*lam_h + 6.0*lam_s + 8.0*lam_hs + 6.0*yt_2 - 0.9*g1_2 - 4.5*g2_2
    )
    dlam_s = INV16PI2 * (18.0*lam_s*lam_s + 8.0*lam_hs*lam_hs)

    # 1-loop non-minimal couplings (SM + singlet sector)
    dxi_h = INV16PI2 * (
        (xi_h + 1.0/6.0) * (12.0*lam_h + 6.0*yt_2 - 0.9*g1_2 - 4.5*g2_2)
        + 2.0*lam_hs*(xi_s + 1.0/6.0)
    )
    dxi_s = INV16PI2 * (
        (xi_s + 1.0/6.0) * (6.0*lam_s)
        + 8.0*lam_hs*(xi_h + 1.0/6.0)
    )

    df0_sq = 0.0
    df2_sq = 0.0

    if include_fqg and f0_sq > 0.0 and f2_sq > 0.0:
        mu = M_T * math.exp(t)
        m2 = math.sqrt(0.5 * f2_sq) * M_P
        active_grav = (mu >= m2) if use_m2_threshold else True

        if active_grav:
            # Salvio & Strumia (1403.4226) 1-loop quadratic gravity beta functions
            # SM + 1 real singlet: N_V = 12, N_f = 45, N_s = 5
            f2_4 = f2_sq * f2_sq
            f0_4 = f0_sq * f0_sq
            c_h = 1.0 + 6.0 * xi_h
            c_s = 1.0 + 6.0 * xi_s

            # f2^2 is asymptotically free
            df2_sq = INV16PI2 * (-f2_4) * (541.0 / 30.0)

            # f0^2 has a positive beta function (Landau pole risk)
            df0_sq = INV16PI2 * (
                (5.0/3.0)*f2_4 + 5.0*f2_sq*f0_sq + (5.0/6.0)*f0_4
                + 0.5*f0_4*(4.0*c_h*c_h + c_s*c_s)
            )

            # Gravitational contributions to non-minimal couplings (xi_H, xi_S)
            # Notice the -(5/3) (f2^4 / f0^2) xi term which drives exponential runaway for large f2!
            dxi_h += INV16PI2 * (
                -(5.0/3.0)*(f2_4 / f0_sq)*xi_h
                + f0_sq*xi_h*(xi_h + 1.0/6.0)*(xi_h + 2.0/3.0)*6.0
            )
            dxi_s += INV16PI2 * (
                -(5.0/3.0)*(f2_4 / f0_sq)*xi_s
                + f0_sq*xi_s*(xi_s + 1.0/6.0)*(xi_s + 2.0/3.0)*6.0
            )

            # Gravitational contributions to scalar quartics
            dlam_h += INV16PI2 * (
                xi_h*xi_h*(5.0*f2_4 + f0_4*c_h*c_h)
                - lam_h*(5.0*f2_sq + (1.0/3.0)*f0_sq*c_h*c_h)
            )
            dlam_s += INV16PI2 * (
                2.0*xi_s*xi_s*(5.0*f2_4 + f0_4*c_s*c_s)
                - lam_s*(5.0*f2_sq + (1.0/3.0)*f0_sq*c_s*c_s)
            )
            dlam_hs += INV16PI2 * (
                xi_h*xi_s*(5.0*f2_4 + f0_4*c_h*c_s)
                - lam_hs*(5.0*f2_sq + (1.0/6.0)*f0_sq*(c_h*c_h + c_s*c_s))
            )

    return np.array([dg1, dg2, dg3, dyt, dlam_h, dlam_hs, dlam_s, dxi_h, dxi_s, df0_sq, df2_sq])


def run_single(f2, lam_hs, lam_s, xi_h, xi_s, f0=F0_STAROBINSKY,
               include_fqg=True, use_m2_threshold=False, t_eval_n=200):
    g1, g2, g3, yt, lam_h = sm_initial_conditions()
    y0 = np.array([g1, g2, g3, yt, lam_h, lam_hs, lam_s, xi_h, xi_s, f0*f0, f2*f2], dtype=float)
    t_eval = np.linspace(T_START, T_END, t_eval_n)

    def blowup_event(t, y):
        max_lam = max(abs(y[4]), abs(y[5]), abs(y[6]))
        max_xi = max(abs(y[7]), abs(y[8]))
        if max_lam > 4.0*math.pi or max_xi > 1e4 or y[9] > 4.0*math.pi:
            return -1.0
        return 1.0
    blowup_event.terminal = True

    sol = solve_ivp(
        lambda t, y: beta_rhs(t, y, include_fqg=include_fqg, use_m2_threshold=use_m2_threshold),
        (T_START, T_END), y0, method="Radau", t_eval=t_eval,
        rtol=1e-7, atol=1e-9, events=blowup_event
    )

    ts = sol.t
    ys = sol.y
    completed = bool(len(ts) > 0 and ts[-1] >= T_END - 1e-3)

    lam_h_arr = ys[4]
    lam_hs_arr = ys[5]
    lam_s_arr = ys[6]
    xi_h_arr = ys[7]
    xi_s_arr = ys[8]
    f0_sq_arr = ys[9]
    f2_sq_arr = ys[10]

    min_lam_h = float(np.min(lam_h_arr))
    min_lam_s = float(np.min(lam_s_arr))
    max_abs_lam = float(max(np.max(np.abs(lam_h_arr)), np.max(np.abs(lam_hs_arr)), np.max(np.abs(lam_s_arr))))
    max_abs_xi_h = float(np.max(np.abs(xi_h_arr)))
    max_abs_xi_s = float(np.max(np.abs(xi_s_arr)))
    max_f0_sq = float(np.max(f0_sq_arr))

    # Instability scale (first mu where lam_h < 0)
    neg_idx = np.where(lam_h_arr < 0.0)[0]
    mu_instab = float(M_T * math.exp(ts[neg_idx[0]])) if len(neg_idx) > 0 else None

    # Bounded from below check (where both lam_h > 0 and lam_s > 0)
    bfb_ok = bool(np.all(lam_h_arr > 0.0) and np.all(lam_s_arr > 0.0) and
                  np.all(lam_hs_arr > -np.sqrt(np.maximum(lam_h_arr * lam_s_arr, 0.0))))

    ew_stable = bool(completed and min_lam_h > 0.0)
    perturbative = bool(completed and max_abs_lam < 4.0*math.pi)
    no_landau_xi = bool(completed and max_abs_xi_h < 1e4 and max_abs_xi_s < 1e4)
    no_landau_f0 = bool(completed and max_f0_sq < 4.0*math.pi)
    all_pass = bool(ew_stable and bfb_ok and perturbative and no_landau_xi and no_landau_f0)

    failure_mode = "PASS"
    if not all_pass:
        reasons = []
        if not ew_stable:
            reasons.append("EW_INSTAB")
        if not bfb_ok and ew_stable:
            reasons.append("BFB_FAIL")
        if not perturbative:
            reasons.append("NON_PERT")
        if not no_landau_xi:
            reasons.append("XI_LANDAU")
        if not no_landau_f0:
            reasons.append("F0_LANDAU")
        if not completed and not reasons:
            reasons.append("ODE_ABORT")
        failure_mode = "|".join(reasons)

    return {
        "f2": f2, "lam_hs": lam_hs, "lam_s": lam_s, "xi_h": xi_h, "xi_s": xi_s,
        "f0": f0, "use_m2_threshold": use_m2_threshold,
        "completed": completed,
        "t_end_reached": float(ts[-1]),
        "mu_end_GeV": float(M_T * math.exp(ts[-1])),
        "mu_instab_GeV": mu_instab,
        "min_lam_h": min_lam_h,
        "lam_h_MP": float(lam_h_arr[-1]),
        "lam_hs_MP": float(lam_hs_arr[-1]),
        "lam_s_MP": float(lam_s_arr[-1]),
        "xi_h_MP": float(xi_h_arr[-1]),
        "xi_s_MP": float(xi_s_arr[-1]),
        "max_abs_lam": max_abs_lam,
        "max_abs_xi_h": max_abs_xi_h,
        "max_abs_xi_s": max_abs_xi_s,
        "max_f0_sq": max_f0_sq,
        "f2_MP": float(math.sqrt(max(f2_sq_arr[-1], 0.0))),
        "ew_stable": ew_stable,
        "bfb_ok": bfb_ok,
        "perturbative": perturbative,
        "no_landau_xi": no_landau_xi,
        "no_landau_f0": no_landau_f0,
        "all_pass": all_pass,
        "failure_mode": failure_mode,
    }

def main():
    print("=== 1. Pure SM 2-loop baseline sanity check ===")
    sm_base = run_single(f2=0.0, lam_hs=0.0, lam_s=0.0, xi_h=0.0, xi_s=0.0, include_fqg=False)
    print(json.dumps(sm_base, indent=2))

    # Pure FQG+SM (lam_hs = 0, lam_s = 0) at f2 values
    print("\n=== 2. Pure FQG+SM baseline (no singlet portal) ===")
    fqg_sm_no_thresh = []
    fqg_sm_thresh = []
    for f2 in [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5]:
        r1 = run_single(f2=f2, lam_hs=0.0, lam_s=0.0, xi_h=0.0, xi_s=0.0, use_m2_threshold=False)
        r2 = run_single(f2=f2, lam_hs=0.0, lam_s=0.0, xi_h=0.0, xi_s=0.0, use_m2_threshold=True)
        fqg_sm_no_thresh.append(r1)
        fqg_sm_thresh.append(r2)
        print(f"  f2={f2:6g} | no_thresh: {r1['failure_mode']:20s} min_lamH={r1['min_lam_h']:+.5f} max_xiH={r1['max_abs_xi_h']:.2e} "
              f"| m2_thresh: {r2['failure_mode']:20s} min_lamH={r2['min_lam_h']:+.5f}")

    # Systematic grid scan: (f2, lam_hs, lam_s, xi_h, xi_s)
    # Using physically motivated M_2 threshold matching (so FQG graviton loops turn on at mu >= f2*M_P/sqrt(2))
    # AND testing a representative slice without M_2 threshold (full agravity from M_t).
    print("\n=== 3. Systematic Grid Scan: FQG + SM + 1 real singlet S (M_2 threshold matched) ===")
    f2_grid = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3]
    lam_hs_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    lam_s_grid = [0.01, 0.10, 0.50]
    xi_h_grid = [-1.0/6.0, 0.0, 1.0]
    xi_s_grid = [-1.0/6.0, 0.0, 10.0]

    # Run grid with M_2 threshold matching
    results_thresh = []
    n_pass = 0
    for f2 in f2_grid:
        for lam_hs in lam_hs_grid:
            for lam_s in lam_s_grid:
                for xi_h in xi_h_grid:
                    for xi_s in xi_s_grid:
                        res = run_single(f2, lam_hs, lam_s, xi_h, xi_s, use_m2_threshold=True)
                        results_thresh.append(res)
                        if res["all_pass"]:
                            n_pass += 1

    print(f"Total M2-threshold grid points: {len(results_thresh)} | ALL PASS: {n_pass} ({100.0*n_pass/len(results_thresh):.1f}%)")

    # Save full CSV
    csv_path = os.path.join(OUT_DIR, "rge_grid_m2thresh.csv")
    fieldnames = list(results_thresh[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results_thresh)

    # Breakdown by lam_hs
    print("\nBreakdown by lambda_HS (M2-threshold matched):")
    by_lhs = {}
    for lhs in lam_hs_grid:
        sub = [r for r in results_thresh if r["lam_hs"] == lhs]
        p = sum(1 for r in sub if r["all_pass"])
        ew = sum(1 for r in sub if r["ew_stable"])
        np_fail = sum(1 for r in sub if not r["perturbative"])
        xi_fail = sum(1 for r in sub if not r["no_landau_xi"])
        f0_fail = sum(1 for r in sub if not r["no_landau_f0"])
        by_lhs[str(lhs)] = {"total": len(sub), "all_pass": p, "ew_stable": ew,
                            "non_pert": np_fail, "xi_landau": xi_fail, "f0_landau": f0_fail}
        print(f"  lam_HS={lhs:.2f}: PASS={p:3d}/{len(sub)} | EW_ok={ew:3d} | non_pert={np_fail:3d} | xi_pole={xi_fail:3d} | f0_pole={f0_fail:3d}")

    # Breakdown by f2
    print("\nBreakdown by f_2 (M2-threshold matched):")
    by_f2 = {}
    for f2 in f2_grid:
        sub = [r for r in results_thresh if r["f2"] == f2]
        p = sum(1 for r in sub if r["all_pass"])
        xi_fail = sum(1 for r in sub if not r["no_landau_xi"])
        f0_fail = sum(1 for r in sub if not r["no_landau_f0"])
        by_f2[str(f2)] = {"total": len(sub), "all_pass": p, "xi_landau": xi_fail, "f0_landau": f0_fail}
        print(f"  f2={f2:6g}: PASS={p:3d}/{len(sub)} | xi_pole={xi_fail:3d} | f0_pole={f0_fail:3d}")

    # Now run unthresholded Salvio-Strumia agravity slice (from M_t to M_P)
    print("\n=== 4. Unthresholded FQG slice (active from M_t to M_P) ===")
    results_nothresh = []
    for f2 in [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1]:
        for lam_hs in [0.0, 0.15, 0.25, 0.35]:
            for xi_h in [-1.0/6.0, 0.0, 1.0]:
                res = run_single(f2, lam_hs, 0.10, xi_h, 0.0, use_m2_threshold=False)
                results_nothresh.append(res)
    nt_pass = sum(1 for r in results_nothresh if r["all_pass"])
    print(f"Total unthresholded slice points: {len(results_nothresh)} | ALL PASS: {nt_pass}/{len(results_nothresh)}")
    for f2 in [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1]:
        sub = [r for r in results_nothresh if r["f2"] == f2]
        p = sum(1 for r in sub if r["all_pass"])
        xi_fail = sum(1 for r in sub if not r["no_landau_xi"])
        print(f"  f2={f2:6g}: PASS={p:2d}/{len(sub)} | xi_pole={xi_fail:2d}")

    # Save JSON summary
    summary = {
        "sm_baseline": sm_base,
        "fqg_sm_no_thresh": fqg_sm_no_thresh,
        "fqg_sm_thresh": fqg_sm_thresh,
        "grid_m2thresh_total": len(results_thresh),
        "grid_m2thresh_pass": n_pass,
        "grid_m2thresh_by_lam_hs": by_lhs,
        "grid_m2thresh_by_f2": by_f2,
        "grid_nothresh_total": len(results_nothresh),
        "grid_nothresh_pass": nt_pass,
        "grid_nothresh_results": results_nothresh,
        "sample_passing_benchmarks": [r for r in results_thresh if r["all_pass"]][:5],
    }
    json_path = os.path.join(OUT_DIR, "rge_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
