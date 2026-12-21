#!/usr/bin/env python3
"""
Wave 13 Agent 1: Complete Quantitative Analysis of Self-Consistent eta_h(r),
Bi-Metric Mass Shift (mu_h), Split-Symmetry Violation (delta_split),
Order Convergence (N=6,8,10), Pade Poles, RG Flow to k_inf, and Global Stability.
"""

import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from scipy.interpolate import pade
import warnings
warnings.filterwarnings("ignore")

# Physical anchors (Waves 10-12)
M_ST = 1.2391e-5
H_INF = 6.116e-6
GAMMA3_PLANCK_2SIG = 3.075e-6
G1_INF_PHYS = 0.5 / (H_INF**2)
G2_INF_PHYS = 1.0 / (12.0 * M_ST**2)

import wave13_fR_bimetric_eta as base


def solve_fp_robust(N=8, reg_type="Type-I", eta_mode="const", eta_0=-1.0,
                    mu_h=0.0, space="H4", delta_split=0.0):
    """
    Robust multi-seed continuation solver N=2 -> N=3 -> ... -> N.
    Returns the converged fixed point with lowest residual and physical #rel.
    """
    seeds_n2 = [
        np.array([0.002, -0.015, 0.002]),
        np.array([0.005, -0.025, 0.005]),
        np.array([0.002, -0.008, -0.002]),
        np.array([-0.002, -0.001, -0.0002]),
        np.array([-0.001, -0.0005, -0.0001]),
        np.array([0.001, -0.002, -0.0005]),
        np.array([0.003, -0.010, -0.001]),
        np.array([0.007, -0.030, -0.003]),
        np.array([-0.0005, -0.0003, -0.0001]),
    ]
    beta2, _ = base.make_flow_model(2, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
    candidates_2 = []
    for s in seeds_n2:
        sol = root(beta2, s, method="hybr", tol=1e-14)
        res = float(np.max(np.abs(beta2(sol.x))))
        if res < 1e-11 and np.all(np.isfinite(sol.x)) and sol.x[1] < 0:
            # deduplicate
            if not any(np.linalg.norm(sol.x - c) < 1e-5 for c in candidates_2):
                candidates_2.append(sol.x.copy())

    best_tuple = None
    for g2 in candidates_2:
        g_cur = g2.copy()
        ok = True
        for n_cur in range(3, N + 1):
            beta_n, _ = base.make_flow_model(n_cur, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
            x0 = np.zeros(n_cur + 1)
            x0[:n_cur] = g_cur
            sol = root(beta_n, x0, method="hybr", tol=1e-14)
            res = float(np.max(np.abs(beta_n(sol.x))))
            if res > 1e-10:
                sol2 = root(beta_n, x0, method="lm", tol=1e-14)
                res2 = float(np.max(np.abs(beta_n(sol2.x))))
                if res2 < res:
                    sol, res = sol2, res2
            if res > 1e-9 or not np.all(np.isfinite(sol.x)):
                ok = False
                break
            g_cur = sol.x.copy()
        if ok:
            beta_N, eval_eta = base.make_flow_model(N, reg_type, eta_mode, eta_0, mu_h, space, delta_split)
            res_N = float(np.max(np.abs(beta_N(g_cur))))
            J = base.numerical_jacobian(beta_N, g_cur)
            thetas = -np.linalg.eigvals(J)
            thetas = thetas[np.argsort(-thetas.real)]
            n_rel = int(np.sum(thetas.real > 0))
            cand = (g_cur, res_N, thetas, n_rel, eval_eta)
            if best_tuple is None:
                best_tuple = cand
            else:
                # Prefer #rel closer to 2, then smaller residual
                if abs(n_rel - 2) < abs(best_tuple[3] - 2) or (
                    abs(n_rel - 2) == abs(best_tuple[3] - 2) and res_N < best_tuple[1]
                ):
                    best_tuple = cand

    if best_tuple is None:
        return None, 1e99, None, None, None
    return best_tuple


def main():
    print("=" * 102)
    print("WAVE 13 AGENT 1: ROBUST SELF-CONSISTENT eta_h(r) & BI-METRIC f(R) FRG VERIFICATION")
    print("=" * 102)

    # 1. Fixed-point scan across baseline, SC_kin, SC_2pt, and bi-metric shifts
    cases = [
        ("A1: H4 T-I const (eta=-1)",     8, "Type-I",  "const",           -1.0,  0.0, "H4", 0.0),
        ("A2: H4 T-II const (eta=-1)",    8, "Type-II", "const",           -1.0,  0.0, "H4", 0.0),
        ("B1: H4 T-I SC_kin (eta0=-2)",   8, "Type-I",  "SC_kin",          -2.0,  0.0, "H4", 0.0),
        ("B2: H4 T-II SC_kin (eta0=-2)",  8, "Type-II", "SC_kin",          -2.0,  0.0, "H4", 0.0),
        ("C1: H4 T-I SC_2pt (eta0=-2)",   8, "Type-I",  "SC_2pt",          -2.0,  0.0, "H4", 0.0),
        ("C2: H4 T-II SC_2pt (eta0=-2)",  8, "Type-II", "SC_2pt",          -2.0,  0.0, "H4", 0.0),
        ("D1: H4 T-I SC_2pt mu=-0.3",     8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
        ("D2: H4 T-I SC_2pt mu=-0.5",     8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.5, "H4", 0.0),
        ("D3: H4 T-I SC_2pt mu=-0.7",     8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.7, "H4", 0.0),
        ("D4: H4 T-I SC_2pt ds=+0.4",     8, "Type-I",  "SC_2pt_bimetric", -2.0,  0.0, "H4", 0.4),
        ("D5: H4 T-I SC_2pt ds=+0.6",     8, "Type-I",  "SC_2pt_bimetric", -2.0,  0.0, "H4", 0.6),
        ("D6: H4 T-II SC_2pt mu=-0.3",    8, "Type-II", "SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
        ("D7: H4 T-II SC_2pt mu=-0.5",    8, "Type-II", "SC_2pt_bimetric", -2.0, -0.5, "H4", 0.0),
        ("D8: H4 T-II SC_2pt ds=+0.4",    8, "Type-II", "SC_2pt_bimetric", -2.0,  0.0, "H4", 0.4),
        ("E1: S4 T-I SC_2pt mu=-0.5",     8, "Type-I",  "SC_2pt_bimetric", -2.0, -0.5, "S4", 0.0),
        ("E2: S4 T-II SC_2pt mu=-0.5",    8, "Type-II", "SC_2pt_bimetric", -2.0, -0.5, "S4", 0.0),
    ]

    print("-" * 136)
    print(f"{'Model':<30} | {'g0*':>9} | {'g1*':>9} | {'g2*':>9} | {'g3*':>10} | {'g3/g1':>10} | {'gamma3^St':>10} | {'#rel':>4} | {'res':>8}")
    print("-" * 136)
    solved = []
    for cfg in cases:
        label, N, reg, emode, e0, mu, spc, ds = cfg
        g_star, res, th, nr, eval_eta = solve_fp_robust(N, reg, emode, e0, mu, spc, ds)
        if g_star is None:
            print(f"{label:<30} |   NO CONV |           |           |            |            |            |      | {res:>8.1e}", flush=True)
            continue
        g3g1 = g_star[3] / g_star[1]
        g3st = (g_star[1] * g_star[3]) / (g_star[2]**2) if abs(g_star[2]) > 1e-16 else np.nan
        print(f"{label:<30} | {g_star[0]:>9.5f} | {g_star[1]:>9.5f} | {g_star[2]:>9.5f} | {g_star[3]:>10.2e} | "
              f"{g3g1:>10.3e} | {g3st:>10.3e} | {nr:>4d} | {res:>8.1e}", flush=True)
        solved.append((cfg, g_star, res, th, nr, eval_eta))

    # 2. Order convergence N = 6, 8, 10 for key converged models
    print("\n" + "=" * 102)
    print("ORDER CONVERGENCE CHECK (N = 6, 8, 10)")
    print("=" * 102)
    conv_list = [
        ("A2: H4 T-II const (-1)",   "Type-II", "const",           -1.0,  0.0, "H4", 0.0),
        ("D2: H4 T-I SC_2pt mu=-0.5","Type-I",  "SC_2pt_bimetric", -2.0, -0.5, "H4", 0.0),
        ("D4: H4 T-I SC_2pt ds=+0.4","Type-I",  "SC_2pt_bimetric", -2.0,  0.0, "H4", 0.4),
        ("D6: H4 T-II SC_2pt mu=-0.3","Type-II","SC_2pt_bimetric", -2.0, -0.3, "H4", 0.0),
        ("D7: H4 T-II SC_2pt mu=-0.5","Type-II","SC_2pt_bimetric", -2.0, -0.5, "H4", 0.0),
    ]
    print(f"{'Model':<28} | {'N':>2} | {'g0*':>9} | {'g1*':>9} | {'g2*':>9} | {'g3/g1':>10} | {'gamma3^St':>10} | {'#rel':>4} | {'res':>8}")
    print("-" * 116)
    for label, reg, emode, e0, mu, spc, ds in conv_list:
        for N in (6, 8, 10):
            g_star, res, th, nr, _ = solve_fp_robust(N, reg, emode, e0, mu, spc, ds)
            if g_star is None:
                print(f"{label:<28} | {N:>2d} | NO CONVERGENCE")
                continue
            g3g1 = g_star[3] / g_star[1]
            g3st = (g_star[1] * g_star[3]) / (g_star[2]**2) if abs(g_star[2]) > 1e-16 else np.nan
            print(f"{label:<28} | {N:>2d} | {g_star[0]:>9.5f} | {g_star[1]:>9.5f} | {g_star[2]:>9.5f} | "
                  f"{g3g1:>10.3e} | {g3st:>10.3e} | {nr:>4d} | {res:>8.1e}")

    # 3. Pade [4/4] real poles + self-consistent eta_h(r) profile
    print("\n" + "=" * 102)
    print("PADE [4/4] REAL POLE STRUCTURE & SELF-CONSISTENT eta_h(r)")
    print("=" * 102)
    for (label, N, reg, emode, e0, mu, spc, ds), g_star, res, th, nr, eval_eta in solved:
        poles = base.analyze_pade(g_star, L=4, M=4)
        p_str = ", ".join([f"{p:+.3f}" for p in poles[:4]]) if poles else "None"
        ev = eval_eta(g_star, [-1.0, 0.0, +1.0])
        print(f"{label:<30} | eta(-1,0,+1)=({ev[0]:+.3f},{ev[1]:+.3f},{ev[2]:+.3f}) | poles: [{p_str}]")

    # 4. RG flow to k_inf = H_inf & Global Stability on R in [0, 300 M_St^2]
    print("\n" + "=" * 102)
    print("RG FLOW TO k_inf = H_inf & GLOBAL STABILITY ON R in [0, 300 M_St^2]")
    print("=" * 102)
    print(f"{'Model':<30} | {'g3/g1(IR)':>10} | {'gam3^St(IR)':>11} | {'Tens(St)':>9} | {'min fp':>8} | {'min fpp':>9} | {'R_crit/M2':>9} | {'Status'}")
    print("-" * 120)
    for (label, N, reg, emode, e0, mu, spc, ds), g_star, res, th, nr, eval_eta in solved:
        fl = base.integrate_to_inflation(g_star, N, reg, emode, e0, mu, spc, ds)
        rc_str = f"{fl['r_crit_m2']:.1f}" if np.isfinite(fl["r_crit_m2"]) else "inf"
        st_str = "FREE" if (fl["ghost_free"] and fl["stable_fp"]) else ("GHOST" if not fl["ghost_free"] else "UNSTAB")
        print(f"{label:<30} | {fl['g3_g1_inf']:>10.2e} | {fl['gamma3_st_inf']:>11.3e} | "
              f"{fl['tension_st']:>8.1e}x | {fl['min_fp']:>8.2f} | {fl['min_fpp']:>9.2f} | {rc_str:>9} | {st_str}")

    # 5. Summary of exact bi-metric mu_h and delta_split sign-flip check on SC_2pt
    print("\n" + "=" * 102)
    print("EXACT CRITICAL EXPONENTS (FIRST 5) FOR CONVERGED MODELS")
    print("=" * 102)
    for (label, N, reg, emode, e0, mu, spc, ds), g_star, res, th, nr, eval_eta in solved:
        t_str = ", ".join([f"{t.real:+.3f}{t.imag:+.3f}i" if abs(t.imag) > 1e-3 else f"{t.real:+.3f}" for t in th[:5]])
        print(f"{label:<30} | #rel={nr} | theta={t_str}")

if __name__ == "__main__":
    main()
