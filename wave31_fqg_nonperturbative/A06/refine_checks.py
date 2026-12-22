#!/usr/bin/env python3
"""
Wave 31 Track A6: Focused refinement checks:
1. Decoupled RGE failure-mode flags in the EW-stabilizing window lam_HS in [0.10, 0.30], lam_S in [0.001, 0.25].
2. Exact kination boundary check at Delta N_eff = 0.28 (max achievable n_s, min sigma_ACT, and 2-sigma P-ACT-LB window).
3. Prefactor sensitivity check (0.5x, 1.0x, 2.0x) on PGW Delta N_eff bound.
4. Direct comparison of beta_xi_grav sign convention (damping vs runaway) for f_2 >= 0.1.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp

from rge_scan import (
    M_T, M_P, T_START, T_END, F0_STAROBINSKY, INV16PI2,
    sm_initial_conditions, beta_rhs,
)
from kination_and_bic import (
    N_S_ACT, SIGMA_NS_ACT, NS_1P5SIG, DELTA_NEFF_MAX,
    starobinsky_observables, N_star_from_reheating, delta_neff_pgw,
)

OUT_DIR = "/working_dir/c_43a67360f7b0493f"

def run_clean(f2, lam_hs, lam_s, xi_h, xi_s, f0=F0_STAROBINSKY,
              use_m2_threshold=True, flip_xi_sign=False):
    g1, g2, g3, yt, lam_h = sm_initial_conditions()
    y0 = np.array([g1, g2, g3, yt, lam_h, lam_hs, lam_s, xi_h, xi_s, f0*f0, f2*f2], dtype=float)
    t_eval = np.linspace(T_START, T_END, 250)

    def rhs(t, y):
        dy = beta_rhs(t, y, include_fqg=True, use_m2_threshold=use_m2_threshold)
        if flip_xi_sign and y[9] > 0.0 and y[10] > 0.0:
            mu = M_T * math.exp(t)
            m2 = math.sqrt(0.5 * y[10]) * M_P
            if (mu >= m2) if use_m2_threshold else True:
                f2_4 = y[10]**2
                f0_sq = y[9]
                dy[7] += 2.0 * INV16PI2 * (5.0 / 3.0) * (f2_4 / f0_sq) * y[7]
                dy[8] += 2.0 * INV16PI2 * (5.0 / 3.0) * (f2_4 / f0_sq) * y[8]
        return dy

    def blowup(t, y):
        if (abs(y[4]) > 4*math.pi or abs(y[5]) > 4*math.pi or abs(y[6]) > 4*math.pi or
            abs(y[7]) > 1e4 or abs(y[8]) > 1e4 or y[9] > 4*math.pi):
            return -1.0
        return 1.0
    blowup.terminal = True

    sol = solve_ivp(rhs, (T_START, T_END), y0, method="Radau", t_eval=t_eval,
                    rtol=1e-7, atol=1e-9, events=blowup)
    ys = sol.y
    completed = bool(len(sol.t) > 0 and sol.t[-1] >= T_END - 1e-3)
    mu_stop = float(M_T * math.exp(sol.t[-1]))

    reasons = []
    if float(np.min(ys[4])) <= 0.0:
        reasons.append("EW_INSTAB")
    if float(np.min(ys[6])) <= 0.0:
        reasons.append("LAM_S_NEG")
    if float(np.max(np.abs(ys[4]))) >= 4*math.pi:
        reasons.append("LAM_H_LANDAU")
    if float(np.max(np.abs(ys[5]))) >= 4*math.pi:
        reasons.append("LAM_HS_LANDAU")
    if float(np.max(np.abs(ys[6]))) >= 4*math.pi:
        reasons.append("LAM_S_LANDAU")
    if float(np.max(np.abs(ys[7]))) >= 1e4:
        reasons.append("XI_H_LANDAU")
    if float(np.max(np.abs(ys[8]))) >= 1e4:
        reasons.append("XI_S_LANDAU")
    if float(np.max(ys[9])) >= 4*math.pi:
        reasons.append("F0_LANDAU")
    if not completed and not reasons:
        reasons.append("ODE_ABORT")

    return {
        "f2": f2, "lam_hs": lam_hs, "lam_s": lam_s, "xi_h": xi_h, "xi_s": xi_s,
        "completed": completed, "mu_stop_GeV": mu_stop,
        "min_lam_h": float(np.min(ys[4])), "lam_h_MP": float(ys[4][-1]),
        "lam_s_MP": float(ys[6][-1]), "lam_hs_MP": float(ys[5][-1]),
        "max_xi_h": float(np.max(np.abs(ys[7]))), "xi_h_MP": float(ys[7][-1]),
        "max_f0_sq": float(np.max(ys[9])),
        "all_pass": len(reasons) == 0 and completed,
        "reasons": reasons,
    }

def main():
    print("=== 1. Cleanly separated RGE boundary scan (lam_HS vs lam_S) ===")
    lam_hs_vals = [0.10, 0.12, 0.13, 0.14, 0.15, 0.18, 0.20, 0.22, 0.25, 0.27, 0.28, 0.30]
    lam_s_vals = [0.001, 0.01, 0.05, 0.10, 0.15, 0.20, 0.23, 0.25]
    fine_grid = []
    for lhs in lam_hs_vals:
        row = []
        for ls in lam_s_vals:
            r = run_clean(f2=0.05, lam_hs=lhs, lam_s=ls, xi_h=0.0, xi_s=0.0, use_m2_threshold=True)
            fine_grid.append(r)
            tag = "OK" if r["all_pass"] else r["reasons"][0][:6]
            row.append(f"{tag:6s}")
        print(f"  lam_HS={lhs:.2f} | " + " ".join(row))
    print("  Columns lam_S:", " ".join(f"{ls:6.3f}" for ls in lam_s_vals))

    print("\n=== 2. Check beta_xi^grav sign convention at f_2 = 0.05, 0.1, 0.3 (xi_H(M_t) = 0) ===")
    sign_checks = []
    for f2 in [0.01, 0.05, 0.10, 0.20, 0.30]:
        r_neg = run_clean(f2=f2, lam_hs=0.20, lam_s=0.05, xi_h=0.0, xi_s=0.0,
                          use_m2_threshold=True, flip_xi_sign=False)
        r_pos = run_clean(f2=f2, lam_hs=0.20, lam_s=0.05, xi_h=0.0, xi_s=0.0,
                          use_m2_threshold=True, flip_xi_sign=True)
        sign_checks.append({"f2": f2, "ss_minus": r_neg, "flipped_plus": r_pos})
        print(f"  f2={f2:.2f} | SS(-): {'PASS' if r_neg['all_pass'] else ','.join(r_neg['reasons']):12s} "
              f"max_xiH={r_neg['max_xi_h']:.2e} | Flipped(+): {'PASS' if r_pos['all_pass'] else ','.join(r_pos['reasons']):12s} "
              f"max_xiH={r_pos['max_xi_h']:.2e} mu_stop={r_pos['mu_stop_GeV']:.2e}")

    print("\n=== 3. Exact Kination (w=1.0) Trade-off at Delta N_eff = 0.28 Boundary ===")
    ref = starobinsky_observables(63.0)
    V14, Hstar, Rend14 = ref["V_star_14_GeV"], ref["H_star_GeV"], ref["rho_end_14_GeV"]
    prefactor_checks = []
    for pref in [0.5, 1.0, 2.0]:
        # Find T_reh where pref * delta_neff_pgw(1.0, T) = 0.28
        Ts = np.logspace(5, 10, 1000)
        vals = [pref * delta_neff_pgw(1.0, float(t), Hstar, Rend14) for t in Ts]
        idx = int(np.argmin(np.abs(np.array(vals) - DELTA_NEFF_MAX)))
        T_crit = float(Ts[idx])
        N_crit = N_star_from_reheating(1.0, T_crit, V14, Rend14)
        o_crit = starobinsky_observables(N_crit)
        sig_crit = (o_crit["n_s"] - N_S_ACT) / SIGMA_NS_ACT
        # Also evaluate dNeff at T_max(1.5 sigma) = 7.92e5 GeV
        dneff_at_1p5 = pref * delta_neff_pgw(1.0, 7.92e5, Hstar, Rend14)
        rec = {
            "prefactor": pref,
            "T_reh_min_GeV": T_crit,
            "N_star_max": N_crit,
            "n_s_max": o_crit["n_s"],
            "min_sigma_ACT": sig_crit,
            "dNeff_at_1p5sigma": dneff_at_1p5,
        }
        prefactor_checks.append(rec)
        print(f"  pref={pref:.1f}x | T_min={T_crit:.2e} GeV | max N_*={N_crit:.2f} | max n_s={o_crit['n_s']:.5f} "
              f"({sig_crit:+.2f} sigma) | dNeff at 1.5sig = {dneff_at_1p5:.2f}")

    # Check exact 2.0-sigma P-ACT-LB threshold (n_s >= 0.9675)
    NS_2SIG = N_S_ACT - 2.0 * SIGMA_NS_ACT
    from scipy.optimize import brentq
    N_2sig = brentq(lambda n: starobinsky_observables(n)["n_s"] - NS_2SIG, 50.0, 80.0)
    T_max_2sig = brentq(lambda lt: N_star_from_reheating(1.0, 10**lt, V14, Rend14) - N_2sig, 2.0, 14.0)
    T_max_2sig_GeV = 10**T_max_2sig
    dneff_at_2sig = delta_neff_pgw(1.0, T_max_2sig_GeV, Hstar, Rend14)
    print(f"  2.0 sigma P-ACT-LB (n_s={NS_2SIG:.4f}): N_* >= {N_2sig:.2f} -> T_reh <= {T_max_2sig_GeV:.2e} GeV "
          f"(dNeff = {dneff_at_2sig:.3f} < 0.28 -> {'PASS' if dneff_at_2sig < 0.28 else 'FAIL'})")

    out = {
        "fine_rge_grid": fine_grid,
        "sign_checks": sign_checks,
        "prefactor_checks": prefactor_checks,
        "two_sigma_w1_check": {
            "n_s_2sig": NS_2SIG, "N_star_2sig": N_2sig,
            "T_max_2sig_GeV": T_max_2sig_GeV,
            "dNeff_at_T_max_2sig": dneff_at_2sig,
            "passes_dNeff": bool(dneff_at_2sig < DELTA_NEFF_MAX),
        },
    }
    path = os.path.join(OUT_DIR, "refine_checks.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")

if __name__ == "__main__":
    main()
