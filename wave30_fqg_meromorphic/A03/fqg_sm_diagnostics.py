#!/usr/bin/env python3
"""
Detailed diagnostics for Wave 30 Track A3:
1. Check y_t(m_t) matching to W29-A5 mu_inst = 5.46e10 GeV.
2. Separate f_0^2 Landau pole / strong coupling from xi_H runaway.
3. Quantify the gravitational vs SM contribution to beta_{lambda_H} at mu_inst and m_chi.
4. Confirm exact analytic asymptotic freedom of f_2^2.
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

from fqg_sm_rge import (
    PI2_16, M_P, M_T, MU_MAX, N_0, B2_PURE, B2_MATTER, B2_TOTAL,
    SM_INIT, beta_sm_2loop,
)

ALPHA_R_STARO = 4.9e8
F0_STARO = 1.0 / math.sqrt(6.0 * ALPHA_R_STARO)
M_PHI_STARO = M_P * F0_STARO / math.sqrt(2.0)


def check_yt_matching():
    """Find y_t(m_t) reproducing W29-A5 mu_inst ~ 5.46e10 GeV."""
    t_max = math.log(MU_MAX / M_T)
    results = []
    for yt0 in [0.9369, 0.9355, 0.9345, 0.9335, 0.9325, 0.9310]:
        y0 = [SM_INIT["g1"], SM_INIT["g2"], SM_INIT["g3"], yt0, SM_INIT["lam"]]
        def rhs(t, y):
            return list(beta_sm_2loop(*y))
        sol = solve_ivp(rhs, (0.0, t_max), y0, method="RK45", t_eval=np.linspace(0, t_max, 1000), rtol=1e-8, atol=1e-11)
        lam = sol.y[4]
        neg = np.where(lam < 0)[0]
        if len(neg) > 0:
            i = neg[0]
            t_c = sol.t[i - 1] + (-lam[i - 1]) * (sol.t[i] - sol.t[i - 1]) / (lam[i] - lam[i - 1])
            mu_inst = float(M_T * math.exp(t_c))
        else:
            mu_inst = None
        results.append({
            "yt_mt": yt0,
            "mu_inst_GeV": mu_inst,
            "lam_min": float(np.min(lam)),
            "lam_1e25": float(lam[-1]),
        })
    return results


def f0_strong_coupling_scale(f2_0, f0_0=F0_STARO, xi_0=0.0, mu_max=1e40):
    """
    Integrate (f2_sq, f0_sq) with xi fixed at xi_0 to isolate the true f_0^2
    Landau pole / strong-coupling scale (f0_sq = 4*pi) without xi_H blowup.
    """
    t_max = math.log(mu_max / M_T)
    y0 = [f2_0**2, f0_0**2]

    def f0_strong_event(t, y):
        return 4.0 * math.pi - y[1]
    f0_strong_event.terminal = True
    f0_strong_event.direction = -1

    def rhs(t, y):
        f2_sq = max(y[0], 0.0)
        f0_sq = max(y[1], 0.0)
        mu = M_T * math.exp(t)
        m_chi = M_P * math.sqrt(f2_sq) / math.sqrt(2.0)
        m_phi = M_P * math.sqrt(f0_sq) / math.sqrt(2.0)
        th2 = 1.0 if mu >= m_chi else 0.0
        th0 = 1.0 if mu >= m_phi else 0.0
        df2_sq = -th2 * B2_TOTAL * (f2_sq**2) * PI2_16
        df0_sq = th0 * PI2_16 * (
            th2 * (5.0 / 3.0) * (f2_sq**2)
            + th2 * 5.0 * f2_sq * f0_sq
            + (5.0 / 6.0) * (f0_sq**2)
            + (N_0 / 12.0) * (f0_sq**2) * (1.0 + 6.0 * xi_0)**2
        )
        return [df2_sq, df0_sq]

    sol = solve_ivp(rhs, (0.0, t_max), y0, method="Radau", events=f0_strong_event, rtol=1e-8, atol=1e-12)
    mu_strong = float(M_T * math.exp(sol.t_events[0][0])) if len(sol.t_events[0]) > 0 else None
    return {
        "f2_init": f2_0,
        "m_chi_GeV": float(M_P * f2_0 / math.sqrt(2.0)),
        "mu_f0_4pi_GeV": mu_strong,
        "f2_end": float(math.sqrt(max(sol.y[0][-1], 0.0))),
        "f0_end": float(math.sqrt(max(sol.y[1][-1], 0.0))),
        "f2_af_ratio": float(math.sqrt(max(sol.y[0][-1], 0.0)) / f2_0) if f2_0 > 0 else 1.0,
    }


def check_xi_runaway_scale(f2_0, f0_0=F0_STARO, xi_0=0.0):
    """Find scale where |xi_H| hits 1e3 under full coupled RGE."""
    t_max = math.log(MU_MAX / M_T)
    y0 = [SM_INIT["g1"], SM_INIT["g2"], SM_INIT["g3"], SM_INIT["yt"], SM_INIT["lam"], xi_0, f2_0**2, f0_0**2]

    def xi_event(t, y):
        return 1e3 - abs(y[5])
    xi_event.terminal = True
    xi_event.direction = -1

    def rhs(t, y):
        g1, g2, g3, yt, lam, xi, f2_sq, f0_sq = y
        mu = M_T * math.exp(t)
        f2_sq_pos = max(f2_sq, 0.0)
        f0_sq_pos = max(f0_sq, 0.0)
        m_chi = M_P * math.sqrt(f2_sq_pos) / math.sqrt(2.0)
        m_phi = M_P * math.sqrt(f0_sq_pos) / math.sqrt(2.0)
        th2 = 1.0 if mu >= m_chi else 0.0
        th0 = 1.0 if mu >= m_phi else 0.0
        dg1, dg2, dg3, dyt, dlam_sm = beta_sm_2loop(g1, g2, g3, yt, lam)
        df2_sq = -th2 * B2_TOTAL * (f2_sq_pos**2) * PI2_16
        one_plus_6xi = 1.0 + 6.0 * xi
        df0_sq = th0 * PI2_16 * (
            th2 * (5.0 / 3.0) * (f2_sq_pos**2)
            + th2 * 5.0 * f2_sq_pos * f0_sq_pos
            + (5.0 / 6.0) * (f0_sq_pos**2)
            + (N_0 / 12.0) * (f0_sq_pos**2) * (one_plus_6xi**2)
        )
        dxi_sm = (xi + 1.0 / 6.0) * (12.0 * lam + 6.0 * yt**2 - 4.5 * g2**2 - 0.9 * g1**2)
        ratio = (f2_sq_pos**2 / f0_sq_pos) if (f0_sq_pos > 1e-30 and th2 > 0.0) else 0.0
        dxi_grav = (
            th2 * th0 * (5.0 / 3.0) * ratio * (xi + 1.0 / 6.0)
            + th0 * (f0_sq_pos / 6.0) * (xi + 1.0 / 6.0) * one_plus_6xi * (2.0 - 3.0 * xi)
        )
        dxi = PI2_16 * (dxi_sm + dxi_grav)
        dlam_grav = PI2_16 * (
            th2 * ((5.0 / 4.0) * (f2_sq_pos**2) * (xi**2) - 5.0 * lam * f2_sq_pos)
            + th0 * (0.25 * (f0_sq_pos**2) * (xi**2) * (one_plus_6xi**2) + 0.5 * lam * f0_sq_pos * (one_plus_6xi**2))
        )
        return [dg1, dg2, dg3, dyt, dlam_sm + dlam_grav, dxi, df2_sq, df0_sq]

    sol = solve_ivp(rhs, (0.0, t_max), y0, method="RK45", events=xi_event, rtol=1e-7, atol=1e-10, max_step=0.2)
    mu_xi = float(M_T * math.exp(sol.t_events[0][0])) if len(sol.t_events[0]) > 0 else None
    return {
        "f2_init": f2_0,
        "m_chi_GeV": float(M_P * f2_0 / math.sqrt(2.0)),
        "ratio_f2_4_over_f0_2": float(f2_0**4 / f0_0**2),
        "mu_xi_1e3_GeV": mu_xi,
        "f0_at_end": float(math.sqrt(max(sol.y[7][-1], 0.0))),
    }


def main():
    yt_res = check_yt_matching()
    print("=== 1. y_t(m_t) Sensitivity vs W29-A5 (mu_inst = 5.46e10 GeV) ===")
    for r in yt_res:
        print(f"  y_t(m_t)={r['yt_mt']:.4f} -> mu_inst={r['mu_inst_GeV']:.3e} GeV, lam_min={r['lam_min']:.5f}")

    print("\n=== 2. Isolated f_0^2 Strong-Coupling Scale (f_0^2 = 4*pi, xi_H = 0 fixed) ===")
    f2_list = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    f0_iso = []
    for f2v in f2_list:
        res = f0_strong_coupling_scale(f2v, mu_max=1e25)
        f0_iso.append(res)
        print(f"  f2={f2v:5.1e} (m_chi={res['m_chi_GeV']:.2e} GeV) -> f2(1e25)={res['f2_end']:.4e} (ratio={res['f2_af_ratio']:.4f}), f0(1e25)={res['f0_end']:.4e}, mu(f0^2=4pi)={res['mu_f0_4pi_GeV']}")

    print("\n=== 3. xi_H Exponential Runaway Scale (|xi_H| = 1000) for f2^4 / f0^2 >> 16*pi^2 ===")
    xi_run = []
    for f2v in [1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5]:
        res = check_xi_runaway_scale(f2v)
        xi_run.append(res)
        print(f"  f2={f2v:5.1e} (m_chi={res['m_chi_GeV']:.2e} GeV) | f2^4/f0^2={res['ratio_f2_4_over_f0_2']:.2e} | mu(|xi|=1e3)={res['mu_xi_1e3_GeV']}")

    print("\n=== 4. Gravitational vs SM Contribution to beta_{lambda_H} at Stabilization Threshold ===")
    beta_lam_grav_examples = []
    for m_chi, xi in [(1e9, 100.0), (5.46e10, 100.0), (1e13, 100.0), (1e16, 100.0), (1e18, 100.0)]:
        f2 = math.sqrt(2.0) * m_chi / M_P
        grav_f2 = PI2_16 * (5.0 / 4.0) * (f2**4) * (xi**2)
        grav_f0 = PI2_16 * 0.25 * (F0_STARO**4) * (xi**2) * (1.0 + 6.0 * xi)**2
        sm_top_abs = PI2_16 * 6.0 * (0.85**4)  # typical negative top contribution near mu_inst
        rec = {
            "m_chi_GeV": m_chi,
            "f2": f2,
            "xi_H": xi,
            "delta_beta_lam_f2": grav_f2,
            "delta_beta_lam_f0_staro": grav_f0,
            "abs_beta_lam_SM_top_est": sm_top_abs,
            "ratio_grav_to_SM": (grav_f2 + grav_f0) / sm_top_abs,
        }
        beta_lam_grav_examples.append(rec)
        print(f"  m_chi={m_chi:.2e}, f2={f2:.2e}, xi=100: grav_f2={grav_f2:.2e}, grav_f0={grav_f0:.2e}, grav/SM={rec['ratio_grav_to_SM']:.2e}")

    out = {
        "yt_matching": yt_res,
        "f0_isolated_strong_coupling_to_1e25": f0_iso,
        "xi_runaway_diagnostics": xi_run,
        "beta_lam_grav_comparison": beta_lam_grav_examples,
    }
    with open("fqg_sm_diagnostics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved: fqg_sm_diagnostics.json")


if __name__ == "__main__":
    main()
