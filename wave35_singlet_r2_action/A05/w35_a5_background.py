#!/usr/bin/env python3
"""
Wave 35 Track A5 - Step 1: Exact Inflationary Calibration & Post-Inflationary
Background Oscillations in Singlet-R^2 Inflation S_W35.

Action (Jordan frame, M_P = 1):
  S_J = int d^4x sqrt(-g_J) [ (1/2) R + (alpha/2) R^2 + (xi/2) phi^2 R
                              - (1/2)(d phi)^2 - (lambda_phi/4) phi^4
                              - (lambda_Hphi/2) phi^2 h^2 - (lambda_H/4) h^4 ]

Einstein frame with Omega^2 = exp(2*beta*s), beta = 1/sqrt(6):
  S_E = int d^4x sqrt(-g_E) [ (1/2) R_E - (1/2)(ds)^2 - (1/2) e^{-2*beta*s} (d phi)^2 - U(s, phi) ]
  U(s, phi) = (1/(8*alpha)) e^{-4*beta*s} (e^{2*beta*s} - 1 - xi*phi^2)^2 + (lambda_phi/4) e^{-4*beta*s} phi^4
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

M_P_GEV = 2.435e18
BETA = 1.0 / np.sqrt(6.0)
XI = 1.0e4
LAMBDA_HPHI = 0.35
A_S_OBS = 2.1e-9
N_STAR_W34 = 55.74


def potential_and_derivs(s, phi, alpha, xi, lam_phi):
    """Return U, U_s, U_phi, F = e^{2*beta*s} - 1 - xi*phi^2."""
    eb = np.exp(2.0 * BETA * s)
    em4 = eb ** (-2.0)  # exp(-4*beta*s)
    F = eb - 1.0 - xi * phi * phi
    U = em4 * (F * F / (8.0 * alpha) + 0.25 * lam_phi * phi**4)
    U_s = 2.0 * BETA * em4 * (F * (1.0 + xi * phi * phi) / (4.0 * alpha) - 0.5 * lam_phi * phi**4)
    U_phi = em4 * phi * (-xi * F / (2.0 * alpha) + lam_phi * phi * phi)
    return U, U_s, U_phi, F


def phi_valley(s, alpha, xi, lam_phi):
    """Valley minimum phi(s) for e^{2*beta*s} > 1."""
    X = np.exp(2.0 * BETA * s) - 1.0
    if X <= 0.0:
        return 0.0
    return np.sqrt(xi * X / (xi * xi + 2.0 * alpha * lam_phi))


def alpha_eff_from_params(alpha, xi, lam_phi):
    return alpha + xi * xi / (2.0 * lam_phi)


def lam_phi_from_alpha_eff(alpha, xi, alpha_eff):
    return xi * xi / (2.0 * (alpha_eff - alpha))


def calibrate_alpha_eff(N_star=N_STAR_W34, A_s_target=A_S_OBS):
    """Exact 1D Starobinsky slow-roll calibration for alpha_eff matching A_s at N_star."""
    def N_of_s(s, s_end):
        # Exact analytical N(s) for Starobinsky U ~ (1 - e^{-2*beta*s})^2
        # N = (3/4) [ e^{2*beta*s} - e^{2*beta*s_end} - 2*beta*(s - s_end) ]
        return 0.75 * (np.exp(2.0 * BETA * s) - np.exp(2.0 * BETA * s_end) - 2.0 * BETA * (s - s_end))

    # epsilon_V = (4/3) / (e^{2*beta*s} - 1)^2 = 1 => e^{2*beta*s_end} = 1 + 2/sqrt(3)
    s_end = np.log(1.0 + 2.0 / np.sqrt(3.0)) / (2.0 * BETA)
    s_star = brentq(lambda s: N_of_s(s, s_end) - N_star, s_end + 0.5, 10.0)

    eb = np.exp(2.0 * BETA * s_star)
    eps_star = (4.0 / 3.0) / (eb - 1.0) ** 2
    eta_star = -(4.0 / 3.0) * (eb - 2.0) / (eb - 1.0) ** 2
    n_s = 1.0 - 6.0 * eps_star + 2.0 * eta_star
    r = 16.0 * eps_star
    # U(s_star) = (1/(8*alpha_eff)) * (1 - 1/eb)^2
    # A_s = U / (24 * pi^2 * eps_star)
    u_factor = (1.0 - 1.0 / eb) ** 2 / 8.0
    alpha_eff = u_factor / (24.0 * np.pi**2 * eps_star * A_s_target)
    return {
        "s_star": float(s_star),
        "s_end_SR": float(s_end),
        "eps_star": float(eps_star),
        "eta_star": float(eta_star),
        "n_s": float(n_s),
        "r": float(r),
        "alpha_eff": float(alpha_eff),
        "M_s_eff_GeV": float(M_P_GEV / np.sqrt(6.0 * alpha_eff)),
    }


def eom_t(t, y, alpha, xi, lam_phi):
    """Background EOMs in cosmic time t: y = [s, ds, phi, dphi, N]."""
    s, ds, phi, dphi, N = y
    em2 = np.exp(-2.0 * BETA * s)
    ep2 = np.exp(2.0 * BETA * s)
    U, U_s, U_phi, _ = potential_and_derivs(s, phi, alpha, xi, lam_phi)
    rho = 0.5 * ds * ds + 0.5 * em2 * dphi * dphi + U
    H = np.sqrt(max(rho / 3.0, 1e-300))
    dds = -3.0 * H * ds - BETA * em2 * dphi * dphi - U_s
    ddphi = -(3.0 * H - 2.0 * BETA * ds) * dphi - ep2 * U_phi
    return [ds, dds, dphi, ddphi, H]


def epsilon_H_from_state(y, alpha, xi, lam_phi):
    s, ds, phi, dphi, N = y
    em2 = np.exp(-2.0 * BETA * s)
    U, _, _, _ = potential_and_derivs(s, phi, alpha, xi, lam_phi)
    kin = 0.5 * ds * ds + 0.5 * em2 * dphi * dphi
    rho = kin + U
    return 3.0 * kin / rho


def run_benchmark(ratio, sr_cal):
    """Run exact background evolution from deep inflation through post-inflationary oscillations."""
    alpha = ratio * XI**2
    alpha_eff = sr_cal["alpha_eff"]
    lam_phi = lam_phi_from_alpha_eff(alpha, XI, alpha_eff)
    M_s = 1.0 / np.sqrt(6.0 * alpha)        # bare scalaron mass (M_P units)
    M_s_eff = 1.0 / np.sqrt(6.0 * alpha_eff)  # effective scalaron mass along valley (M_P units)

    # Start in slow-roll valley around s = 5.4 (before end of inflation)
    s0 = 2.0
    phi0 = phi_valley(s0, alpha, XI, lam_phi)
    U0, Us0, _, _ = potential_and_derivs(s0, phi0, alpha, XI, lam_phi)
    H0 = np.sqrt(U0 / 3.0)
    # Slow-roll initial velocities
    ds0 = -Us0 / (3.0 * H0)
    # dphi/ds along valley
    X0 = np.exp(2.0 * BETA * s0) - 1.0
    dphi_ds = (XI / (XI**2 + 2.0 * alpha * lam_phi)) * (BETA * np.exp(2.0 * BETA * s0)) / max(phi0, 1e-30)
    dphi0 = dphi_ds * ds0
    y0 = [s0, ds0, phi0, dphi0, 0.0]

    # Event to detect epsilon_H = 1
    def event_eps1(t, y):
        return epsilon_H_from_state(y, alpha, XI, lam_phi) - 1.0
    event_eps1.terminal = True
    event_eps1.direction = 1

    t_max_inf = 200.0 / M_s_eff
    sol_inf = solve_ivp(
        lambda t, y: eom_t(t, y, alpha, XI, lam_phi),
        (0.0, t_max_inf),
        y0,
        method="DOP853",
        events=event_eps1,
        rtol=1e-10,
        atol=1e-12,
        max_step=0.05 / M_s_eff,
    )
    if len(sol_inf.t_events[0]) == 0:
        raise RuntimeError(f"Failed to reach epsilon_H = 1 for alpha/xi^2={ratio}")

    t_end = sol_inf.t_events[0][0]
    y_end = sol_inf.y_events[0][0].copy()
    y_end[4] = 0.0  # reset N=0 at epsilon_H=1

    U_end, _, _, _ = potential_and_derivs(y_end[0], y_end[2], alpha, XI, lam_phi)
    kin_end = 0.5 * y_end[1]**2 + 0.5 * np.exp(-2.0 * BETA * y_end[0]) * y_end[3]**2
    rho_end = kin_end + U_end
    H_end = np.sqrt(rho_end / 3.0)

    # Now integrate post-inflationary oscillations in units of tau_s = M_s_eff * t
    # Aim for ~3.5 e-folds of oscillations (or ~25-40 oscillation cycles, enough for clean w_eff and Floquet)
    t_osc_end = 120.0 / M_s_eff
    n_pts = 24001
    t_eval = np.linspace(0.0, t_osc_end, n_pts)
    sol_osc = solve_ivp(
        lambda t, y: eom_t(t, y, alpha, XI, lam_phi),
        (0.0, t_osc_end),
        y_end,
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
        max_step=0.02 / M_s_eff,
    )

    t = sol_osc.t
    s, ds, phi, dphi, N = sol_osc.y
    eb = np.exp(2.0 * BETA * s)
    em2 = 1.0 / eb
    em4 = em2 * em2
    F = eb - 1.0 - XI * phi * phi
    U = em4 * (F * F / (8.0 * alpha) + 0.25 * lam_phi * phi**4)
    kin = 0.5 * ds * ds + 0.5 * em2 * dphi * dphi
    rho = kin + U
    p = kin - U
    H = np.sqrt(np.maximum(rho / 3.0, 1e-300))
    w_inst = p / np.maximum(rho, 1e-300)
    # Exact Ricci scalars (M_P = 1):
    # Einstein-frame: R_E = 4U - 2*kin = 3H^2(1 - 3w)
    R_E = 4.0 * U - 2.0 * kin
    # Jordan-frame auxiliary field chi = R_J = F / (2*alpha)
    R_J = F / (2.0 * alpha)

    # Effective masses squared (in units of M_s_eff^2)
    m2_h_min_E = LAMBDA_HPHI * phi * phi - R_E / 6.0
    m2_h_min_J = LAMBDA_HPHI * phi * phi - R_J / 6.0
    m2_h_phi_only = LAMBDA_HPHI * phi * phi

    # Find zero-crossings of s (upward) to compute cycle-averaged w_eff and oscillation period
    zc = np.where((s[:-1] < 0.0) & (s[1:] >= 0.0))[0]
    cycles = []
    for i in range(len(zc) - 1):
        i0, i1 = zc[i], zc[i + 1]
        if i1 - i0 < 5:
            continue
        dt_cyc = t[i1] - t[i0]
        w_cyc = np.trapezoid(p[i0:i1+1], t[i0:i1+1]) / np.trapezoid(rho[i0:i1+1], t[i0:i1+1])
        cycles.append({
            "cycle": i + 1,
            "t_start_Ms": float(t[i0] * M_s_eff),
            "period_Ms": float(dt_cyc * M_s_eff),
            "N_mid": float(0.5 * (N[i0] + N[i1])),
            "w_avg": float(w_cyc),
            "s_max": float(np.max(s[i0:i1+1])),
            "s_min": float(np.min(s[i0:i1+1])),
            "phi_max": float(np.max(np.abs(phi[i0:i1+1]))),
            "R_E_min_Ms2": float(np.min(R_E[i0:i1+1]) / M_s_eff**2),
            "R_E_max_Ms2": float(np.max(R_E[i0:i1+1]) / M_s_eff**2),
            "R_J_min_Ms2": float(np.min(R_J[i0:i1+1]) / M_s_eff**2),
            "R_J_max_Ms2": float(np.max(R_J[i0:i1+1]) / M_s_eff**2),
            "m2_h_min_E_min_Ms2": float(np.min(m2_h_min_E[i0:i1+1]) / M_s_eff**2),
            "m2_h_min_J_min_Ms2": float(np.min(m2_h_min_J[i0:i1+1]) / M_s_eff**2),
        })

    # Overall cycle-averaged w_eff (skip first half-cycle, take remaining complete cycles)
    if len(cycles) >= 4:
        w_early = float(np.mean([c["w_avg"] for c in cycles[:3]]))
        w_late = float(np.mean([c["w_avg"] for c in cycles[-5:]]))
        w_all = float(np.mean([c["w_avg"] for c in cycles]))
        T_mean_Ms = float(np.mean([c["period_Ms"] for c in cycles[-5:]]))
    else:
        w_early = w_late = w_all = float(np.mean(w_inst))
        T_mean_Ms = float(2.0 * np.pi)

    # Check tachyonic spikes (fraction of time m^2 < 0)
    frac_tach_RE = float(np.mean(m2_h_min_E < 0.0))
    frac_tach_RJ = float(np.mean(m2_h_min_J < 0.0))

    # Save trajectory for Floquet/mode analysis (in compressed npz)
    np.savez_compressed(
        f"bg_alpha{int(ratio)}.npz",
        t=t,
        s=s,
        ds=ds,
        phi=phi,
        dphi=dphi,
        N=N,
        H=H,
        rho=rho,
        p=p,
        R_E=R_E,
        R_J=R_J,
        M_s_eff=M_s_eff,
        M_s=M_s,
        alpha=alpha,
        xi=XI,
        lam_phi=lam_phi,
        lam_Hphi=LAMBDA_HPHI,
    )

    summary = {
        "alpha_over_xi2": ratio,
        "alpha": float(alpha),
        "xi": float(XI),
        "lambda_Hphi": float(LAMBDA_HPHI),
        "lambda_phi": float(lam_phi),
        "alpha_eff": float(alpha_eff),
        "M_s_GeV": float(M_s * M_P_GEV),
        "M_s_eff_GeV": float(M_s_eff * M_P_GEV),
        "H_end_GeV": float(H_end * M_P_GEV),
        "H_end_over_Ms_eff": float(H_end / M_s_eff),
        "rho_end_14_GeV": float((rho_end**0.25) * M_P_GEV),
        "s_end_MP": float(y_end[0]),
        "phi_end_MP": float(y_end[2]),
        "N_osc_simulated": float(N[-1]),
        "n_cycles": len(cycles),
        "T_osc_late_Ms_eff": T_mean_Ms,
        "omega_over_Ms_eff": float(2.0 * np.pi / T_mean_Ms),
        "w_eff_early": w_early,
        "w_eff_late": w_late,
        "w_eff_mean": w_all,
        "R_E_min_Ms2": float(np.min(R_E) / M_s_eff**2),
        "R_E_max_Ms2": float(np.max(R_E) / M_s_eff**2),
        "R_J_min_Ms2": float(np.min(R_J) / M_s_eff**2),
        "R_J_max_Ms2": float(np.max(R_J) / M_s_eff**2),
        "m2_h_min_E_min_Ms2": float(np.min(m2_h_min_E) / M_s_eff**2),
        "m2_h_min_E_max_Ms2": float(np.max(m2_h_min_E) / M_s_eff**2),
        "m2_h_min_J_min_Ms2": float(np.min(m2_h_min_J) / M_s_eff**2),
        "m2_h_min_J_max_Ms2": float(np.max(m2_h_min_J) / M_s_eff**2),
        "m2_h_phi_max_Ms2": float(np.max(m2_h_phi_only) / M_s_eff**2),
        "frac_tachyonic_RE_xiH0": frac_tach_RE,
        "frac_tachyonic_RJ_xiH0": frac_tach_RJ,
        "first_3_cycles": cycles[:3],
        "last_3_cycles": cycles[-3:] if len(cycles) >= 3 else cycles,
    }
    return summary


def main():
    sr_cal = calibrate_alpha_eff(N_STAR_W34, A_S_OBS)
    print("=== W34-A5 Slow-Roll Baseline (N_* = 55.74, T_reh = T_inst) ===")
    print(json.dumps(sr_cal, indent=2))

    results = []
    for ratio in [1.0, 2.0, 5.0]:
        print(f"\n--- Integrating alpha/xi^2 = {ratio} ---")
        res = run_benchmark(ratio, sr_cal)
        results.append(res)
        print(
            f"lam_phi={res['lambda_phi']:.5f}, M_s_eff={res['M_s_eff_GeV']:.3e} GeV, "
            f"H_end={res['H_end_GeV']:.3e} GeV, rho_end^(1/4)={res['rho_end_14_GeV']:.3e} GeV"
        )
        print(
            f"N_osc={res['N_osc_simulated']:.3f}, n_cycles={res['n_cycles']}, "
            f"w_eff(early/late/mean)={res['w_eff_early']:.4f}/{res['w_eff_late']:.4f}/{res['w_eff_mean']:.4f}"
        )
        print(
            f"R_E/M_s_eff^2 in [{res['R_E_min_Ms2']:.2f}, {res['R_E_max_Ms2']:.2f}], "
            f"R_J/M_s_eff^2 in [{res['R_J_min_Ms2']:.2f}, {res['R_J_max_Ms2']:.2f}]"
        )
        print(
            f"m_h^2(xi_H=0,R_E)/M_s_eff^2 in [{res['m2_h_min_E_min_Ms2']:.2f}, {res['m2_h_min_E_max_Ms2']:.2f}], "
            f"m_h^2(phi)/M_s_eff^2 max={res['m2_h_phi_max_Ms2']:.2e}"
        )

    out = {"sr_baseline_W34": sr_cal, "benchmarks": results}
    with open("w35_a5_background_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved w35_a5_background_summary.json")


if __name__ == "__main__":
    main()
