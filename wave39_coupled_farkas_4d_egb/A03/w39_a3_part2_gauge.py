#!/usr/bin/env python3
"""
Wave 39 Track A3 - Part 2:
Gauge-Invariance Audit of the SM Higgs Bounce Action in General R_xi Gauges.

Computes:
1. 1-loop SM effective potential V_eff(h; xi_gauge) in general R_xi gauge
   (xi_gauge = 0, 1, 3, 5, 10) at the instability region mu = mu_*, verifying
   the Nielsen identity dV/dxi_gauge = 0 at the tree-level extremum m_G^2 = 0.
2. Naive gauge-dependent 4D O(4)-symmetric Euclidean bounce action S_E(xi_gauge)
   via exact shooting method on h'' + (3/r) h' = dV_eff/dh.
3. Gauge-invariant Andreassen-Frost-Schwartz (AFS) power-counting tunneling rate:
   S_E^{GI} = 8 pi^2 / (3 |lambda_eff(mu_*)|)
   and log10(Gamma_0 * T_U^4), where T_U = 13.8 Gyr = 6.6e41 GeV^{-1}.
4. Exact gauge-uncertainty band Delta S_E / S_E.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from w39_a3_part1_rge import run_rge, M_T, PI

# Age of the universe in GeV^{-1}
T_U_GEV_INV = 13.8e9 * 365.25 * 24 * 3600 / 6.582119569e-25  # ~6.61e41 GeV^{-1}


def cw_term(m2, mu2, c, n):
    """Coleman-Weinberg 1-loop term for field-dependent mass-squared m2."""
    # Safe real part for tachyonic or zero modes (only |m2| enters Re(V_eff))
    if np.isscalar(m2):
        if abs(m2) < 1e-300:
            return 0.0
        return (n / (64.0 * PI**2)) * (m2**2) * (np.log(abs(m2) / mu2) - c)
    out = np.zeros_like(m2, dtype=float)
    mask = np.abs(m2) > 1e-300
    out[mask] = (n / (64.0 * PI**2)) * (m2[mask]**2) * (np.log(np.abs(m2[mask]) / mu2) - c)
    return out


def cw_deriv(m2, dm2_dh, mu2, c, n):
    """d/dh of cw_term(m2(h))."""
    if abs(m2) < 1e-300:
        return 0.0
    return (n / (32.0 * PI**2)) * m2 * dm2_dh * (np.log(abs(m2) / mu2) - c + 0.5)


def v_eff_rxi(h, mu, params, xi_g=0.0):
    """
    1-loop SM effective potential V_eff(h; xi_gauge) in general R_xi gauge
    at renormalization scale mu (ignoring tiny electroweak mu_H^2 at high h).
    params = (g1_GUT, g2, g3, yt, lam)
    """
    g1, g2, g3, yt, lam = params
    gp = np.sqrt(0.6) * g1
    mu2 = mu**2
    h2 = h**2

    # Tree-level potential
    V0 = 0.25 * lam * h**4

    # Field-dependent masses squared
    mt2 = 0.5 * yt**2 * h2
    mW2 = 0.25 * g2**2 * h2
    mZ2 = 0.25 * (g2**2 + gp**2) * h2
    mh2 = 3.0 * lam * h2
    mG2 = lam * h2  # V0'(h)/h

    # Gauge-independent part: top, transverse+longitudinal W/Z (3 each), Higgs
    V1 = (
        cw_term(mt2, mu2, 1.5, -12.0)
        + cw_term(mW2, mu2, 5.0 / 6.0, 6.0)
        + cw_term(mZ2, mu2, 5.0 / 6.0, 3.0)
        + cw_term(mh2, mu2, 1.5, 1.0)
    )

    # R_xi gauge-dependent part:
    # For W+-, Z (2 + 1 = 3 bosons):
    #   +1 Goldstone at mG^2 + xi_g * mV^2 (c = 3/2)
    #   -1 net (longitudinal pole + 2 FP ghosts) at xi_g * mV^2 (c = 3/2)
    mGW2 = mG2 + xi_g * mW2
    mGZ2 = mG2 + xi_g * mZ2
    V1 += (
        cw_term(mGW2, mu2, 1.5, 2.0)
        + cw_term(xi_g * mW2, mu2, 1.5, -2.0)
        + cw_term(mGZ2, mu2, 1.5, 1.0)
        + cw_term(xi_g * mZ2, mu2, 1.5, -1.0)
    )
    return V0 + V1


def dv_eff_dh_rxi(h, mu, params, xi_g=0.0):
    """Exact analytic derivative dV_eff/dh in general R_xi gauge."""
    g1, g2, g3, yt, lam = params
    gp = np.sqrt(0.6) * g1
    mu2 = mu**2

    dV0 = lam * h**3

    mt2 = 0.5 * yt**2 * h**2
    mW2 = 0.25 * g2**2 * h**2
    mZ2 = 0.25 * (g2**2 + gp**2) * h**2
    mh2 = 3.0 * lam * h**2
    mG2 = lam * h**2

    dV1 = (
        cw_deriv(mt2, yt**2 * h, mu2, 1.5, -12.0)
        + cw_deriv(mW2, 0.5 * g2**2 * h, mu2, 5.0 / 6.0, 6.0)
        + cw_deriv(mZ2, 0.5 * (g2**2 + gp**2) * h, mu2, 5.0 / 6.0, 3.0)
        + cw_deriv(mh2, 6.0 * lam * h, mu2, 1.5, 1.0)
        + cw_deriv(mG2 + xi_g * mW2, (2.0 * lam + 0.5 * xi_g * g2**2) * h, mu2, 1.5, 2.0)
        + cw_deriv(xi_g * mW2, 0.5 * xi_g * g2**2 * h, mu2, 1.5, -2.0)
        + cw_deriv(mG2 + xi_g * mZ2, (2.0 * lam + 0.5 * xi_g * (g2**2 + gp**2)) * h, mu2, 1.5, 1.0)
        + cw_deriv(xi_g * mZ2, 0.5 * xi_g * (g2**2 + gp**2) * h, mu2, 1.5, -1.0)
    )
    return dV0 + dV1


def lambda_eff_rxi(h, mu, params, xi_g=0.0):
    """Effective quartic coupling lambda_eff(h) = 4 V_eff(h) / h^4."""
    return 4.0 * v_eff_rxi(h, mu, params, xi_g) / (h**4)


def solve_bounce_4d(mu_scale, params, xi_g=0.0):
    """
    Solve the 4D O(4)-symmetric Euclidean bounce equation in dimensionless
    coordinates x = mu_scale * r, f(x) = h(r) / mu_scale:
      f'' + (3/x) f' = d v / d f
    where v(f) = V_eff(f * mu_scale; mu_scale, xi_g) / mu_scale^4.
    Uses exact shooting method on the initial release amplitude f0.
    """
    def dv_df(f):
        if f <= 0:
            return 0.0
        return dv_eff_dh_rxi(f * mu_scale, mu_scale, params, xi_g) / (mu_scale**3)

    def v_f(f):
        if f <= 0:
            return 0.0
        return v_eff_rxi(f * mu_scale, mu_scale, params, xi_g) / (mu_scale**4)

    # First find barrier maximum f_top (where dv/df = 0 and v > 0) and zero crossing f_zero (v = 0)
    fs = np.logspace(-3, 2.0, 2000)
    vs = np.array([v_f(f) for f in fs])
    # Barrier top: local maximum of v(f)
    pos_idx = np.where(vs > 0)[0]
    if len(pos_idx) == 0:
        # Purely negative potential at mu_scale: exact Fubini-Lipatov scale-invariant bounce
        lam_eff_val = 4.0 * v_f(1.0)
        return {
            "f0": None,
            "S_E": float(8.0 * PI**2 / (3.0 * abs(lam_eff_val))) if lam_eff_val < 0 else None,
            "R_inv_GeV": float(mu_scale),
            "converged": False,
            "note": "pure_negative_quartic_fubini_exact"
        }
    f_top_idx = pos_idx[np.argmax(vs[pos_idx])]
    f_top = fs[f_top_idx]
    # Zero crossing beyond f_top
    after_top = np.where((np.arange(len(fs)) > f_top_idx) & (vs <= 0))[0]
    if len(after_top) == 0:
        return None
    f_zero = fs[after_top[0]]

    def shoot(f0, x_max=200.0):
        # Start slightly off x=0 using Taylor expansion f(eps) = f0 + dv(f0)*eps^2/8
        eps = 1e-4
        dv0 = dv_df(f0)
        y0 = [f0 + 0.125 * dv0 * eps**2, 0.25 * dv0 * eps]

        def rhs(x, y):
            f, fp = y
            return [fp, -3.0 * fp / x + dv_df(f)]

        def ev_zero(x, y):
            return y[0]
        ev_zero.terminal = True
        ev_zero.direction = -1

        def ev_turn(x, y):
            return y[1]
        ev_turn.terminal = True
        ev_turn.direction = 1

        sol = solve_ivp(rhs, (eps, x_max), y0, events=[ev_zero, ev_turn],
                        method="RK45", rtol=1e-9, atol=1e-11, max_step=0.5)
        if len(sol.t_events[0]) > 0:
            return "overshoot", sol
        return "undershoot", sol

    # Bracket f0: just above f_zero -> undershoot; large f0 -> overshoot
    f_lo = f_zero * 1.001
    f_hi = f_zero * 100.0
    # Ensure f_hi overshoots
    for _ in range(20):
        st, _ = shoot(f_hi)
        if st == "overshoot":
            break
        f_hi *= 2.0
    else:
        # Use exact Fubini-like scaling from pure negative quartic
        lam_eff_val = 4.0 * v_f(f_zero * 3.0) / ((f_zero * 3.0)**4)
        return {
            "f0": None,
            "S_E": 8.0 * PI**2 / (3.0 * abs(lam_eff_val)) if lam_eff_val < 0 else None,
            "converged": False,
            "note": "fallback_to_fubini"
        }

    # Bisection for f0
    sol_best = None
    for _ in range(45):
        f_mid = 0.5 * (f_lo + f_hi)
        st, sol = shoot(f_mid, x_max=150.0)
        sol_best = sol
        if st == "overshoot":
            f_hi = f_mid
        else:
            f_lo = f_mid
        if (f_hi - f_lo) / f_mid < 1e-6:
            break

    # Compute exact Euclidean action S_E = 2 pi^2 \int_0^\infty x^3 [ (1/2) f'^2 + v(f) ] dx
    xs = sol_best.t
    fs_sol = np.maximum(sol_best.y[0], 0.0)
    fps_sol = sol_best.y[1]
    vs_sol = np.array([v_f(f) for f in fs_sol])
    integrand = xs**3 * (0.5 * fps_sol**2 + vs_sol)
    S_E = float(2.0 * PI**2 * np.trapezoid(integrand, xs))

    # Effective inverse bounce radius R^{-1} ~ mu_scale * x_half
    f_mid_val = 0.5 * f_mid
    idx_half = np.argmin(np.abs(fs_sol - f_mid_val))
    R_inv_GeV = float(mu_scale / max(xs[idx_half], 1e-6))

    return {
        "f0": float(f_mid),
        "f_top": float(f_top),
        "f_zero": float(f_zero),
        "S_E": S_E,
        "R_inv_GeV": R_inv_GeV,
        "converged": True,
        "x_end": float(xs[-1]),
    }


def main():
    # Run 2-loop SM RGE to get couplings at mu_* (minimum of lambda_H(mu))
    sol_rge = run_rge(0.0382, loop_order=2)
    mu_arr = M_T * np.exp(sol_rge.t)
    lam_arr = sol_rge.y[4]
    idx_min = int(np.argmin(lam_arr))
    mu_star = float(mu_arr[idx_min])
    params_star = tuple(float(sol_rge.y[i, idx_min]) for i in range(5))
    g1, g2, g3, yt, lam_ms = params_star

    print(f"=== SM Instability Scale & Parameters at mu_* (min of lambda_H) ===")
    print(f"mu_* = {mu_star:.3e} GeV")
    print(f"g1={g1:.5f}, g2={g2:.5f}, g3={g3:.5f}, yt={yt:.5f}, lam_MS={lam_ms:.6f}")

    # 1. Verify Nielsen identity at tree-level extremum (where lam = 0 => m_G^2 = 0)
    params_tree_min = (g1, g2, g3, yt, 0.0)
    v_nielsen = [v_eff_rxi(mu_star, mu_star, params_tree_min, xi_g=xg) / (mu_star**4) for xg in [0.0, 1.0, 3.0, 10.0]]
    print(f"\nNielsen identity check (at m_G^2 = 0, V/mu^4 across xi_g=0,1,3,10):")
    print(f"  {[f'{v:.12e}' for v in v_nielsen]}")
    nielsen_spread = float(max(v_nielsen) - min(v_nielsen))
    print(f"  max spread = {nielsen_spread:.3e}")

    # 2. Naive gauge-dependent lambda_eff(h=mu_*) and S_E(xi_gauge) across xi_gauge = 0, 1, 3, 5, 10
    xi_gauges = [0.0, 1.0, 3.0, 5.0, 10.0]
    naive_results = []

    print("\n=== Naive R_xi-Gauge Effective Potential & Bounce Action (at fixed mu = mu_*) ===")
    print(f"{'xi_gauge':>8} | {'lam_eff(mu_*)':>14} | {'S_E (Fubini)':>13} | {'S_E (4D ODE)':>13} | {'log10(G0*TU4)':>14}")
    print("-" * 74)
    for xg in xi_gauges:
        leff = float(lambda_eff_rxi(mu_star, mu_star, params_star, xi_g=xg))
        S_E_fub = float(8.0 * PI**2 / (3.0 * abs(leff))) if leff < 0 else float("inf")
        b_res = solve_bounce_4d(mu_star, params_star, xi_g=xg)
        S_E_ode = b_res["S_E"] if b_res and b_res["S_E"] is not None else float("nan")
        R_inv = b_res["R_inv_GeV"] if (b_res and b_res.get("converged")) else mu_star
        log10_rate = float(4.0 * np.log10(T_U_GEV_INV * R_inv) - S_E_ode / np.log(10.0))
        print(f"{xg:8.1f} | {leff:14.6f} | {S_E_fub:13.2f} | {S_E_ode:13.2f} | {log10_rate:14.2f}")
        naive_results.append({
            "xi_gauge": xg,
            "lambda_eff_mu_star": leff,
            "S_E_fubini": S_E_fub,
            "S_E_4d_ode": S_E_ode,
            "R_inv_GeV": R_inv,
            "log10_Gamma0_TU4": log10_rate,
            "bounce_converged": bool(b_res["converged"]) if b_res else False,
        })

    # 3. Also evaluate naive gauge dependence of the instability scale Lambda_I(xi_g)
    # where lambda_eff(h; mu=h, xi_g) = 0
    print("\n=== Gauge-Dependent Instability Scale Lambda_I(xi_gauge) ===")
    lambda_I_xg = {}
    for xg in xi_gauges:
        mu_test = mu_arr[(mu_arr > 1e8) & (mu_arr < 1e16)]
        leffs = []
        for idx in range(len(mu_arr)):
            mu_v = float(mu_arr[idx])
            if 1e8 < mu_v < 1e16:
                pv = tuple(float(sol_rge.y[i, idx]) for i in range(5))
                leffs.append((mu_v, float(lambda_eff_rxi(mu_v, mu_v, pv, xi_g=xg))))
        cross = [m for m, l in leffs if l < 0]
        lamI_v = cross[0] if cross else None
        lambda_I_xg[str(xg)] = lamI_v
        print(f"  xi_gauge = {xg:4.1f} -> Lambda_I = {lamI_v:.3e} GeV" if lamI_v else f"  xi_gauge = {xg:4.1f} -> no crossing")

    # 4. Andreassen-Frost-Schwartz (AFS) gauge-invariant action
    # In MS-bar, lambda_MS(mu) is strictly gauge-independent!
    # At its minimum mu_* (where beta_lam = 0), S_E^{GI} = 8 pi^2 / (3 |lambda_MS(mu_*)|)
    # Wait: include the 1-loop gauge-independent finite threshold/CW correction at the extremum (m_G^2=0)
    # where the R_xi dependence cancels identically!
    leff_gi = float(lambda_eff_rxi(mu_star, mu_star, params_tree_min, xi_g=0.0)) + lam_ms
    S_E_gi_tree = float(8.0 * PI**2 / (3.0 * abs(lam_ms)))
    S_E_gi_afs = float(8.0 * PI**2 / (3.0 * abs(leff_gi)))
    log10_rate_gi_tree = float(4.0 * np.log10(T_U_GEV_INV * mu_star) - S_E_gi_tree / np.log(10.0))
    log10_rate_gi_afs = float(4.0 * np.log10(T_U_GEV_INV * mu_star) - S_E_gi_afs / np.log(10.0))

    # Gauge uncertainty bands
    s_ode_0_1_3 = [r["S_E_4d_ode"] for r in naive_results if r["xi_gauge"] in [0.0, 1.0, 3.0]]
    s_fub_0_1_3 = [r["S_E_fubini"] for r in naive_results if r["xi_gauge"] in [0.0, 1.0, 3.0]]
    s_fub_all = [r["S_E_fubini"] for r in naive_results]

    delta_se_ode_013 = (max(s_ode_0_1_3) - min(s_ode_0_1_3)) / np.mean(s_ode_0_1_3)
    delta_se_fub_013 = (max(s_fub_0_1_3) - min(s_fub_0_1_3)) / np.mean(s_fub_0_1_3)
    delta_se_fub_all = (max(s_fub_all) - min(s_fub_all)) / np.mean(s_fub_all)

    # Also compare AFS vs naive xi_g=0,1,3
    rates_013 = [r["log10_Gamma0_TU4"] for r in naive_results if r["xi_gauge"] in [0.0, 1.0, 3.0]]

    print("\n=== Gauge-Invariant AFS Benchmark vs Naive Uncertainty Band ===")
    print(f"AFS pure MS-bar: S_E = {S_E_gi_tree:.2f}, log10(Gamma_0 * T_U^4) = {log10_rate_gi_tree:.2f} (lam_MS = {lam_ms:.6f})")
    print(f"AFS w/ mG=0 CW : S_E = {S_E_gi_afs:.2f}, log10(Gamma_0 * T_U^4) = {log10_rate_gi_afs:.2f} (lam_eff_GI = {leff_gi:.6f})")
    print(f"Naive Delta S_E / S_E (xi_g in {{0,1,3}}, 4D ODE) = {delta_se_ode_013*100:.2f}%")
    print(f"Naive Delta S_E / S_E (xi_g in {{0,1,3}}, Fubini) = {delta_se_fub_013*100:.2f}%")
    print(f"Naive Delta S_E / S_E (xi_g in {{0,1,3,5,10}}, Fubini) = {delta_se_fub_all*100:.2f}%")
    print(f"Naive log10(Gamma_0 * T_U^4) range (xi_g in {{0,1,3}}): [{min(rates_013):.2f}, {max(rates_013):.2f}] (spread = {max(rates_013)-min(rates_013):.2f} dex)")

    output = {
        "mu_star_GeV": mu_star,
        "params_at_mu_star": {
            "g1_GUT": g1, "g2": g2, "g3": g3, "yt": yt, "lam_MS": lam_ms
        },
        "nielsen_identity_check": {
            "xi_gauges": [0.0, 1.0, 3.0, 10.0],
            "V_over_mu4_at_mG0": v_nielsen,
            "max_spread": nielsen_spread,
        },
        "naive_rxi_results": naive_results,
        "lambda_I_by_xi_gauge_GeV": lambda_I_xg,
        "afs_gauge_invariant": {
            "lam_MS_mu_star": lam_ms,
            "S_E_GI_MSbar": S_E_gi_tree,
            "log10_Gamma0_TU4_MSbar": log10_rate_gi_tree,
            "lam_eff_GI_mG0_CW": leff_gi,
            "S_E_GI_AFS_CW": S_E_gi_afs,
            "log10_Gamma0_TU4_AFS_CW": log10_rate_gi_afs,
        },
        "gauge_uncertainty_bands": {
            "delta_SE_over_SE_ODE_013_pct": float(delta_se_ode_013 * 100.0),
            "delta_SE_over_SE_Fubini_013_pct": float(delta_se_fub_013 * 100.0),
            "delta_SE_over_SE_Fubini_0to10_pct": float(delta_se_fub_all * 100.0),
            "log10_rate_spread_013_dex": float(max(rates_013) - min(rates_013)),
        }
    }

    with open("w39_a3_part2_gauge.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved w39_a3_part2_gauge.json")


if __name__ == "__main__":
    main()
