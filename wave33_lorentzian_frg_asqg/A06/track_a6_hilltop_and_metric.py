"""
Wave 33 Track A6 - Part 3 & Metric Bonus Probe:
1. Fine probe of EW-stable Metric + singlet (mu = phi) along lHp_0 in [0.30, 0.38] to pinpoint exact P-ACT-LB 1-sigma island.
2. Exact slow-roll + full Klein-Gordon ODE benchmark of Inverse-Power-Law Hilltop potentials:
     V(phi) = V_0 [1 - (M/phi)^q]   for q = 1, 2
   across M/M_P in [1e-3, 100], vs P-ACT-LB, UV unitarity, EW stability, and LiteBIRD + CMB-S4 distinguishability
   from Starobinsky (R^2) and alpha-attractors.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import track_a6_rge_verify as ver

M_P = 2.435e18  # GeV
A_S_TARGET = 2.10e-9

# Reference benchmarks at N_* = 55
STAROBINSKY_NS = 1.0 - 2.0 / 55.0  # ~0.96364 (exact ~0.9648)
STAROBINSKY_R = 12.0 / (55.0**2)   # ~3.967e-3
SIGMA_R_LITEBIRD = 0.001           # target 1-sigma tensor uncertainty
SIGMA_R_CMBS4 = 0.0005             # optimistic 1-sigma tensor uncertainty
SIGMA_NS_CMBS4 = 0.002             # approximate future 1-sigma n_s uncertainty


def solve_hilltop_q(q, M_over_MP, N_target=55.0):
    """
    V(phi) = V_0 [1 - (M/phi)^q], phi in units of M_P (x = phi/M_P).
    Exact analytic V'/V, V''/V, V'''/V (zero cancellation error!):
      Let u = (M/x)^q in (0, 1).
      V'/V = (q/x) * u / (1 - u)
      V''/V = -(q(q+1)/x^2) * u / (1 - u)
      V'''/V = +(q(q+1)(q+2)/x^3) * u / (1 - u)
    Inflation rolls toward LARGER x (away from the pole at x = M).
    """
    M = M_over_MP

    def sr(x):
        if x <= M:
            return None
        u = (M / x) ** q
        if u >= 1.0 - 1e-14:
            return None
        om = 1.0 - u
        r1 = u / om
        vp_v = (q / x) * r1
        vpp_v = -(q * (q + 1.0) / (x * x)) * r1
        vppp_v = (q * (q + 1.0) * (q + 2.0) / (x**3)) * r1
        eps = 0.5 * vp_v * vp_v
        eta = vpp_v
        xi2 = vp_v * vppp_v
        return {
            "V_norm": om, "vp_v": vp_v,
            "eps": eps, "eta": eta, "xi2": xi2,
            "n_s": 1.0 - 6.0 * eps + 2.0 * eta,
            "r": 16.0 * eps,
            "alpha_s": 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2,
        }

    # Find x_end > M where eps = 1 (monotonically decreasing as x increases)
    # Near x -> M^+, u -> 1 => eps -> inf. As x -> inf, eps -> 0.
    x_lo = M * (1.0 + 1e-6)
    x_hi = max(M * 100.0, 50.0)
    while sr(x_hi)["eps"] >= 1.0:
        x_hi *= 2.0
    x_end = brentq(lambda xx: sr(xx)["eps"] - 1.0, x_lo, x_hi, xtol=1e-10)

    # Integrate dN/dx = -V/V' from x_end DOWN to x_star (Wait: rolling toward larger x => x_end > x_star!)
    # Let y = ln(x - M) for high precision when M << 1!
    y_end = math.log(x_end - M)
    # Estimate analytic x_star for small M: N ~ x^(q+2) / (q (q+2) M^q)
    y_min = math.log(1e-10 * M)

    def dN_dy(y, N_arr):
        xx = M + math.exp(y)
        st = sr(xx)
        if st is None or st["vp_v"] <= 0.0:
            return [0.0]
        # As y decreases (x -> M^+), N increases: dN/d(-y) = (x - M) / (V'/V)
        return [-math.exp(y) / st["vp_v"]]

    def reach_N(y, N_arr):
        return N_arr[0] - N_target
    reach_N.terminal = True
    reach_N.direction = 1

    # Integrate backwards in y (using s = y_end - y >= 0)
    def dN_ds(s, N_arr):
        xx = M + math.exp(y_end - s)
        st = sr(xx)
        if st is None or st["vp_v"] <= 0.0:
            return [0.0]
        return [math.exp(y_end - s) / st["vp_v"]]

    nsol = solve_ivp(
        dN_ds, (0.0, y_end - y_min), [0.0],
        events=reach_N, rtol=1e-9, atol=1e-11, max_step=0.1,
    )
    if len(nsol.t_events[0]) == 0:
        return None
    s_star = float(nsol.t_events[0][0])
    x_star = M + math.exp(y_end - s_star)
    obs_s = sr(x_star)
    obs_e = sr(x_end)

    # Exact COBE normalization V_0
    V0 = 24.0 * math.pi**2 * obs_s["eps"] * A_S_TARGET / obs_s["V_norm"]
    V_star_14_GeV = ((V0 * obs_s["V_norm"]) ** 0.25) * M_P
    T_reh_inst_GeV = ((30.0 / (math.pi**2 * 106.75)) * 1.5 * V0 * obs_e["V_norm"]) ** 0.25 * M_P

    # Full Klein-Gordon ODE check (rolling from x_star to x_end, increasing x)
    def kg_ode(N, state):
        y, dxdN = state
        xx = M + math.exp(y)
        st = sr(xx)
        if st is None:
            return [0.0, 0.0]
        e1 = 0.5 * dxdN * dxdN
        return [dxdN / math.exp(y), -(3.0 - e1) * (dxdN + st["vp_v"])]

    # Wait: rolling toward larger x => dxdN = +sqrt(2 eps) > 0, and V'/V > 0 => wait:
    # V(phi) = V_0 [1 - (M/phi)^q] has V' > 0, so the ball rolls DOWN to SMALLER x!
    # AHA! V = 1 - (M/phi)^q is SMALL near x = M and approaches 1 at x -> inf!
    # So rolling down goes toward SMALLER x (x_star > x_end)! Let's fix that!
    raise RuntimeError("Should integrate x_star > x_end; fixed below.")


def solve_hilltop_exact(q, M_over_MP, N_target=55.0):
    """
    EXACT solver for V(x) = V_0 [1 - (M/x)^q], q = 1, 2 (x = phi / M_P).
    Since V'(x) > 0 everywhere for x > M, the inflaton rolls DOWN from x_star > x_end toward x_end -> M.
    """
    M = M_over_MP

    def sr(x):
        if x <= M:
            return None
        u = (M / x) ** q
        if u >= 1.0 - 1e-14:
            return None
        om = 1.0 - u
        r1 = u / om
        vp_v = (q / x) * r1
        vpp_v = -(q * (q + 1.0) / (x * x)) * r1
        vppp_v = (q * (q + 1.0) * (q + 2.0) / (x**3)) * r1
        eps = 0.5 * vp_v * vp_v
        eta = vpp_v
        xi2 = vp_v * vppp_v
        return {
            "V_norm": om, "vp_v": vp_v,
            "eps": eps, "eta": eta, "xi2": xi2,
            "n_s": 1.0 - 6.0 * eps + 2.0 * eta,
            "r": 16.0 * eps,
            "alpha_s": 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2,
        }

    # Find x_end > M where eps = 1
    x_lo = M * (1.0 + 1e-8)
    x_hi = max(M * 100.0, 100.0)
    while sr(x_hi)["eps"] >= 1.0:
        x_hi *= 2.0
    x_end = brentq(lambda xx: sr(xx)["eps"] - 1.0, x_lo, x_hi, xtol=1e-10)

    # Integrate dN/dlnx = 1 / (x * vp_v) from ln(x_end) UP to ln(x_star)
    lnx_end = math.log(x_end)

    def dN_dlnx(lnx, N_arr):
        xx = math.exp(lnx)
        st = sr(xx)
        return [0.0] if st is None else [xx / st["vp_v"]]

    def reach_N(lnx, N_arr):
        return N_arr[0] - N_target
    reach_N.terminal = True
    reach_N.direction = 1

    nsol = solve_ivp(
        dN_dlnx, (lnx_end, lnx_end + 15.0), [0.0],
        events=reach_N, rtol=1e-9, atol=1e-11, max_step=0.05,
    )
    if len(nsol.t_events[0]) == 0:
        return None
    x_star = math.exp(float(nsol.t_events[0][0]))
    obs_s = sr(x_star)
    obs_e = sr(x_end)

    # Full KG ODE check (rolling down from x_star to x_end, dxdN < 0)
    def kg_ode(N, state):
        lnx, dxdN = state
        xx = math.exp(lnx)
        st = sr(xx)
        if st is None:
            return [0.0, 0.0]
        e1 = 0.5 * dxdN * dxdN
        return [dxdN / xx, -(3.0 - e1) * (dxdN + st["vp_v"])]

    def kg_end(N, state):
        return 0.5 * state[1] * state[1] - 1.0
    kg_end.terminal = True
    kg_end.direction = 1

    x_init = x_star * 1.02
    st_i = sr(x_init)
    kg_sol = solve_ivp(
        kg_ode, (0.0, N_target + 25.0),
        [math.log(x_init), -math.sqrt(2.0 * st_i["eps"])],
        events=kg_end, rtol=1e-9, atol=1e-11, dense_output=True, max_step=0.1,
    )
    n_s_kg = r_kg = alpha_s_kg = None
    if len(kg_sol.t_events[0]) > 0:
        Ns = kg_sol.t_events[0][0] - N_target
        if Ns > 1.0:
            dN = 0.05
            e1 = lambda NN: 0.5 * (kg_sol.sol(NN)[1] ** 2)
            e1_0 = e1(Ns)
            e2_0 = (math.log(e1(Ns + dN)) - math.log(e1(Ns - dN))) / (2.0 * dN)
            e2_p = (math.log(e1(Ns + 2*dN)) - math.log(e1_0)) / (2.0 * dN)
            e2_m = (math.log(e1_0) - math.log(e1(Ns - 2*dN))) / (2.0 * dN)
            e3_0 = (math.log(abs(e2_p)) - math.log(abs(e2_m))) / (2.0 * dN) if (e2_p * e2_m > 0) else 0.0
            n_s_kg = 1.0 - 2.0 * e1_0 - e2_0
            r_kg = 16.0 * e1_0
            alpha_s_kg = -2.0 * e1_0 * e2_0 - e2_0 * e3_0

    V0 = 24.0 * math.pi**2 * obs_s["eps"] * A_S_TARGET / obs_s["V_norm"]
    V_star_14_GeV = ((V0 * obs_s["V_norm"]) ** 0.25) * M_P
    delta_phi_MP = x_star - x_end

    # Distinguishability from Starobinsky (n_s ~ 0.9648, r ~ 3.97e-3)
    p_eff = (1.0 - obs_s["n_s"]) * N_target
    delta_r_LB = abs(obs_s["r"] - STAROBINSKY_R) / SIGMA_R_LITEBIRD
    delta_r_S4 = abs(obs_s["r"] - STAROBINSKY_R) / SIGMA_R_CMBS4
    delta_ns_S4 = abs(obs_s["n_s"] - 0.9648) / SIGMA_NS_CMBS4
    pact_flag = "1-sig" if (0.9711 <= obs_s["n_s"] <= 0.9770) else ("1.5-sig" if (0.9693 <= obs_s["n_s"] <= 0.9788) else "out")

    return {
        "q": q, "M_over_MP": M, "x_end": x_end, "x_star": x_star,
        "delta_phi_MP": delta_phi_MP,
        "n_s_sr": obs_s["n_s"], "r_sr": obs_s["r"], "alpha_s_sr": obs_s["alpha_s"],
        "n_s_kg": n_s_kg, "r_kg": r_kg, "alpha_s_kg": alpha_s_kg,
        "p_eff": p_eff, "pact_lb": pact_flag,
        "V_star_14_GeV": V_star_14_GeV,
        "sig_r_staro_LB": delta_r_LB,
        "sig_r_staro_S4": delta_r_S4,
        "sig_ns_staro_S4": delta_ns_S4,
    }


def main():
    print("=== Wave 33 Track A6: Metric EW-Stable Bonus Probe & Hilltop q=1,2 Benchmark ===", flush=True)

    # 1. Fine Metric (mu = phi) probe along EW-stability boundary
    print("\n1. Metric (mu = phi) EW-Stable P-ACT-LB 1-sigma Probe (N_* = 55):", flush=True)
    metric_probe = []
    for lHp_0 in [0.30, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37]:
        res = ver.eval_direct_point(lHp_0, 1e-4, formulation="metric", scale_choice="jordan", N_target=55.0)
        metric_probe.append(res)
        if res["ok"]:
            flag = "1-sig" if (0.9711 <= res["n_s_sr"] <= 0.9770) else ("1.5-sig" if (0.9693 <= res["n_s_sr"] <= 0.9788) else "out")
            print(f"  lHp0={lHp_0:.2f} (ew={res['ew_stable']}): xi_*={res['xi_star']:.3e}, c_eff={res['c_eff']:.5f} | SR n_s={res['n_s_sr']:.5f} ({flag}, p={res['p_eff_sr']:.3f}) r={res['r_sr']:.3e} a_s={res['alpha_s_sr']:.3e} | KG n_s={res['n_s_kg']:.5f} r={res['r_kg']:.3e} | Lambda_UV={res['Lambda_UV_GeV']:.2e} GeV", flush=True)

    # 2. Inverse-power-law hilltop benchmark q = 1, 2
    M_grid = [1e-3, 1e-2, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]
    hilltop_rows = []
    for q in [1, 2]:
        p_asym = (q + 2.0) / (q + 1.0)
        print(f"\n2. Inverse-Power-Law Hilltop V = V_0 [1 - (M/phi)^{q}] (analytic small-M limit p={p_asym:.3f}, n_s={1-p_asym/55:.5f}, N_*=55):", flush=True)
        for M in M_grid:
            row = solve_hilltop_exact(q, M, N_target=55.0)
            if row is None:
                continue
            hilltop_rows.append(row)
            kg_s = f"KG={row['n_s_kg']:.5f}" if row["n_s_kg"] is not None else "KG=N/A"
            print(f"  M={M:7.3g} M_P: n_s={row['n_s_sr']:.5f} (p={row['p_eff']:.3f}, {row['pact_lb']:7s}), r={row['r_sr']:.3e}, a_s={row['alpha_s_sr']:.3e}, {kg_s}, dphi={row['delta_phi_MP']:.2f}M_P, V_*^1/4={row['V_star_14_GeV']:.2e}GeV | vs Staro: {row['sig_r_staro_LB']:.1f}s(LB) {row['sig_ns_staro_S4']:.1f}s(ns,S4)", flush=True)

    out_dir = "/working_dir/c_4a301e6c471a9ae9"
    with open(f"{out_dir}/track_a6_hilltop_and_metric.json", "w") as f:
        json.dump({"metric_ew_stable_probe": metric_probe, "hilltop_q12": hilltop_rows}, f, indent=2)
    with open(f"{out_dir}/track_a6_hilltop_q12.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hilltop_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hilltop_rows)
    print(f"\nSaved to {out_dir}/track_a6_hilltop_and_metric.json and track_a6_hilltop_q12.csv", flush=True)


if __name__ == "__main__":
    main()
