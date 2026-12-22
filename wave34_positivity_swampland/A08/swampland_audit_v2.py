import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import swampland_audit as sa

def fix_wi_quartic(Q_star, N_star=60.0, g_star=sa.G_STAR_SM):
    dlnV = lambda phi: 4.0 / phi
    d2lnV = lambda phi: -4.0 / phi**2
    eps_V_fn = lambda phi: 0.5 * dlnV(phi)**2
    eta_V_fn = lambda phi: d2lnV(phi) + dlnV(phi)**2

    def rhs_forward(N, y):
        phi, Q = y
        if phi <= 1e-6 or Q <= 1e-12:
            return [0.0, 0.0]
        eV = eps_V_fn(phi)
        etV = eta_V_fn(phi)
        return [-dlnV(phi) / (1.0 + Q), Q * (6.0 * eV - 2.0 * etV) / (3.0 + 5.0 * Q)]

    def end_event(N, y):
        phi, Q = y
        if phi <= 1e-4:
            return -1.0
        return eps_V_fn(phi) / (1.0 + Q) - 1.0
    end_event.terminal = True
    end_event.direction = 1.0

    def N_of_phi_star(phi_s):
        sol = solve_ivp(rhs_forward, [0.0, N_star * 2.5], [phi_s, Q_star],
                        events=end_event, rtol=1e-8, atol=1e-10, max_step=0.5)
        if len(sol.t_events[0]) > 0:
            return float(sol.t_events[0][0])
        return float(sol.t[-1])

    phi_low = math.sqrt(8.0 / (1.0 + Q_star)) * 1.02
    phi_high = math.sqrt(8.0 * N_star * (1.0 + Q_star)) * 2.0
    phi_star = brentq(lambda x: N_of_phi_star(x) - N_star, phi_low, phi_high, xtol=1e-6)
    sol = solve_ivp(rhs_forward, [0.0, N_star * 1.5], [phi_star, Q_star],
                    events=end_event, rtol=1e-9, atol=1e-11, max_step=0.2)
    phi_end = float(sol.y_events[0][0][0]) if len(sol.t_events[0]) > 0 else float(sol.y[0, -1])
    Q_end = float(sol.y_events[0][0][1]) if len(sol.t_events[0]) > 0 else float(sol.y[1, -1])

    eps_s = eps_V_fn(phi_star)
    eta_s = eta_V_fn(phi_star)
    dphi = abs(phi_star - phi_end)

    def PR_eq(log10_H):
        H = 10.0**log10_H
        ToH = sa.wi_T_over_H(Q_star, eps_s, H, g_star=g_star)
        F = sa.wi_power_ratio(Q_star, ToH)
        PR = (H**2 * (1.0 + Q_star)**2) / (8.0 * math.pi**2 * eps_s) * F
        return math.log10(PR) - math.log10(sa.A_S_OBS)

    log10_H = brentq(PR_eq, -15.0, -1.0)
    H_star = 10.0**log10_H
    V_star = 3.0 * H_star**2
    V14 = V_star**0.25
    T_over_H = sa.wi_T_over_H(Q_star, eps_s, H_star, g_star=g_star)
    P_T = 2.0 * H_star**2 / (math.pi**2)
    r = P_T / sa.A_S_OBS

    dN = 1e-3
    def PR_at_step(delta_N):
        if delta_N > 0:
            y_step = solve_ivp(rhs_forward, [0.0, abs(delta_N)], [phi_star, Q_star], rtol=1e-10, atol=1e-12)
        else:
            y_step = solve_ivp(lambda N, y: [-v for v in rhs_forward(N, y)], [0.0, abs(delta_N)],
                               [phi_star, Q_star], rtol=1e-10, atol=1e-12)
        p, q_v = float(y_step.y[0, -1]), float(y_step.y[1, -1])
        e_v = eps_V_fn(p)
        H_v = H_star * math.exp(-0.5 * (e_v / (1.0 + q_v) + eps_s / (1.0 + Q_star)) * delta_N)
        ToH_v = sa.wi_T_over_H(q_v, e_v, H_v, g_star=g_star)
        F_v = sa.wi_power_ratio(q_v, ToH_v)
        return (H_v**2 * (1.0 + q_v)**2) / (8.0 * math.pi**2 * e_v) * F_v

    n_s = 1.0 + (math.log(PR_at_step(dN)) - math.log(PR_at_step(-dN))) / (2.0 * dN)

    rec = {
        "model_family": "Linear Warm Inflation (c=1)",
        "variant": "Quartic",
        "param_name": "Q_*",
        "param_val": Q_star,
        "N_star": N_star,
        "phi_star": phi_star,
        "phi_end": phi_end,
        "eps_V": eps_s,
        "eta_V": eta_s,
        "n_s": n_s,
        "r": r,
        "H_star_MP": H_star,
        "V14_MP": V14,
        "Q_star": Q_star,
        "Q_end": Q_end,
        "T_over_H": T_over_H,
        "P_ACT_LB_1sig": sa.NS_MIN_1SIG <= n_s <= sa.NS_MAX_1SIG,
        "BK18_pass": r < sa.BK18_R_MAX,
    }
    rec.update(sa.sdc_gates(dphi, H_star, V14))
    rec.update(sa.tcc_gates(H_star, N_star, rec["Lambda_sp_a_1_sqrt6"], rec["Lambda_sp_a_1_sqrt2"]))
    rec.update(sa.rdsc_gates(eps_s, eta_s, Q_star))
    return rec

print("=== QUARTIC LINEAR WARM INFLATION (c=1, N_*=60) ===")
quartic_rows = []
for Q in [0.05, 0.10, 0.20, 0.30, 0.50, 1.0, 2.0, 5.0, 10.0]:
    rec = fix_wi_quartic(Q, N_star=60.0)
    quartic_rows.append(rec)
    print(f"Q*={Q:<5g} | dphi={rec['delta_phi_MP']:.3f} H*={rec['H_star_MP']:.2e} V1/4={rec['V14_MP']:.2e} "
          f"| T/H={rec['T_over_H']:.2f} epsV={rec['eps_V']:.4f} etaV={rec['eta_V']:+.4f} ns={rec['n_s']:.4f} r={rec['r']:.2e} "
          f"| sqrt2e={rec['sqrt_2epsV']:.3f} SDC={rec['SDC_dphi_le_1']} PACT={rec['P_ACT_LB_1sig']}")

print("\n=== HILLTOP N_*=55 INTERSECTION (P-ACT-LB 1sig + SDC dphi<1 + Lam_sp>V1/4 + BK18) ===")
M_fine = np.logspace(-5, 0.5, 200)
ht55_summary = {}
for q in [1, 2, 4]:
    valid = []
    for M in M_fine:
        rec = sa.solve_inverse_hilltop(q, float(M), N_star=55.0)
        if (rec["P_ACT_LB_1sig"] and rec["SDC_dphi_le_1"]
            and rec["LamSp_gt_V14_a1sqrt2"] and rec["BK18_pass"]):
            valid.append(rec)
    if valid:
        ht55_summary[f"q={q}"] = {
            "M_min": valid[0]["param_val"],
            "M_max": valid[-1]["param_val"],
            "dphi_max": max(v["delta_phi_MP"] for v in valid),
            "r_max": max(v["r"] for v in valid),
            "ns_range": [min(v["n_s"] for v in valid), max(v["n_s"] for v in valid)],
        }
    else:
        ht55_summary[f"q={q}"] = None
print(json.dumps(ht55_summary, indent=2))

print("\n=== WARM INFLATION ON SMALL-alpha (alpha=0.01) ATTRACTOR (N_*=60) ===")
wi_aa_small = []
for Q in [0.05, 0.10, 0.30, 1.0, 5.0]:
    rec = sa.solve_warm_inflation_point("Alpha-Attractor", Q, alpha=0.01, N_star=60.0)
    wi_aa_small.append(rec)
    print(f"a=0.01 Q*={Q:<5g} | dphi={rec['delta_phi_MP']:.3f} H*={rec['H_star_MP']:.2e} V1/4={rec['V14_MP']:.2e} "
          f"| T/H={rec['T_over_H']:.2f} ns={rec['n_s']:.4f} r={rec['r']:.2e} "
          f"| SDC={rec['SDC_dphi_le_1']} PACT={rec['P_ACT_LB_1sig']}")

# Save combined results
with open("swampland_audit_results.json") as f:
    data = json.load(f)
data["results"].extend(quartic_rows)
data["results"].extend(wi_aa_small)
data["intersections"]["Hilltop_N55"] = ht55_summary

with open("swampland_audit_results_v2.json", "w") as f:
    json.dump(data, f, indent=2)

# TCC exact arithmetic check
print("\n=== TCC EXACT ARITHMETIC CHECK ===")
print(f"e^(-60) = {math.exp(-60):.2e} M_P")
print(f"e^(-55) = {math.exp(-55):.2e} M_P")
print(f"If H_* = 1e-11 M_P -> V_*^(1/4) = {(3*1e-22)**0.25:.2e} M_P, r = {2*(1e-11)**2 / (math.pi**2 * sa.A_S_OBS):.2e}")
print(f"If r = 1e-30 -> H_* = {math.sqrt(1e-30 * math.pi**2 * sa.A_S_OBS / 2):.2e} M_P, V_*^(1/4) = {(3*(1e-30 * math.pi**2 * sa.A_S_OBS / 2))**0.25:.2e} M_P")
print(f"If V_*^(1/4) = 1e9 GeV (~4.1e-10 M_P) -> H_* = {(4.1e-10)**2/math.sqrt(3):.2e} M_P, r = {2*((4.1e-10)**2/math.sqrt(3))**2/(math.pi**2*sa.A_S_OBS):.2e}")

# Species scale cutoff boundary: max dphi where Lambda_sp > V_*^(1/4) for typical V_*^(1/4) ~ 1e-3 M_P
for name, alp in [("1/sqrt(6)", sa.ALPHA_SDC_LOW), ("1/sqrt(2)", sa.ALPHA_SDC_HIGH)]:
    print(f"alpha_SDC={name}: max dphi for Lam_sp > 1e-3 M_P is {-math.log(1e-3)/alp:.2f} M_P; for Lam_sp > 1e-5 M_P is {-math.log(1e-5)/alp:.2f} M_P")
