"""
Wave 33 Track A6 - Focused Exact 2-Loop RGE Verification Script:
1. Directly tests the W32-A4 window (xi ~ 1, lp ~ 1e-10, lHp ~ 0 to 0.5) for EW stability, c_eff, and slow-roll.
2. Computes exact slow-roll + full KG ODE for ALL 4 prescriptions:
   - Palatini, mu = phi
   - Palatini, mu = phi / sqrt(1 + xi phi^2)
   - Metric, mu = phi
   - Metric, mu = phi / sqrt(1 + xi phi^2)
3. Finds the exact EW stability threshold lHp_min (at 2-loop, central m_t = 172.69 GeV).
4. Saves complete JSON/CSV summary.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import track_a6_rge_palatini as mod

M_P = mod.M_P
M_T = mod.M_T
T_MP = mod.T_MP
A_S_TARGET = mod.A_S_TARGET


def find_ew_stability_threshold(lp_0=1e-4):
    """Binary search for exact minimum lHp_0(m_t) ensuring lambda_H(mu) > 0 everywhere up to M_P."""
    def min_lH_fn(lHp_0):
        sol = mod.solve_rge(lHp_0, lp_0)
        st = mod.check_stability(sol, T_MP)
        return st["min_lH"]
    lHp_crit = brentq(min_lH_fn, 0.10, 0.50, xtol=1e-4)
    sol = mod.solve_rge(lHp_crit, lp_0)
    st = mod.check_stability(sol, T_MP)
    y_mp = sol.sol(T_MP)
    return {
        "lHp_0_crit": lHp_crit,
        "lp_0": lp_0,
        "lp_at_MP": float(y_mp[6]),
        "lHp_at_MP": float(y_mp[5]),
        "lH_at_MP": float(y_mp[4]),
        "min_lH": st["min_lH"],
        "beta_lp_over_lp_at_MP": mod.beta_couplings(T_MP, y_mp, True)[6] / float(y_mp[6]),
        "c_eff_at_MP": 0.5 * mod.beta_couplings(T_MP, y_mp, True)[6] / float(y_mp[6]),
    }


def eval_direct_point(lHp_0, lp_0, formulation="palatini", scale_choice="einstein", N_target=55.0):
    sol = mod.solve_rge(lHp_0, lp_0)
    stab = mod.check_stability(sol, T_MP)
    if not stab["no_landau"]:
        return {"ok": False, "reason": "landau_pole", "lHp_0": lHp_0, "lp_0": lp_0, "stab": stab}
    out = mod.solve_xi_for_COBE(sol, lp_0, formulation=formulation, scale_choice=scale_choice, N_target=N_target)
    if out is None:
        return {"ok": False, "reason": "no_slow_roll_or_no_COBE", "lHp_0": lHp_0, "lp_0": lp_0, "stab": stab}
    xi_mt, obs = out
    return {
        "ok": True,
        "formulation": formulation,
        "scale_choice": scale_choice,
        "lHp_0": lHp_0,
        "lp_0": lp_0,
        "xi_mt": xi_mt,
        "xi_star": obs["xi_star"],
        "lp_star": obs["lp_star"],
        "lHp_star": obs["lHp_star"],
        "lH_star": obs["lH_star"],
        "c_eff": obs["c_eff"],
        "beta_over_lp": obs["beta_over_lp"],
        "ew_stable": stab["ew_stable"],
        "all_stable": stab["stable"],
        "min_lH": stab["min_lH"],
        "n_s_sr": obs["n_s_sr"],
        "r_sr": obs["r_sr"],
        "alpha_s_sr": obs["alpha_s_sr"],
        "n_s_kg": obs["kg"]["n_s_kg"] if obs["kg"] else None,
        "r_kg": obs["kg"]["r_kg"] if obs["kg"] else None,
        "alpha_s_kg": obs["kg"]["alpha_s_kg"] if obs["kg"] else None,
        "p_eff_sr": (1.0 - obs["n_s_sr"]) * N_target,
        "x_star": obs["x_star"],
        "mu_star_GeV": obs["mu_star_GeV"],
        "V_star_14_GeV": obs["V_star_14_GeV"],
        "T_reh_inst_GeV": obs["T_reh_inst_GeV"],
        "N_star_reh": obs["N_star_reh"],
        "Lambda_UV_GeV": obs["Lambda_UV_GeV"],
        "A_s": obs["A_s"],
    }


def main():
    print("=== Wave 33 Track A6: Focused Exact 2-Loop RGE Verification ===", flush=True)

    # 1. Exact EW stability threshold
    print("\n1. Exact EW stability threshold (lambda_H(mu) > 0 for all mu <= M_P, central m_t = 172.69 GeV):", flush=True)
    ew_thresh = {}
    for lp_0 in [1e-10, 1e-6, 1e-4, 1e-2, 0.05]:
        th = find_ew_stability_threshold(lp_0)
        ew_thresh[f"lp_{lp_0:g}"] = th
        print(f"  lp_0={lp_0:8.1e} -> lHp_0_crit={th['lHp_0_crit']:.4f} | at M_P: lp={th['lp_at_MP']:.4e}, lHp={th['lHp_at_MP']:.4f}, c_eff={th['c_eff_at_MP']:.5f}", flush=True)

    # 2. Test representative points across ALL 4 prescriptions
    # Including tiny lp_0 ~ 1e-10 (xi ~ 1) AND EW-stable lHp_0 ~ 0.35-0.45
    test_points = [
        # (label, lHp_0, lp_0)
        ("pure_singlet_xi1",       0.0,    1.0e-10),
        ("tiny_portal_W32A4",      1.4e-5, 1.0e-10),
        ("tiny_portal_hi",         3.0e-5, 1.0e-10),
        ("mod_portal_small_lp",    1.0e-3, 1.0e-8),
        ("ew_stab_edge_lp1e-6",    0.37,   1.0e-6),
        ("ew_stab_edge_lp1e-2",    0.37,   1.0e-2),
        ("ew_stab_safe_lp1e-2",    0.42,   1.0e-2),
        ("pure_singlet_lp1e-2",    0.0,    1.0e-2),
    ]

    configs = [
        ("palatini", "jordan"),
        ("palatini", "einstein"),
        ("metric", "jordan"),
        ("metric", "einstein"),
    ]

    results = []
    print("\n2. Exact 2-Loop RGE Slow-Roll + Full KG ODE across all 4 prescriptions (N_* = 55):", flush=True)
    for form, sc in configs:
        print(f"\n[{form.upper()} | mu = {'phi' if sc == 'jordan' else 'phi/sqrt(1+xi phi^2)'}]", flush=True)
        for label, lHp_0, lp_0 in test_points:
            res = eval_direct_point(lHp_0, lp_0, formulation=form, scale_choice=sc, N_target=55.0)
            res["label"] = label
            results.append(res)
            if not res["ok"]:
                print(f"  {label:22s} (lHp0={lHp_0:7.1e}, lp0={lp_0:7.1e}): FAIL ({res['reason']}), ew_stab={res['stab']['ew_stable']}", flush=True)
            else:
                kg_str = f"KG n_s={res['n_s_kg']:.5f} r={res['r_kg']:.3e}" if res["n_s_kg"] is not None else "KG=N/A"
                print(f"  {label:22s}: xi_*={res['xi_star']:.3e}, c_eff={res['c_eff']:.5f}, ew_stab={str(res['ew_stable']):5s} | SR n_s={res['n_s_sr']:.5f} (p={res['p_eff_sr']:.3f}) r={res['r_sr']:.3e} a_s={res['alpha_s_sr']:.3e} | {kg_str} | Lambda_UV={res['Lambda_UV_GeV']:.2e} GeV", flush=True)

    # Save
    out_dir = "/working_dir/c_4a301e6c471a9ae9"
    with open(f"{out_dir}/track_a6_rge_verify.json", "w") as f:
        json.dump({"ew_thresholds": ew_thresh, "points": results}, f, indent=2)

    ok_rows = [r for r in results if r["ok"]]
    if ok_rows:
        with open(f"{out_dir}/track_a6_rge_verify.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ok_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ok_rows)
    print(f"\nSaved to {out_dir}/track_a6_rge_verify.{{json,csv}}", flush=True)


if __name__ == "__main__":
    main()
