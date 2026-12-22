#!/usr/bin/env python3
"""
Wave 37 Track A3: Diagnostics, Corrected Palatini R^2 Run & Regime Sensitivity Matrix
"""
import json
import math
import time
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc
import w37_a3_global_search as gs


def verify_palatini_fix():
    res = gs.eval_palatini_singlet_r2_inflation(0.05, 1e4, 1.0, 0.33, 10.0)
    print(f"[Verify Palatini Fix] N*={res['N_star']:.3f} | ns={res['ns']:.5f} (expect ~{1-2/res['N_star']:.5f}) | r={res['r']:.3e} | alpha_s={res['alpha_s']:.5f} | A_s={res['A_s']:.3e}")
    return res


def run_inf_custom(model_class, ns_lo, ns_hi, dneff_max, n_sobol=16384, seed=500):
    t0 = time.time()
    if model_class in ("metric_r2", "palatini_r2"):
        lb = np.array([math.log10(1e-4), math.log10(1.0), math.log10(0.01), 0.0, math.log10(gs.T_BBN)])
        ub = np.array([math.log10(0.5), math.log10(1e6), math.log10(1e4), 1.0, 16.0])
        names = ["log10_lam_phi", "log10_xi_phi", "log10_alpha_xi2", "w_reh", "log10_Treh"]
        def eval_pt(x):
            lp, xi, ax2, w, lt = 10.0**x[0], 10.0**x[1], 10.0**x[2], float(x[3]), float(x[4])
            if model_class == "metric_r2":
                return gs.eval_metric_singlet_r2_inflation(lp, xi, ax2, w, lt)
            else:
                return gs.eval_palatini_singlet_r2_inflation(lp, xi, ax2, w, lt)
    else:
        lb = np.array([0.5, math.log10(1e-3), 0.0, math.log10(gs.T_BBN)])
        ub = np.array([4.0, math.log10(10.0), 1.0, 16.0])
        names = ["q", "log10_M_MP", "w_reh", "log10_Treh"]
        def eval_pt(x):
            return gs.eval_ipl_hilltop_inflation(float(x[0]), 10.0**x[1], float(x[2]), float(x[3]))

    def obj_detail(x):
        res = eval_pt(x)
        if res is None:
            return 10.0, None, {}
        v_ns = max(0.0, (ns_lo - res["ns"]) / 0.005, (res["ns"] - ns_hi) / 0.005)
        v_r = max(0.0, (res["r"] - gs.R_MAX) / gs.R_MAX)
        v_as = max(0.0, (abs(res["alpha_s"]) - gs.ALPHA_S_MAX) / gs.ALPHA_S_MAX)
        v_As = max(0.0, (abs(math.log10(max(res["A_s"], 1e-30) / gs.A_S_OBS)) - 0.05) / 0.1)
        v_dNeff = max(0.0, (res["dNeff"] - dneff_max) / dneff_max)
        v_treh = res["treh_exceed"]
        d = max(v_ns, v_r, v_as, v_As, v_dNeff, v_treh)
        return float(d), res, {"v_ns": v_ns, "v_r": v_r, "v_as": v_as, "v_As": v_As, "v_dNeff": v_dNeff, "v_treh": v_treh}

    sampler = qmc.Sobol(d=len(lb), scramble=True, seed=seed)
    X = qmc.scale(sampler.random(n_sobol), lb, ub)
    d_vals = np.array([obj_detail(X[i])[0] for i in range(n_sobol)])
    n_feas = int(np.sum(d_vals <= 1e-6))
    idx_best = int(np.argmin(d_vals))
    x_best = X[idx_best].copy()
    d_best = float(d_vals[idx_best])

    bounds = list(zip(lb, ub))
    res_de = differential_evolution(lambda x: obj_detail(x)[0], bounds, maxiter=55, popsize=15, seed=seed, polish=False, tol=1e-4)
    if res_de.fun < d_best:
        d_best = float(res_de.fun)
        x_best = res_de.x.copy()

    res_nm = minimize(lambda x: obj_detail(x)[0], x_best, method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-4})
    x_nm = np.clip(res_nm.x, lb, ub)
    d_nm = obj_detail(x_nm)[0]
    if d_nm < d_best:
        d_best = float(d_nm)
        x_best = x_nm.copy()

    d_f, res_f, vd_f = obj_detail(x_best)
    elapsed = time.time() - t0
    bp = {names[j]: float(x_best[j]) for j in range(len(lb))}
    print(f"[{model_class:11s} | ns in [{ns_lo:.4f},{ns_hi:.4f}] | dNeff<={dneff_max}] {elapsed:.1f}s | feas={n_feas:5d}/{n_sobol} | d_min={d_f:.5f} | N*={res_f['N_star']:.2f} | ns={res_f['ns']:.5f} | r={res_f['r']:.3e} | dNeff={res_f['dNeff']:.3e}")
    return {
        "model_class": model_class, "ns_lo": ns_lo, "ns_hi": ns_hi, "dneff_max": dneff_max,
        "sobol_feasible_count": n_feas, "n_sobol": n_sobol, "d_min": float(d_f),
        "best_params": bp, "best_observables": res_f, "best_violations": vd_f, "elapsed_s": round(elapsed, 2)
    }


def run_pp_regime(label, M_lo, M_hi, coup_max, seed=77):
    t0 = time.time()
    lb = np.array([math.log10(1e-4), math.log10(0.01), math.log10(M_lo)])
    ub = np.array([math.log10(0.5), math.log10(1.5), math.log10(M_hi)])

    def obj(x):
        lp, lhp, mp = 10.0**x[0], 10.0**x[1], 10.0**x[2]
        ew = gs.eval_ew_stability_2loop(lp, lhp, mp)
        dm = gs.eval_dm_higgs(lhp, mp)
        v_lamH = max(0.0, -ew["min_lamH"] / 0.01)
        v_coup = max(0.0, (ew["max_coupling"] - coup_max) / coup_max)
        v_lz = max(0.0, math.log10(max(dm["sigma_SI_eff_cm2"], 1e-60) / dm["lz2024_lim_cm2"]))
        v_br = max(0.0, (dm["br_inv"] - gs.BR_INV_MAX) / gs.BR_INV_MAX)
        v_om = max(0.0, math.log10(max(dm["omega_h2"], 1e-20) / gs.OMEGA_DM_MAX))
        v_lp = max(0.0, -ew["min_lamP"] / 0.01)
        v_cop = max(0.0, -ew["min_copos"] / 0.01)
        return max(v_lamH, v_coup, v_lz, v_br, v_om, v_lp, v_cop)

    bounds = list(zip(lb, ub))
    res_de = differential_evolution(obj, bounds, maxiter=40, popsize=12, seed=seed, polish=False, tol=1e-4)
    res_nm = minimize(obj, res_de.x, method="Nelder-Mead", options={"maxiter": 100})
    xf = np.clip(res_nm.x if res_nm.fun <= res_de.fun else res_de.x, lb, ub)
    lp, lhp, mp = 10.0**xf[0], 10.0**xf[1], 10.0**xf[2]
    ew = gs.eval_ew_stability_2loop(lp, lhp, mp)
    dm = gs.eval_dm_higgs(lhp, mp)
    d = float(obj(xf))
    print(f"[PP | {label:28s}] {time.time()-t0:.1f}s | d_min={d:.4f} | lp={lp:.3g}, lhp={lhp:.3g}, Mp={mp:.3g} | min_lamH={ew['min_lamH']:.4g} | max_c={ew['max_coupling']:.3g} | Om={dm['omega_h2']:.3g} | LZ_ratio={dm['sigma_SI_eff_cm2']/dm['lz2024_lim_cm2']:.3g}")
    return {"label": label, "d_min": d, "best_params": {"lam_phi": float(lp), "lam_Hphi": float(lhp), "M_phi_GeV": float(mp)}, "ew": ew, "dm": dm}


def main():
    diag = {}
    diag["palatini_sanity_check"] = verify_palatini_fix()

    # 1. Verify Funnel Candidate from first run with Radau stiff ODE solver
    t_end = math.log(gs.M_P / gs.m_t)
    lp0, lhp0, mp0 = 0.0003805, 0.7268, 62.64
    y0 = [gs.G1_MT, gs.G2_MT, gs.G3_MT, gs.YT_MT, gs.LAM_H_MT, lp0, lhp0]
    sol_r = solve_ivp(gs.sm_singlet_beta_2loop, (0.0, t_end), y0, args=(math.log(gs.m_t), True),
                      method="Radau", rtol=1e-8, atol=1e-10, t_eval=np.linspace(0.0, t_end, 400))
    diag["radau_verify_funnel_pt"] = {
        "lam_phi": lp0, "lam_Hphi": lhp0, "M_phi_GeV": mp0,
        "min_lamH": float(np.min(sol_r.y[4])),
        "max_lamH": float(np.max(sol_r.y[4])),
        "max_lamP": float(np.max(sol_r.y[5])),
        "max_lamHP": float(np.max(sol_r.y[6])),
        "final_mu_GeV": float(gs.m_t * math.exp(sol_r.t[-1])),
        "status": sol_r.message,
    }
    print("[Radau Verify Funnel]", diag["radau_verify_funnel_pt"])

    # 2. Corrected Palatini R^2 full search + ACT DR6 1-sigma matrix across all 3 models
    diag["palatini_ACT_2sigma"] = run_inf_custom("palatini_r2", 0.968, 0.980, 0.12, seed=601)
    diag["palatini_ACT_1sigma"] = run_inf_custom("palatini_r2", 0.9709, 0.9777, 0.12, seed=602)
    diag["palatini_Planck_cons"] = run_inf_custom("palatini_r2", 0.961, 0.980, 0.28, seed=603)

    diag["metric_ACT_1sigma"] = run_inf_custom("metric_r2", 0.9709, 0.9777, 0.12, seed=701)
    diag["ipl_ACT_1sigma"] = run_inf_custom("ipl_hilltop", 0.9709, 0.9777, 0.12, seed=801)

    # 3. Particle-Physics Regime Sensitivity Matrix
    diag["pp_regimes"] = [
        run_pp_regime("Full + Landau<=4pi", 50.0, 1e10, 4.0 * math.pi, seed=11),
        run_pp_regime("Full + Pert<=4pi/3", 50.0, 1e10, 4.0 * math.pi / 3.0, seed=12),
        run_pp_regime("Non-res Mp>=75 + Landau<=4pi", 75.0, 1e10, 4.0 * math.pi, seed=13),
        run_pp_regime("Non-res Mp>=75 + Pert<=4pi/3", 75.0, 1e10, 4.0 * math.pi / 3.0, seed=14),
    ]

    with open("w37_a3_diagnostics.json", "w") as f:
        json.dump(diag, f, indent=2)

    # Also update w37_a3_summary.json with corrected Palatini R^2 results
    with open("w37_a3_summary.json") as f:
        summ = json.load(f)
    summ["inflation_reheating_pgw"]["palatini_r2_ACT_strict"] = diag["palatini_ACT_2sigma"]
    summ["inflation_reheating_pgw"]["palatini_r2_Planck_cons"] = diag["palatini_Planck_cons"]
    d_pp = summ["particle_physics_sector"]["d_min"]
    summ["joint_6of6_summary"]["palatini_r2"] = {
        "d_min_inf_ACT_strict": diag["palatini_ACT_2sigma"]["d_min"],
        "d_min_inf_Planck_cons": diag["palatini_Planck_cons"]["d_min"],
        "d_min_pp_2loop_LZ24": d_pp,
        "d_min_joint_6of6_ACT_strict_lowerbound": max(diag["palatini_ACT_2sigma"]["d_min"], d_pp),
        "d_min_joint_6of6_Planck_cons_lowerbound": max(diag["palatini_Planck_cons"]["d_min"], d_pp),
        "verdict_ACT_strict": "FEASIBLE (6/6)" if max(diag["palatini_ACT_2sigma"]["d_min"], d_pp) <= 1e-4 else "INFEASIBLE (NO-GO HOLDS)",
        "verdict_Planck_cons": "FEASIBLE (6/6)" if max(diag["palatini_Planck_cons"]["d_min"], d_pp) <= 1e-4 else "INFEASIBLE (NO-GO HOLDS)",
    }
    summ["regime_sensitivity_summary"] = {
        "ACT_1sigma_metric_d_min": diag["metric_ACT_1sigma"]["d_min"],
        "ACT_1sigma_palatini_d_min": diag["palatini_ACT_1sigma"]["d_min"],
        "ACT_1sigma_ipl_d_min": diag["ipl_ACT_1sigma"]["d_min"],
        "non_resonant_pp_d_min": diag["pp_regimes"][2]["d_min"],
    }
    with open("w37_a3_summary.json", "w") as f:
        json.dump(summ, f, indent=2)

    print("Saved: w37_a3_diagnostics.json and updated w37_a3_summary.json")


if __name__ == "__main__":
    main()
