#!/usr/bin/env python3
"""
Wave 16 Agent 5 Study Driver:
  Stage 1 (--stage sweep):
    - Positive-mass cutoff verification at alpha_H = 5e-2 (M_cut=0.0 vs 0.05)
    - Outgoing greybody backscattering sweep: alpha_H in {0.0, 2e-2, 3e-2, 5e-2}, eta_back in {0.0, 0.05, 0.15}
    - Exact global energy budget & apparent-horizon area evolution A_AH(v) = 4*pi*r_AH(v)^2
  Stage 2 (--stage conv):
    - High-resolution 3-grid convergence (N_v = 200, 400, 800) with fixed aspect ratio:
        (N_v=200, du_tilde_0=0.16, max_rows=500)
        (N_v=400, du_tilde_0=0.08, max_rows=1000)
        (N_v=800, du_tilde_0=0.04, max_rows=2000)
      for strong flux:
        alpha_H = 2e-2, eta_back = 0.0
        alpha_H = 3e-2, eta_back = 0.0
        alpha_H = 3e-2, eta_back = 0.15
    - Computes exact observed convergence orders p = log2(err_200_400 / err_400_800) and p_res = log2(res_N / res_2N).
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from wave16_evap_strong import solve_evap_mm_v16, integrate_u0_initial_data


def run_case(kwargs):
    return solve_evap_mm_v16(**kwargs)


def conv_order(q200, q400, q800):
    if any(x is None or not math.isfinite(x) for x in (q200, q400, q800)):
        return float("nan")
    d1 = abs(q400 - q200)
    d2 = abs(q800 - q400)
    if d1 < 1e-14 or d2 < 1e-14:
        return float("nan")
    return math.log2(d1 / d2)


def res_order(r_coarse, r_fine):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (r_coarse, r_fine)):
        return float("nan")
    return math.log2(r_coarse / r_fine)


def stage_sweep():
    print("============================================================")
    print("STAGE 1A: POSITIVE-MASS CUTOFF VERIFICATION (u=0 ODE)")
    print("============================================================")
    v200 = np.linspace(0.0, 50.0, 200)
    ref = integrate_u0_initial_data(v200, 8.0, 0.18, 3.0, 1.2, 0.0, 3.0, 0.5, 8.0, 2.0, 0.0, ode_sub=16)
    M_ref = ref["M_0"]
    cutoff_rows = []
    for aH in [2e-2, 3e-2, 5e-2, 1e-1]:
        for mcut in [0.0, 0.05]:
            for sub in [1, 16]:
                d = integrate_u0_initial_data(v200, 8.0, 0.18, 3.0, 1.2, aH, M_ref, 0.5, 8.0, 2.0, mcut, ode_sub=sub)
                m_final = float(d["m_raw_arr"][np.where(np.isfinite(d["r_init"]))[0][-1]])
                row = {
                    "alpha_H": aH, "M_cut": mcut, "ode_sub": sub,
                    "M_0": d["M_0"], "M_final": m_final,
                    "undershoot_min": d["undershoot_min"],
                    "E_scalar_exact": d["E_scalar_exact_int"],
                    "E_rad_exact": d["E_rad_exact_int"],
                    "closure_err": d["E_scalar_exact_int"] - d["E_rad_exact_int"] - m_final,
                }
                cutoff_rows.append(row)
                print(
                    f"aH={aH:6.1e} M_cut={mcut:.2f} sub={sub:2d} | M_0={row['M_0']:.5f} M_f={m_final:.6f} "
                    f"min(m)={row['undershoot_min']:.3e} | closure={row['closure_err']:.2e}"
                )

    print("\n============================================================")
    print("STAGE 1B: BACKSCATTERING SWEEP & ENERGY BUDGET (N_v=200)")
    print("============================================================")
    cases = []
    for aH in [0.0, 2e-2, 3e-2, 5e-2]:
        ebs = [0.0] if aH == 0.0 else [0.0, 0.05, 0.15]
        for eb in ebs:
            cases.append(dict(
                N_v=200, du_tilde_0=0.16, max_rows=500,
                alpha_H=aH, M_scale=0.5, M_cut=0.05, eta_back=eb,
                return_fields=(eb in (0.0, 0.15) and aH in (0.0, 3e-2)),
            ))

    sweep_results = []
    ah_profiles = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for kw, r in zip(cases, ex.map(run_case, cases)):
            key = f"aH={kw['alpha_H']:.0e}_eta={kw['eta_back']:.2f}"
            if "ah_samples" in r:
                ah_profiles[key] = r.pop("ah_samples")
            r.pop("fields", None)
            sweep_results.append(r)
            print(
                f"aH={r['alpha_H']:6.1e} eta={r['eta_back']:.2f} | dM/M={r['frac_M_evap']*100:6.2f}% "
                f"E_sc={r['E_scalar_exact']:.4f} E_esc={r['E_rad_esc']:.4f} E_bk={r['E_back']:.4f} "
                f"M_rem={r['M_init_final']:.4f} err={r['budget_closure_err']:.2e} | "
                f"r_min={r['r_min']:.4f} r_ce={r['r_core_end_probe']:.4f} m_c={r['m_core_end_probe']:.4f} K_c={r['K_core_end_probe']:.4f} | "
                f"Bu={r['B_u_norm_med']:.2e} Bv={r['B_v_norm_med']:.2e} Bn={r['B_res_norm_med']:.2e} | "
                f"A_AH=[{r['A_ah_max']:.2f}->{r['A_ah_last']:.2f}] ({r['elapsed_s']:.1f}s)"
            )

    out = {
        "cutoff_verification": cutoff_rows,
        "sweep_N200": sweep_results,
        "ah_profiles": ah_profiles,
    }
    with open("wave16_sweep.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved wave16_sweep.json")


def stage_conv():
    print("============================================================")
    print("STAGE 2: HIGH-RESOLUTION 3-GRID CONVERGENCE (N_v = 200, 400, 800)")
    print("============================================================")
    configs = [
        (2e-2, 0.0),
        (3e-2, 0.0),
        (3e-2, 0.15),
    ]
    grids = [
        (200, 0.16, 500),
        (400, 0.08, 1000),
        (800, 0.04, 2000),
    ]
    cases = []
    for aH, eb in configs:
        for nv, dut, mr in grids:
            cases.append(dict(
                N_v=nv, du_tilde_0=dut, max_rows=mr,
                alpha_H=aH, M_scale=0.5, M_cut=0.05, eta_back=eb,
                ode_sub=16, tol=1e-10,
            ))

    t_all = time.time()
    all_res = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_case, cases):
            all_res.append(r)
            print(
                f"DONE aH={r['alpha_H']:6.1e} eta={r['eta_back']:.2f} N_v={r['N_v']:3d} rows={r['rows_taken']:4d} | "
                f"Bu={r['B_u_norm_med']:.3e} Bv={r['B_v_norm_med']:.3e} Bn={r['B_res_norm_med']:.3e} | "
                f"r_min={r['r_min']:.5f} r_ce={r['r_core_end_probe']:.5f} m_c={r['m_core_end_probe']:.5f} K_c={r['K_core_end_probe']:.5f} | "
                f"K_max={r['K_max']:.4f} m_max={r['m_max']:.4f} | A_AH_end={r['A_ah_last']:.3f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n--- OBSERVED CONVERGENCE ORDERS ---")
    for aH, eb in configs:
        sub = sorted([x for x in all_res if x["alpha_H"] == aH and x["eta_back"] == eb], key=lambda x: x["N_v"])
        r2, r4, r8 = sub
        p_Bu_1 = res_order(r2["B_u_norm_med"], r4["B_u_norm_med"])
        p_Bu_2 = res_order(r4["B_u_norm_med"], r8["B_u_norm_med"])
        p_Bv_1 = res_order(r2["B_v_norm_med"], r4["B_v_norm_med"])
        p_Bv_2 = res_order(r4["B_v_norm_med"], r8["B_v_norm_med"])
        p_Bn_1 = res_order(r2["B_res_norm_med"], r4["B_res_norm_med"])
        p_Bn_2 = res_order(r4["B_res_norm_med"], r8["B_res_norm_med"])
        p_rmin = conv_order(r2["r_min"], r4["r_min"], r8["r_min"])
        p_rce = conv_order(r2["r_core_end_probe"], r4["r_core_end_probe"], r8["r_core_end_probe"])
        p_mc = conv_order(r2["m_core_end_probe"], r4["m_core_end_probe"], r8["m_core_end_probe"])
        p_Kc = conv_order(r2["K_core_end_probe"], r4["K_core_end_probe"], r8["K_core_end_probe"])

        key = f"aH={aH:.0e}_eta={eb:.2f}"
        summary[key] = {
            "p_Bu_200_400": p_Bu_1, "p_Bu_400_800": p_Bu_2,
            "p_Bv_200_400": p_Bv_1, "p_Bv_400_800": p_Bv_2,
            "p_Bn_200_400": p_Bn_1, "p_Bn_400_800": p_Bn_2,
            "p_r_min": p_rmin, "p_r_core_end": p_rce,
            "p_m_core_end": p_mc, "p_K_core_end": p_Kc,
        }
        print(
            f"{key}: p(Bu)=[{p_Bu_1:.2f}, {p_Bu_2:.2f}] p(Bv)=[{p_Bv_1:.2f}, {p_Bv_2:.2f}] p(Bn)=[{p_Bn_1:.2f}, {p_Bn_2:.2f}] | "
            f"p(r_min)={p_rmin:.2f} p(r_ce)={p_rce:.2f} p(m_c)={p_mc:.2f} p(K_c)={p_Kc:.2f}"
        )

    out = {"runs": all_res, "orders": summary, "total_wall_s": time.time() - t_all}
    with open("wave16_conv.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave16_conv.json (wall={out['total_wall_s']:.1f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sweep", "conv"], required=True)
    args = ap.parse_args()
    if args.stage == "sweep":
        stage_sweep()
    else:
        stage_conv()
