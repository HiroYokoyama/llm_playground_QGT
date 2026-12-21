#!/usr/bin/env python3
"""
Wave 14 Agent 6: Full Verified Study Script
Conformally Compactified / Adaptive-Gauge 4D Markov-Mukhanov Model B Bounce PDE.

Outputs:
  - /working_dir/c_345c70f98929c5ea/wave14_results.json
  - Printed tables, convergence orders, scaling fits, Penrose region summary, PASS/PARTIAL/FAIL verdicts
"""

import json
import math
import time
import numpy as np
from wave14_compact_mm import solve_compact_mm, switching_closure


def fit_r2(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(y) < 1e-15:
        return 0.0, 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(intercept), float(r2)


def main():
    t_all = time.time()
    results = {}

    # ------------------------------------------------------------------
    # PART A: Gauge Comparison (Wave 13 Affine vs Wave 14 Kruskal-Compactified)
    # ------------------------------------------------------------------
    print("=" * 88)
    print("PART A: Gauge Comparison (p=2 algebraic_smooth, beta_LC=2.0, K_crit=10.0, v_max=30.0)")
    print("=" * 88)
    aff = solve_compact_mm(
        N_v=200, du_tilde_0=0.088, v_max=30.0, r0=8.0,
        amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
        ko_eps=0.02, substeps=4, gauge_mode="affine",
        max_rows=200, c_rate_limit=1.0,
    )
    kru30 = solve_compact_mm(
        N_v=200, du_tilde_0=0.088, v_max=30.0, r0=8.0,
        amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
        ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
        max_rows=420, c_rate_limit=1.0,
    )
    kru50 = solve_compact_mm(
        N_v=200, du_tilde_0=0.16, v_max=50.0, r0=8.0,
        amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
        ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
        max_rows=500, c_rate_limit=1.0, return_fields=True,
    )
    for label, r in [("Affine (W13 ref)", aff), ("Kruskal v_max=30", kru30), ("Kruskal v_max=50", kru50)]:
        print(
            f"{label:18s} | rows={r['rows_taken']:3d} crash={str(r['crashed']):5s} "
            f"u_end={r['u_phys_end']:.4f} ut_end={r['u_tilde_end']:5.2f} "
            f"sig_max={r['sig_orig_max']:4.2f} st_max={r['sig_tilde_max']:5.3f} "
            f"r_min={r['r_min']:.4f} r_maxA={r['r_max_anti']:.4f} "
            f"trap={r['trapped_cells']:5d} anti={r['antitrapped_cells']:4d} pWH={r['post_wh_cells']:3d} "
            f"sub={r['substep_triggers']:3d} Bn_med={r['B_res_norm_med']:.2e} "
            f"fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )
    kru50_summary = {k: v for k, v in kru50.items() if k != "fields"}
    results["partA_gauge_comparison"] = {
        "affine_w13": aff,
        "kruskal_v30": kru30,
        "kruskal_v50": kru50_summary,
    }

    # ------------------------------------------------------------------
    # PART B: Deep Asymptotic Post-Bounce Diagnostics & Horizon Contours
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PART B: Asymptotic Fate & Horizon Contours (Kruskal v_max=50.0, N_v=200, rows=500)")
    print("=" * 88)
    f = kru50["fields"]
    ut = f["u_tilde"]
    up = f["u_phys"]
    v = f["v"]
    r_arr = f["r"]
    s_arr = f["sig"]
    reg = f["region"]
    dv = v[1] - v[0]

    # Sample physical invariants at representative points in each region
    region_samples = {}
    for code, name in [(0, "normal"), (1, "trapped"), (2, "bounce_ru>=0_rv<=0"), (3, "anti_trapped"), (4, "post_WH_corridor")]:
        pts = np.argwhere(reg == code)
        if len(pts) == 0:
            region_samples[name] = None
            continue
        mid = pts[len(pts) // 2]
        ii, jj = int(mid[0]), int(mid[1])
        dut = ut[ii] - ut[ii - 1]
        du_p = up[ii] - up[ii - 1]
        r_u = (r_arr[ii, jj] - r_arr[ii - 1, jj]) / du_p
        r_v = (r_arr[ii, jj] - r_arr[ii, jj - 1]) / dv
        om2 = math.exp(min(80.0, max(-80.0, 2.0 * s_arr[ii, jj])))
        m_loc = 0.5 * r_arr[ii, jj] * (1.0 + 4.0 * r_u * r_v / om2)
        K_loc = 48.0 * m_loc * m_loc / (r_arr[ii, jj] ** 6)
        Ge, Le = switching_closure(K_loc, K_crit=10.0, beta_LC=2.0)
        info = {
            "count": int(len(pts)),
            "sample_ut": float(ut[ii]),
            "sample_u_phys": float(up[ii]),
            "sample_v": float(v[jj]),
            "r": float(r_arr[ii, jj]),
            "sig": float(s_arr[ii, jj]),
            "m_MS": float(m_loc),
            "K": float(K_loc),
            "G_eff": float(Ge),
            "Lambda_eff": float(Le),
            "ut_range": [float(ut[pts[:, 0].min()]), float(ut[pts[:, 0].max()])],
            "v_range": [float(v[pts[:, 1].min()]), float(v[pts[:, 1].max()])],
        }
        region_samples[name] = info
        print(
            f"  {name:20s} | n={info['count']:5d} ut=[{info['ut_range'][0]:5.2f},{info['ut_range'][1]:5.2f}] "
            f"v=[{info['v_range'][0]:5.2f},{info['v_range'][1]:5.2f}] | "
            f"mid: r={info['r']:.4f} m={info['m_MS']:.3f} K={info['K']:.3f} "
            f"G_eff={info['G_eff']:.3f} L_eff={info['Lambda_eff']:.3f}"
        )
    results["partB_region_samples"] = region_samples

    # ------------------------------------------------------------------
    # PART C: 3-Resolution Grid Convergence Study (N = 150, 300, 600)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PART C: 3-Resolution Convergence Study (N = 150, 300, 600; v_max=36.0, ut_max=40.0)")
    print("=" * 88)
    conv_list = []
    ut_target = 40.0
    for N in [150, 300, 600]:
        du_t = ut_target / (N - 1)
        r = solve_compact_mm(
            N_v=N, du_tilde_0=du_t, v_max=36.0, r0=8.0,
            amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
            ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
            max_rows=N, c_rate_limit=1.0,
        )
        conv_list.append(r)
        print(
            f"  N={N:3d} (rows={r['rows_taken']:3d}) | crash={str(r['crashed']):5s} "
            f"u_end={r['u_phys_end']:.4f} ut_end={r['u_tilde_end']:5.2f} "
            f"r_min={r['r_min']:.5f} r_maxA={r['r_max_anti']:.5f} "
            f"K_max={r['K_max']:.4f} m_max={r['m_max']:.5f} "
            f"trap={r['trapped_cells']:6d} anti={r['antitrapped_cells']:5d} "
            f"Bn_med={r['B_res_norm_med']:.2e} ({r['elapsed_s']:.1f}s)"
        )

    conv_metrics = {}
    print("\n  Observed Convergence Ratios (150 -> 300 -> 600):")
    for key in ["r_min", "K_max", "m_max", "r_max_anti", "B_res_norm_med"]:
        v1, v2, v3 = conv_list[0][key], conv_list[1][key], conv_list[2][key]
        d12 = abs(v2 - v1)
        d23 = abs(v3 - v2)
        rel12 = d12 / max(abs(v2), 1e-15) * 100.0
        rel23 = d23 / max(abs(v3), 1e-15) * 100.0
        p_obs = math.log2(d12 / d23) if (d12 > 0 and d23 > 0) else float("nan")
        conv_metrics[key] = {
            "N150": float(v1), "N300": float(v2), "N600": float(v3),
            "rel_diff_150_300_pct": float(rel12),
            "rel_diff_300_600_pct": float(rel23),
            "p_obs": float(p_obs),
        }
        print(f"    {key:14s}: 150->300={rel12:6.3f}%, 300->600={rel23:6.3f}%, p_obs={p_obs:5.2f}")

    results["partC_convergence"] = {
        "runs": conv_list,
        "metrics": conv_metrics,
    }

    # ------------------------------------------------------------------
    # PART D: Bounce-to-Re-Expansion Proper-Time Scaling tau_bounce(M_0)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PART D: Proper-Time Bounce Scaling tau_bounce(M_0) across 4 Initial Masses M_0")
    print("=" * 88)
    mass_runs = []
    # Fixed v_max=40, du_tilde=0.14, rows=420; vary amp to sweep M_0 cleanly
    for amp in [0.14, 0.16, 0.18, 0.20]:
        r = solve_compact_mm(
            N_v=200, du_tilde_0=0.14, v_max=40.0, r0=8.0,
            amp=amp, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
            ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
            max_rows=420, c_rate_limit=1.0,
        )
        mass_runs.append(r)
        print(
            f"  amp={amp:.2f} M_0={r['M_0']:.4f} | crash={str(r['crashed']):5s} "
            f"r_min={r['r_min']:.4f} r_maxA={r['r_max_anti']:.4f} K_max={r['K_max']:.3f} "
            f"anti={r['antitrapped_cells']:4d} pWH={r['post_wh_cells']:3d} "
            f"tau_trap={r['tau_trap_to_bounce']} tau_pulse={r['tau_pulse_to_bounce']} "
            f"tau_ut={r['tau_bounce_ut']} Bn_med={r['B_res_norm_med']:.2e}"
        )

    valid_m = [r for r in mass_runs if r["tau_trap_to_bounce"] is not None and r["tau_trap_to_bounce"] > 0]
    scaling_fits = {}
    if len(valid_m) >= 3:
        M_vec = np.array([r["M_0"] for r in valid_m])
        for tau_key in ["tau_trap_to_bounce", "tau_pulse_to_bounce"]:
            t_vec = np.array([r[tau_key] for r in valid_m], dtype=float)
            s_lin, b_lin, r2_lin = fit_r2(M_vec, t_vec)
            s_quad, b_quad, r2_quad = fit_r2(M_vec ** 2, t_vec)
            s_log, b_log, r2_log = fit_r2(np.log(M_vec), t_vec)
            gamma, b_pow, r2_pow = fit_r2(np.log(M_vec), np.log(t_vec))
            scaling_fits[tau_key] = {
                "linear": {"slope": s_lin, "intercept": b_lin, "R2": r2_lin},
                "quadratic": {"slope": s_quad, "intercept": b_quad, "R2": r2_quad},
                "logarithmic": {"slope": s_log, "intercept": b_log, "R2": r2_log},
                "power_law": {"exponent": gamma, "log_prefactor": b_pow, "R2": r2_pow},
            }
            print(f"\n  Fits for {tau_key}(M_0) [n={len(valid_m)}]:")
            print(f"    Linear      (a*M0 + b):      a={s_lin:+.4f}, b={b_lin:+.4f}, R^2={r2_lin:.5f}")
            print(f"    Quadratic   (a*M0^2 + b):    a={s_quad:+.4f}, b={b_quad:+.4f}, R^2={r2_quad:.5f}")
            print(f"    Logarithmic (a*ln(M0) + b):  a={s_log:+.4f}, b={b_log:+.4f}, R^2={r2_log:.5f}")
            print(f"    Power-law   (c*M0^gamma):    gamma={gamma:+.4f}, R^2={r2_pow:.5f}")

    results["partD_mass_scaling"] = {
        "runs": mass_runs,
        "fits": scaling_fits,
    }
    results["total_elapsed_s"] = float(time.time() - t_all)

    out_path = "/working_dir/c_345c70f98929c5ea/wave14_results.json"
    with open(out_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved {out_path} (total runtime: {results['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
