#!/usr/bin/env python3
"""
Wave 19 Agent 6: Full targeted ablation across N_v in {200, 400, 800}:
  1. BASELINE_W18         (tol=1e-10, naive_up,            standard)
  2. EXACT_DU_TOL10       (tol=1e-10, exact_du,            standard)
  3. COMPACT_UTILDE_TOL10 (tol=1e-10, compactified_utilde, standard)
  4. EXACT_DU_TOL13_COMP  (tol=1e-13, exact_du,            compensated)
  5. EXACT_DU_TOL14_COMP  (tol=1e-14, exact_du,            compensated)
"""
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from wave19_cov_bianchi_solver import solve_evap_mm_v19


def run_one(args):
    name, nv, dut, mr, tol, u_mode, s_mode = args
    r = solve_evap_mm_v19(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=32, max_iter=30, tol=tol, v_probe=48.0,
        scalar_mode="minimal", u_deriv_mode=u_mode, sum_mode=s_mode,
    )
    r["config"] = name
    return r


def res_order(rc, rf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (rc, rf)):
        return float("nan")
    return math.log2(rc / rf)


def conv_order(q2, q4, q8):
    if any(x is None or not math.isfinite(x) for x in (q2, q4, q8)):
        return float("nan")
    d1, d2 = abs(q4 - q2), abs(q8 - q4)
    if d1 < 1e-14 or d2 < 1e-14:
        return float("nan")
    return math.log2(d1 / d2)


def main():
    t0 = time.time()
    grids = [(200, 0.16, 500), (400, 0.08, 1000), (800, 0.04, 2000)]
    configs = [
        ("BASELINE_W18",         1e-10, "naive_up",            "standard"),
        ("EXACT_DU_TOL10",       1e-10, "exact_du",            "standard"),
        ("COMPACT_UTILDE_TOL10", 1e-10, "compactified_utilde", "standard"),
        ("EXACT_DU_TOL13_COMP",  1e-13, "exact_du",            "compensated"),
        ("EXACT_DU_TOL14_COMP",  1e-14, "exact_du",            "compensated"),
    ]
    jobs = [
        (name, nv, dut, mr, tol, um, sm)
        for (nv, dut, mr) in grids
        for (name, tol, um, sm) in configs
    ]

    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            print(
                f"{r['config']:21s} N={r['N_v']:3d} | "
                f"DiffCore(Bu={r['B_u_diff_cov_core']:.3e},Bv={r['B_v_diff_cov_core']:.3e}) | "
                f"IntAll(Bu={r['B_u_int_cov_all']:.3e},Bv={r['B_v_int_cov_all']:.3e}) | "
                f"IntCore(Bu={r['B_u_int_cov_core']:.3e},Bv={r['B_v_int_cov_core']:.3e}) | "
                f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} | "
                f"rmin={r['r_min']:.6f} Kc={r['K_core_end']:.5f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n=== WAVE 19 3-GRID CONVERGENCE ORDERS ===")
    for name, tol, um, sm in configs:
        sub = sorted([x for x in results if x["config"] == name], key=lambda x: x["N_v"])
        r2, r4, r8 = sub
        s = {}
        for metric in [
            "B_u_diff_cov_all", "B_v_diff_cov_all",
            "B_u_diff_cov_core", "B_v_diff_cov_core",
            "B_u_int_cov_all", "B_v_int_cov_all",
            "B_u_int_cov_ext", "B_v_int_cov_ext",
            "B_u_int_cov_core", "B_v_int_cov_core",
        ]:
            s[f"p_{metric}_24"] = res_order(r2[metric], r4[metric])
            s[f"p_{metric}_48"] = res_order(r4[metric], r8[metric])
        for obs in ["r_min", "r_core_end", "m_core_end", "K_core_end", "A_ah_vprobe"]:
            s[f"p_{obs}"] = conv_order(r2[obs], r4[obs], r8[obs])
        summary[name] = s

        print(f"\n[{name}] (tol={tol:.0e}, u_deriv={um}, sum={sm})")
        print(f"  DiffCov GLOBAL : p(Bu)=[{s['p_B_u_diff_cov_all_24']:.2f}, {s['p_B_u_diff_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_all_24']:.2f}, {s['p_B_v_diff_cov_all_48']:.2f}]")
        print(f"  DiffCov CORE<2 : p(Bu)=[{s['p_B_u_diff_cov_core_24']:.2f}, {s['p_B_u_diff_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_core_24']:.2f}, {s['p_B_v_diff_cov_core_48']:.2f}]")
        print(f"  IntCov  GLOBAL : p(Bu)=[{s['p_B_u_int_cov_all_24']:.2f}, {s['p_B_u_int_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_all_24']:.2f}, {s['p_B_v_int_cov_all_48']:.2f}]")
        print(f"  IntCov  EXT>3  : p(Bu)=[{s['p_B_u_int_cov_ext_24']:.2f}, {s['p_B_u_int_cov_ext_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_ext_24']:.2f}, {s['p_B_v_int_cov_ext_48']:.2f}]")
        print(f"  IntCov  CORE<2 : p(Bu)=[{s['p_B_u_int_cov_core_24']:.2f}, {s['p_B_u_int_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_core_24']:.2f}, {s['p_B_v_int_cov_core_48']:.2f}]")
        print(f"  N=800 IntCore  : Bu={r8['B_u_int_cov_core']:.3e}, Bv={r8['B_v_int_cov_core']:.3e}")
        print(f"  N=800 DiffCore : Bu={r8['B_u_diff_cov_core']:.3e}, Bv={r8['B_v_diff_cov_core']:.3e}")
        print(f"  Observables    : p(r_min)={s['p_r_min']:.2f}  p(r_core)={s['p_r_core_end']:.2f}  p(m_core)={s['p_m_core_end']:.2f}  p(K_core)={s['p_K_core_end']:.2f}  p(A_AH@48)={s['p_A_ah_vprobe']:.2f}")

    out = {"runs": results, "summary": summary, "wall_s": time.time() - t0}
    with open("wave19_ablation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave19_ablation.json (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
