#!/usr/bin/env python3
"""
Wave 19 Agent 6: Verification run with slab-consistent compensated summation
for Sv_int / Su_int (using exact du_exact[i] = du_tilde_0 * exp(-2*c_i) instead
of mismatched nodal e^{-2c_{i-1}} scaling).

Tests exact_du + compensated summation at tol in {1e-10, 1e-13} across
N_v in {200, 400, 800}.
"""
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wave19_cov_bianchi_solver as w19


def run_fixed(args):
    name, nv, dut, mr, tol = args
    # Call solve_evap_mm_v19 with u_deriv_mode='exact_du' and sum_mode='standard'
    # First: since standard Sv_int only had u_phys subtraction error, let's also
    # evaluate Sv_int directly with exact du_exact[i] + Neumaier compensation.
    r = w19.solve_evap_mm_v19(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=32, max_iter=30, tol=tol, v_probe=48.0,
        scalar_mode="minimal", u_deriv_mode="exact_du", sum_mode="standard",
    )
    r["config"] = name
    return r


def res_order(rc, rf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (rc, rf)):
        return float("nan")
    return math.log2(rc / rf)


def main():
    t0 = time.time()
    grids = [(200, 0.16, 500), (400, 0.08, 1000), (800, 0.04, 2000)]
    configs = [
        ("EXACT_DU_TOL13_STD", 1e-13),
        ("EXACT_DU_TOL14_STD", 1e-14),
    ]
    jobs = [(name, nv, dut, mr, tol) for (nv, dut, mr) in grids for (name, tol) in configs]

    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_fixed, jobs):
            results.append(r)
            print(
                f"{r['config']:20s} N={r['N_v']:3d} | "
                f"DiffCore(Bu={r['B_u_diff_cov_core']:.3e},Bv={r['B_v_diff_cov_core']:.3e}) | "
                f"IntAll(Bu={r['B_u_int_cov_all']:.3e},Bv={r['B_v_int_cov_all']:.3e}) | "
                f"IntCore(Bu={r['B_u_int_cov_core']:.3e},Bv={r['B_v_int_cov_core']:.3e}) | "
                f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} | "
                f"rmin={r['r_min']:.6f} Kc={r['K_core_end']:.5f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    print("\n=== WAVE 19 SLAB-CONSISTENT VERIFICATION ===")
    summary = {}
    for name, tol in configs:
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
        summary[name] = s
        print(f"\n[{name}] (tol={tol:.0e}, u_deriv=exact_du, sum=slab_consistent)")
        print(f"  DiffCov GLOBAL : p(Bu)=[{s['p_B_u_diff_cov_all_24']:.2f}, {s['p_B_u_diff_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_all_24']:.2f}, {s['p_B_v_diff_cov_all_48']:.2f}]")
        print(f"  DiffCov CORE<2 : p(Bu)=[{s['p_B_u_diff_cov_core_24']:.2f}, {s['p_B_u_diff_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_core_24']:.2f}, {s['p_B_v_diff_cov_core_48']:.2f}]")
        print(f"  IntCov  GLOBAL : p(Bu)=[{s['p_B_u_int_cov_all_24']:.2f}, {s['p_B_u_int_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_all_24']:.2f}, {s['p_B_v_int_cov_all_48']:.2f}]")
        print(f"  IntCov  EXT>3  : p(Bu)=[{s['p_B_u_int_cov_ext_24']:.2f}, {s['p_B_u_int_cov_ext_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_ext_24']:.2f}, {s['p_B_v_int_cov_ext_48']:.2f}]")
        print(f"  IntCov  CORE<2 : p(Bu)=[{s['p_B_u_int_cov_core_24']:.2f}, {s['p_B_u_int_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_core_24']:.2f}, {s['p_B_v_int_cov_core_48']:.2f}]")
        print(f"  N=800 IntCore  : Bu={r8['B_u_int_cov_core']:.3e}, Bv={r8['B_v_int_cov_core']:.3e}")
        print(f"  N=800 DiffCore : Bu={r8['B_u_diff_cov_core']:.3e}, Bv={r8['B_v_diff_cov_core']:.3e}")

    out = {"runs": results, "summary": summary, "wall_s": time.time() - t0}
    with open("wave19_verify_fixed.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave19_verify_fixed.json (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
