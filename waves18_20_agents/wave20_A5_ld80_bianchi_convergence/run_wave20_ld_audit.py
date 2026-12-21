#!/usr/bin/env python3
"""
Wave 20 Agent 5: 4-Level Grid Refinement Convergence Audit in 80-bit Extended Precision
(np.longdouble, eps = 1.084e-19, ~19.2 decimal digits) across N_v in {100, 200, 400, 800}.
"""
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import wave20_ld_solver as w20_ld


def run_one(args):
    nv, dut, mr, tol = args
    r = w20_ld.solve_evap_mm_ld(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=32, max_iter=40, tol=tol, v_probe=48.0,
    )
    return r


def order(rc, rf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (rc, rf)):
        return float("nan")
    return math.log2(rc / rf)


def main():
    t0 = time.time()
    grids = [
        (100, 0.32, 250, 1e-17),
        (200, 0.16, 500, 1e-17),
        (400, 0.08, 1000, 1e-17),
        (800, 0.04, 2000, 1e-17),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_one, grids):
            results.append(r)
            print(
                f"LD80 N={r['N_v']:3d} | "
                f"DiffAll(Bu={r['B_u_diff_cov_all']:.3e},Bv={r['B_v_diff_cov_all']:.3e}) | "
                f"DiffCore(Bu={r['B_u_diff_cov_core']:.3e},Bv={r['B_v_diff_cov_core']:.3e}) | "
                f"IntAll(Bu={r['B_u_int_cov_all']:.3e},Bv={r['B_v_int_cov_all']:.3e}) | "
                f"IntCore(Bu={r['B_u_int_cov_core']:.3e},Bv={r['B_v_int_cov_core']:.3e}) | "
                f"rmin={r['r_min']:.8f} Kc={r['K_core_end']:.7f} | "
                f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} sub={r['substep_triggers']} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    results = sorted(results, key=lambda x: x["N_v"])
    metrics = [
        "B_u_diff_cov_all", "B_v_diff_cov_all",
        "B_u_diff_cov_core", "B_v_diff_cov_core",
        "B_u_int_cov_all", "B_v_int_cov_all",
        "B_u_int_cov_ext", "B_v_int_cov_ext",
        "B_u_int_cov_core", "B_v_int_cov_core",
    ]
    orders = {}
    print("\n=== WAVE 20 80-BIT LONGDOUBLE RICHARDSON CONVERGENCE ORDERS ===")
    for m in metrics:
        p12 = order(results[0][m], results[1][m])
        p24 = order(results[1][m], results[2][m])
        p48 = order(results[2][m], results[3][m])
        orders[m] = {"p_100_200": p12, "p_200_400": p24, "p_400_800": p48}
        print(f"  {m:20s}: [{p12:5.2f}, {p24:5.2f}, {p48:5.2f}]  (N=800: {results[3][m]:.4e})")

    out = {"runs": results, "orders": orders, "wall_s": time.time() - t0}
    with open("wave20_ld80_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave20_ld80_results.json (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
