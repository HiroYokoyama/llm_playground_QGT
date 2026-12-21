#!/usr/bin/env python3
"""
Wave 21 Agent 6: Driver & Richardson Convergence Analysis for C-Compiled
80-bit long double 4D Kruskal Markov-Mukhanov solver across
N_v in {100, 200, 400, 800, 1200}.
"""
import json
import math
import subprocess
import time

BIN = "./wave21_ld80"
WAVE20_JSON = "/working_dir/c_975c94843a5de801/wave20_ld80_3level.json"

GRIDS = [
    (100, "0.32", 250, "1e-17"),
    (200, "0.16", 500, "1e-17"),
    (400, "0.08", 1000, "1e-17"),
    (800, "0.04", 2000, "1e-17"),
    (1200, "0.02666666666666666667", 3000, "1e-17"),
]

METRICS = [
    "B_u_diff_cov_all", "B_v_diff_cov_all",
    "B_u_diff_cov_core", "B_v_diff_cov_core",
    "B_u_int_cov_all", "B_v_int_cov_all",
    "B_u_int_cov_ext", "B_v_int_cov_ext",
    "B_u_int_cov_core", "B_v_int_cov_core",
]

P95_METRICS = [
    "B_u_diff_cov_core_p95", "B_v_diff_cov_core_p95",
    "B_u_int_cov_core_p95", "B_v_int_cov_core_p95",
]

INVARIANTS = ["r_min", "r_core_end", "m_core_end", "K_core_end", "K_max"]


def rich_order(ec, ef, nc, nf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (ec, ef)):
        return float("nan")
    return math.log(ec / ef) / math.log(nf / nc)


def richardson_3level_general(y1, y2, y3, h1, h2, h3):
    """Solve y(h) = y_inf + C * h^p for (y_inf, p, C) using bisection on p."""
    # (y1 - y2) / (y2 - y3) = (h1^p - h2^p) / (h2^p - h3^p)
    d12 = y1 - y2
    d23 = y2 - y3
    if abs(d23) < 1e-300 or d12 * d23 <= 0:
        return float("nan"), float("nan")
    target = d12 / d23
    def f(p):
        return (h1**p - h2**p) / (h2**p - h3**p) - target
    lo, hi = 0.1, 6.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return float("nan"), float("nan")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-14:
            break
        if flo * fm <= 0:
            hi = mid; fhi = fm
        else:
            lo = mid; flo = fm
    p = 0.5 * (lo + hi)
    C = d23 / (h2**p - h3**p)
    y_inf = y3 - C * (h3**p)
    return y_inf, p


def main():
    t0 = time.time()
    results = []
    for nv, dut, mr, tol in GRIDS:
        out = subprocess.check_output([BIN, str(nv), dut, str(mr), tol]).decode()
        r = json.loads(out)
        results.append(r)
        print(
            f"C-LD80 N={r['N_v']:4d} | rows={r['rows_taken']:4d} | "
            f"DiffAll(Bu={r['B_u_diff_cov_all']:.3e}, Bv={r['B_v_diff_cov_all']:.3e}) | "
            f"IntAll(Bu={r['B_u_int_cov_all']:.3e}, Bv={r['B_v_int_cov_all']:.3e}) | "
            f"rmin={r['r_min']:.12f} Kc={r['K_core_end']:.10f} | "
            f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} sub={r['substep_triggers']} ({r['elapsed_s']:.2f}s)",
            flush=True,
        )

    # Parity vs Wave 20 Python LD80
    parity = {}
    with open(WAVE20_JSON) as f:
        w20_runs = {x["N_v"]: x for x in json.load(f)["runs"]}
    print("\n=== PARITY CHECK: C-LD80 vs Python Wave 20 LD80 ===")
    for r in results:
        nv = r["N_v"]
        if nv not in w20_runs:
            continue
        p = w20_runs[nv]
        d = {}
        for k in INVARIANTS + METRICS + P95_METRICS:
            pv, cv = p[k], r[k]
            d[k] = abs(cv - pv) / max(abs(pv), 1e-300)
        parity[str(nv)] = d
        print(
            f"  N={nv:3d}: r_min={d['r_min']:.3e}, r_core={d['r_core_end']:.3e}, "
            f"K_core={d['K_core_end']:.3e}, Bv_int_all={d['B_v_int_cov_all']:.3e}, "
            f"Bu_diff_all={d['B_u_diff_cov_all']:.3e}, Bu_int_all={d['B_u_int_cov_all']:.3e}, "
            f"speedup={p['elapsed_s']/r['elapsed_s']:.1f}x"
        )

    # Convergence orders
    orders = {}
    print("\n=== RICHARDSON CONVERGENCE ORDERS (ALL 10 NORMS + 4 P95) ===")
    print(f"  {'Metric':24s} {'p(100-200)':>10s} {'p(200-400)':>10s} {'p(400-800)':>10s} {'p(800-1200)':>11s} {'N=800':>12s} {'N=1200':>12s}")
    for m in METRICS + P95_METRICS:
        p12 = rich_order(results[0][m], results[1][m], 100, 200)
        p24 = rich_order(results[1][m], results[2][m], 200, 400)
        p48 = rich_order(results[2][m], results[3][m], 400, 800)
        p8c = rich_order(results[3][m], results[4][m], 800, 1200)
        orders[m] = {
            "p_100_200": p12, "p_200_400": p24,
            "p_400_800": p48, "p_800_1200": p8c,
        }
        print(f"  {m:24s} {p12:10.4f} {p24:10.4f} {p48:10.4f} {p8c:11.4f} {results[3][m]:12.4e} {results[4][m]:12.4e}")

    # Remnant invariants Richardson extrapolation
    inv_analysis = {}
    print("\n=== REMNANT INVARIANTS RICHARDSON EXTRAPOLATION ===")
    by_n = {r["N_v"]: r for r in results}
    for k in INVARIANTS:
        y200, y400, y800, y1200 = by_n[200][k], by_n[400][k], by_n[800][k], by_n[1200][k]
        yinf_248, p_248 = richardson_3level_general(y200, y400, y800, 1/200, 1/400, 1/800)
        yinf_48c, p_48c = richardson_3level_general(y400, y800, y1200, 1/400, 1/800, 1/1200)
        rel_800_1200 = abs(y1200 - y800) / abs(y1200)
        rel_extrap_diff = abs(yinf_48c - yinf_248) / abs(yinf_48c) if math.isfinite(yinf_48c) and math.isfinite(yinf_248) else float("nan")
        # Also fixed p=2 Richardson between 800 and 1200: (r^2 * y_f - y_c) / (r^2 - 1), r=1.5 -> r^2 = 2.25
        yinf_p2 = (2.25 * y1200 - y800) / 1.25
        inv_analysis[k] = {
            "N_100": by_n[100][k], "N_200": y200, "N_400": y400, "N_800": y800, "N_1200": y1200,
            "p_200_400_800": p_248, "y_inf_200_400_800": yinf_248,
            "p_400_800_1200": p_48c, "y_inf_400_800_1200": yinf_48c,
            "y_inf_p2_800_1200": yinf_p2,
            "rel_800_vs_1200": rel_800_1200,
            "rel_extrap_248_vs_48c": rel_extrap_diff,
            "locked_sig_digits_est": -math.log10(max(rel_extrap_diff, 1e-30)) if math.isfinite(rel_extrap_diff) and rel_extrap_diff > 0 else float("nan"),
        }
        print(
            f"  {k:12s}: N1200={y1200:.12f} | "
            f"p(248)={p_248:.4f} y_inf(248)={yinf_248:.12f} | "
            f"p(48c)={p_48c:.4f} y_inf(48c)={yinf_48c:.12f} | "
            f"extrap_diff={rel_extrap_diff:.3e} (~{inv_analysis[k]['locked_sig_digits_est']:.1f} digits)"
        )

    out_data = {
        "runs": results,
        "parity_vs_wave20_py": parity,
        "orders": orders,
        "invariants": inv_analysis,
        "wall_s": time.time() - t0,
    }
    with open("wave21_ld80_results.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved wave21_ld80_results.json (total wall = {out_data['wall_s']:.2f}s)")


if __name__ == "__main__":
    main()
