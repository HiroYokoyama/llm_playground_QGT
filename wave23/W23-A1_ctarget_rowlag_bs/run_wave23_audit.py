#!/usr/bin/env python3
"""Wave 23 Agent 1: Full ld80 + f128 convergence, extrapolation, and Bianchi dip audit."""
import json
import math
import subprocess
import time
from decimal import Decimal, getcontext

getcontext().prec = 50

NV_LIST = [100, 200, 400, 800, 1200, 1600]
ROWS_MAP = {100: 249, 200: 499, 400: 999, 800: 1999, 1200: 2999, 1600: 3999}
RATIO = Decimal("0.64")
V_MAX = Decimal("50")


def run_case(binary, nv, tol, u_rule=0, diag=1):
    dv = V_MAX / Decimal(nv - 1)
    du_t = RATIO * dv
    rows = ROWS_MAP[nv]
    cmd = [binary, str(nv), f"{du_t:.35f}", str(rows), str(tol), "0", str(u_rule), str(diag)]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def bulirsch_stoer_h2(hs, ys):
    """50-digit Decimal Neville/Bulirsch-Stoer polynomial extrapolation in x = h^2 to x = 0."""
    n = len(hs)
    xs = [h * h for h in hs]
    T = [[Decimal(0)] * n for _ in range(n)]
    for i in range(n):
        T[i][0] = ys[i]
    for j in range(1, n):
        for i in range(j, n):
            num = xs[i] * T[i - 1][j - 1] - xs[i - j] * T[i][j - 1]
            den = xs[i] - xs[i - j]
            T[i][j] = num / den
    best = T[n - 1][n - 1]
    col_prev = T[n - 2][n - 2] if n >= 2 else best
    row_prev = T[n - 1][n - 2] if n >= 2 else best
    rel_col = float(abs(best - col_prev) / abs(best)) if best != 0 else 0.0
    rel_row = float(abs(best - row_prev) / abs(best)) if best != 0 else 0.0
    digits = -math.log10(max(rel_col, rel_row, 1e-49))
    return {
        "best": str(best)[:24],
        "col_prev": str(col_prev)[:24],
        "row_prev": str(row_prev)[:24],
        "rel_col": rel_col,
        "rel_row": rel_row,
        "digits": digits,
    }


def bulirsch_stoer_h1(hs, ys):
    """50-digit Decimal Neville/Bulirsch-Stoer polynomial extrapolation in x = h to x = 0."""
    n = len(hs)
    xs = list(hs)
    T = [[Decimal(0)] * n for _ in range(n)]
    for i in range(n):
        T[i][0] = ys[i]
    for j in range(1, n):
        for i in range(j, n):
            num = xs[i] * T[i - 1][j - 1] - xs[i - j] * T[i][j - 1]
            den = xs[i] - xs[i - j]
            T[i][j] = num / den
    best = T[n - 1][n - 1]
    col_prev = T[n - 2][n - 2] if n >= 2 else best
    row_prev = T[n - 1][n - 2] if n >= 2 else best
    rel_col = float(abs(best - col_prev) / abs(best)) if best != 0 else 0.0
    rel_row = float(abs(best - row_prev) / abs(best)) if best != 0 else 0.0
    digits = -math.log10(max(rel_col, rel_row, 1e-49))
    return {
        "best": str(best)[:24],
        "rel_col": rel_col,
        "rel_row": rel_row,
        "digits": digits,
    }


def fit_c1_c2(h1, h2, h3, y1, y2, y3):
    """Solve y_i = y0 + c1*h_i + c2*h_i^2 exactly in 50-digit Decimal."""
    # Vandermonde 3x3 via Cramer's rule
    def det3(a, b, c):
        return (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
    c0 = [Decimal(1), Decimal(1), Decimal(1)]
    c1 = [h1, h2, h3]
    c2 = [h1 * h1, h2 * h2, h3 * h3]
    yv = [y1, y2, y3]
    D = det3(c0, c1, c2)
    y0 = det3(yv, c1, c2) / D
    k1 = det3(c0, yv, c2) / D
    k2 = det3(c0, c1, yv) / D
    ratio_12 = float(abs(k1 * h3) / abs(k2 * h3 * h3)) if k2 != 0 else float("inf")
    return {"y0": str(y0)[:22], "c1": float(k1), "c2": float(k2), "c1h_over_c2h2_at_1600": ratio_12}


def conv_order_3pt(h1, h2, h3, y1, y2, y3):
    """Solve (y2-y1)/(y3-y2) = (h2^p - h1^p)/(h3^p - h2^p) by bisection."""
    d12 = y2 - y1
    d23 = y3 - y2
    if d12 == 0 or d23 == 0 or (d12 > 0) != (d23 > 0):
        return float("nan")
    target = float(d12 / d23)
    r1, r2, r3 = float(h1), float(h2), float(h3)
    lo, hi = 0.05, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = (r2 ** mid - r1 ** mid) / (r3 ** mid - r2 ** mid)
        if val > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    t0 = time.time()
    print("=== Wave 23 Agent 1: ld80 Sweep (u_rule=0 exact gauge-matched) ===")
    ld80_runs = []
    for nv in NV_LIST:
        r = run_case("./wave23_ld80", nv, "1e-17", u_rule=0, diag=1)
        ld80_runs.append(r)
        print(
            f"  ld80 N_v={nv:4d} rows={r['rows_taken']:4d} t={r['elapsed_s']:.2f}s "
            f"r_min_sp={r['r_min_spline_str'][:16]} "
            f"BuDiffAll={r['B_u_diff_cov_all']:.3e} BuIntAll={r['B_u_int_cov_all']:.3e}",
            flush=True,
        )

    print("\n=== Wave 23 Agent 1: f128 Parity Verification (N_v = 100, 200, 400) ===")
    f128_runs = []
    parity = {}
    for nv in [100, 200, 400]:
        r = run_case("./wave23_f128", nv, "1e-30", u_rule=0, diag=1)
        f128_runs.append(r)
        rl = next(x for x in ld80_runs if x["N_v"] == nv)
        diffs = {}
        for k in ["r_min_spline_str", "r_core_u79_str", "m_core_u79_str", "K_core_u79_str", "K_max_str", "u_phys_end_str", "u_phys_star_str"]:
            dl = Decimal(rl[k])
            df = Decimal(r[k])
            diffs[k] = float(abs(dl - df) / abs(df))
        parity[str(nv)] = diffs
        max_rel = max(diffs.values())
        print(f"  f128 N_v={nv:4d} t={r['elapsed_s']:.2f}s max_rel_diff_vs_ld80={max_rel:.3e}", flush=True)

    # Bianchi orders and monotonicity
    b_keys = [
        "B_u_diff_cov_all", "B_v_diff_cov_all",
        "B_u_diff_cov_core", "B_v_diff_cov_core",
        "B_u_diff_cov_core_p95", "B_v_diff_cov_core_p95",
        "B_u_int_cov_all", "B_v_int_cov_all",
        "B_u_int_cov_ext", "B_v_int_cov_ext",
        "B_u_int_cov_core", "B_v_int_cov_core",
        "B_u_int_cov_core_p95", "B_v_int_cov_core_p95",
    ]
    orders = {}
    all_mono = True
    for k in b_keys:
        vals = [r[k] for r in ld80_runs]
        mono = all(vals[i + 1] < vals[i] for i in range(len(vals) - 1))
        if not mono:
            all_mono = False
        ord_map = {}
        for i in range(len(NV_LIST) - 1):
            h1 = float(Decimal(V_MAX) / Decimal(NV_LIST[i] - 1))
            h2 = float(Decimal(V_MAX) / Decimal(NV_LIST[i + 1] - 1))
            ord_map[f"{NV_LIST[i]}_{NV_LIST[i + 1]}"] = math.log(vals[i] / vals[i + 1]) / math.log(h1 / h2)
        orders[k] = {"vals": {str(n): v for n, v in zip(NV_LIST, vals)}, "orders": ord_map, "monotonic": mono}

    # Extrapolation on invariants
    hs = [Decimal(V_MAX) / Decimal(n - 1) for n in NV_LIST]
    inv_keys = [
        "r_min_spline_str", "r_core_u79_str", "m_core_u79_str",
        "K_core_u79_str", "K_max_str", "u_phys_end_str", "u_phys_star_str", "c_at_u79_str",
    ]
    extrap = {}
    for k in inv_keys:
        ys = [Decimal(r[k]) for r in ld80_runs]
        p_2_4_8 = conv_order_3pt(hs[1], hs[2], hs[3], ys[1], ys[2], ys[3])
        p_4_8_12 = conv_order_3pt(hs[2], hs[3], hs[4], ys[2], ys[3], ys[4])
        p_8_12_16 = conv_order_3pt(hs[3], hs[4], hs[5], ys[3], ys[4], ys[5])
        bs4_h2 = bulirsch_stoer_h2(hs[2:], ys[2:])
        bs6_h2 = bulirsch_stoer_h2(hs, ys)
        bs4_h1 = bulirsch_stoer_h1(hs[2:], ys[2:])
        bs6_h1 = bulirsch_stoer_h1(hs, ys)
        c1c2 = fit_c1_c2(hs[3], hs[4], hs[5], ys[3], ys[4], ys[5])
        extrap[k] = {
            "raw_by_N": {str(n): str(y) for n, y in zip(NV_LIST, ys)},
            "p_200_400_800": p_2_4_8,
            "p_400_800_1200": p_4_8_12,
            "p_800_1200_1600": p_8_12_16,
            "BS_4lvl_h2": bs4_h2,
            "BS_6lvl_h2": bs6_h2,
            "BS_4lvl_h1": bs4_h1,
            "BS_6lvl_h1": bs6_h1,
            "fit_c1_c2_800_1200_1600": c1c2,
        }

    wall_s = time.time() - t0
    results = {
        "u_rule": 0,
        "exact_ratio": "0.64",
        "ld80_runs": ld80_runs,
        "f128_runs": f128_runs,
        "parity_ld80_vs_f128": parity,
        "all_14_monotonic": all_mono,
        "orders": orders,
        "extrapolation": extrap,
        "wall_s": wall_s,
    }
    with open("wave23_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved wave23_results.json in {wall_s:.2f}s (all_14_monotonic={all_mono})")


if __name__ == "__main__":
    main()
