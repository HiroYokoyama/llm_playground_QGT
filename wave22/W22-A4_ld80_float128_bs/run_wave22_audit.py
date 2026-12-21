#!/usr/bin/env python3
"""
Wave 22 Agent 4: High-Order / Quad-Precision (__float128 & ld80) Driver,
Multi-Level Richardson / Bulirsch-Stoer Extrapolation (in 50-digit Decimal),
and 10-Norm Covariant Bianchi Convergence Audit across
N_v in {100, 200, 400, 800, 1200, 1600}.
"""
import decimal
from decimal import Decimal
import json
import math
import subprocess
import time

decimal.getcontext().prec = 50

BIN_LD80 = "./wave22_ld80"
BIN_F128 = "./wave22_f128"

# Exact constant ratio du_tilde_0 / dv = 0.64 across all N_v so truncation error
# has a pure even expansion y(h) = y_inf + c2*h^2 + c4*h^4 + c6*h^6 + ...
EXACT_NV_LIST = [100, 200, 400, 800, 1200, 1600]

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

INV_STR_KEYS = [
    "r_min_grid_str",
    "r_min_spline_str",
    "r_core_end_str",
    "r_core_u79_str",
    "r_core_u795_str",
    "m_core_end_str",
    "m_core_u79_str",
    "m_core_u795_str",
    "K_core_end_str",
    "K_core_u79_str",
    "K_core_u795_str",
    "K_max_str",
]


def grid_params(nv):
    dv = Decimal(50) / Decimal(nv - 1)
    du_t = Decimal("0.64") * dv  # exact ratio 0.64
    max_rows = int(math.ceil(80.0 / float(du_t))) + 1
    return dv, du_t, max_rows


def rich_order(ec, ef, hc, hf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (ec, ef)):
        return float("nan")
    return math.log(ec / ef) / math.log(float(hc) / float(hf))


def neville_table_h2(xs, ys):
    """
    Build Neville / Bulirsch-Stoer polynomial extrapolation tableau evaluated at x=0
    where x_i = h_i^2. Returns T[i][j] (list of lists of Decimals).
    """
    n = len(xs)
    T = [[Decimal(0)] * (i + 1) for i in range(n)]
    for i in range(n):
        T[i][0] = ys[i]
    for j in range(1, n):
        for i in range(j, n):
            xi = xs[i]
            xij = xs[i - j]
            T[i][j] = T[i][j - 1] + (T[i][j - 1] - T[i - 1][j - 1]) * xi / (xij - xi)
    return T


def richardson_3level_general(y1, y2, y3, h1, h2, h3):
    """Solve y(h) = y_inf + C * h^p using bisection in float/Decimal."""
    d12 = float(y1 - y2)
    d23 = float(y2 - y3)
    if abs(d23) < 1e-300 or d12 * d23 <= 0:
        return float("nan"), float("nan")
    target = d12 / d23
    fh1, fh2, fh3 = float(h1), float(h2), float(h3)
    def f(p):
        return (fh1**p - fh2**p) / (fh2**p - fh3**p) - target
    lo, hi = 0.2, 6.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return float("nan"), float("nan")
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-15:
            break
        if flo * fm <= 0:
            hi = mid; fhi = fm
        else:
            lo = mid; flo = fm
    p = 0.5 * (lo + hi)
    C = d23 / (fh2**p - fh3**p)
    y_inf = float(y3) - C * (fh3**p)
    return y_inf, p


def main():
    t0 = time.time()
    ld80_runs = []
    print("=== WAVE 22 LD80 EXACT-RATIO SWEEP (du_tilde_0 / dv = 0.64) ===", flush=True)
    for nv in EXACT_NV_LIST:
        dv, du_t, max_rows = grid_params(nv)
        du_str = f"{du_t:.25f}"
        out = subprocess.check_output([BIN_LD80, str(nv), du_str, str(max_rows), "1e-17", "0"]).decode()
        r = json.loads(out)
        ld80_runs.append(r)
        print(
            f"LD80 N={r['N_v']:4d} | rows={r['rows_taken']:4d} | "
            f"IntAll(Bu={r['B_u_int_cov_all']:.3e}, Bv={r['B_v_int_cov_all']:.3e}) | "
            f"rmin_g={float(r['r_min_grid_str']):.11f} rmin_s={float(r['r_min_spline_str']):.11f} | "
            f"K79={float(r['K_core_u79_str']):.10f} | "
            f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} ({r['elapsed_s']:.2f}s)",
            flush=True,
        )

    # Also run __float128 at N_v in {100, 200} to verify zero precision/cancellation floor
    f128_runs = []
    print("\n=== WAVE 22 __float128 PARITY & FLOOR CHECK (libquadmath) ===", flush=True)
    for nv in [100, 200]:
        dv, du_t, max_rows = grid_params(nv)
        du_str = f"{du_t:.34f}"
        out = subprocess.check_output([BIN_F128, str(nv), du_str, str(max_rows), "1e-30", "0"]).decode()
        r = json.loads(out)
        f128_runs.append(r)
        print(
            f"F128 N={r['N_v']:4d} | rows={r['rows_taken']:4d} | "
            f"IntAll(Bu={r['B_u_int_cov_all']:.3e}, Bv={r['B_v_int_cov_all']:.3e}) | "
            f"rmin_s={r['r_min_spline_str'][:20]} | "
            f"K79={r['K_core_u79_str'][:18]} | "
            f"it={r['max_picard_it']:2d} unc={r['unconverged_cells']} ({r['elapsed_s']:.2f}s)",
            flush=True,
        )

    # Parity ld80 vs f128
    parity_f128 = {}
    ld_by_n = {r["N_v"]: r for r in ld80_runs}
    print("\n=== PARITY: LD80 vs __float128 ===")
    for rf in f128_runs:
        nv = rf["N_v"]
        rl = ld_by_n[nv]
        d = {}
        for k in INV_STR_KEYS:
            vl, vf = Decimal(rl[k]), Decimal(rf[k])
            d[k] = float(abs(vl - vf) / abs(vf))
        parity_f128[str(nv)] = d
        print(
            f"  N={nv:3d}: r_min_s={d['r_min_spline_str']:.2e}, r_u79={d['r_core_u79_str']:.2e}, "
            f"m_u79={d['m_core_u79_str']:.2e}, K_u79={d['K_core_u79_str']:.2e}, "
            f"K_max={d['K_max_str']:.2e}"
        )

    # Convergence orders for all 10 Bianchi norms + 4 p95 norms
    orders = {}
    print("\n=== COVARIANT BIANCHI CONVERGENCE ORDERS (ALL 10 + 4 P95, UP TO N_v=1600) ===")
    hdr = f"  {'Metric':24s} {'p(1-2)':>7s} {'p(2-4)':>7s} {'p(4-8)':>7s} {'p(8-12)':>8s} {'p(12-16)':>9s} {'N=1600':>11s} {'Mono?':>6s}"
    print(hdr)
    all_mono = True
    for m in METRICS + P95_METRICS:
        vals = [r[m] for r in ld80_runs]
        hs = [Decimal(1) / Decimal(r["N_v"] - 1) for r in ld80_runs]
        ps = [rich_order(vals[i], vals[i + 1], hs[i], hs[i + 1]) for i in range(len(vals) - 1)]
        mono = all(vals[i + 1] < vals[i] for i in range(len(vals) - 1))
        if not mono:
            all_mono = False
        orders[m] = {
            "vals": {str(ld80_runs[i]["N_v"]): vals[i] for i in range(len(vals))},
            "orders": {f"{EXACT_NV_LIST[i]}_{EXACT_NV_LIST[i+1]}": ps[i] for i in range(len(ps))},
            "monotonic": mono,
        }
        print(
            f"  {m:24s} {ps[0]:7.3f} {ps[1]:7.3f} {ps[2]:7.3f} {ps[3]:8.3f} {ps[4]:9.3f} "
            f"{vals[-1]:11.4e} {'YES' if mono else 'NO':>6s}"
        )

    # Multi-level Richardson / Bulirsch-Stoer extrapolation in h^2
    hs_dec = [Decimal(1) / Decimal(nv - 1) for nv in EXACT_NV_LIST]
    xs_h2 = [h * h for h in hs_dec]

    extrap_results = {}
    print("\n=== MULTI-LEVEL RICHARDSON / BULIRSCH-STOER EXTRAPOLATION IN h^2 (6 LEVELS) ===")
    for k in INV_STR_KEYS:
        ys = [Decimal(r[k]) for r in ld80_runs]
        T = neville_table_h2(xs_h2, ys)
        n = len(ys)
        # Key estimates along the bottom row T[n-1][j] and previous row T[n-2][j]
        # Effective orders from consecutive 3-level triples
        yinf_248, p_248 = richardson_3level_general(ys[1], ys[2], ys[3], hs_dec[1], hs_dec[2], hs_dec[3])
        yinf_48c, p_48c = richardson_3level_general(ys[2], ys[3], ys[4], hs_dec[2], hs_dec[3], hs_dec[4])
        yinf_8cg, p_8cg = richardson_3level_general(ys[3], ys[4], ys[5], hs_dec[3], hs_dec[4], hs_dec[5])

        t_best = T[n - 1][n - 1]
        t_prev_col = T[n - 1][n - 2]
        t_prev_row = T[n - 2][n - 2]
        rel_col = float(abs(t_best - t_prev_col) / abs(t_best))
        rel_row = float(abs(t_best - t_prev_row) / abs(t_best))
        rel_err = max(rel_col, rel_row)
        sig_dig = -math.log10(max(rel_err, 1e-30)) if rel_err > 0 else 30.0

        # Also check 4-level (last 4 levels: 400, 800, 1200, 1600)
        T4 = neville_table_h2(xs_h2[2:], ys[2:])
        t4_best = T4[3][3]
        t4_prev = T4[3][2]
        rel_4 = float(abs(t4_best - t4_prev) / abs(t4_best))
        sig_4 = -math.log10(max(rel_4, 1e-30)) if rel_4 > 0 else 30.0

        extrap_results[k] = {
            "raw_by_N": {str(EXACT_NV_LIST[i]): str(ys[i]) for i in range(n)},
            "p_200_400_800": p_248,
            "p_400_800_1200": p_48c,
            "p_800_1200_1600": p_8cg,
            "y_inf_3pt_800_1200_1600": yinf_8cg,
            "BS_4lvl_400_1600": f"{t4_best:.16f}",
            "BS_4lvl_rel_diff": rel_4,
            "BS_4lvl_digits": sig_4,
            "BS_6lvl_best": f"{t_best:.16f}",
            "BS_6lvl_col_prev": f"{t_prev_col:.16f}",
            "BS_6lvl_row_prev": f"{t_prev_row:.16f}",
            "BS_6lvl_rel_col": rel_col,
            "BS_6lvl_rel_row": rel_row,
            "BS_6lvl_digits": sig_dig,
        }
        print(
            f"  {k:18s} | p(248/48c/8cg)={p_248:5.3f}/{p_48c:5.3f}/{p_8cg:5.3f} | "
            f"BS6={t_best:.14f} | rel={rel_err:.2e} (~{sig_dig:.1f} dig) | "
            f"BS4={t4_best:.14f} (~{sig_4:.1f} dig)"
        )

    out_data = {
        "exact_ratio": 0.64,
        "ld80_runs": ld80_runs,
        "f128_runs": f128_runs,
        "parity_ld80_vs_f128": parity_f128,
        "all_14_monotonic": all_mono,
        "orders": orders,
        "extrapolation": extrap_results,
        "wall_s": time.time() - t0,
    }
    with open("wave22_results.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nALL_14_MONOTONIC={all_mono} | Saved wave22_results.json (total wall = {out_data['wall_s']:.2f}s)")


if __name__ == "__main__":
    main()
