#!/usr/bin/env python3
"""
Wave 20 Agent 5: Quantitative Comparison & Richardson Extrapolation Analysis
comparing W19-A6 float64 (eps=2.22e-16) vs W20-A5 80-bit longdouble (eps=1.08e-19).
Also checks invariant convergence (r_min, r_core_end, m_core_end, K_core_end) to >=8 sig figs.
"""
import json
import math
import numpy as np

with open("/working_dir/c_298d0842a4b0fc95/wave19_verify_fixed.json") as f:
    w19 = json.load(f)
with open("wave20_ld80_3level.json") as f:
    w20 = json.load(f)

w19_f64 = {r["N_v"]: r for r in w19["runs"] if r["config"] == "EXACT_DU_TOL14_STD"}
w20_ld = {r["N_v"]: r for r in w20["runs"]}

print("=== DIRECT PRECISION COMPARISON (float64 tol=1e-14 vs LD80 tol=1e-17) ===")
metrics = [
    ("B_u_diff_cov_all",  "DiffAll B_u"),
    ("B_v_diff_cov_all",  "DiffAll B_v"),
    ("B_u_diff_cov_core", "DiffCore B_u"),
    ("B_v_diff_cov_core", "DiffCore B_v"),
    ("B_u_int_cov_all",   "IntAll B_u"),
    ("B_v_int_cov_all",   "IntAll B_v"),
    ("B_u_int_cov_core",  "IntCore B_u"),
    ("B_v_int_cov_core",  "IntCore B_v"),
]

for key, label in metrics:
    print(f"\n{label}:")
    for nv in [100, 200, 400, 800]:
        f_val = w19_f64[nv][key] if nv in w19_f64 else float("nan")
        l_val = w20_ld[nv][key] if nv in w20_ld else float("nan")
        ratio = f_val / l_val if (math.isfinite(f_val) and math.isfinite(l_val) and l_val > 0) else float("nan")
        f_str = f"{f_val:.4e}" if math.isfinite(f_val) else "     (n/a)"
        l_str = f"{l_val:.4e}" if math.isfinite(l_val) else "     (n/a)"
        r_str = f"{ratio:6.2f}x" if math.isfinite(ratio) else "    n/a"
        print(f"  N={nv:3d}: float64={f_str}  LD80={l_str}  (f64/LD80={r_str})")

print("\n=== REMNANT INVARIANTS & RICHARDSON CONVERGENCE (LD80) ===")
def richardson_2(y1, y2, y3):
    # y1 (100), y2 (200), y3 (400)
    d12 = y2 - y1
    d23 = y3 - y2
    p = math.log2(abs(d12 / d23)) if (d12 != 0 and d23 != 0) else float("nan")
    y_inf = y3 + (y3 - y2) / (2.0 ** p - 1.0) if (math.isfinite(p) and p > 0.5) else y3 + (y3 - y2) / 3.0
    rel_diff = abs(y3 - y2) / abs(y3)
    return p, y_inf, rel_diff

invs = [
    ("r_min",      "r_min"),
    ("r_core_end", "r_core_end"),
    ("m_core_end", "m_core_end"),
    ("K_core_end", "K_core_end"),
]
summary_inv = {}
for key, label in invs:
    y1, y2, y3 = w20_ld[100][key], w20_ld[200][key], w20_ld[400][key]
    p, y_inf, rel = richardson_2(y1, y2, y3)
    f400 = w19_f64[400][key]
    prec_agree = abs(y3 - f400) / abs(y3)
    f800 = w19_f64[800][key]
    summary_inv[key] = {
        "LD80_100": y1, "LD80_200": y2, "LD80_400": y3,
        "f64_400": f400, "f64_800": f800,
        "p_richardson": p, "y_inf_richardson": y_inf,
        "rel_200_400": rel, "rel_LD80_vs_f64_400": prec_agree,
    }
    print(f"  {label:11s}: LD80[100,200,400]=[{y1:.8f}, {y2:.8f}, {y3:.8f}] | p={p:.2f} | y_inf={y_inf:.8f} | rel(LD80-f64@400)={prec_agree:.2e} | f64@800={f800:.8f}")

# Check projected LD80 at N=800 using observed p(200->400)
print("\n=== PROJECTED LD80 AT N=800 (from observed p_200_400) ===")
for key, label in metrics:
    l2, l4 = w20_ld[200][key], w20_ld[400][key]
    p = math.log2(l2 / l4)
    proj8 = l4 / (2.0 ** p)
    print(f"  {label:13s}: LD80@400={l4:.4e}, p(200->400)={p:.2f}, proj_LD80@800={proj8:.4e}")

with open("wave20_analysis.json", "w") as f:
    json.dump({"invariants": summary_inv, "orders_ld80": w20["orders"]}, f, indent=2)
print("\nSaved wave20_analysis.json")
