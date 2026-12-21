#!/usr/bin/env python3
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

WORKDIR = Path("/working_dir/c_83d845a11a1dedbe")

# ==============================================================================
# PART 1: OpenMP ld80 vs __float128 Parity & Convergence Analysis
# ==============================================================================
def load_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            row = {}
            for k, v in r.items():
                if k in ("prec", "mode"):
                    row[k] = v
                elif k in ("threads", "Nv"):
                    row[k] = int(v)
                else:
                    row[k] = float(v)
            rows.append(row)
    return rows

def fit_order(nvs, vals):
    x = np.log(np.array(nvs, dtype=float))
    y = np.log(np.array(vals, dtype=float))
    # OLS slope p where err ~ C * Nv^{-p}
    slope, intercept = np.polyfit(x, y, 1)
    p = -slope
    # Pairwise orders
    pairwise = []
    for i in range(len(nvs) - 1):
        p_ij = -math.log(vals[i+1] / vals[i]) / math.log(nvs[i+1] / nvs[i])
        pairwise.append({"from": nvs[i], "to": nvs[i+1], "p": round(p_ij, 6)})
    return round(float(p), 6), pairwise

ld80_rows = load_csv(WORKDIR / "results_ld80_lagfree_omp.csv")
f128_rows = load_csv(WORKDIR / "results_f128_lagfree_omp.csv")

assert [r["Nv"] for r in ld80_rows] == [r["Nv"] for r in f128_rows]
nvs = [r["Nv"] for r in f128_rows]

parity_table = []
for rl, rf in zip(ld80_rows, f128_rows):
    dr = abs(rf["r_end"] - rl["r_end"])
    ds = abs(rf["sig_end"] - rl["sig_end"])
    dm = abs(rf["m_end"] - rl["m_end"])
    dK = abs(rf["K_max"] - rl["K_max"])
    dC2 = abs(rf["C2_max"] - rl["C2_max"])
    dR = abs(rf["R_max"] - rl["R_max"])
    dp50_rel = abs(rf["p50"] - rl["p50"]) / rf["p50"]
    dp75_rel = abs(rf["p75"] - rl["p75"]) / rf["p75"]
    dp95_rel = abs(rf["p95"] - rl["p95"]) / rf["p95"]
    dpmax_rel = abs(rf["pmax"] - rl["pmax"]) / rf["pmax"]
    dint_rel = abs(rf["int_all_Bu"] - rl["int_all_Bu"]) / rf["int_all_Bu"]
    parity_table.append({
        "Nv": rf["Nv"],
        "ld80_r_end": rl["r_end"],
        "f128_r_end": rf["r_end"],
        "abs_diff_r_end": dr,
        "abs_diff_sig_end": ds,
        "abs_diff_m_end": dm,
        "abs_diff_K_max": dK,
        "abs_diff_C2_max": dC2,
        "abs_diff_R_max": dR,
        "ld80_Bu_p50": rl["p50"],
        "f128_Bu_p50": rf["p50"],
        "abs_diff_Bu_p50": abs(rf["p50"] - rl["p50"]),
        "rel_diff_Bu_p50": dp50_rel,
        "ld80_Bu_p75": rl["p75"],
        "f128_Bu_p75": rf["p75"],
        "rel_diff_Bu_p75": dp75_rel,
        "ld80_Bu_p95": rl["p95"],
        "f128_Bu_p95": rf["p95"],
        "rel_diff_Bu_p95": dp95_rel,
        "ld80_Bu_pmax": rl["pmax"],
        "f128_Bu_pmax": rf["pmax"],
        "rel_diff_Bu_pmax": dpmax_rel,
        "ld80_int_all_Bu": rl["int_all_Bu"],
        "f128_int_all_Bu": rf["int_all_Bu"],
        "rel_diff_int_all_Bu": dint_rel,
        "ld80_wall_sec": rl["wall_sec"],
        "f128_wall_sec": rf["wall_sec"],
    })

metrics = ["p50", "p75", "p95", "pmax", "int_all_Bu", "bv_p50", "bv_p75", "bv_p95", "bv_pmax", "int_all_Bv"]
conv_f128 = {}
conv_ld80 = {}
for m in metrics:
    pf, pwf = fit_order(nvs, [r[m] for r in f128_rows])
    pl, pwl = fit_order(nvs, [r[m] for r in ld80_rows])
    conv_f128[m] = {"p_ols": pf, "pairwise": pwf}
    conv_ld80[m] = {"p_ols": pl, "pairwise": pwl}

# Also compare against W24-A6 reference if available
w24_ref = None
w24_path = Path("/working_dir/c_8c125116491e9520/results_f128_lagfree.csv")
if w24_path.exists():
    w24_f128 = load_csv(w24_path)
    w24_ref = []
    for rw, rn in zip(w24_f128, f128_rows):
        w24_ref.append({
            "Nv": rn["Nv"],
            "abs_diff_r_end": abs(rn["r_end"] - rw["r_end"]),
            "abs_diff_int_all_Bu": abs(rn["int_all_Bu"] - rw["int_all_Bu"]),
            "w24_elapsed_sec": rw["elapsed_sec"],
            "w25_wall_sec": rn["wall_sec"],
            "speedup_vs_w24_single": round(rw["elapsed_sec"] / rn["wall_sec"], 3) if rn["wall_sec"] > 0 else None
        })

# ==============================================================================
# PART 2: Magnetic-NED Hayward Lagrangian, Sound Speeds & Energy Conditions
# ==============================================================================
M0 = 1.0
ell_max = 4.0 / (3.0 * math.sqrt(3.0)) * M0  # 0.769800358919501 M0
ratios = [0.25, 0.50, 0.90, 0.98]

def hayward_f(r, g3):
    return 1.0 - 2.0 * M0 * r**2 / (r**3 + g3)

def find_horizons(g3):
    # r_minus in (1e-9, r_ext_guess)
    r_crit = (2.0 * g3)**(1.0 / 3.0)
    # f has minimum at r_min where f'(r) = 0 -> 2*M0*r*(2*g3 - r^3)/(r^3+g3)^2 = 0 -> r_min = (2*g3)^(1/3)
    if hayward_f(r_crit, g3) > 0:
        return None, None
    # bisect r_minus in (1e-12, r_crit)
    lo, hi = 1e-12, r_crit
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if hayward_f(mid, g3) > 0:
            lo = mid
        else:
            hi = mid
    r_minus = 0.5 * (lo + hi)
    # bisect r_plus in (r_crit, 2.5*M0)
    lo, hi = r_crit, 2.5 * M0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if hayward_f(mid, g3) < 0:
            lo = mid
        else:
            hi = mid
    r_plus = 0.5 * (lo + hi)
    return r_minus, r_plus

ned_summary = []
for frac in ratios:
    ell = frac * ell_max
    g3 = 2.0 * M0 * ell**2
    g = g3**(1.0 / 3.0)
    r_minus, r_plus = find_horizons(g3)

    # Critical NED / EC radii (exact analytical formulas)
    # x = g^3 / r^3
    r_lum = (3.5)**(1.0 / 3.0) * g       # x = 2/7: c_t^2 = 1
    r_grad = (1.25)**(1.0 / 3.0) * g     # x = 4/5: c_t^2 = 0
    r_dec = (2.0)**(1.0 / 3.0) * g       # x = 1/2: p_perp = rho (DEC boundary)
    r_sec = (0.5)**(1.0 / 3.0) * g       # x = 2:   p_perp = 0   (SEC boundary)
    r_fmin = (2.0)**(1.0 / 3.0) * g      # minimum of f(r) coincides with r_dec!

    def classify_region(r_val):
        if r_val > r_plus:
            return "exterior (r > r_+)"
        elif r_val > r_minus:
            return "trapped interior (r_- < r < r_+)"
        else:
            return "inner core (r < r_-)"

    # Evaluate c_t^2 at r_+, r_-, r_fmin
    def ct2(r_val):
        x = g3 / (r_val**3)
        return (4.0 - 5.0 * x) / (2.0 * (1.0 + x))

    # Sample radial grid for numerical verification of WEC/NEC/SEC/DEC & optical metric
    rs = np.concatenate([
        np.geomspace(1e-3 * g, r_minus * 0.999, 400),
        np.linspace(r_minus * 1.001, r_plus * 0.999, 600),
        np.geomspace(r_plus * 1.001, 20.0 * M0, 500)
    ])
    xs = g3 / (rs**3)
    rho = 6.0 * M0 * g3 / (8.0 * math.pi * (rs**3 + g3)**2)
    p_r = -rho
    p_t = rho * (2.0 - xs) / (1.0 + xs)
    ct2_arr = (4.0 - 5.0 * xs) / (2.0 * (1.0 + xs))
    cr2_arr = np.ones_like(rs)
    LF_norm = (3.0 / 2.0) * (xs**2) / ((1.0 + xs)**3) # F * L_F > 0 everywhere

    wec_ok = bool(np.all(rho >= -1e-18) and np.all(rho + p_r >= -1e-18) and np.all(rho + p_t >= -1e-18))
    nec_ok = bool(np.all(rho + p_r >= -1e-18) and np.all(rho + p_t >= -1e-18))
    sec_mask = (rho + p_r + 2.0 * p_t) >= 0.0
    dec_mask = (rho >= np.abs(p_r) - 1e-18) & (rho >= np.abs(p_t) - 1e-18)
    causal_mask = (ct2_arr >= 0.0) & (ct2_arr <= 1.0)
    hyperbolic_mask = ct2_arr > 0.0

    ned_summary.append({
        "ell_over_ell_max": frac,
        "ell": round(ell, 10),
        "g3": round(g3, 10),
        "g": round(g, 10),
        "r_minus": round(r_minus, 10),
        "r_plus": round(r_plus, 10),
        "r_lum_ct2_eq_1": round(r_lum, 10),
        "r_lum_region": classify_region(r_lum),
        "r_grad_ct2_eq_0": round(r_grad, 10),
        "r_grad_region": classify_region(r_grad),
        "r_dec_boundary": round(r_dec, 10),
        "r_dec_region": classify_region(r_dec),
        "r_sec_boundary": round(r_sec, 10),
        "r_sec_region": classify_region(r_sec),
        "ct2_at_r_plus": round(ct2(r_plus), 8),
        "ct2_at_r_minus": round(ct2(r_minus), 8),
        "ct2_at_r_fmin": round(ct2(r_fmin), 8),
        "wec_everywhere": wec_ok,
        "nec_everywhere": nec_ok,
        "sec_violated_for_r_lt": round(r_sec, 10),
        "dec_violated_for_r_gt": round(r_dec, 10),
        "optical_metric_hyperbolic_for_r_gt": round(r_grad, 10),
        "optical_metric_nonhyperbolic_for_r_lt": round(r_grad, 10),
        "superluminal_ct2_gt_1_for_r_gt": round(r_lum, 10),
        "strict_causal_shell": [round(r_grad, 10), round(r_lum, 10)],
        "min_FLF_pos": float(np.min(LF_norm)),
        "numeric_sec_min_r_ok": float(np.min(rs[sec_mask])),
        "numeric_dec_max_r_ok": float(np.max(rs[dec_mask])),
        "numeric_causal_r_range": [float(np.min(rs[causal_mask])), float(np.max(rs[causal_mask]))],
        "numeric_hyperbolic_min_r": float(np.min(rs[hyperbolic_mask])),
    })

# ==============================================================================
# PART 3: Save JSON Diagnostics
# ==============================================================================
all_p_in_band = all(1.98 <= conv_f128[m]["p_ols"] <= 2.02 for m in metrics)
max_abs_r_parity = max(r["abs_diff_r_end"] for r in parity_table)
max_abs_s_parity = max(r["abs_diff_sig_end"] for r in parity_table)
max_abs_m_parity = max(r["abs_diff_m_end"] for r in parity_table)

diag = {
    "meta": {
        "agent": "W25-A3 (Bridge 3)",
        "compiler": "gcc 12.2.0 -O3 -fopenmp -lquadmath",
        "threads": 2,
        "ell_max_over_M0": ell_max,
    },
    "parity_table": parity_table,
    "convergence_f128": conv_f128,
    "convergence_ld80": conv_ld80,
    "w24_comparison": w24_ref,
    "parity_checks": {
        "max_abs_diff_r_end": max_abs_r_parity,
        "max_abs_diff_sig_end": max_abs_s_parity,
        "max_abs_diff_m_end": max_abs_m_parity,
        "state_parity_lt_1e15": bool(max(max_abs_r_parity, max_abs_s_parity, max_abs_m_parity) < 1e-15),
        "all_f128_percentiles_p_in_2_pm_002": bool(all_p_in_band),
    },
    "ned_analytical_constants": {
        "x_definition": "x = g^3 / r^3 = 2 M0 ell^2 / r^3",
        "L_of_F": "L(x) = (3 M0 / g^3) * x^2 / (1 + x)^2, where x = (g^4 F / (2 q_m^2))^(3/4)",
        "c_r2_optical": "1 (identically luminal in (t, r) for purely magnetic NED)",
        "c_t2_optical": "(4 - 5x) / (2(1 + x))",
        "x_lum_ct2_eq_1": 2.0 / 7.0,
        "r_lum_over_g": 3.5**(1.0 / 3.0),
        "x_grad_ct2_eq_0": 4.0 / 5.0,
        "r_grad_over_g": 1.25**(1.0 / 3.0),
        "x_dec_boundary": 0.5,
        "r_dec_over_g": 2.0**(1.0 / 3.0),
        "x_sec_boundary": 2.0,
        "r_sec_over_g": 0.5**(1.0 / 3.0),
        "ct2_as_r_to_inf": 2.0,
        "ct2_as_r_to_0": -2.5,
    },
    "ned_summary_by_ell": ned_summary,
}

with open(WORKDIR / "w25_a3_diagnostics.json", "w") as f:
    json.dump(diag, f, indent=2)

# ==============================================================================
# PART 4: Plots
# ==============================================================================
# Plot 1: __float128 vs ld80 Convergence & Parity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

nv_arr = np.array(nvs, dtype=float)
colors = {"p50": "#1f77b4", "p75": "#2ca02c", "p95": "#ff7f0e", "pmax": "#d62728", "int_all_Bu": "#9467bd"}
labels = {"p50": "p50", "p75": "p75", "p95": "p95", "pmax": "pmax", "int_all_Bu": "IntAll $B_u$"}

for m in ["pmax", "p95", "int_all_Bu", "p75", "p50"]:
    vals_f = np.array([r[m] for r in f128_rows])
    vals_l = np.array([r[m] for r in ld80_rows])
    ax1.loglog(nv_arr, vals_f, "o-", color=colors[m], lw=1.8, ms=6,
               label=f"{labels[m]} f128 (p={conv_f128[m]['p_ols']:.4f})")
    ax1.loglog(nv_arr, vals_l, "x--", color=colors[m], lw=1.0, ms=6, alpha=0.6)

# Reference O(h^2) slope line
ref = f128_rows[0]["int_all_Bu"] * (nv_arr[0] / nv_arr)**2
ax1.loglog(nv_arr, ref, "k:", lw=1.4, label=r"Exact $O(N_v^{-2})$ ref")
ax1.set_xlabel(r"$N_v (= N_u)$", fontsize=11)
ax1.set_ylabel(r"Discrete Bianchi Residual $|B_u|$", fontsize=11)
ax1.set_title("OpenMP Lag-Free Convergence: __float128 vs ld80", fontsize=11.5, fontweight="bold")
ax1.grid(True, which="both", alpha=0.25)
ax1.legend(fontsize=8.2, loc="lower left")

# Parity panel
ax2.semilogy(nv_arr, [r["abs_diff_r_end"] for r in parity_table], "o-", lw=1.8, label=r"$|\Delta r_{\mathrm{end}}|$ (f128 - ld80)")
ax2.semilogy(nv_arr, [r["abs_diff_sig_end"] for r in parity_table], "s-", lw=1.8, label=r"$|\Delta \sigma_{\mathrm{end}}|$")
ax2.semilogy(nv_arr, [r["abs_diff_m_end"] for r in parity_table], "^-", lw=1.8, label=r"$|\Delta m_{\mathrm{end}}|$")
ax2.semilogy(nv_arr, [r["abs_diff_Bu_p50"] for r in parity_table], "d--", lw=1.5, label=r"$|\Delta B_u^{\mathrm{p50}}|$ ($\sim \epsilon_{80}/h^2$)")
ax2.axhline(1e-15, color="red", ls="--", lw=1.3, label=r"$10^{-15}$ parity target")
ax2.set_xlabel(r"$N_v (= N_u)$", fontsize=11)
ax2.set_ylabel("Absolute Difference |f128 - ld80|", fontsize=11)
ax2.set_title("ld80 vs __float128 State & Residual Parity", fontsize=11.5, fontweight="bold")
ax2.grid(True, which="both", alpha=0.25)
ax2.legend(fontsize=8.5, loc="best")

plt.tight_layout()
plt.savefig(WORKDIR / "f128_ld80_parity_convergence.png", dpi=150)
plt.close()

# Plot 2: NED Causality c_t^2(r) & Energy Conditions across horizons
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=150)

pal = {0.25: "#1f77b4", 0.50: "#2ca02c", 0.90: "#ff7f0e", 0.98: "#d62728"}
r_plot = np.geomspace(0.05, 4.0, 1000)

ax1.axhspan(0.0, 1.0, color="#d4edda", alpha=0.55, label=r"Causal & hyperbolic ($0 \leq c_t^2 \leq 1$)")
ax1.axhspan(1.0, 2.2, color="#fff3cd", alpha=0.45, label=r"Superluminal ($c_t^2 > 1$)")
ax1.axhspan(-2.7, 0.0, color="#f8d7da", alpha=0.45, label=r"Gradient unstable ($c_t^2 < 0$)")
ax1.axhline(1.0, color="k", ls="--", lw=1.0)
ax1.axhline(0.0, color="k", ls="-", lw=1.0)

for rec in ned_summary:
    frac = rec["ell_over_ell_max"]
    g3 = rec["g3"]
    xs = g3 / (r_plot**3)
    ct2_v = (4.0 - 5.0 * xs) / (2.0 * (1.0 + xs))
    ax1.plot(r_plot, ct2_v, color=pal[frac], lw=2.0,
             label=rf"$\ell/\ell_{{\max}}={frac:.2f}$ ($r_-={rec['r_minus']:.2f}, r_+={rec['r_plus']:.2f}$)")
    # Mark horizons
    ax1.plot(rec["r_plus"], rec["ct2_at_r_plus"], "o", color=pal[frac], ms=6, mec="k", mew=0.6)
    ax1.plot(rec["r_minus"], rec["ct2_at_r_minus"], "s", color=pal[frac], ms=6, mec="k", mew=0.6)

ax1.set_xlim(0.05, 3.0)
ax1.set_ylim(-2.65, 2.15)
ax1.set_xlabel(r"Radius $r / M_0$  (circles = $r_+$, squares = $r_-$)", fontsize=10.5)
ax1.set_ylabel(r"Tangential Optical Sound Speed $c_t^2(r) = \frac{4-5x}{2(1+x)}$", fontsize=10.5)
ax1.set_title(r"Magnetic-NED Hayward $c_t^2(r)$ & Horizon Crossing", fontsize=11.5, fontweight="bold")
ax1.grid(True, alpha=0.25)
ax1.legend(fontsize=7.6, loc="lower right")

# Right panel: Universal curve vs r/g with EC & causality zones
rg = np.geomspace(0.3, 3.0, 600)
xg = 1.0 / (rg**3)
ct2_g = (4.0 - 5.0 * xg) / (2.0 * (1.0 + xg))
pt_over_rho = (2.0 - xg) / (1.0 + xg)

ax2.plot(rg, ct2_g, "b-", lw=2.2, label=r"$c_t^2 = (4-5x)/(2(1+x))$")
ax2.plot(rg, pt_over_rho, "r-", lw=2.0, label=r"$p_\perp / \rho = (2-x)/(1+x)$")
ax2.axhline(1.0, color="k", ls="--", lw=0.9)
ax2.axhline(0.0, color="k", ls="-", lw=0.9)

ax2.axvline(0.5**(1.0/3.0), color="purple", ls=":", lw=1.4, label=rf"SEC boundary $r/g={0.5**(1/3):.3f}$")
ax2.axvline(1.25**(1.0/3.0), color="crimson", ls=":", lw=1.4, label=rf"$c_t^2=0$: $r/g={1.25**(1/3):.3f}$")
ax2.axvline(2.0**(1.0/3.0), color="darkorange", ls=":", lw=1.4, label=rf"DEC boundary $r/g={2.0**(1/3):.3f}$")
ax2.axvline(3.5**(1.0/3.0), color="green", ls=":", lw=1.4, label=rf"$c_t^2=1$: $r/g={3.5**(1/3):.3f}$")

ax2.set_xlim(0.3, 2.8)
ax2.set_ylim(-2.6, 2.2)
ax2.set_xlabel(r"Universal dimensionless radius $r / g$", fontsize=10.5)
ax2.set_ylabel("Dimensionless Ratio", fontsize=10.5)
ax2.set_title("Universal Causality & Energy-Condition Boundaries", fontsize=11.5, fontweight="bold")
ax2.grid(True, alpha=0.25)
ax2.legend(fontsize=7.7, loc="lower right")

plt.tight_layout()
plt.savefig(WORKDIR / "hayward_ned_causality_ec.png", dpi=150)
plt.close()

# Print clean summary to stdout
print("=== CONVERGENCE ORDERS (f128) ===")
for m in metrics:
    print(f"  {m:12s}: p_ols = {conv_f128[m]['p_ols']:.6f}  |  ld80 p_ols = {conv_ld80[m]['p_ols']:.6f}")
print("\n=== PARITY (max abs diff across Nv=400..2400) ===")
print(f"  max |dr_end|   = {max_abs_r_parity:.3e}")
print(f"  max |dsig_end| = {max_abs_s_parity:.3e}")
print(f"  max |dm_end|   = {max_abs_m_parity:.3e}")
print("\n=== NED SUMMARY BY ell/ell_max ===")
for rec in ned_summary:
    print(f"  ell/ell_max={rec['ell_over_ell_max']:.2f}: g={rec['g']:.4f}, r_-={rec['r_minus']:.4f}, r_+={rec['r_plus']:.4f}, "
          f"r_grad(ct2=0)={rec['r_grad_ct2_eq_0']:.4f} [{rec['r_grad_region']}], "
          f"r_lum(ct2=1)={rec['r_lum_ct2_eq_1']:.4f} [{rec['r_lum_region']}]")
print(f"\nSaved JSON: {WORKDIR / 'w25_a3_diagnostics.json'}")
