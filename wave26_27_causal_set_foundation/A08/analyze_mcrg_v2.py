import csv
import json
import math
import numpy as np
from scipy.special import gamma
from scipy.optimize import brentq

def mm_ordering_fraction(d):
    return (gamma(d + 1.0) * gamma(d / 2.0)) / (2.0 * gamma(1.5 * d))

def invert_d_mm(f):
    if f <= 0.0:
        return float("inf")
    if f >= 1.0:
        return 1.0
    try:
        return float(brentq(lambda d: mm_ordering_fraction(d) - f, 1.0, 40.0))
    except ValueError:
        return float("nan")

def load_csv(path):
    with open(path, "r") as fp:
        return list(csv.DictReader(fp))

bare_raw = load_csv("mcrg_2d_bare_pt.csv")
flow_raw = load_csv("mcrg_2d_flow_pt.csv")

bare = []
for r in bare_raw:
    bare.append({
        "N": int(r["N"]),
        "beta": float(r["beta"]),
        "mean_S": float(r["mean_S"]),
        "var_S": float(r["var_S"]),
        "mean_s": float(r["mean_s"]),
        "var_s": float(r["var_s"]),
        "C_V": float(r["C_V"]),
        "mean_f": float(r["mean_f"]),
        "var_f": float(r["var_f"]),
        "chi_f": float(r["chi_f"]),
        "n_samp": int(r["n_samp"]),
        "acc_rate": float(r["acc_rate"]),
    })

flow = []
for r in flow_raw:
    flow.append({
        "mode": r["mode"],
        "N0": int(r["N0"]),
        "beta0": float(r["beta0"]),
        "p": float(r["p"]),
        "mean_N_eff": float(r["mean_N_eff"]),
        "mean_S": float(r["mean_S"]),
        "var_S": float(r["var_S"]),
        "mean_s": float(r["mean_s"]),
        "var_s": float(r["var_s"]),
        "mean_f": float(r["mean_f"]),
        "var_f": float(r["var_f"]),
        "chi_f": float(r["chi_f"]),
        "n_samp": int(r["n_samp"]),
    })

# 1. Phase transition table across N
sizes = sorted(set(r["N"] for r in bare))
betas = sorted(set(r["beta"] for r in bare))

print("=== PARALLEL-TEMPERING PHASE TRANSITION PEAKS ===")
print(f"{'N':>4} {'beta_c(CV)':>11} {'CV_max':>10} {'beta_c(chif)':>13} {'chif_max':>10} {'<s>(bc)':>10} {'dMM(bc)':>9} {'acc(bc)':>8}")
phase_peaks = []
for N in sizes:
    sub = [r for r in bare if r["N"] == N]
    r_cv = max(sub, key=lambda x: x["C_V"])
    r_cf = max(sub, key=lambda x: x["chi_f"])
    dmm_bc = invert_d_mm(r_cv["mean_f"])
    print(f"{N:4d} {r_cv['beta']:11.4f} {r_cv['C_V']:10.4f} {r_cf['beta']:13.4f} {r_cf['chi_f']:10.4f} {r_cv['mean_s']:10.4f} {dmm_bc:9.3f} {r_cv['acc_rate']:8.3f}")
    phase_peaks.append({
        "N": N,
        "beta_c_CV": r_cv["beta"],
        "CV_max": r_cv["C_V"],
        "beta_c_chif": r_cf["beta"],
        "chif_max": r_cf["chi_f"],
        "mean_s_at_bc": r_cv["mean_s"],
        "dMM_at_bc": dmm_bc,
        "acc_at_bc": r_cv["acc_rate"],
    })

print("\n=== N=40 DETAILED PT BARE SCAN ===")
print(f"{'beta':>6} {'<S>':>9} {'<s>':>9} {'C_V':>9} {'<f>':>8} {'d_MM':>6} {'chi_f':>8} {'acc':>6}")
for r in [x for x in bare if x["N"] == 40]:
    dmm = invert_d_mm(r["mean_f"])
    print(f"{r['beta']:6.3f} {r['mean_S']:9.3f} {r['mean_s']:9.4f} {r['C_V']:9.4f} {r['mean_f']:8.4f} {dmm:6.3f} {r['chi_f']:8.4f} {r['acc_rate']:6.3f}")

# Build calibration lookup: for any (N_eff, target_s), interpolate bare s(N, beta) in N then invert in beta
bare_by_N = {N: sorted([r for r in bare if r["N"] == N], key=lambda x: x["beta"]) for N in sizes}

def bare_curve_at_N(N_eff, key="mean_s"):
    """Linearly interpolate bare curve (beta -> key) at continuous N_eff."""
    if N_eff <= sizes[0]:
        return np.array([r["beta"] for r in bare_by_N[sizes[0]]]), np.array([r[key] for r in bare_by_N[sizes[0]]])
    if N_eff >= sizes[-1]:
        return np.array([r["beta"] for r in bare_by_N[sizes[-1]]]), np.array([r[key] for r in bare_by_N[sizes[-1]]])
    for i in range(len(sizes) - 1):
        if sizes[i] <= N_eff <= sizes[i + 1]:
            w = (N_eff - sizes[i]) / (sizes[i + 1] - sizes[i])
            b_arr = np.array([r["beta"] for r in bare_by_N[sizes[i]]])
            v0 = np.array([r[key] for r in bare_by_N[sizes[i]]])
            v1 = np.array([r[key] for r in bare_by_N[sizes[i + 1]]])
            return b_arr, (1.0 - w) * v0 + w * v1
    raise RuntimeError("N_eff out of bounds")

def invert_beta_eff(N_eff, target_s):
    b_arr, s_arr = bare_curve_at_N(N_eff, "mean_s")
    # Note s(beta) decreases monotonically from ~0 (beta=0) to very negative (large beta)
    # Check if target_s > s_arr[0] (above beta=0, i.e., positive overshoot)
    if target_s >= s_arr[0]:
        return 0.0, "clamped_low"
    if target_s <= s_arr[-1]:
        return float(b_arr[-1]), "clamped_high"
    # Find first decreasing crossing
    for i in range(len(b_arr) - 1):
        if s_arr[i] >= target_s >= s_arr[i + 1]:
            denom = s_arr[i + 1] - s_arr[i]
            frac = 0.0 if abs(denom) < 1e-12 else (target_s - s_arr[i]) / denom
            return float(b_arr[i] + frac * (b_arr[i + 1] - b_arr[i])), "matched"
    return float("nan"), "no_crossing"

# 2. Match dynamical MCRG flows across representative beta_0 values
selected_betas = [0.000, 0.040, 0.060, 0.080, 0.090, 0.100, 0.110, 0.120, 0.140, 0.170, 0.210]
matched_rows = []
flow_summaries = []

print("\n=== DYNAMICAL MCRG MATCHED RG FLOW (N0=40) ===")
for b0 in selected_betas:
    sub = [r for r in flow if abs(r["beta0"] - b0) < 1e-5]
    sub.sort(key=lambda x: -x["p"])
    if not sub:
        continue
    print(f"\n-- beta_0 = {b0:.3f} ({sub[0]['mode']}) --")
    print(f"{'p':>5} {'<N_eff>':>7} {'<s>':>9} {'<f>':>8} {'d_MM':>6} {'chi_f':>7} {'beta_eff':>9} {'status':>12} {'ln(k/k0)':>9}")
    valid_lnk = []
    valid_lnb = []
    valid_lng = []
    for r in sub:
        dmm = invert_d_mm(r["mean_f"])
        beff, status = invert_beta_eff(r["mean_N_eff"], r["mean_s"])
        # Momentum scale ratio k/k0 = p^(-1/d_MM) (wait: coarse graining lowers k -> UV->IR means p<1 has k/k0 = p^(+1/d_MM) < 1!)
        # Here k_eff / k_0 = p^(1/d_MM) so moving p: 1.0 -> 0.3 decreases k!
        lnk = math.log(r["p"]) / dmm if (r["p"] > 0 and math.isfinite(dmm)) else float("nan")
        print(f"{r['p']:5.2f} {r['mean_N_eff']:7.2f} {r['mean_s']:9.4f} {r['mean_f']:8.4f} {dmm:6.3f} {r['chi_f']:7.4f} {beff:9.4f} {status:>12} {lnk:9.4f}")
        matched_rows.append({
            "mode": r["mode"],
            "beta0": b0,
            "p": r["p"],
            "mean_N_eff": r["mean_N_eff"],
            "mean_s": r["mean_s"],
            "var_s": r["var_s"],
            "mean_f": r["mean_f"],
            "d_MM": dmm,
            "chi_f": r["chi_f"],
            "beta_eff": beff,
            "match_status": status,
            "ln_k_over_k0": lnk,
        })
        if status == "matched" and beff > 1e-4:
            valid_lnk.append(lnk)
            valid_lnb.append(math.log(beff))
            valid_lng.append(-math.log(beff))  # g ~ 1/beta_eff in d=2

    slope_b, se_b, r2_b = float("nan"), float("nan"), float("nan")
    slope_g, se_g = float("nan"), float("nan")
    if len(valid_lnk) >= 3:
        x = np.array(valid_lnk)
        y = np.array(valid_lnb)
        n = len(x)
        xmean = np.mean(x)
        ymean = np.mean(y)
        sxx = np.sum((x - xmean) ** 2)
        if sxx > 1e-12:
            slope_b = float(np.sum((x - xmean) * (y - ymean)) / sxx)
            intercept = ymean - slope_b * xmean
            resid = y - (intercept + slope_b * x)
            s2 = np.sum(resid ** 2) / max(n - 2, 1)
            se_b = float(math.sqrt(s2 / sxx))
            sst = np.sum((y - ymean) ** 2)
            r2_b = float(1.0 - np.sum(resid ** 2) / sst) if sst > 1e-12 else 0.0
            slope_g = -slope_b
            se_g = se_b

    flow_summaries.append({
        "mode": sub[0]["mode"],
        "beta0": b0,
        "n_matched_points": len(valid_lnk),
        "d_ln_beta_d_ln_k": slope_b,
        "se_d_ln_beta_d_ln_k": se_b,
        "d_ln_g_d_ln_k": slope_g,
        "se_d_ln_g_d_ln_k": se_g,
        "R2": r2_b,
        "d_MM_p10": invert_d_mm(sub[0]["mean_f"]),
        "d_MM_p03": invert_d_mm(sub[-1]["mean_f"]),
        "chi_f_p10": sub[0]["chi_f"],
        "chi_f_p03": sub[-1]["chi_f"],
    })

print("\n=== EFFECTIVE RG FLOW SLOPE SUMMARY: g_eff ~ 1/beta_eff, k/k0 = p^(1/d_MM) ===")
print(f"{'beta0':>6} {'mode':>10} {'n_pts':>6} {'dln(beta)/dlnk':>16} {'dln(g)/dlnk':>18} {'R2':>6} {'dMM(1->0.3)':>14}")
for s in flow_summaries:
    print(f"{s['beta0']:6.3f} {s['mode']:>10} {s['n_matched_points']:6d} "
          f"{s['d_ln_beta_d_ln_k']:8.3f}+/-{s['se_d_ln_beta_d_ln_k']:<5.3f} "
          f"{s['d_ln_g_d_ln_k']:9.3f}+/-{s['se_d_ln_g_d_ln_k']:<5.3f} "
          f"{s['R2']:6.3f} {s['d_MM_p10']:5.3f}->{s['d_MM_p03']:5.3f}")

# Save matched CSV and JSON summary
with open("mcrg_2d_matched_flow.csv", "w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(matched_rows[0].keys()))
    writer.writeheader()
    writer.writerows(matched_rows)

summary = {
    "model": "2D-order causal set with unsmeared BD2 action (epsilon=1.0), weight exp(-beta * S_BD2)",
    "algorithm": "Parallel Tempering (20 replicas, beta in [0.000, 0.240]), N0=40, bare calibration N in [12, 40]",
    "phase_transition_peaks": phase_peaks,
    "flow_summaries": flow_summaries,
    "w26_a1_4d_passive_baseline": {
        "d_ln_g_d_ln_k": 1.581,
        "se": 0.185,
        "alpha_R2_BD4": 0.1720,
    },
}
with open("mcrg_2d_summary.json", "w") as fp:
    json.dump(summary, fp, indent=2)

print("\nSaved mcrg_2d_matched_flow.csv and mcrg_2d_summary.json")
