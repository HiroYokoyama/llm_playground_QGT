import csv
import json
import math
import numpy as np
from scipy.special import gamma
from scipy.optimize import brentq
from scipy.interpolate import LinearNDInterpolator

def mm_ordering_fraction(d):
    return (gamma(d + 1.0) * gamma(d / 2.0)) / (2.0 * gamma(1.5 * d))

def invert_d_mm(f):
    if f <= 0.0:
        return float("inf")
    if f >= 1.0:
        return 1.0
    # f(d) is strictly decreasing from 1 (at d=1) to 0 (as d -> inf)
    try:
        return float(brentq(lambda d: mm_ordering_fraction(d) - f, 1.0, 40.0))
    except ValueError:
        return float("nan")

rows = []
with open("mcrg_2d_raw.csv", "r") as fp:
    reader = csv.DictReader(fp)
    for r in reader:
        rows.append({
            "mode": r["mode"],
            "N": int(r["N"]),
            "beta": float(r["beta"]),
            "p": float(r["p"]),
            "mean_N_eff": float(r["mean_N_eff"]),
            "mean_S": float(r["mean_S"]),
            "var_S": float(r["var_S"]),
            "mean_s": float(r["mean_s"]),
            "C_V": float(r["C_V"]),
            "mean_f": float(r["mean_f"]),
            "var_f": float(r["var_f"]),
            "chi_f": float(r["chi_f"]),
            "n_samp": int(r["n_samp"]),
            "acc_rate": float(r["acc_rate"]),
        })

print("=== BARE PHASE SCAN (N=36) ===")
print(f"{'beta':>6} {'<S>':>10} {'<s>':>9} {'C_V':>9} {'<f>':>8} {'d_MM':>6} {'chi_f':>8} {'acc':>6}")
scan36 = [r for r in rows if r["mode"] == "bare" and r["N"] == 36]
for r in scan36:
    dmm = invert_d_mm(r["mean_f"])
    print(f"{r['beta']:6.2f} {r['mean_S']:10.3f} {r['mean_s']:9.4f} {r['C_V']:9.4f} {r['mean_f']:8.4f} {dmm:6.3f} {r['chi_f']:8.4f} {r['acc_rate']:6.3f}")

print("\n=== BARE SCAN SUMMARY ACROSS N (beta=0.00, 0.50, 0.56, 0.62, 0.75, 0.85) ===")
for b in [0.00, 0.50, 0.56, 0.62, 0.75, 0.85]:
    sub = [r for r in rows if r["mode"] == "bare" and abs(r["beta"] - b) < 1e-3]
    sub.sort(key=lambda x: x["N"])
    line = f"beta={b:.2f}: " + " | ".join([f"N={r['N']}:<s>={r['mean_s']:.3f},f={r['mean_f']:.3f},CV={r['C_V']:.2f}" for r in sub])
    print(line)

print("\n=== DYNAMICAL & PASSIVE MCRG RAW (N_0=40) ===")
for m_beta in [0.00, 0.45, 0.52, 0.58, 0.64]:
    sub = [r for r in rows if r["mode"] in ("passive", "dynamical") and abs(r["beta"] - m_beta) < 1e-3]
    print(f"\n-- beta_0 = {m_beta:.2f} ({sub[0]['mode']}) --")
    print(f"{'p':>5} {'<N_eff>':>8} {'<S>':>9} {'<s>':>9} {'<f>':>8} {'d_MM':>6} {'chi_f':>8} {'C_V_eff':>9}")
    for r in sub:
        dmm = invert_d_mm(r["mean_f"])
        print(f"{r['p']:5.2f} {r['mean_N_eff']:8.2f} {r['mean_S']:9.3f} {r['mean_s']:9.4f} {r['mean_f']:8.4f} {dmm:6.3f} {r['chi_f']:8.4f} {r['C_V']:9.4f}")
