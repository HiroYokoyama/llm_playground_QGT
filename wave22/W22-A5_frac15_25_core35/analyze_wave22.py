import csv
import json
import math
from collections import defaultdict
import numpy as np
from scipy import stats

FILES = [
    (8000,  50, "wave22_N8000_M50.csv"),
    (12000, 16, "wave22_N12000_M16.csv"),
    (16000,  6, "wave22_N16000_M6.csv"),
]

CUTS = [
    "np600", "np800", "np1000", "np1200",
    "frac10", "frac15", "frac20", "frac25",
    "core35", "core35_f10",
]

def paired_stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    m = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if m > 1 else float("nan")
    sem = sd / math.sqrt(m) if m > 1 else float("nan")
    t = mean / sem if (sem and sem > 0) else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=m - 1)) if m > 1 and np.isfinite(t) else float("nan")
    return dict(M=m, mean=mean, sd=sd, sem=sem, t=t, p=p)

summary = {}

for N, M_exp, fname in FILES:
    rows = defaultdict(list)
    with open(fname) as f:
        for r in csv.DictReader(f):
            rows[r["cut"]].append({
                "R_mink": float(r["R_mink"]),
                "R_rad": float(r["R_rad"]),
                "R_mat": float(r["R_mat"]),
                "R_true_mat": float(r["R_true_mat"]),
                "cnt_rad": int(r["cnt_rad"]),
                "npmean_rad": float(r["npmean_rad"]),
            })

    summary[N] = {}
    print(f"\n================ N = {N} (M = {M_exp}, eta_c = 1.30, eps = 0.050) ================")
    hdr = (f"{'cut':10s} {'cnt_R':>6s} {'np_R':>6s} {'R_true':>7s} | "
           f"{'Mat-Rad':>8s} {'SEM':>6s} {'t_MR':>6s} {'p_MR':>9s} {'ratio':>11s} | "
           f"{'Rad-Mink':>8s} {'SEM':>6s} {'t_RM':>6s} {'p_RM':>9s} | "
           f"{'Mat-Mink':>8s} {'t_MM':>6s}")
    print(hdr)
    print("-" * len(hdr))

    for c in CUTS:
        rs = rows[c]
        rm = np.array([r["R_mink"] for r in rs])
        rr = np.array([r["R_rad"] for r in rs])
        rmt = np.array([r["R_mat"] for r in rs])
        rt = float(np.mean([r["R_true_mat"] for r in rs]))
        cnt_r = float(np.mean([r["cnt_rad"] for r in rs]))
        np_r = float(np.mean([r["npmean_rad"] for r in rs]))

        s_mr = paired_stats(rmt - rr)
        s_rm = paired_stats(rr - rm)
        s_mm = paired_stats(rmt - rm)
        ratio = s_mr["mean"] / rt if rt > 0 else float("nan")
        ratio_sem = s_mr["sem"] / rt if rt > 0 else float("nan")

        summary[N][c] = {
            "cnt_rad": cnt_r, "npmean_rad": np_r, "R_true_mat": rt,
            "R_mink": float(np.mean(rm)), "R_rad": float(np.mean(rr)), "R_mat": float(np.mean(rmt)),
            "Mat_minus_Rad": s_mr,
            "Rad_minus_Mink": s_rm,
            "Mat_minus_Mink": s_mm,
            "ratio": ratio, "ratio_sem": ratio_sem,
        }

        print(f"{c:10s} {cnt_r:6.0f} {np_r:6.0f} {rt:7.3f} | "
              f"{s_mr['mean']:8.3f} {s_mr['sem']:6.3f} {s_mr['t']:+6.2f} {s_mr['p']:9.2e} {ratio:5.2f}+/-{ratio_sem:.2f} | "
              f"{s_rm['mean']:8.3f} {s_rm['sem']:6.3f} {s_rm['t']:+6.2f} {s_rm['p']:9.2e} | "
              f"{s_mm['mean']:8.3f} {s_mm['t']:+6.2f}")

# Fit power law |B_Rad(N)| = A * N^(-gamma)
print("\n================ Finite-N Decay Fit: |B_Rad(N)| = A * N^(-gamma) ================")
print(f"{'cut':10s} {'|B(8k)|':>9s} {'|B(12k)|':>9s} {'|B(16k)|':>9s} {'gamma_OLS':>10s} {'A_OLS':>10s} {'R2':>6s} {'gamma_WLS':>10s} {'sign(8k,12k,16k)':>18s}")
print("-" * 98)

fits = {}
Ns = np.array([8000.0, 12000.0, 16000.0])
logN = np.log(Ns)

for c in CUTS:
    vals = np.array([summary[int(n)][c]["Rad_minus_Mink"]["mean"] for n in Ns])
    sems = np.array([summary[int(n)][c]["Rad_minus_Mink"]["sem"] for n in Ns])
    absv = np.abs(vals)
    signs = ",".join("+" if v >= 0 else "-" for v in vals)
    if np.all(absv > 0):
        logy = np.log(absv)
        # Unweighted OLS
        slope, intercept, r_val, _, _ = stats.linregress(logN, logy)
        gamma_ols = -slope
        A_ols = math.exp(intercept)
        r2 = r_val ** 2
        # Weighted OLS in log space: Var(log|B|) ~ (sem / |B|)^2
        w = (absv / np.maximum(sems, 1e-12)) ** 2
        X = np.vstack([np.ones_like(logN), logN]).T
        W = np.diag(w)
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ logy)
        gamma_wls = -beta[1]
        fits[c] = {
            "absB": absv.tolist(), "signedB": vals.tolist(), "semB": sems.tolist(),
            "gamma_ols": float(gamma_ols), "A_ols": float(A_ols), "r2_ols": float(r2),
            "gamma_wls": float(gamma_wls), "A_wls": float(math.exp(beta[0])),
        }
        print(f"{c:10s} {absv[0]:9.3f} {absv[1]:9.3f} {absv[2]:9.3f} {gamma_ols:10.3f} {A_ols:10.3e} {r2:6.3f} {gamma_wls:10.3f} {signs:>18s}")

# Combined pooled z-score across N for null purity and detection checks
print("\n================ Null-Purity & Detection Check Across N ================")
print(f"{'cut':10s} {'|t_RM|<1.5 & p>0.10?':>22s} {'t_RM(8k,12k,16k)':>24s} {'Stouffer_Z(MR)':>15s} {'Stouffer_Z(MM)':>15s}")
for c in CUTS:
    t_rm = [summary[int(n)][c]["Rad_minus_Mink"]["t"] for n in Ns]
    p_rm = [summary[int(n)][c]["Rad_minus_Mink"]["p"] for n in Ns]
    ok_all = all(abs(t) < 1.5 and p > 0.10 for t, p in zip(t_rm, p_rm))
    t_mr = [summary[int(n)][c]["Mat_minus_Rad"]["t"] for n in Ns]
    t_mm = [summary[int(n)][c]["Mat_minus_Mink"]["t"] for n in Ns]
    z_mr_comb = sum(t_mr) / math.sqrt(len(t_mr))
    z_mm_comb = sum(t_mm) / math.sqrt(len(t_mm))
    t_str = f"({t_rm[0]:+.2f},{t_rm[1]:+.2f},{t_rm[2]:+.2f})"
    print(f"{c:10s} {str(ok_all):>22s} {t_str:>24s} {z_mr_comb:+15.2f} {z_mm_comb:+15.2f}")

with open("wave22_summary.json", "w") as f:
    json.dump({"summary": summary, "fits": fits}, f, indent=2)
print("\nSaved wave22_summary.json")
