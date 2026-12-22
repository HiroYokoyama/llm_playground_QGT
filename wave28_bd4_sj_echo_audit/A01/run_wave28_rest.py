#!/usr/bin/env python3
import os
import json
import math
import time
import struct
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.special import gamma as gamma_fn
from scipy.optimize import brentq

BIN = "./pt_bd2_local"
WORKDIR = os.path.dirname(os.path.abspath(__file__))

def mm_ordering_fraction(d):
    return (gamma_fn(d + 1.0) * gamma_fn(d / 2.0)) / (2.0 * gamma_fn(1.5 * d))

def invert_d_mm(R):
    if R >= 0.999: return 1.0
    if R <= 0.01: return 6.0
    try:
        return brentq(lambda d: mm_ordering_fraction(d) - R, 1.0, 6.0, xtol=1e-6)
    except ValueError:
        return float("nan")

def count_kde_peaks(x, rel_thresh=0.05):
    x = np.asarray(x, dtype=np.float64)
    if np.std(x) < 1e-12: return 1, 0.0
    kde = gaussian_kde(x, bw_method="scott")
    lo, hi = np.percentile(x, [0.2, 99.8])
    if hi <= lo: return 1, 0.0
    grid = np.linspace(lo, hi, 256)
    y = kde(grid)
    ymax = np.max(y)
    peaks = [i for i in range(1, len(y) - 1) if y[i] > y[i-1] and y[i] > y[i+1] and y[i] >= rel_thresh * ymax]
    if len(peaks) <= 1: return max(1, len(peaks)), 0.0
    valid = [peaks[0]]
    max_dip = 0.0
    for p in peaks[1:]:
        prev = valid[-1]
        valley = np.min(y[prev:p+1])
        lp = min(y[prev], y[p])
        dip = (lp - valley) / max(lp, 1e-18)
        if dip >= 0.05:
            valid.append(p)
            max_dip = max(max_dip, dip)
        elif y[p] > y[prev]:
            valid[-1] = p
    return len(valid), float(max_dip)

def stats(x, N):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m1 = np.mean(x)
    dx = x - m1
    mu2 = np.mean(dx*dx)
    mu3 = np.mean(dx**3)
    mu4 = np.mean(dx**4)
    chi = mu2 / N
    u4 = 1.0 - mu4 / (3.0 * mu2 * mu2) if mu2 > 1e-18 else 0.0
    skew = mu3 / (mu2**1.5) if mu2 > 1e-18 else 0.0
    kurt = mu4 / (mu2*mu2) if mu2 > 1e-18 else 3.0
    denom = (kurt - 3.0) + 3.0 * ((n - 1.0)**2) / ((n - 2.0)*(n - 3.0))
    bc = (skew*skew + 1.0) / denom if denom > 1e-18 else 0.0
    return float(m1/N), float(chi), float(u4), float(skew), float(kurt), float(bc)

def load_bin(path):
    with open(path, "rb") as f:
        N, n_rep, n_meas, mode = struct.unpack("4i", f.read(16))
        betas = np.frombuffer(f.read(8*n_rep), dtype=np.float64)
        tot = n_rep * n_meas
        s_bd = np.frombuffer(f.read(4*tot), dtype=np.float32).reshape(n_rep, n_meas)
        s_eff = np.frombuffer(f.read(4*tot), dtype=np.float32).reshape(n_rep, n_meas)
        r2 = np.frombuffer(f.read(4*tot), dtype=np.float32).reshape(n_rep, n_meas)
        rvar = np.frombuffer(f.read(4*tot), dtype=np.float32).reshape(n_rep, n_meas)
        ord_f = np.frombuffer(f.read(4*tot), dtype=np.float32).reshape(n_rep, n_meas)
    return N, n_rep, n_meas, mode, betas, s_bd, s_eff, r2, rvar, ord_f

def run_one(N, eps, lam, mode, seed):
    b0 = 760.0 * ((0.10 / eps) ** 2) / N
    if eps <= 0.12:
        b_lo = 0.65 * b0
        b_hi = 1.65 * b0 * (1.0 + 0.12 * min(lam, 10.0))
    else:
        b_lo = 0.55 * b0
        b_hi = 2.00 * b0 * (1.0 + 1.50 * lam)

    if N <= 36:
        n_rep, n_therm, n_meas, thin = 12, 350, 900, 2
    elif N == 48:
        n_rep, n_therm, n_meas, thin = 12, 300, 750, 2
    else:
        n_rep, n_therm, n_meas, thin = 12, 250, 600, 2

    tmp_bin = os.path.join(WORKDIR, "_tmp_fast.bin")
    tmp_csv = os.path.join(WORKDIR, "_tmp_fast.csv")
    cmd = [BIN, str(N), f"{eps:.6f}", f"{lam:.6f}", str(mode),
           f"{b_lo:.6f}", f"{b_hi:.6f}", str(n_rep),
           str(n_therm), str(n_meas), str(thin), str(seed), tmp_bin, tmp_csv]
    subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True, check=True)
    df_f = pd.read_csv(tmp_csv)
    _, _, _, _, betas, s_bd, s_eff, r2, rvar, ord_f = load_bin(tmp_bin)
    os.remove(tmp_bin); os.remove(tmp_csv)

    rows = []
    for r in range(len(betas)):
        s_m, chi, u4, sk, ku, bc = stats(s_bd[r], N)
        ord_m = float(np.mean(ord_f[r]))
        rows.append({
            "mode": mode, "eps": eps, "lambda_loc": lam, "N": N,
            "beta": float(betas[r]), "s_bd_mean": s_m, "chi_S": chi,
            "u4_cent_S": u4, "skew_S": sk, "kurt_S": ku, "bc_S": bc,
            "r2_mean": float(np.mean(r2[r]) / N),
            "r_var_mean": float(np.mean(rvar[r])),
            "ord_mean": ord_m, "d_mm": float(invert_d_mm(ord_m)),
            "acc_move": float(df_f.loc[r, "acc_move"]),
            "acc_swap": float(df_f.loc[r, "acc_swap"]),
        })
    r_pk = int(np.argmax([rw["chi_S"] for rw in rows]))
    n_peaks, dip = count_kde_peaks(s_bd[r_pk])
    u4_min = float(np.min([rw["u4_cent_S"] for rw in rows]))
    pk = dict(rows[r_pk])
    pk["kde_peaks"] = int(n_peaks)
    pk["kde_dip"] = float(dip)
    pk["u4_min_window"] = u4_min
    pk["beta_lo"] = float(b_lo)
    pk["beta_hi"] = float(b_hi)
    return rows, pk

def fit_exp(ps):
    ps = sorted(ps, key=lambda d: d["N"])
    x = np.log([d["N"] for d in ps])
    y = np.log([max(d["chi_S"], 1e-12) for d in ps])
    slope, intercept = np.polyfit(x, y, 1)
    yh = slope * x + intercept
    ss_res = np.sum((y - yh)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    se = math.sqrt((ss_res / (len(x) - 2)) / np.sum((x - np.mean(x))**2)) if len(x) > 2 else 0.0
    return float(slope), float(se), float(r2)

def detect_crossings(rows):
    by_N = {}
    for rw in rows:
        by_N.setdefault(rw["N"], []).append(rw)
    Ns = sorted(by_N.keys())
    for n in Ns:
        by_N[n] = sorted(by_N[n], key=lambda d: d["beta"])
    cross = []
    for i in range(len(Ns)):
        for j in range(i+1, len(Ns)):
            n1, n2 = Ns[i], Ns[j]
            b1 = np.array([d["beta"] for d in by_N[n1]])
            u1 = np.array([d["u4_cent_S"] for d in by_N[n1]])
            b2 = np.array([d["beta"] for d in by_N[n2]])
            u2 = np.array([d["u4_cent_S"] for d in by_N[n2]])
            lo, hi = max(b1.min(), b2.min()), min(b1.max(), b2.max())
            if hi <= lo: continue
            bg = np.linspace(lo, hi, 150)
            diff = np.interp(bg, b1, u1) - np.interp(bg, b2, u2)
            for k in range(len(bg)-1):
                if diff[k] == 0 or (diff[k] < 0 and diff[k+1] > 0) or (diff[k] > 0 and diff[k+1] < 0):
                    fr = abs(diff[k]) / max(abs(diff[k]) + abs(diff[k+1]), 1e-18)
                    bc = float(bg[k] + fr*(bg[k+1]-bg[k]))
                    uc = float(np.interp(bc, b1, u1))
                    cross.append({"N1": n1, "N2": n2, "beta_cross": bc, "u4_cross": uc})
    return cross

def main():
    t0 = time.time()
    jobs = [
        # Remaining eps=0.10 required + strong coupling probe
        (0, 0.10, 0.50),
        (0, 0.10, 1.00),
        (0, 0.10, 4.00),
        (0, 0.10, 8.00),
        # Full eps=0.20 required grid
        (0, 0.20, 0.00),
        (0, 0.20, 0.05),
        (0, 0.20, 0.10),
        (0, 0.20, 0.25),
        (0, 0.20, 0.50),
        (0, 0.20, 1.00),
        # Past-only local check + Wave 27 global control
        (1, 0.10, 1.00),
        (2, 0.20, 1.00),
    ]
    Ns = [24, 36, 48, 64]
    all_rows, all_peaks, summary = [], [], {}
    seed = 777001
    for mode, eps, lam in jobs:
        key = f"mode{mode}_eps{eps:.2f}_lam{lam:.2f}"
        sub_r, sub_p = [], []
        print(f"Running {key} ...", flush=True)
        for N in Ns:
            seed += 97
            rws, pk = run_one(N, eps, lam, mode, seed)
            all_rows.extend(rws); sub_r.extend(rws)
            all_peaks.append(pk); sub_p.append(pk)
            print(f"  N={N:2d}  bc={pk['beta']:6.2f}  chi={pk['chi_S']:.5f}  "
                  f"U4={pk['u4_cent_S']:+.3f} (min={pk['u4_min_window']:+.3f})  "
                  f"BC={pk['bc_S']:.3f}  KDE={pk['kde_peaks']}  dMM={pk['d_mm']:.3f}  "
                  f"rvar={pk['r_var_mean']:.4f}", flush=True)
        gnu, gnu_se, r2 = fit_exp(sub_p)
        cr = detect_crossings(sub_r)
        nt = [c for c in cr if 0.05 < c["u4_cross"] < 0.62]
        summary[key] = {
            "mode": mode, "eps": eps, "lambda_loc": lam,
            "gamma_over_nu": gnu, "gamma_over_nu_se": gnu_se, "r2": r2,
            "n_cross": len(cr), "n_cross_nontriv": len(nt),
            "mean_d_mm": float(np.mean([p["d_mm"] for p in sub_p])),
            "mean_bc": float(np.mean([p["bc_S"] for p in sub_p])),
            "min_u4": float(np.min([p["u4_min_window"] for p in sub_p])),
            "max_u4_peak": float(np.max([p["u4_cent_S"] for p in sub_p])),
            "peaks": sub_p,
            "crossings_sample": cr[:10],
        }
        print(f"  -> gamma/nu={gnu:.3f}±{gnu_se:.3f} (R2={r2:.3f})  cross={len(cr)} (nontriv={len(nt)})", flush=True)

    pd.DataFrame(all_rows).to_csv(os.path.join(WORKDIR, "wave28_rest_curves.csv"), index=False)
    pd.DataFrame(all_peaks).to_csv(os.path.join(WORKDIR, "wave28_rest_peaks.csv"), index=False)
    with open(os.path.join(WORKDIR, "wave28_rest_summary.json"), "w") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 2), "analyses": summary}, f, indent=2)
    print(f"ALL DONE in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
