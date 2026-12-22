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
    if R >= 0.999:
        return 1.0
    if R <= 0.01:
        return 6.0
    try:
        return brentq(lambda d: mm_ordering_fraction(d) - R, 1.0, 6.0, xtol=1e-6)
    except ValueError:
        return float("nan")

def count_kde_peaks(x, rel_thresh=0.05):
    x = np.asarray(x, dtype=np.float64)
    if np.std(x) < 1e-12:
        return 1, 0.0
    kde = gaussian_kde(x, bw_method="scott")
    lo, hi = np.percentile(x, [0.2, 99.8])
    if hi <= lo:
        return 1, 0.0
    grid = np.linspace(lo, hi, 256)
    y = kde(grid)
    ymax = np.max(y)
    peaks = []
    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] > y[i + 1] and y[i] >= rel_thresh * ymax:
            peaks.append(i)
    if len(peaks) <= 1:
        return max(1, len(peaks)), 0.0
    valid_peaks = [peaks[0]]
    max_dip = 0.0
    for p in peaks[1:]:
        prev = valid_peaks[-1]
        valley = np.min(y[prev:p + 1])
        lower_peak = min(y[prev], y[p])
        dip = (lower_peak - valley) / max(lower_peak, 1e-18)
        if dip >= 0.05:
            valid_peaks.append(p)
            max_dip = max(max_dip, dip)
        else:
            if y[p] > y[prev]:
                valid_peaks[-1] = p
    return len(valid_peaks), float(max_dip)

def compute_sample_stats(x, N):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m1 = np.mean(x)
    dx = x - m1
    mu2 = np.mean(dx * dx)
    mu3 = np.mean(dx ** 3)
    mu4 = np.mean(dx ** 4)
    chi = mu2 / N
    u4 = 1.0 - mu4 / (3.0 * mu2 * mu2) if mu2 > 1e-18 else 0.0
    skew = mu3 / (mu2 ** 1.5) if mu2 > 1e-18 else 0.0
    kurt = mu4 / (mu2 * mu2) if mu2 > 1e-18 else 3.0
    denom = (kurt - 3.0) + 3.0 * ((n - 1.0) ** 2) / ((n - 2.0) * (n - 3.0))
    bc = (skew * skew + 1.0) / denom if denom > 1e-18 else 0.0
    return {
        "mean_per_N": float(m1 / N),
        "var": float(mu2),
        "chi": float(chi),
        "u4_cent": float(u4),
        "skew": float(skew),
        "kurt": float(kurt),
        "bc": float(bc),
    }

def block_bootstrap_se(x, N, n_blocks=16, n_boot=150, rng=None):
    if rng is None:
        rng = np.random.default_rng(12345)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    bsz = n // n_blocks
    if bsz < 5:
        return 0.0, 0.0, 0.0
    blocks = [x[i * bsz:(i + 1) * bsz] for i in range(n_blocks)]
    chis, u4s, bcs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        xb = np.concatenate([blocks[i] for i in idx])
        st = compute_sample_stats(xb, N)
        chis.append(st["chi"])
        u4s.append(st["u4_cent"])
        bcs.append(st["bc"])
    return float(np.std(chis)), float(np.std(u4s)), float(np.std(bcs))

def load_binary_samples(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("4i", f.read(16))
        N, n_rep, n_meas, mode = hdr
        betas = np.frombuffer(f.read(8 * n_rep), dtype=np.float64)
        tot = n_rep * n_meas
        s_bd = np.frombuffer(f.read(4 * tot), dtype=np.float32).reshape(n_rep, n_meas)
        s_eff = np.frombuffer(f.read(4 * tot), dtype=np.float32).reshape(n_rep, n_meas)
        r2 = np.frombuffer(f.read(4 * tot), dtype=np.float32).reshape(n_rep, n_meas)
        rvar = np.frombuffer(f.read(4 * tot), dtype=np.float32).reshape(n_rep, n_meas)
        ord_f = np.frombuffer(f.read(4 * tot), dtype=np.float32).reshape(n_rep, n_meas)
    return N, n_rep, n_meas, mode, betas, s_bd, s_eff, r2, rvar, ord_f

def run_pt(N, eps, lam, mode, bmin, bmax, n_rep, n_therm, n_meas, thin, seed, dump_bin=None, summary_csv=None):
    cmd = [
        BIN, str(N), f"{eps:.6f}", f"{lam:.6f}", str(mode),
        f"{bmin:.6f}", f"{bmax:.6f}", str(n_rep),
        str(n_therm), str(n_meas), str(thin), str(seed),
        dump_bin if dump_bin else "",
        summary_csv if summary_csv else ""
    ]
    res = subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True, check=True)
    return res.stdout

def run_adaptive(N, eps, lam, mode, seed_base):
    # Empirical baseline beta_c(N, eps, lam=0) ~ 760 * (0.10/eps)^2 / N
    b0 = 760.0 * ((0.10 / eps) ** 2) / N
    # Widen search slightly for nonzero lambda_loc (stabilizer shifts transition up)
    if eps <= 0.12:
        lam_factor = 1.0 + 0.35 * lam
    else:
        lam_factor = 1.0 + 1.2 * lam
    b_max_guess = max(2.5 * b0 * lam_factor, b0 + 2.0)

    # Fast Stage 1 coarse locate
    coarse_csv = os.path.join(WORKDIR, "_tmp_coarse.csv")
    run_pt(N, eps, lam, mode, 0.25 * b0, b_max_guess, 10, 250, 400, 1, seed_base, None, coarse_csv)
    df_c = pd.read_csv(coarse_csv)
    best_idx = int(df_c["chi_S"].idxmax())
    b_c_est = float(df_c.loc[best_idx, "beta"])
    if best_idx >= 8:
        b_max_guess *= 2.0
        run_pt(N, eps, lam, mode, 0.3 * b0, b_max_guess, 10, 250, 400, 1, seed_base + 77, None, coarse_csv)
        df_c = pd.read_csv(coarse_csv)
        best_idx = int(df_c["chi_S"].idxmax())
        b_c_est = float(df_c.loc[best_idx, "beta"])

    half_w = max(0.35 * b_c_est, 0.15 * b0)
    b_min_f = max(0.0, b_c_est - half_w)
    b_max_f = b_c_est + half_w

    # Tuned production budget: fast on 2 cores, high precision around peak
    if N == 24:
        n_rep_f, n_therm_f, n_meas_f, thin_f = 16, 600, 1800, 2
    elif N == 36:
        n_rep_f, n_therm_f, n_meas_f, thin_f = 16, 500, 1500, 2
    elif N == 48:
        n_rep_f, n_therm_f, n_meas_f, thin_f = 14, 400, 1200, 2
    else:
        n_rep_f, n_therm_f, n_meas_f, thin_f = 14, 350, 1000, 2

    tmp_bin = os.path.join(WORKDIR, "_tmp_samples.bin")
    tmp_csv = os.path.join(WORKDIR, "_tmp_fine.csv")
    run_pt(N, eps, lam, mode, b_min_f, b_max_f, n_rep_f, n_therm_f, n_meas_f, thin_f, seed_base + 1000, tmp_bin, tmp_csv)

    df_f = pd.read_csv(tmp_csv)
    _, _, _, _, betas, s_bd, s_eff, r2, rvar, ord_f = load_binary_samples(tmp_bin)

    rows = []
    for r in range(len(betas)):
        x = s_bd[r]
        st = compute_sample_stats(x, N)
        ord_m = float(np.mean(ord_f[r]))
        d_mm = invert_d_mm(ord_m)
        rows.append({
            "mode": mode,
            "eps": eps,
            "lambda_loc": lam,
            "N": N,
            "beta": float(betas[r]),
            "s_bd_mean": st["mean_per_N"],
            "chi_S": st["chi"],
            "u4_cent_S": st["u4_cent"],
            "skew_S": st["skew"],
            "kurt_S": st["kurt"],
            "bc_S": st["bc"],
            "s_eff_mean": float(df_f.loc[r, "s_eff_mean"]),
            "chi_eff": float(df_f.loc[r, "chi_eff"]),
            "u4_cent_eff": float(df_f.loc[r, "u4_cent_eff"]),
            "r2_mean": float(np.mean(r2[r]) / N),
            "r_var_mean": float(np.mean(rvar[r])),
            "ord_mean": ord_m,
            "d_mm": float(d_mm),
            "acc_move": float(df_f.loc[r, "acc_move"]),
            "acc_swap": float(df_f.loc[r, "acc_swap"]),
        })

    chi_arr = [rw["chi_S"] for rw in rows]
    r_peak = int(np.argmax(chi_arr))
    x_peak = s_bd[r_peak]
    chi_se, u4_se, bc_se = block_bootstrap_se(x_peak, N, n_blocks=16, n_boot=150)
    n_peaks, dip_depth = count_kde_peaks(x_peak)

    u4_arr = [rw["u4_cent_S"] for rw in rows]
    u4_min = float(np.min(u4_arr))
    u4_max = float(np.max(u4_arr))
    r_u4min = int(np.argmin(u4_arr))
    n_peaks_u4min, dip_u4min = count_kde_peaks(s_bd[r_u4min])

    peak_info = dict(rows[r_peak])
    peak_info.update({
        "chi_S_se": chi_se,
        "u4_cent_S_se": u4_se,
        "bc_S_se": bc_se,
        "kde_peaks": int(n_peaks),
        "kde_dip": float(dip_depth),
        "u4_min_window": u4_min,
        "u4_max_window": u4_max,
        "kde_peaks_at_u4min": int(n_peaks_u4min),
        "dip_at_u4min": float(dip_u4min),
        "beta_min_win": float(b_min_f),
        "beta_max_win": float(b_max_f),
    })

    for p in (coarse_csv, tmp_bin, tmp_csv):
        if os.path.exists(p):
            os.remove(p)

    return rows, peak_info

def fit_scaling_exponent(peaks_subset):
    ps = sorted(peaks_subset, key=lambda d: d["N"])
    Ns = np.array([d["N"] for d in ps], dtype=np.float64)
    chis = np.array([max(d["chi_S"], 1e-12) for d in ps], dtype=np.float64)
    chi_ses = np.array([max(d["chi_S_se"], 1e-12) for d in ps], dtype=np.float64)
    x = np.log(Ns)
    y = np.log(chis)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    resid = y - y_hat
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    se_slope = math.sqrt((ss_res / (len(x) - 2)) / np.sum((x - np.mean(x)) ** 2)) if len(x) > 2 else 0.0
    return {
        "gamma_over_nu": float(slope),
        "gamma_over_nu_se": float(se_slope),
        "r2": float(r2),
        "Ns": Ns.tolist(),
        "chi_max": chis.tolist(),
        "chi_max_se": chi_ses.tolist(),
    }

def detect_u4_crossings(curve_rows):
    by_N = {}
    for rw in curve_rows:
        by_N.setdefault(rw["N"], []).append(rw)
    Ns = sorted(by_N.keys())
    if len(Ns) < 2:
        return []
    for n in Ns:
        by_N[n] = sorted(by_N[n], key=lambda d: d["beta"])
    crossings = []
    for i in range(len(Ns)):
        for j in range(i + 1, len(Ns)):
            n1, n2 = Ns[i], Ns[j]
            b1 = np.array([d["beta"] for d in by_N[n1]])
            u1 = np.array([d["u4_cent_S"] for d in by_N[n1]])
            b2 = np.array([d["beta"] for d in by_N[n2]])
            u2 = np.array([d["u4_cent_S"] for d in by_N[n2]])
            lo = max(b1.min(), b2.min())
            hi = min(b1.max(), b2.max())
            if hi <= lo:
                continue
            bg = np.linspace(lo, hi, 200)
            diff = np.interp(bg, b1, u1) - np.interp(bg, b2, u2)
            for k in range(len(bg) - 1):
                if diff[k] == 0.0 or (diff[k] < 0 and diff[k + 1] > 0) or (diff[k] > 0 and diff[k + 1] < 0):
                    frac = abs(diff[k]) / max(abs(diff[k]) + abs(diff[k + 1]), 1e-18)
                    bcross = bg[k] + frac * (bg[k + 1] - bg[k])
                    ucross = float(np.interp(bcross, b1, u1))
                    crossings.append({
                        "N1": int(n1), "N2": int(n2),
                        "beta_cross": float(bcross),
                        "u4_cross": ucross,
                    })
    return crossings

def main():
    t0 = time.time()
    all_curves = []
    all_peaks = []
    analyses = {}

    jobs = []
    # Primary: mode=0 (sym), eps=0.10, requested lambda grid
    for lam in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]:
        jobs.append((0, 0.10, lam))
    # Secondary: mode=0 (sym), eps=0.20, requested lambda grid
    for lam in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]:
        jobs.append((0, 0.20, lam))
    # Past-only local curvature check (mode=1)
    for lam in [0.25, 1.0]:
        jobs.append((1, 0.10, lam))
    # Wave-27 global stabilizer control (mode=2)
    for lam in [0.25, 1.0]:
        jobs.append((2, 0.20, lam))

    Ns = [24, 36, 48, 64]
    seed_counter = 20261222

    for (mode, eps, lam) in jobs:
        key = f"mode{mode}_eps{eps:.2f}_lam{lam:.2f}"
        sub_curves = []
        sub_peaks = []
        print(f"Running {key} ...", flush=True)
        for N in Ns:
            seed_counter += 137
            rows, pk = run_adaptive(N, eps, lam, mode, seed_counter)
            all_curves.extend(rows)
            sub_curves.extend(rows)
            all_peaks.append(pk)
            sub_peaks.append(pk)
            print(f"  N={N:2d}  beta_c={pk['beta']:6.3f}  chi_S={pk['chi_S']:.5f}±{pk['chi_S_se']:.5f}  "
                  f"U4={pk['u4_cent_S']:+.3f} (min={pk['u4_min_window']:+.3f})  "
                  f"BC={pk['bc_S']:.3f}  KDE={pk['kde_peaks']}  d_MM={pk['d_mm']:.3f}", flush=True)
        scaling = fit_scaling_exponent(sub_peaks)
        crossings = detect_u4_crossings(sub_curves)
        nt_cross = [c for c in crossings if 0.05 < c["u4_cross"] < 0.62]
        analyses[key] = {
            "mode": mode, "eps": eps, "lambda_loc": lam,
            "scaling": scaling,
            "n_crossings_total": len(crossings),
            "n_crossings_nontrivial": len(nt_cross),
            "crossings_sample": crossings[:12],
            "mean_d_mm_peak": float(np.mean([p["d_mm"] for p in sub_peaks])),
            "mean_bc_peak": float(np.mean([p["bc_S"] for p in sub_peaks])),
            "mean_u4_peak": float(np.mean([p["u4_cent_S"] for p in sub_peaks])),
            "min_u4_across_N": float(np.min([p["u4_min_window"] for p in sub_peaks])),
        }
        print(f"  -> gamma/nu = {scaling['gamma_over_nu']:.3f}±{scaling['gamma_over_nu_se']:.3f} (R2={scaling['r2']:.3f}), "
              f"crossings={len(crossings)} (nontriv={len(nt_cross)})", flush=True)

    pd.DataFrame(all_curves).to_csv(os.path.join(WORKDIR, "wave28_full_curves.csv"), index=False)
    pd.DataFrame(all_peaks).to_csv(os.path.join(WORKDIR, "wave28_peaks.csv"), index=False)
    with open(os.path.join(WORKDIR, "wave28_summary.json"), "w") as f:
        json.dump({
            "elapsed_sec": round(time.time() - t0, 2),
            "analyses": analyses,
        }, f, indent=2)
    print(f"DONE in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
